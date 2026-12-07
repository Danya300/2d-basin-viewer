//! GPU path for the 2D basin model.
//!
//! The vertical heat equation is solved implicitly inside each column (Thomas
//! algorithm in a compute shader), while the lateral coupling is iterated with
//! Picard sweeps on the GPU.  Properties are evaluated at 40 °C once per epoch;
//! this keeps the shader simple and is clearly marked as experimental.

use std::collections::HashMap;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::basin::{BasinData, Lithotype};
use crate::field2d::{
    build_snapshot, cell_props, compute_ro_steps, first_valid, initial_guess, map_previous,
    FieldMesh, FieldOptions, FieldResult, TimeMesh, TimeValues,
};

const SEC_PER_MA: f64 = 1.0e6 * 365.25 * 86400.0;
const NODE_STRIDE: usize = 8;
const MAX_NZ: usize = 32;
const PICARD_ITERS: usize = 200;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    nx: u32,
    nz: u32,
    pad0: u32,
    pad1: u32,
}

struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

struct StepParams {
    nx: usize,
    nz: usize,
    node: Vec<f32>,
    column: Vec<f32>,
    initial: Vec<f32>,
    previous: Vec<f32>,
}

fn create_gpu_context() -> Result<GpuContext, String> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|error| format!("wgpu: не найден GPU-адаптер: {error}"))?;

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("basin-gpu"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|error| format!("wgpu: не удалось создать устройство: {error}"))?;

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("basin-2d-shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("field2d_gpu.wgsl").into()),
    });

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("basin-2d-layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("basin-2d-pipeline-layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("basin-2d-pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    Ok(GpuContext {
        device,
        queue,
        pipeline,
        bind_group_layout,
    })
}

fn buffer_with_data<T: Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn empty_storage(device: &wgpu::Device, label: &str, bytes: u64, copy_src: bool) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE;
    if copy_src {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage,
        mapped_at_creation: false,
    })
}

fn make_bind_group(
    context: &GpuContext,
    t_old: &wgpu::Buffer,
    t_new: &wgpu::Buffer,
    t_prev: &wgpu::Buffer,
    node: &wgpu::Buffer,
    column: &wgpu::Buffer,
    uniform: &wgpu::Buffer,
) -> wgpu::BindGroup {
    context.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("basin-2d-bind-group"),
        layout: &context.bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: t_old.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: t_new.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: t_prev.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: node.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: column.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: uniform.as_entire_binding(),
            },
        ],
    })
}

fn dispatch(context: &GpuContext, bind_group: &wgpu::BindGroup, nx: usize) {
    let mut encoder = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("basin-2d-encoder"),
        });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("basin-2d-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&context.pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups((nx as u32).div_ceil(64), 1, 1);
    }
    context.queue.submit(Some(encoder.finish()));
}

pub fn run_model_gpu(data: &BasinData, options: &FieldOptions) -> Result<FieldResult, String> {
    let mesh = FieldMesh::build(data, options)?;
    let nx = mesh.x.len();
    let lithotypes: HashMap<i64, Lithotype> = data
        .lithotypes
        .iter()
        .map(|(id, value)| (*id, value.clone()))
        .collect();
    let context = create_gpu_context()?;

    let start = std::time::Instant::now();
    let mut temperatures: Vec<TimeValues> = Vec::with_capacity(mesh.steps.len());
    let mut previous: Option<TimeValues> = None;
    let mut previous_tsurf: Option<Vec<f64>> = None;

    for (step, time_mesh) in mesh.steps.iter().enumerate() {
        let nz = time_mesh.active.len() + 1;
        if nz > MAX_NZ {
            return Err(format!(
                "wgpu-решатель поддерживает не более {MAX_NZ} узлов по Z, получено {nz}"
            ));
        }

        let initial_nodes = if step == 0 {
            initial_guess(&lithotypes, time_mesh, nx, nz, options)?
        } else {
            map_previous(
                previous.as_ref().expect("previous temperature"),
                &mesh.steps[step - 1],
                time_mesh,
                previous_tsurf.as_ref().expect("previous tsurf"),
                nx,
                nz,
            )
        };

        let dt_sec = if step == 0 {
            None
        } else {
            Some((mesh.steps[step - 1].time - time_mesh.time) * SEC_PER_MA)
        };
        let params = build_step_params(
            time_mesh,
            &mesh.x,
            options,
            &lithotypes,
            dt_sec,
            &initial_nodes,
        )?;
        let nodes = solve_step_gpu(&context, &params)?;
        let values = TimeValues::from_nodes(&nodes, nx, nz);
        temperatures.push(values);

        previous = temperatures.last().cloned();
        previous_tsurf = Some(time_mesh.tsurf.clone());
    }

    let ro_steps = compute_ro_steps(data, &mesh, &temperatures, options.ro_a_scale)?;
    let temperature = mesh
        .steps
        .iter()
        .zip(temperatures.iter())
        .map(|(time_mesh, values)| build_snapshot(time_mesh, &mesh.x, values))
        .collect();
    let ro = mesh
        .steps
        .iter()
        .zip(ro_steps.iter())
        .map(|(time_mesh, values)| build_snapshot(time_mesh, &mesh.x, values))
        .collect();

    let adapter_name = "wgpu";
    eprintln!(
        "wgpu-решатель: {adapter_name}, {:.2} с, {} эпох",
        start.elapsed().as_secs_f64(),
        mesh.steps.len()
    );

    Ok(FieldResult {
        times: mesh.steps.iter().map(|mesh| mesh.time).collect(),
        temperature,
        ro,
    })
}

fn build_step_params(
    mesh: &TimeMesh,
    x_grid: &[f64],
    options: &FieldOptions,
    lithotypes: &HashMap<i64, Lithotype>,
    dt_sec: Option<f64>,
    initial_nodes: &[f64],
) -> Result<StepParams, String> {
    let nx = x_grid.len();
    let nz = mesh.active.len() + 1;
    let n = nx * nz;
    if initial_nodes.len() != n {
        return Err(format!(
            "wgpu: initial nodes {} != {n}",
            initial_nodes.len()
        ));
    }

    let mut dx_left = vec![0.0f64; nx];
    let mut dx_right = vec![0.0f64; nx];
    for i in 1..nx {
        dx_left[i] = (x_grid[i] - x_grid[i - 1]).max(0.0);
    }
    for i in 0..(nx - 1) {
        dx_right[i] = (x_grid[i + 1] - x_grid[i]).max(0.0);
    }
    let dx_cell: Vec<f64> = (0..nx)
        .map(|i| 0.5 * (dx_left[i] + dx_right[i]))
        .collect();

    let mut lam_cell = vec![0.0f32; n];
    let mut rc_cell = vec![0.0f32; n];
    let mut a_cell = vec![0.0f32; n];
    let mut dz_cell = vec![0.0f32; n];
    for k in 0..mesh.active.len() {
        for i in 0..nx {
            let row = k * nx + i;
            let dz = mesh.layers[k].dz[i];
            dz_cell[row] = dz as f32;
            if mesh.layers[k].valid[i] && dz > 1e-9 {
                let props = cell_props(lithotypes, mesh, k, i, 40.0, options)?;
                lam_cell[row] = props.lam as f32;
                rc_cell[row] = props.rc as f32;
                a_cell[row] = props.a as f32;
            }
        }
    }

    let mut z_node = vec![f64::NAN; n];
    for k in 0..mesh.active.len() {
        for i in 0..nx {
            if !mesh.layers[k].valid[i] {
                continue;
            }
            let top = k * nx + i;
            if z_node[top].is_nan() {
                z_node[top] = mesh.layers[k].z_top[i];
            }
            z_node[(k + 1) * nx + i] = mesh.layers[k].z_bot[i];
        }
    }

    let mut node = vec![0.0f32; n * NODE_STRIDE];
    let mut column = vec![0.0f32; nx * 3];

    for i in 0..nx {
        let k_top = first_valid(mesh, i);
        column[i * 3] = k_top as f32;
        column[i * 3 + 1] = mesh.tsurf[i] as f32;
        column[i * 3 + 2] = (mesh.q[i] * dx_cell[i]) as f32;

        let width = dx_cell[i];
        for k in 0..nz {
            if k <= k_top {
                continue;
            }
            let row = k * nx + i;
            let p = row * NODE_STRIDE;

            let mut cond_up = 0.0f64;
            let mut cond_dn = 0.0f64;
            let mut capacity = 0.0f64;
            let mut source = 0.0f64;
            let mut tie = 0.0f64;

            if k > k_top {
                let up = k - 1;
                let dz_up = dz_cell[up * nx + i] as f64;
                if dz_up > 1e-9 {
                    let lam = lam_cell[up * nx + i] as f64;
                    cond_up = width * lam / dz_up;
                    capacity += 0.5 * rc_cell[up * nx + i] as f64 * dz_up * width;
                    source += 0.5 * a_cell[up * nx + i] as f64 * dz_up * width;
                } else {
                    tie = 1.0;
                }
            }

            if k < nz - 1 {
                let dn = k;
                let dz_dn = dz_cell[dn * nx + i] as f64;
                if dz_dn > 1e-9 {
                    let lam = lam_cell[dn * nx + i] as f64;
                    cond_dn = width * lam / dz_dn;
                    capacity += 0.5 * rc_cell[dn * nx + i] as f64 * dz_dn * width;
                    source += 0.5 * a_cell[dn * nx + i] as f64 * dz_dn * width;
                }
            }

            if let Some(dt) = dt_sec {
                capacity /= dt;
            } else {
                capacity = 0.0;
            }

            let mut cond_left = 0.0f64;
            let mut cond_right = 0.0f64;
            if tie < 0.5 {
                let half_up_i = if k > k_top {
                    0.5 * dz_cell[(k - 1) * nx + i] as f64
                } else {
                    0.0
                };
                let half_dn_i = if k < nz - 1 {
                    0.5 * dz_cell[k * nx + i] as f64
                } else {
                    0.0
                };
                let h_i = half_up_i + half_dn_i;
                if h_i > 1e-12 {
                    let lam_up_i = if k > k_top {
                        lam_cell[(k - 1) * nx + i] as f64
                    } else {
                        0.0
                    };
                    let lam_dn_i = if k < nz - 1 {
                        lam_cell[k * nx + i] as f64
                    } else {
                        0.0
                    };
                    let lam_i = (half_up_i * lam_up_i + half_dn_i * lam_dn_i) / h_i;
                    if lam_i > 1e-12 {
                        let z_i = z_node[row];
                        for (j, dxn) in [(i.wrapping_sub(1), dx_left[i]), (i + 1, dx_right[i])] {
                            if j >= nx || dxn <= 1e-12 {
                                continue;
                            }
                            let k_top_j = first_valid(mesh, j);
                            if k <= k_top_j {
                                continue;
                            }
                            let half_up_j = if k > k_top_j {
                                0.5 * dz_cell[(k - 1) * nx + j] as f64
                            } else {
                                0.0
                            };
                            let half_dn_j = if k < nz - 1 {
                                0.5 * dz_cell[k * nx + j] as f64
                            } else {
                                0.0
                            };
                            let h_j = half_up_j + half_dn_j;
                            if h_j <= 1e-12 {
                                continue;
                            }
                            let lam_up_j = if k > k_top_j {
                                lam_cell[(k - 1) * nx + j] as f64
                            } else {
                                0.0
                            };
                            let lam_dn_j = if k < nz - 1 {
                                lam_cell[k * nx + j] as f64
                            } else {
                                0.0
                            };
                            let lam_j = (half_up_j * lam_up_j + half_dn_j * lam_dn_j) / h_j;
                            if lam_j <= 1e-12 {
                                continue;
                            }
                            let z_j = z_node[k * nx + j];
                            if !z_i.is_finite() || !z_j.is_finite() {
                                continue;
                            }
                            if (z_i - z_j).abs() > 0.5 * h_i.min(h_j) + 1.0 {
                                continue;
                            }
                            let lam_h = 2.0 * lam_i * lam_j / (lam_i + lam_j);
                            let cond = 0.5 * (h_i + h_j) * lam_h / dxn;
                            if j < i {
                                cond_left = cond;
                            } else {
                                cond_right = cond;
                            }
                        }
                    }
                }
            }

            node[p] = cond_up as f32;
            node[p + 1] = cond_dn as f32;
            node[p + 2] = capacity as f32;
            node[p + 3] = source as f32;
            node[p + 4] = cond_left as f32;
            node[p + 5] = cond_right as f32;
            node[p + 6] = tie as f32;
        }
    }

    let mut initial = vec![0.0f32; n];
    let mut previous = vec![0.0f32; n];
    for i in 0..nx {
        for k in 0..nz {
            let value = initial_nodes[i * nz + k] as f32;
            initial[k * nx + i] = value;
            previous[k * nx + i] = value;
        }
    }

    Ok(StepParams {
        nx,
        nz,
        node,
        column,
        initial,
        previous,
    })
}

fn solve_step_gpu(context: &GpuContext, params: &StepParams) -> Result<Vec<f64>, String> {
    let n = params.nx * params.nz;
    let bytes = (n * std::mem::size_of::<f32>()) as u64;
    let device = &context.device;
    let queue = &context.queue;

    let node = buffer_with_data(device, "node-params", &params.node);
    let column = buffer_with_data(device, "column-params", &params.column);
    let previous = buffer_with_data(device, "t-prev", &params.previous);
    let uniform = Uniforms {
        nx: params.nx as u32,
        nz: params.nz as u32,
        pad0: 0,
        pad1: 0,
    };
    let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("uniforms"),
        contents: bytemuck::bytes_of(&uniform),
        usage: wgpu::BufferUsages::UNIFORM,
    });

    let t_a = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("t-a"),
        contents: bytemuck::cast_slice(&params.initial),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let t_b = empty_storage(device, "t-b", bytes, true);

    let bind_a = make_bind_group(context, &t_a, &t_b, &previous, &node, &column, &uniform_buffer);
    let bind_b = make_bind_group(context, &t_b, &t_a, &previous, &node, &column, &uniform_buffer);

    let mut current_is_a = true;
    for _ in 0..PICARD_ITERS {
        let bind = if current_is_a { &bind_a } else { &bind_b };
        dispatch(context, bind, params.nx);
        current_is_a = !current_is_a;
    }

    let current = if current_is_a { &t_a } else { &t_b };
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback-encoder"),
    });
    encoder.copy_buffer_to_buffer(current, 0, &readback, 0, bytes);
    queue.submit(Some(encoder.finish()));

    let slice = readback.slice(..);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| format!("wgpu poll: {error}"))?;
    receiver
        .recv()
        .map_err(|error| format!("wgpu map channel: {error}"))?
        .map_err(|error| format!("wgpu map: {error}"))?;

    let data = slice
        .get_mapped_range()
        .map_err(|error| format!("wgpu mapped range: {error}"))?;
    let gpu: &[f32] = bytemuck::cast_slice(&data);
    let mut nodes = vec![0.0f64; n];
    for k in 0..params.nz {
        for i in 0..params.nx {
            nodes[i * params.nz + k] = gpu[k * params.nx + i] as f64;
        }
    }
    drop(data);
    readback.unmap();

    Ok(nodes)
}
