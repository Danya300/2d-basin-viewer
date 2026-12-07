//! Batched wgpu solver for K candidate parameter sets.
//!
//! One workgroup = one candidate.  Every thread handles one column per round;
//! the vertical system is solved with Thomas inside the shader, while the
//! lateral coupling is Picard-iterated in the same dispatch.  The barriers are
//! deliberately placed outside the per-column conditional and the column loop
//! is split into uniform rounds, so every thread executes the same number of
//! `storageBarrier` calls.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::basin::{BasinData, Lithotype};
use crate::field2d::{
    build_snapshot, compute_ro_steps, first_valid, initial_guess, lithotype_index, map_previous,
    FieldMesh, FieldOptions, FieldResult, TimeMesh, TimeValues,
};
use crate::wells::{compute_well_rmse, WellPointInput};

const MAX_NZ: u32 = 64;
const SEC_PER_MA: f64 = 1.0e6 * 365.25 * 86400.0;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct StepUniforms {
    pub nx: u32,
    pub nz: u32,
    pub n_layers: u32,
    pub n_candidates: u32,
    pub max_iter: u32,
    pub has_dt: u32,
    pub dt_seconds: f32,
    pub tol: f32,
    pub relaxation: f32,
    pub eq_conductance: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct CandidateTheta {
    pub lambda_mult: [f32; 5],
    pub rho_c_mult: f32,
    pub q_basal_mult: f32,
    pub ro_a_scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct GpuLithotype {
    pub lambda_20: f32,
    pub c20_j: f32,
    pub rho_s: f32,
    pub as_heat: f32,
}

pub struct PackedStepMesh {
    pub data: Vec<f32>,
    pub init_temp: Vec<f32>,
}

/// Packs a `TimeMesh` into the layout expected by `gpu_batch.wgsl`.
///
/// `init_temp_f64` must be in the CPU column-major layout `i * nz + k`.
#[allow(dead_code)]
pub(crate) fn pack_time_mesh(
    mesh: &TimeMesh,
    x_grid: &[f64],
    init_temp_f64: &[f64],
) -> Result<PackedStepMesh, String> {
    let nx = x_grid.len();
    let n_layers = mesh.layers.len();
    let nz = n_layers + 1;

    if nx == 0 || n_layers == 0 {
        return Err("pack_time_mesh: пустая сетка".to_string());
    }
    if nz as u32 > MAX_NZ {
        return Err(format!("pack_time_mesh: nz={nz} > MAX_NZ={MAX_NZ}"));
    }
    if mesh.tsurf.len() != nx || mesh.q.len() != nx {
        return Err("pack_time_mesh: tsurf/q length mismatch".to_string());
    }
    if init_temp_f64.len() != nx * nz {
        return Err(format!(
            "pack_time_mesh: init_temp={}, ожидается {}",
            init_temp_f64.len(),
            nx * nz
        ));
    }

    let mut dx_left = vec![0.0f32; nx];
    let mut dx_right = vec![0.0f32; nx];
    for i in 1..nx {
        dx_left[i] = (x_grid[i] - x_grid[i - 1]).max(0.0) as f32;
    }
    for i in 0..(nx - 1) {
        dx_right[i] = (x_grid[i + 1] - x_grid[i]).max(0.0) as f32;
    }
    let dx_cell: Vec<f32> = (0..nx)
        .map(|i| 0.5 * (dx_left[i] + dx_right[i]))
        .collect();

    let ktop_bits: Vec<f32> = (0..nx)
        .map(|i| f32::from_bits(first_valid(mesh, i) as u32))
        .collect();

    let cell_count = nx * n_layers;
    let mut dz = vec![0.0f32; cell_count];
    let mut phi = vec![0.0f32; cell_count];
    let mut lith_bits = vec![f32::from_bits(0u32); cell_count];

    for (k, layer) in mesh.layers.iter().enumerate() {
        for i in 0..nx {
            let idx = k * nx + i;
            if layer.valid[i] {
                dz[idx] = layer.dz[i] as f32;
                phi[idx] = layer.phi[i] as f32;
                let lith_index = lithotype_index(layer.lith[i]).unwrap_or(0) as u32;
                lith_bits[idx] = f32::from_bits(lith_index);
            }
        }
    }

    let mut z_node = vec![f32::NAN; nx * nz];
    for (k, layer) in mesh.layers.iter().enumerate() {
        for i in 0..nx {
            if !layer.valid[i] {
                continue;
            }
            if !z_node[i * nz + k].is_finite() {
                z_node[i * nz + k] = layer.z_top[i] as f32;
            }
            z_node[i * nz + k + 1] = layer.z_bot[i] as f32;
        }
    }

    let mut data = Vec::with_capacity(6 * nx + 3 * cell_count + nx * nz);
    data.extend_from_slice(&dx_left);
    data.extend_from_slice(&dx_right);
    data.extend_from_slice(&dx_cell);
    data.extend(mesh.tsurf.iter().map(|&value| value as f32));
    data.extend(mesh.q.iter().map(|&value| value as f32));
    data.extend_from_slice(&ktop_bits);
    data.extend_from_slice(&dz);
    data.extend_from_slice(&phi);
    data.extend_from_slice(&lith_bits);
    data.extend_from_slice(&z_node);

    let init_temp = init_temp_f64.iter().map(|&value| value as f32).collect();

    Ok(PackedStepMesh { data, init_temp })
}

pub struct WgpuBatchSolver {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl WgpuBatchSolver {
    pub async fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            })
            .await
            .map_err(|error| format!("Не найден GPU-адаптер для wgpu: {error}"))?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("basin-batch-gpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|error| format!("Ошибка инициализации wgpu::Device: {error}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Basin Thermal Batch Solver WGSL"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_batch.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Basin Batch BindGroupLayout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                bgl_entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_entry(5, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Basin Batch PipelineLayout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Basin Batch Step Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("solve_step_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
        })
    }

    pub fn run_time_step(
        &self,
        uniforms: &StepUniforms,
        candidates: &[CandidateTheta],
        lithotypes: &[GpuLithotype],
        packed_mesh: &[f32],
        temp_prev_step: &[f32],
        temp_init_guess: &[f32],
    ) -> Result<Vec<f32>, String> {
        let nx = uniforms.nx as usize;
        let nz = uniforms.nz as usize;
        let n_layers = uniforms.n_layers as usize;
        let n_candidates = uniforms.n_candidates as usize;
        let cell_count = nx
            .checked_mul(n_layers)
            .ok_or_else(|| "gpu_batch: nx * n_layers overflow".to_string())?;
        let nodes = nx
            .checked_mul(nz)
            .ok_or_else(|| "gpu_batch: nx * nz overflow".to_string())?;
        let expected_temp = n_candidates
            .checked_mul(nodes)
            .ok_or_else(|| "gpu_batch: candidate * nodes overflow".to_string())?;
        let expected_mesh = 6 * nx + 3 * cell_count + nodes;

        if nx == 0 || nz < 2 || n_layers == 0 {
            return Err("gpu_batch: пустая сетка".to_string());
        }
        if nz as u32 > MAX_NZ {
            return Err(format!(
                "gpu_batch: nz={nz} > MAX_NZ={MAX_NZ}"
            ));
        }
        if n_layers + 1 != nz {
            return Err(format!(
                "gpu_batch: n_layers={n_layers}, nz={nz} (ожидается n_layers + 1)"
            ));
        }
        if candidates.len() != n_candidates {
            return Err(format!(
                "gpu_batch: candidates={}, uniforms.n_candidates={n_candidates}",
                candidates.len()
            ));
        }
        if n_candidates == 0 {
            return Err("gpu_batch: нет кандидатов".to_string());
        }
        if lithotypes.len() != 5 {
            return Err(format!(
                "gpu_batch: lithotypes={}, ожидается 5",
                lithotypes.len()
            ));
        }
        if packed_mesh.len() != expected_mesh {
            return Err(format!(
                "gpu_batch: packed_mesh={}, ожидается {expected_mesh}",
                packed_mesh.len()
            ));
        }
        if temp_prev_step.len() != expected_temp {
            return Err(format!(
                "gpu_batch: temp_prev_step={}, ожидается {expected_temp}",
                temp_prev_step.len()
            ));
        }
        if temp_init_guess.len() != expected_temp {
            return Err(format!(
                "gpu_batch: temp_init_guess={}, ожидается {expected_temp}",
                temp_init_guess.len()
            ));
        }

        let out_size = (expected_temp * std::mem::size_of::<f32>()) as u64;

        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BatchUniforms"),
                contents: bytemuck::bytes_of(uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let cand_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BatchCandidates"),
                contents: bytemuck::cast_slice(candidates),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let lith_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BatchLithotypes"),
                contents: bytemuck::cast_slice(lithotypes),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let mesh_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BatchMesh"),
                contents: bytemuck::cast_slice(packed_mesh),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let prev_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BatchTempPrev"),
                contents: bytemuck::cast_slice(temp_prev_step),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let curr_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BatchTempCurr"),
                contents: bytemuck::cast_slice(temp_init_guess),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });

        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("BatchReadback"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Basin Batch BindGroup"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: cand_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: lith_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: mesh_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: prev_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: curr_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("BatchEncoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("BatchPass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(n_candidates as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&curr_buf, 0, &readback_buf, 0, out_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback_buf.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|error| format!("gpu_batch poll: {error}"))?;
        receiver
            .recv()
            .map_err(|error| format!("gpu_batch map channel: {error}"))?
            .map_err(|error| format!("gpu_batch map: {error}"))?;

        let data = slice
            .get_mapped_range()
            .map_err(|error| format!("gpu_batch mapped range: {error}"))?;
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        readback_buf.unmap();

        Ok(result)
    }

    /// Runs the full 200..0 Ma chain for every candidate on the GPU, then
    /// computes EASY%Ro on the CPU and returns the combined well-loss for each
    /// candidate.  The well observations are evaluated at 0 Ma.
    pub fn evaluate_candidates(
        &self,
        data: &BasinData,
        mesh: &FieldMesh,
        candidates: &[FieldOptions],
        wells: &[WellPointInput],
        batch: &FieldOptions,
    ) -> Result<Vec<f64>, String> {
        if candidates.is_empty() {
            return Err("evaluate_candidates: пустой список кандидатов".to_string());
        }

        let nx = mesh.x.len();
        let n_candidates = candidates.len();
        let lithotypes: HashMap<i64, Lithotype> = data
            .lithotypes
            .iter()
            .map(|(id, value)| (*id, value.clone()))
            .collect();
        let gpu_lithotypes = gpu_lithotypes(data);
        let gpu_candidates: Vec<CandidateTheta> =
            candidates.iter().map(candidate_theta).collect();

        let mut histories: Vec<Vec<TimeValues>> = (0..n_candidates)
            .map(|_| Vec::with_capacity(mesh.steps.len()))
            .collect();
        let mut previous: Vec<Option<TimeValues>> = vec![None; n_candidates];
        let mut previous_tsurf: Option<Vec<f64>> = None;
        let mut previous_time: Option<f64> = None;

        for (step, time_mesh) in mesh.steps.iter().enumerate() {
            let nz = time_mesh.active.len() + 1;
            if nz as u32 > MAX_NZ {
                return Err(format!(
                    "evaluate_candidates: nz={nz} > MAX_NZ={MAX_NZ}"
                ));
            }
            let nodes = nx * nz;
            let dummy = vec![0.0f64; nodes];
            let packed = pack_time_mesh(time_mesh, &mesh.x, &dummy)?;

            let mut temp_init = vec![0.0f32; n_candidates * nodes];
            let mut temp_prev = vec![0.0f32; n_candidates * nodes];

            for candidate_index in 0..n_candidates {
                let initial = if step == 0 {
                    initial_guess(
                        &lithotypes,
                        time_mesh,
                        nx,
                        nz,
                        &candidates[candidate_index],
                    )?
                } else {
                    map_previous(
                        previous[candidate_index]
                            .as_ref()
                            .ok_or_else(|| "evaluate_candidates: нет предыдущего T".to_string())?,
                        &mesh.steps[step - 1],
                        time_mesh,
                        previous_tsurf
                            .as_ref()
                            .ok_or_else(|| "evaluate_candidates: нет предыдущего Tsurf".to_string())?,
                        nx,
                        nz,
                    )
                };
                if initial.len() != nodes {
                    return Err(format!(
                        "evaluate_candidates: initial nodes {} != {nodes}",
                        initial.len()
                    ));
                }
                let offset = candidate_index * nodes;
                for index in 0..nodes {
                    let value = initial[index] as f32;
                    temp_init[offset + index] = value;
                    temp_prev[offset + index] = value;
                }
            }

            let dt_seconds = if step == 0 {
                0.0
            } else {
                (previous_time.unwrap_or(time_mesh.time) - time_mesh.time) * SEC_PER_MA
            };
            let uniforms = StepUniforms {
                nx: nx as u32,
                nz: nz as u32,
                n_layers: (nz - 1) as u32,
                n_candidates: n_candidates as u32,
                max_iter: batch.max_iter as u32,
                has_dt: if step == 0 { 0 } else { 1 },
                dt_seconds: dt_seconds as f32,
                tol: batch.tol as f32,
                relaxation: batch.relaxation as f32,
                eq_conductance: 1.0e5,
                _pad0: 0,
                _pad1: 0,
            };

            let result = self.run_time_step(
                &uniforms,
                &gpu_candidates,
                &gpu_lithotypes,
                &packed.data,
                &temp_prev,
                &temp_init,
            )?;

            for candidate_index in 0..n_candidates {
                let offset = candidate_index * nodes;
                let nodes_f64: Vec<f64> = result[offset..offset + nodes]
                    .iter()
                    .map(|&value| value as f64)
                    .collect();
                let values = TimeValues::from_nodes(&nodes_f64, nx, nz);
                histories[candidate_index].push(values.clone());
                previous[candidate_index] = Some(values);
            }

            previous_tsurf = Some(time_mesh.tsurf.clone());
            previous_time = Some(time_mesh.time);
        }

        let mut losses = Vec::with_capacity(n_candidates);
        for candidate_index in 0..n_candidates {
            let ro_steps = compute_ro_steps(
                data,
                mesh,
                &histories[candidate_index],
                candidates[candidate_index].ro_a_scale,
            )?;
            let temperature = mesh
                .steps
                .iter()
                .zip(histories[candidate_index].iter())
                .map(|(time_mesh, values)| build_snapshot(time_mesh, &mesh.x, values))
                .collect();
            let ro = mesh
                .steps
                .iter()
                .zip(ro_steps.iter())
                .map(|(time_mesh, values)| build_snapshot(time_mesh, &mesh.x, values))
                .collect();
            let field = FieldResult {
                times: mesh.steps.iter().map(|time_mesh| time_mesh.time).collect(),
                temperature,
                ro,
            };
            let (rmse_t, rmse_ro) = compute_well_rmse(&field, wells);
            let mut loss = 0.0;
            let mut used = false;
            if rmse_t.is_finite() {
                loss += rmse_t * rmse_t;
                used = true;
            }
            if rmse_ro.is_finite() {
                loss += rmse_ro * rmse_ro;
                used = true;
            }
            losses.push(if used { loss } else { f64::INFINITY });
        }

        Ok(losses)
    }
}

fn candidate_theta(options: &FieldOptions) -> CandidateTheta {
    CandidateTheta {
        lambda_mult: options.lambda_by_lithotype.map(|value| value as f32),
        rho_c_mult: options.rho_c as f32,
        q_basal_mult: options.q_basal_mult as f32,
        ro_a_scale: options.ro_a_scale as f32,
    }
}

fn gpu_lithotypes(data: &BasinData) -> [GpuLithotype; 5] {
    let mut result = [GpuLithotype {
        lambda_20: 0.0,
        c20_j: 0.0,
        rho_s: 0.0,
        as_heat: 0.0,
    }; 5];
    for (index, id) in [1001i64, 1002, 1003, 1004, 1005].into_iter().enumerate() {
        if let Some(lithotype) = data.lithotypes.get(&id) {
            result[index] = GpuLithotype {
                lambda_20: lithotype.lambda_20 as f32,
                c20_j: lithotype.c20_j as f32,
                rho_s: lithotype.rho_s as f32,
                as_heat: lithotype.as_ as f32,
            };
        }
    }
    result
}

fn bgl_entry(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
