use calc_lib::gpu_batch::{
    CandidateTheta, GpuLithotype, StepUniforms, WgpuBatchSolver,
};

fn lambda_at(temp_c: f32, lambda_20: f32, phi: f32) -> f32 {
    let tk = temp_c + 273.15;
    let lam_s = 1.84 + 358.0 * (1.0227 * lambda_20 - 1.882) * (1.0 / tk - 0.00068);
    lam_s.max(0.05).powf(1.0 - phi) * 0.7f32.powf(phi)
}

fn main() -> Result<(), String> {
    let nx = 1usize;
    let nz = 2usize;
    let n_layers = 1usize;
    let cell_count = nx * n_layers;
    let nodes = nx * nz;

    let mut mesh = Vec::with_capacity(6 * nx + 3 * cell_count + nodes);
    mesh.extend_from_slice(&[1.0]); // dx_left
    mesh.extend_from_slice(&[1.0]); // dx_right
    mesh.extend_from_slice(&[1.0]); // dx_cell
    mesh.extend_from_slice(&[20.0]); // tsurf
    mesh.extend_from_slice(&[0.06]); // q_basal W/m2
    mesh.extend_from_slice(&[f32::from_bits(0)]); // ktop
    mesh.extend_from_slice(&[1000.0]); // dz
    mesh.extend_from_slice(&[0.1]); // phi
    mesh.extend_from_slice(&[f32::from_bits(0)]); // lith_idx
    mesh.extend_from_slice(&[0.0, 1000.0]); // z_node

    let candidates = [CandidateTheta {
        lambda_mult: [1.0; 5],
        rho_c_mult: 1.0,
        q_basal_mult: 1.0,
        ro_a_scale: 1.0,
    }];

    let lithotypes = [GpuLithotype {
        lambda_20: 2.5,
        c20_j: 900.0,
        rho_s: 2700.0,
        as_heat: 0.0,
    }; 5];

    let uniforms = StepUniforms {
        nx: nx as u32,
        nz: nz as u32,
        n_layers: n_layers as u32,
        n_candidates: 1,
        max_iter: 50,
        has_dt: 0,
        dt_seconds: 0.0,
        tol: 1e-7,
        relaxation: 1.0,
        eq_conductance: 1e5,
        _pad0: 0,
        _pad1: 0,
    };

    let initial = vec![20.0f32; nodes];
    let solver = pollster::block_on(WgpuBatchSolver::new())?;
    let result = solver.run_time_step(
        &uniforms,
        &candidates,
        &lithotypes,
        &mesh,
        &initial,
        &initial,
    )?;

    if result.len() != nodes {
        return Err(format!("результат {} != {nodes}", result.len()));
    }

    let mut expected = 20.0f32;
    for _ in 0..50 {
        let avg = 0.5 * (20.0 + expected);
        let lam = lambda_at(avg, 2.5, 0.1);
        expected = 20.0 + 0.06 * 1000.0 / lam;
    }

    println!("top={:.6}, bottom={:.6}, expected={:.6}", result[0], result[1], expected);
    println!("diff={:.6e}", (result[1] - expected).abs());

    if (result[0] - 20.0).abs() > 1e-5 {
        return Err("top node is not Dirichlet".to_string());
    }
    if (result[1] - expected).abs() > 0.02 {
        return Err("bottom node differs from the CPU reference".to_string());
    }

    // 130 columns -> two uniform rounds (128 + 2).  dx is huge so the lateral
    // term is negligible; every column must still get the same 1D answer.
    let nx = 130usize;
    let dx = 1.0e9f32;
    let mut mesh = Vec::with_capacity(6 * nx + 3 * nx + 2 * nx);
    mesh.extend(std::iter::repeat_n(dx, nx));
    mesh.extend(std::iter::repeat_n(dx, nx));
    mesh.extend(std::iter::repeat_n(dx, nx));
    mesh.extend(std::iter::repeat_n(20.0f32, nx));
    mesh.extend(std::iter::repeat_n(0.06f32, nx));
    mesh.extend(std::iter::repeat_n(f32::from_bits(0), nx));
    mesh.extend(std::iter::repeat_n(1000.0f32, nx));
    mesh.extend(std::iter::repeat_n(0.1f32, nx));
    mesh.extend(std::iter::repeat_n(f32::from_bits(0), nx));
    for _ in 0..nx {
        mesh.extend_from_slice(&[0.0, 1000.0]);
    }

    let initial = vec![20.0f32; nx * 2];
    let uniforms = StepUniforms {
        nx: nx as u32,
        nz: 2,
        n_layers: 1,
        n_candidates: 1,
        max_iter: 50,
        has_dt: 0,
        dt_seconds: 0.0,
        tol: 1e-7,
        relaxation: 1.0,
        eq_conductance: 1e5,
        _pad0: 0,
        _pad1: 0,
    };
    let result = solver.run_time_step(
        &uniforms,
        &candidates,
        &lithotypes,
        &mesh,
        &initial,
        &initial,
    )?;

    let mut max_diff = 0.0f32;
    for i in 0..nx {
        if (result[i * 2] - 20.0).abs() > 1e-5 {
            return Err(format!("column {i}: top node is not Dirichlet"));
        }
        max_diff = max_diff.max((result[i * 2 + 1] - expected).abs());
    }
    println!("130 columns: max bottom diff={max_diff:.6e}");

    if max_diff > 0.02 {
        return Err("130-column case differs from the 1D reference".to_string());
    }

    Ok(())
}
