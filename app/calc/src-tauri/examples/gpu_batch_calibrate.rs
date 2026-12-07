use std::path::Path;
use std::time::Instant;

use calc_lib::basin::BasinData;
use calc_lib::field2d::{run_model, write_workbooks, FieldMesh, FieldOptions};
use calc_lib::gpu_batch::WgpuBatchSolver;
use calc_lib::wells::{compute_well_rmse, WellPointInput};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let data_dir = args
        .next()
        .unwrap_or_else(|| "../../../прямаязадача/data1".to_string());
    let out_dir = args
        .next()
        .unwrap_or_else(|| "../../../app/gpu_batch_calibrate_out".to_string());

    let data = BasinData::load(Path::new(&data_dir), None)?;
    let mesh_options = FieldOptions {
        q_basal_mult: 1.0,
        ..FieldOptions::default()
    };
    let mesh = FieldMesh::build(&data, &mesh_options)?;

    let candidates = vec![FieldOptions::calibrated(), FieldOptions::default()];
    let batch = FieldOptions {
        max_iter: 200,
        tol: 1.0e-6,
        relaxation: 0.7,
        ..FieldOptions::default()
    };
    let wells = vec![
        WellPointInput {
            well_name: "A".to_string(),
            x: 733.330017,
            z: 1459.9,
            t_obs: Some(55.017),
            ro_obs: None,
            weight_t: 1.0,
            weight_ro: 0.0,
        },
        WellPointInput {
            well_name: "B".to_string(),
            x: 733.330017,
            z: 3806.9,
            t_obs: Some(132.340),
            ro_obs: None,
            weight_t: 1.0,
            weight_ro: 0.0,
        },
    ];

    let gpu = pollster::block_on(WgpuBatchSolver::new())?;
    let gpu_start = Instant::now();
    let losses = gpu.evaluate_candidates(&data, &mesh, &candidates, &wells, &batch)?;
    println!(
        "gpu losses: {:?} in {:.2} s",
        losses,
        gpu_start.elapsed().as_secs_f64()
    );

    let (best_index, best_loss) = losses
        .iter()
        .enumerate()
        .filter(|(_, loss)| loss.is_finite())
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .ok_or_else(|| "all candidates have NaN loss".to_string())?;
    println!("best_index={best_index}, gpu_loss={best_loss}");

    for (index, candidate) in candidates.iter().enumerate() {
        let mut options = *candidate;
        options.gpu = false;
        let start = Instant::now();
        let field = run_model(&data, &options)?;
        let (rmse_t, rmse_ro) = compute_well_rmse(&field, &wells);
        println!(
            "cpu candidate {index}: rmse_t={rmse_t:.4}, rmse_ro={rmse_ro:.6}, {:.2} s",
            start.elapsed().as_secs_f64()
        );
    }

    let mut best_options = candidates[best_index];
    best_options.gpu = false;
    let cpu_start = Instant::now();
    let cpu_field = run_model(&data, &best_options)?;
    let cpu_elapsed = cpu_start.elapsed().as_secs_f64();
    let (rmse_t, rmse_ro) = compute_well_rmse(&cpu_field, &wells);
    println!("cpu verified: rmse_t={rmse_t:.4}, rmse_ro={rmse_ro:.6}, {cpu_elapsed:.2} s");

    std::fs::create_dir_all(&out_dir)
        .map_err(|error| format!("create_dir_all({out_dir}): {error}"))?;
    write_workbooks(&data, &cpu_field, Path::new(&out_dir))?;
    println!("saved to {out_dir}");
    Ok(())
}
