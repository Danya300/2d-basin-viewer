pub mod basin;
pub mod blas;
pub mod easy_ro;
pub mod field2d;
pub mod field2d_gpu;
pub mod forward;
pub mod gpu_batch;
pub mod viewer;
pub mod wells;
pub mod xlsx;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tauri::State;

use basin::{
    effective_a, effective_lambda, effective_rho_c, sekiguchi, waples, BasinData, BasinInfo,
    EasyRo, Geometry, Lithotype, SnapshotEntry, WorkbookDump,
};
use field2d::{FieldMesh, FieldOptions};
use gpu_batch::WgpuBatchSolver;
use wells::{compute_well_rmse, WellPointInput};

#[derive(Default)]
pub struct AppState {
    basin: Mutex<Option<BasinData>>,
    viewer: Mutex<Option<viewer::ViewerData>>,
}

fn with_basin<T>(
    state: &AppState,
    action: impl FnOnce(&BasinData) -> Result<T, String>,
) -> Result<T, String> {
    let guard = state
        .basin
        .lock()
        .map_err(|_| "Состояние данных повреждено".to_string())?;

    let data = guard
        .as_ref()
        .ok_or_else(|| "Данные бассейна не загружены".to_string())?;

    action(data)
}

fn with_viewer<T>(
    state: &AppState,
    action: impl FnOnce(&viewer::ViewerData) -> Result<T, String>,
) -> Result<T, String> {
    let guard = state
        .viewer
        .lock()
        .map_err(|_| "Состояние данных повреждено".to_string())?;

    let data = guard
        .as_ref()
        .ok_or_else(|| "Данные бассейна не загружены".to_string())?;

    action(data)
}

#[derive(Debug, Clone, Serialize)]
pub struct FormulaResult {
    pub sekiguchi: f64,
    pub waples: f64,
    pub lambda: f64,
    pub rho_c: f64,
    pub a: f64,
}

#[tauri::command]
fn basin_load(path: String, state: State<'_, AppState>) -> Result<BasinInfo, String> {
    let data = BasinData::load(&path, None)?;
    let info = data.info();

    let mut guard = state
        .basin
        .lock()
        .map_err(|_| "Состояние данных повреждено".to_string())?;
    *guard = Some(data);

    Ok(info)
}

#[tauri::command]
fn basin_geometry(
    layer: String,
    time: f64,
    state: State<'_, AppState>,
) -> Result<Geometry, String> {
    with_basin(&state, |data| data.geometry(&layer, time))
}

#[tauri::command]
fn basin_lithology(
    layer: String,
    time: f64,
    state: State<'_, AppState>,
) -> Result<Vec<i64>, String> {
    with_basin(&state, |data| data.lithology(&layer, time))
}

#[tauri::command]
fn basin_porosity(
    layer: String,
    time: f64,
    state: State<'_, AppState>,
) -> Result<Vec<f64>, String> {
    with_basin(&state, |data| data.porosity(&layer, time))
}

#[tauri::command]
fn basin_tsurf(
    time: f64,
    state: State<'_, AppState>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    with_basin(&state, |data| data.tsurf(time))
}

#[tauri::command]
fn basin_heat_flow(
    time: f64,
    state: State<'_, AppState>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    with_basin(&state, |data| data.heat_flow(time))
}

#[tauri::command]
fn basin_layers_at(time: f64, state: State<'_, AppState>) -> Result<Vec<String>, String> {
    with_basin(&state, |data| Ok(data.layers_at(time)))
}

#[tauri::command]
fn basin_snapshot(
    time: f64,
    state: State<'_, AppState>,
) -> Result<Vec<SnapshotEntry>, String> {
    with_basin(&state, |data| data.snapshot(time))
}

#[tauri::command]
fn basin_lithotypes(state: State<'_, AppState>) -> Result<Vec<Lithotype>, String> {
    with_basin(&state, |data| {
        Ok(data.lithotypes.values().cloned().collect())
    })
}

#[tauri::command]
fn basin_easy_ro(state: State<'_, AppState>) -> Result<EasyRo, String> {
    with_basin(&state, |data| Ok(data.easy_ro.clone()))
}

#[tauri::command]
fn basin_formulas(
    t_k: f64,
    lambda_20: f64,
    c20_j: f64,
    rho_s: f64,
    phi: f64,
    as_: f64,
) -> FormulaResult {
    FormulaResult {
        sekiguchi: sekiguchi(t_k, lambda_20),
        waples: waples(t_k, c20_j),
        lambda: effective_lambda(t_k, lambda_20, phi, 0.7),
        rho_c: effective_rho_c(t_k, c20_j, rho_s, phi, 1040.0, 4184.0),
        a: effective_a(as_, phi),
    }
}

#[tauri::command]
fn basin_solve_column(
    x: f64,
    dt_ma: f64,
    state: State<'_, AppState>,
) -> Result<forward::ColumnResult, String> {
    with_basin(&state, |data| {
        let options = forward::SolverOptions {
            x,
            dt_ma,
            ..Default::default()
        };
        forward::run_column(data, &options)
    })
}

#[tauri::command]
fn basin_solve_field(
    xs: Vec<f64>,
    dt_ma: f64,
    state: State<'_, AppState>,
) -> Result<Vec<forward::ColumnResult>, String> {
    with_basin(&state, |data| {
        let options = forward::SolverOptions {
            dt_ma,
            ..Default::default()
        };
        forward::run_field(data, &options, &xs)
            .into_iter()
            .collect::<Result<Vec<_>, String>>()
    })
}

#[tauri::command]
fn viewer_read_files(paths: Vec<String>) -> Result<Vec<viewer::FileBlob>, String> {
    let paths: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    viewer::read_files(&paths)
}

#[tauri::command]
async fn viewer_load(
    paths: Vec<String>,
    state: State<'_, AppState>,
) -> Result<viewer::Summary, String> {
    let data = tauri::async_runtime::spawn_blocking(move || {
        let paths: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
        viewer::ViewerData::load(&paths)
    })
    .await
    .map_err(|error| error.to_string())??;

    let summary = data.summary.clone();
    let mut guard = state
        .viewer
        .lock()
        .map_err(|_| "Состояние данных повреждено".to_string())?;
    *guard = Some(data);

    Ok(summary)
}

#[tauri::command]
fn viewer_active(
    prop: String,
    time: f64,
    state: State<'_, AppState>,
) -> Result<viewer::ActivePayload, String> {
    with_viewer(&state, |data| data.active(&prop, time))
}

#[tauri::command]
fn viewer_burial(
    prop: String,
    x: f64,
    state: State<'_, AppState>,
) -> Result<viewer::BurialPayload, String> {
    with_viewer(&state, |data| data.burial(&prop, x))
}

#[tauri::command]
async fn viewer_solve(
    paths: Vec<String>,
    out_dir: Option<String>,
    calibrated: Option<bool>,
    gpu: Option<bool>,
) -> Result<viewer::SolveResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let paths: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
        let output = out_dir.as_deref().map(Path::new);
        viewer::solve_model(
            &paths,
            output,
            calibrated.unwrap_or(true),
            gpu.unwrap_or(false),
        )
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
fn read_workbook(path: String) -> Result<WorkbookDump, String> {
    basin::dump_workbook(Path::new(&path))
}

#[tauri::command]
fn blas_smoke() -> Result<Vec<f64>, String> {
    blas::dgemm(2, 2, 2, &[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0])
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CalibrationResponse {
    pub best_index: usize,
    pub best_options: FieldOptions,
    pub gpu_ranked_losses: Vec<f64>,
    pub cpu_well_rmse_t: f64,
    pub cpu_well_rmse_ro: f64,
    pub out_dir: String,
    pub files: Vec<String>,
    pub gpu_elapsed_s: f64,
    pub cpu_elapsed_s: f64,
}

#[tauri::command]
async fn calibrate_batch_gpu(
    paths: Vec<String>,
    out_dir: Option<String>,
    candidates: Vec<FieldOptions>,
    wells: Vec<WellPointInput>,
) -> Result<CalibrationResponse, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let input_paths: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
        let input_files = viewer::expand_paths(&input_paths);
        if input_files.is_empty() {
            return Err("calibrate_batch_gpu: не выбрано ни одного .xlsx".to_string());
        }
        if candidates.is_empty() {
            return Err("calibrate_batch_gpu: пустой батч кандидатов".to_string());
        }

        let output = match out_dir {
            Some(path) if !path.is_empty() => PathBuf::from(path),
            _ => input_files
                .first()
                .and_then(|path| path.parent())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf(),
        };
        fs::create_dir_all(&output)
            .map_err(|error| format!("не удалось создать {}: {error}", output.display()))?;

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|value| value.as_nanos())
            .unwrap_or(0);
        let temp = std::env::temp_dir().join(format!("basin_calibrate_{stamp}"));
        fs::create_dir_all(&temp)
            .map_err(|error| format!("не удалось создать {}: {error}", temp.display()))?;

        let result = (|| {
            for file in &input_files {
                let name = file
                    .file_name()
                    .ok_or_else(|| format!("некорректный путь {}", file.display()))?;
                fs::copy(file, temp.join(name))
                    .map_err(|error| format!("не удалось скопировать {}: {error}", file.display()))?;
            }

            let data = BasinData::load(&temp, None)?;
            let mesh_options = FieldOptions {
                q_basal_mult: 1.0,
                ..FieldOptions::default()
            };
            let mesh = FieldMesh::build(&data, &mesh_options)?;
            let batch_options = FieldOptions {
                max_iter: 200,
                tol: 1.0e-6,
                relaxation: 0.7,
                ..FieldOptions::default()
            };

            let gpu_start = Instant::now();
            let solver = pollster::block_on(WgpuBatchSolver::new())?;
            let losses = solver.evaluate_candidates(
                &data,
                &mesh,
                &candidates,
                &wells,
                &batch_options,
            )?;
            let gpu_elapsed_s = gpu_start.elapsed().as_secs_f64();

            let (best_index, _) = losses
                .iter()
                .enumerate()
                .filter(|(_, loss)| loss.is_finite())
                .min_by(|(_, a), (_, b)| a.total_cmp(b))
                .ok_or_else(|| "calibrate_batch_gpu: все кандидаты дали NaN-loss".to_string())?;

            let mut best_options = candidates[best_index];
            best_options.gpu = false;

            let cpu_start = Instant::now();
            let cpu_field = field2d::run_model(&data, &best_options)?;
            let cpu_elapsed_s = cpu_start.elapsed().as_secs_f64();
            let (cpu_well_rmse_t, cpu_well_rmse_ro) =
                compute_well_rmse(&cpu_field, &wells);

            field2d::write_workbooks(&data, &cpu_field, &output)?;
            let output_files = vec![
                output.join("Temperature_calc.xlsx").display().to_string(),
                output
                    .join("Sweeney_Burnham_1990_EASY_Ro_calc.xlsx")
                    .display()
                    .to_string(),
            ];

            Ok(CalibrationResponse {
                best_index,
                best_options,
                gpu_ranked_losses: losses,
                cpu_well_rmse_t,
                cpu_well_rmse_ro,
                out_dir: output.display().to_string(),
                files: output_files,
                gpu_elapsed_s,
                cpu_elapsed_s,
            })
        })();

        let _ = fs::remove_dir_all(&temp);
        result
    })
    .await
    .map_err(|error| error.to_string())?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default();
    #[cfg(not(test))]
    let builder = builder.plugin(tauri_plugin_dialog::init());

    builder
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            basin_load,
            basin_geometry,
            basin_lithology,
            basin_porosity,
            basin_tsurf,
            basin_heat_flow,
            basin_layers_at,
            basin_snapshot,
            basin_lithotypes,
            basin_easy_ro,
            basin_formulas,
            basin_solve_column,
            basin_solve_field,
            viewer_read_files,
            viewer_load,
            viewer_active,
            calibrate_batch_gpu,
            viewer_burial,
            viewer_solve,
            read_workbook,
            blas_smoke,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
