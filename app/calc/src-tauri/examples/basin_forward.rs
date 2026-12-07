use std::path::{Path, PathBuf};
use std::process::ExitCode;

use calc_lib::basin::BasinData;
use calc_lib::field2d::{self, FieldOptions};
use calc_lib::forward::{
    run_column, run_field, BcMode, CapacityMode, DepositionMode, Frame, GeometryMode, LambdaMode,
    MixMode, SolverOptions, SurfaceMode,
};
use calc_lib::viewer::ViewerData;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        eprintln!(
            "usage: basin_forward <xlsx_dir> [x=750] [dt_ma=0.01] [surface|steady] [task|pybasin] \
[effective|matrix] [dirichlet|reset] [piecewise|linear] [cells=2] [uniform|linear] \
 [lagrangian|eulerian]\n       basin_forward <xlsx_dir> field <dt_ma> <x_json_path>\n       \
basin_forward model <xlsx_dir> <output_dir> [halite] [dolomite] [sandstone] [shale] [siltstone] [rho_c] [ro_a_scale] [cpu|gpu] [q_mult]"
        );
        return ExitCode::from(2);
    }

    if args.get(1).map(String::as_str) == Some("viewer") {
        let Some(dir) = args.get(2) else {
            eprintln!("viewer mode needs: basin_forward viewer <xlsx_dir>");
            return ExitCode::from(2);
        };

        let data = match ViewerData::load(&[PathBuf::from(dir)]) {
            Ok(data) => data,
            Err(error) => {
                eprintln!("{error}");
                return ExitCode::FAILURE;
            }
        };

        match serde_json::to_string(&data.summary) {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("JSON error: {error}");
                return ExitCode::FAILURE;
            }
        }

        if let Some(prop) = data.summary.properties.first() {
            let times = data
                .summary
                .times
                .get(prop)
                .cloned()
                .unwrap_or_default();
            if let Some(time) = times.first().copied() {
                match data.active(prop, time) {
                    Ok(active) => {
                        println!(
                            "active {prop} {time}: layers={} z=[{}, {}] v=[{}, {}]",
                            active.layers.len(),
                            active.ranges.z_min,
                            active.ranges.z_max,
                            active.ranges.v_min,
                            active.ranges.v_max,
                        );

                        if let Some(out_dir) = args.get(3) {
                            let out_dir = Path::new(out_dir);
                            if let Err(error) = std::fs::create_dir_all(out_dir) {
                                eprintln!("{error}");
                            } else {
                                let _ = serde_json::to_writer_pretty(
                                    std::fs::File::create(out_dir.join("summary.json"))
                                        .expect("summary"),
                                    &data.summary,
                                );
                                let _ = serde_json::to_writer_pretty(
                                    std::fs::File::create(out_dir.join("active.json"))
                                        .expect("active"),
                                    &active,
                                );
                            }
                        }
                    }
                    Err(error) => eprintln!("active: {error}"),
                }
            }

            match data.burial(prop, 750.0) {
                Ok(burial) => {
                    println!(
                        "burial {prop} x=750: nAge={} nDepth={} bytes={} horizons={}",
                        burial.n_age,
                        burial.n_depth,
                        burial.field.len(),
                        burial.horizons.len(),
                    );

                    if let Some(out_dir) = args.get(3) {
                        if let Ok(file) =
                            std::fs::File::create(Path::new(out_dir).join("burial.json"))
                        {
                            let _ = serde_json::to_writer_pretty(file, &burial);
                        }
                    }
                }
                Err(error) => eprintln!("burial: {error}"),
            }
        }

        return ExitCode::SUCCESS;
    }

    if args.get(1).map(String::as_str) == Some("model") {
        let Some(dir) = args.get(2) else {
            eprintln!("model mode needs: basin_forward model <xlsx_dir> <output_dir>");
            return ExitCode::from(2);
        };
        let Some(output) = args.get(3) else {
            eprintln!("model mode needs: basin_forward model <xlsx_dir> <output_dir>");
            return ExitCode::from(2);
        };

        let data = match BasinData::load(dir, None) {
            Ok(data) => data,
            Err(error) => {
                eprintln!("{error}");
                return ExitCode::FAILURE;
            }
        };

        let mut options = FieldOptions::default();
        for (index, arg_index) in [4usize, 5, 6, 7, 8].into_iter().enumerate() {
            if let Some(value) = args.get(arg_index).and_then(|value| value.parse().ok()) {
                options.lambda_by_lithotype[index] = value;
            }
        }
        if let Some(value) = args.get(9).and_then(|value| value.parse().ok()) {
            options.rho_c = value;
        }
        if let Some(value) = args.get(10).and_then(|value| value.parse().ok()) {
            options.ro_a_scale = value;
        }
        if args.get(11).map(|value| value == "gpu").unwrap_or(false) {
            options.gpu = true;
        }
        if let Some(value) = args.get(12).and_then(|value| value.parse().ok()) {
            options.q_basal_mult = value;
        }

        let result = match field2d::run_model(&data, &options) {
            Ok(result) => result,
            Err(error) => {
                eprintln!("{error}");
                return ExitCode::FAILURE;
            }
        };

        if let Err(error) = field2d::write_workbooks(&data, &result, Path::new(output)) {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }

        let last = result.temperature.last().map(|snapshot| snapshot.time_ma);
        println!(
            "2D model: {} epochs, {} layers, last age {:?} Ma -> {}",
            result.times.len(),
            data.layers.len(),
            last,
            output
        );
        return ExitCode::SUCCESS;
    }

    let dir = Path::new(&args[1]);
    let field_mode = args.get(2).map(|value| value == "field").unwrap_or(false);
    let x = args.get(2).and_then(|value| value.parse().ok()).unwrap_or(750.0);
    let dt_ma = args.get(3).and_then(|value| value.parse().ok()).unwrap_or(0.01);
    let initial_surface = args.get(4).map(|value| value == "surface").unwrap_or(false);
    let mixing = if args.get(5).map(|value| value == "pybasin").unwrap_or(false) {
        MixMode::PyBasin
    } else {
        MixMode::Task
    };
    let lambda_mode = if args.get(6).map(|value| value == "matrix").unwrap_or(false) {
        LambdaMode::Matrix
    } else {
        LambdaMode::Effective
    };
    let surface_mode = if args.get(7).map(|value| value == "reset").unwrap_or(false) {
        SurfaceMode::NodeReset
    } else {
        SurfaceMode::Dirichlet
    };
    let bc_mode = if args.get(8).map(|value| value == "linear").unwrap_or(false) {
        BcMode::Linear
    } else {
        BcMode::Piecewise
    };
    let cells_per_layer = args
        .get(9)
        .and_then(|value| value.parse().ok())
        .unwrap_or(2usize);
    let deposition_mode = if args.get(10).map(|value| value == "linear").unwrap_or(false) {
        DepositionMode::Linear
    } else {
        DepositionMode::Uniform
    };
    let frame = if args.get(11).map(|value| value == "eulerian").unwrap_or(false) {
        Frame::Eulerian
    } else {
        Frame::Lagrangian
    };
    let capacity_mode = match args.get(12).map(|value| value.as_str()) {
        Some("above") => CapacityMode::Above,
        Some("below") => CapacityMode::Below,
        _ => CapacityMode::Half,
    };
    let mut calibration = calc_lib::forward::Calibration::default();
    if let Some(value) = args.get(13).and_then(|value| value.parse().ok()) {
        calibration.band_depth = value;
    }
    if let Some(value) = args.get(14).and_then(|value| value.parse().ok()) {
        calibration.lambda_deep = value;
    }
    if let Some(value) = args.get(15).and_then(|value| value.parse().ok()) {
        calibration.lambda_shallow = value;
    }
    if let Some(value) = args.get(16).and_then(|value| value.parse().ok()) {
        calibration.rho_c = value;
    }
    for index in 0..5 {
        if let Some(value) = args.get(17 + index).and_then(|value| value.parse().ok()) {
            calibration.lambda_by_lithotype[index] = value;
        }
    }
    calc_lib::forward::set_calibration(calibration);
    let geometry_mode = if args.get(22).map(|value| value == "step").unwrap_or(false) {
        GeometryMode::Step
    } else {
        GeometryMode::Linear
    };
    let advection = args.get(23).map(|value| value == "adv").unwrap_or(false);
    for index in 0..5 {
        if let Some(value) = args.get(25 + index).and_then(|value| value.parse().ok()) {
            calibration.phi_by_lithotype[index] = value;
        }
    }

    let data = match BasinData::load(dir, None) {
        Ok(data) => data,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::FAILURE;
        }
    };

    let options = SolverOptions {
        x,
        dt_ma,
        initial_surface,
        mixing,
        lambda_mode,
        surface_mode,
        bc_mode,
        deposition_mode,
        cells_per_layer,
        frame,
        capacity_mode,
        geometry_mode,
        advection,
    };

    if field_mode {
        let Some(path) = args.get(4) else {
            eprintln!("field mode needs a json file with the x positions");
            return ExitCode::from(2);
        };

        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) => {
                eprintln!("{error}");
                return ExitCode::FAILURE;
            }
        };

        let xs: Vec<f64> = match serde_json::from_str(&text) {
            Ok(xs) => xs,
            Err(error) => {
                eprintln!("x list: {error}");
                return ExitCode::FAILURE;
            }
        };

        let results: Vec<_> = run_field(&data, &options, &xs)
            .into_iter()
            .filter_map(|result| result.ok())
            .collect();

        return match serde_json::to_string(&results) {
            Ok(json) => {
                println!("{json}");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("JSON error: {error}");
                ExitCode::FAILURE
            }
        };
    }

    match run_column(&data, &options) {
        Ok(result) => match serde_json::to_string(&result) {
            Ok(json) => {
                println!("{json}");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("JSON error: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
