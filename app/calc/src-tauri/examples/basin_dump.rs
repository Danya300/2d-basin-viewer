use std::path::Path;
use std::process::ExitCode;

use calc_lib::basin::{
    dump_workbook, effective_a, effective_lambda, effective_rho_c, sekiguchi, waples,
    BasinData, EasyRo, Geometry, Lithotype,
};
use serde::Serialize;

#[derive(Serialize)]
struct GeometryAtTime {
    time: f64,
    geometry: Geometry,
}

#[derive(Serialize)]
struct ValuesAtTime {
    time: f64,
    values: Vec<f64>,
}

#[derive(Serialize)]
struct IntValuesAtTime {
    time: f64,
    values: Vec<i64>,
}

#[derive(Serialize)]
struct LayerDump {
    layer: String,
    times: Vec<f64>,
    geometry: Vec<GeometryAtTime>,
    lithology: Vec<IntValuesAtTime>,
    porosity: Vec<ValuesAtTime>,
}

#[derive(Serialize)]
struct BoundaryAtTime {
    time: f64,
    x: Vec<f64>,
    values: Vec<f64>,
}

#[derive(Serialize)]
struct FormulaDump {
    id: i64,
    t_k: f64,
    lambda_20: f64,
    c20_j: f64,
    rho_s: f64,
    phi: f64,
    as_: f64,
    sekiguchi: f64,
    waples: f64,
    lambda: f64,
    rho_c: f64,
    a: f64,
}

#[derive(Serialize)]
struct BasinDump {
    layers: Vec<String>,
    times: Vec<f64>,
    layer_times: Vec<(String, Vec<f64>)>,
    lithotypes: Vec<Lithotype>,
    easy_ro: EasyRo,
    layers_list: Vec<LayerDump>,
    tsurf: Vec<BoundaryAtTime>,
    heat_flow: Vec<BoundaryAtTime>,
    formulas: Vec<FormulaDump>,
}

fn dump_basin(dir: &str) -> Result<BasinDump, String> {
    let data = BasinData::load(dir, None)?;

    let mut layers_list = Vec::new();

    for layer in &data.layers {
        let times = data
            .layer_times(layer)
            .ok_or_else(|| format!("Нет времён для слоя {layer}"))?
            .to_vec();

        let mut geometry = Vec::new();
        let mut lithology = Vec::new();
        let mut porosity = Vec::new();

        for time in &times {
            geometry.push(GeometryAtTime {
                time: *time,
                geometry: data.geometry(layer, *time)?,
            });
            lithology.push(IntValuesAtTime {
                time: *time,
                values: data.lithology(layer, *time)?,
            });
            porosity.push(ValuesAtTime {
                time: *time,
                values: data.porosity(layer, *time)?,
            });
        }

        layers_list.push(LayerDump {
            layer: layer.clone(),
            times,
            geometry,
            lithology,
            porosity,
        });
    }

    let mut tsurf = Vec::new();
    let mut heat_flow = Vec::new();

    for time in &data.times {
        let (x, values) = data.tsurf(*time)?;
        tsurf.push(BoundaryAtTime {
            time: *time,
            x,
            values,
        });

        let (x, values) = data.heat_flow(*time)?;
        heat_flow.push(BoundaryAtTime {
            time: *time,
            x,
            values,
        });
    }

    let mut formulas = Vec::new();

    for lithotype in data.lithotypes.values() {
        let t_k = 353.15;
        let phi = 0.3;

        formulas.push(FormulaDump {
            id: lithotype.id,
            t_k,
            lambda_20: lithotype.lambda_20,
            c20_j: lithotype.c20_j,
            rho_s: lithotype.rho_s,
            phi,
            as_: lithotype.as_,
            sekiguchi: sekiguchi(t_k, lithotype.lambda_20),
            waples: waples(t_k, lithotype.c20_j),
            lambda: effective_lambda(t_k, lithotype.lambda_20, phi, 0.7),
            rho_c: effective_rho_c(
                t_k,
                lithotype.c20_j,
                lithotype.rho_s,
                phi,
                1040.0,
                4184.0,
            ),
            a: effective_a(lithotype.as_, phi),
        });
    }

    Ok(BasinDump {
        layers: data.layers.clone(),
        times: data.times.clone(),
        layer_times: data
            .layers
            .iter()
            .map(|layer| {
                (
                    layer.clone(),
                    data.layer_times(layer).unwrap_or_default().to_vec(),
                )
            })
            .collect(),
        lithotypes: data.lithotypes.values().cloned().collect(),
        easy_ro: data.easy_ro.clone(),
        layers_list,
        tsurf,
        heat_flow,
        formulas,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();

    if args.len() >= 3 && args[1] == "--book" {
        return match dump_workbook(Path::new(&args[2])) {
            Ok(dump) => match serde_json::to_string(&dump) {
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
        };
    }

    if args.len() < 2 {
        eprintln!("usage: basin_dump <xlsx_dir> | basin_dump --book <xlsx_file>");
        return ExitCode::from(2);
    }

    match dump_basin(&args[1]) {
        Ok(dump) => match serde_json::to_string(&dump) {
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
