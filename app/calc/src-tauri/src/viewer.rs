//! Native viewer backend: reads the xlsx property books directly and serves
//! the payloads expected by the Tauri frontend.  No Python/Pyodide involved.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use calamine::{open_workbook_auto, Data, Reader};
use rayon::prelude::*;
use serde::Serialize;

use crate::basin::BasinData;
use crate::field2d::{self, FieldOptions};

const REQUIRED: [&str; 5] = ["X", "Time_Ma", "Z_Top [m]", "Z_Bot [m]", "Z_Aver [m]"];
const DEPTH_POINTS: usize = 300;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Ranges {
    pub z_min: f64,
    pub z_max: f64,
    pub v_min: f64,
    pub v_max: f64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LayerArrays {
    pub name: String,
    pub x: Vec<f64>,
    pub z_top: Vec<f64>,
    pub z_bot: Vec<f64>,
    pub v_top: Vec<f64>,
    pub v_bot: Vec<f64>,
    pub v_aver: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ActivePayload {
    pub prop: String,
    pub time: f64,
    pub unit: String,
    pub ranges: Ranges,
    pub layers: Vec<LayerArrays>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SkippedFile {
    pub name: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Summary {
    pub properties: Vec<String>,
    pub units: HashMap<String, String>,
    pub times: HashMap<String, Vec<f64>>,
    pub ranges: HashMap<String, Ranges>,
    pub skipped: Vec<SkippedFile>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BurialHorizon {
    pub name: String,
    pub t: Vec<f64>,
    pub z_top: Vec<f64>,
    pub z_bot: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BurialPayload {
    pub prop: String,
    pub x: f64,
    pub unit: String,
    pub title: String,
    pub ages: Vec<f64>,
    pub depths: Vec<f64>,
    pub field: Vec<u8>,
    pub n_age: usize,
    pub n_depth: usize,
    pub v_min: f64,
    pub v_max: f64,
    pub horizons: Vec<BurialHorizon>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SolveResult {
    pub files: Vec<String>,
    pub out_dir: String,
    pub engine: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct FileBlob {
    pub name: String,
    pub data: String,
}

#[derive(Debug, Clone, Default)]
struct LayerRows {
    x: Vec<f64>,
    time: Vec<f64>,
    z_top: Vec<f64>,
    z_bot: Vec<f64>,
    v_top: Vec<f64>,
    v_bot: Vec<f64>,
    v_avg: Vec<f64>,
}

#[derive(Debug, Clone)]
struct Property {
    unit: String,
    layers: BTreeMap<String, LayerRows>,
}

#[derive(Debug, Clone)]
pub struct ViewerData {
    pub summary: Summary,
    properties: BTreeMap<String, Property>,
}

#[derive(Debug, Clone, Copy)]
struct Sample {
    z_top: f64,
    z_bot: f64,
    v_top: f64,
    v_bot: f64,
}

#[derive(Debug, Clone)]
struct TrackPoint {
    time: f64,
    z_top: f64,
    z_bot: f64,
    v_top: f64,
    v_bot: f64,
}

fn cell_f64(cell: Option<&Data>) -> f64 {
    match cell {
        Some(Data::Float(value)) => *value,
        Some(Data::Int(value)) => *value as f64,
        Some(Data::Bool(value)) => {
            if *value {
                1.0
            } else {
                0.0
            }
        }
        Some(Data::String(value)) => value.trim().parse::<f64>().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

fn cell_text(cell: &Data) -> String {
    match cell {
        Data::String(value) => value.clone(),
        Data::Int(value) => value.to_string(),
        Data::Float(value) => value.to_string(),
        Data::Bool(value) => value.to_string(),
        _ => String::new(),
    }
}

fn header_index(headers: &[String], name: &str) -> Option<usize> {
    headers.iter().position(|value| value == name)
}

fn value_column(headers: &[String], prefix: &str) -> Option<usize> {
    headers
        .iter()
        .position(|value| value.starts_with(prefix) && value.contains('['))
}

fn unit_from_header(header: &str) -> String {
    header
        .split_once('[')
        .map(|(_, rest)| rest.trim_end_matches(']').to_string())
        .unwrap_or_default()
}

fn read_viewer_book(path: &Path) -> Result<(BTreeMap<String, LayerRows>, String), String> {
    let mut workbook = open_workbook_auto(path)
        .map_err(|error| format!("не удалось открыть {}: {error}", path.display()))?;
    let sheets = workbook.sheet_names().to_owned();
    if sheets.is_empty() {
        return Err("в книге нет листов".to_string());
    }

    let mut layers = BTreeMap::new();
    let mut unit = String::new();

    for sheet in sheets {
        let range = workbook
            .worksheet_range(&sheet)
            .map_err(|error| format!("лист {sheet}: {error}"))?;
        let mut rows = range.rows();
        let header = rows.next().ok_or_else(|| format!("лист {sheet} пуст"))?;
        let headers: Vec<String> = header.iter().map(cell_text).collect();

        for required in REQUIRED {
            if header_index(&headers, required).is_none() {
                return Err(format!("нет колонки {required}"));
            }
        }
        let x_index = header_index(&headers, "X").unwrap();
        let time_index = header_index(&headers, "Time_Ma").unwrap();
        let z_top_index = header_index(&headers, "Z_Top [m]").unwrap();
        let z_bot_index = header_index(&headers, "Z_Bot [m]").unwrap();
        let top_index = value_column(&headers, "Top")
            .ok_or_else(|| "нет колонки Top с единицами".to_string())?;
        let bot_index = value_column(&headers, "Bot")
            .ok_or_else(|| "нет колонки Bot с единицами".to_string())?;
        let aver_index = value_column(&headers, "Aver")
            .ok_or_else(|| "нет колонки Aver с единицами".to_string())?;

        if unit.is_empty() {
            unit = unit_from_header(&headers[aver_index]);
        }

        let mut layer = LayerRows::default();

        for row in rows {
            if row.iter().all(|cell| matches!(cell, Data::Empty)) {
                continue;
            }

            let x = cell_f64(row.get(x_index));
            let time = cell_f64(row.get(time_index));
            if !x.is_finite() || !time.is_finite() {
                continue;
            }

            layer.x.push(x);
            layer.time.push(time);
            layer.z_top.push(cell_f64(row.get(z_top_index)));
            layer.z_bot.push(cell_f64(row.get(z_bot_index)));
            layer.v_top.push(cell_f64(row.get(top_index)));
            layer.v_bot.push(cell_f64(row.get(bot_index)));
            layer.v_avg.push(cell_f64(row.get(aver_index)));
        }

        if layer.x.is_empty() {
            return Err(format!("лист {sheet} не содержит данных"));
        }

        sort_layer_by_x(&mut layer);
        layers.insert(sheet, layer);
    }

    Ok((layers, unit))
}

fn sort_layer_by_x(layer: &mut LayerRows) {
    let mut order: Vec<usize> = (0..layer.x.len()).collect();
    order.sort_by(|a, b| layer.x[*a].total_cmp(&layer.x[*b]));

    let x = order.iter().map(|index| layer.x[*index]).collect();
    let time = order.iter().map(|index| layer.time[*index]).collect();
    let z_top = order.iter().map(|index| layer.z_top[*index]).collect();
    let z_bot = order.iter().map(|index| layer.z_bot[*index]).collect();
    let v_top = order.iter().map(|index| layer.v_top[*index]).collect();
    let v_bot = order.iter().map(|index| layer.v_bot[*index]).collect();
    let v_avg = order.iter().map(|index| layer.v_avg[*index]).collect();

    layer.x = x;
    layer.time = time;
    layer.z_top = z_top;
    layer.z_bot = z_bot;
    layer.v_top = v_top;
    layer.v_bot = v_bot;
    layer.v_avg = v_avg;
}

fn property_ranges(property: &Property) -> Ranges {
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    for layer in property.layers.values() {
        for value in layer.z_top.iter().chain(layer.z_bot.iter()) {
            if value.is_finite() {
                z_min = z_min.min(*value);
                z_max = z_max.max(*value);
            }
        }
        for value in &layer.v_avg {
            if value.is_finite() {
                v_min = v_min.min(*value);
                v_max = v_max.max(*value);
            }
        }
    }

    if !z_min.is_finite() || !z_max.is_finite() {
        z_min = 0.0;
        z_max = 1.0;
    }
    if !v_min.is_finite() || !v_max.is_finite() {
        v_min = 0.0;
        v_max = 1.0;
    }

    let margin = (z_max - z_min) * 0.03;

    Ranges {
        z_min: z_min - margin,
        z_max: z_max + margin,
        v_min,
        v_max,
    }
}

fn property_times(property: &Property) -> Vec<f64> {
    let mut times = Vec::new();
    for layer in property.layers.values() {
        for value in &layer.time {
            if value.is_finite() {
                times.push(*value);
            }
        }
    }
    times.sort_by(|a, b| b.total_cmp(a));
    times.dedup_by(|a, b| *a == *b);
    times
}

fn viewer_summary(properties: &BTreeMap<String, Property>, skipped: &[SkippedFile]) -> Summary {
    let mut units = HashMap::new();
    let mut times = HashMap::new();
    let mut ranges = HashMap::new();

    for (name, property) in properties {
        units.insert(name.clone(), property.unit.clone());
        times.insert(name.clone(), property_times(property));
        ranges.insert(name.clone(), property_ranges(property));
    }

    Summary {
        properties: properties.keys().cloned().collect(),
        units,
        times,
        ranges,
        skipped: skipped.to_vec(),
    }
}

impl ViewerData {
    pub fn load(paths: &[PathBuf]) -> Result<Self, String> {
        let files = expand_paths(paths);
        let mut properties = BTreeMap::new();
        let mut skipped = Vec::new();

        let loaded: Vec<(PathBuf, Result<(BTreeMap<String, LayerRows>, String), String>)> =
            files
                .par_iter()
                .map(|path| (path.clone(), read_viewer_book(path)))
                .collect();

        for (path, result) in loaded {
            let name = path
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or("")
                .to_string();
            if name.is_empty() {
                continue;
            }

            match result {
                Ok((layers, unit)) => {
                    properties.insert(name, Property { unit, layers });
                }
                Err(reason) => skipped.push(SkippedFile {
                    name: path
                        .file_name()
                        .and_then(|value| value.to_str())
                        .unwrap_or("")
                        .to_string(),
                    reason,
                }),
            }
        }

        let summary = viewer_summary(&properties, &skipped);
        Ok(Self { summary, properties })
    }

    pub fn active(&self, prop: &str, time: f64) -> Result<ActivePayload, String> {
        let property = self
            .properties
            .get(prop)
            .ok_or_else(|| format!("свойство {prop} не найдено"))?;

        let mut layers = Vec::new();
        for (name, layer) in &property.layers {
            let mut arrays = LayerArrays {
                name: name.clone(),
                x: Vec::new(),
                z_top: Vec::new(),
                z_bot: Vec::new(),
                v_top: Vec::new(),
                v_bot: Vec::new(),
                v_aver: Vec::new(),
            };

            for index in 0..layer.x.len() {
                if (layer.time[index] - time).abs() > 1.0e-9 {
                    continue;
                }
                arrays.x.push(layer.x[index]);
                arrays.z_top.push(layer.z_top[index]);
                arrays.z_bot.push(layer.z_bot[index]);
                arrays.v_top.push(layer.v_top[index]);
                arrays.v_bot.push(layer.v_bot[index]);
                arrays.v_aver.push(layer.v_avg[index]);
            }

            if !arrays.x.is_empty() {
                layers.push(arrays);
            }
        }

        Ok(ActivePayload {
            prop: prop.to_string(),
            time,
            unit: property.unit.clone(),
            ranges: property_ranges(property),
            layers,
        })
    }

    pub fn burial(&self, prop: &str, x: f64) -> Result<BurialPayload, String> {
        let property = self
            .properties
            .get(prop)
            .ok_or_else(|| format!("свойство {prop} не найдено"))?;
        let ranges = property_ranges(property);
        let mut times = property_times(property);
        times.reverse();

        let mut tracks: BTreeMap<String, Vec<TrackPoint>> = BTreeMap::new();
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;

        for (layer_name, layer) in &property.layers {
            let mut points = Vec::new();
            for time in &times {
                let mut rows: Vec<(f64, usize)> = Vec::new();
                for index in 0..layer.x.len() {
                    if (layer.time[index] - *time).abs() <= 1.0e-9 {
                        rows.push((layer.x[index], index));
                    }
                }
                if rows.is_empty() {
                    continue;
                }
                rows.sort_by(|a, b| a.0.total_cmp(&b.0));

                if let Some(sample) = sample_at_x(layer, &rows, x) {
                    points.push(TrackPoint {
                        time: *time,
                        z_top: sample.z_top,
                        z_bot: sample.z_bot,
                        v_top: sample.v_top,
                        v_bot: sample.v_bot,
                    });
                    z_min = z_min.min(sample.z_top).min(sample.z_bot);
                    z_max = z_max.max(sample.z_top).max(sample.z_bot);
                }
            }
            if !points.is_empty() {
                tracks.insert(layer_name.clone(), points);
            }
        }

        if tracks.is_empty() || !z_min.is_finite() || !z_max.is_finite() {
            return Ok(empty_burial(prop, x, &ranges, &property.unit));
        }

        let mut ages = BTreeSet::new();
        for points in tracks.values() {
            for point in points {
                ages.insert(point.time.to_bits());
            }
        }
        let mut ages: Vec<f64> = ages.into_iter().map(f64::from_bits).collect();
        ages.sort_by(|a, b| a.total_cmp(b));

        let mut age_fine = Vec::new();
        if let (Some(first), Some(last)) = (ages.first(), ages.last()) {
            let mut value = *first;
            while value <= *last + 0.5 {
                age_fine.push(value);
                value += 1.0;
            }
            age_fine.extend(ages.iter().copied());
            age_fine.sort_by(|a, b| a.total_cmp(b));
            age_fine.dedup_by(|a, b| *a == *b);
        }

        let depths = linspace(z_min, z_max, DEPTH_POINTS);
        let n_age = age_fine.len();
        let n_depth = depths.len();
        let mut field = vec![f32::NAN; n_age * n_depth];
        let mut horizons = Vec::new();

        for (name, points) in &tracks {
            let t_pts: Vec<f64> = points.iter().map(|point| point.time).collect();
            let zt_pts: Vec<f64> = points.iter().map(|point| point.z_top).collect();
            let zb_pts: Vec<f64> = points.iter().map(|point| point.z_bot).collect();
            let vt_pts: Vec<f64> = points.iter().map(|point| point.v_top).collect();
            let vb_pts: Vec<f64> = points.iter().map(|point| point.v_bot).collect();

            if t_pts.is_empty() {
                continue;
            }

            for (row, age) in age_fine.iter().enumerate() {
                if *age < t_pts[0] || *age > t_pts[t_pts.len() - 1] {
                    continue;
                }
                let z0 = interp(&t_pts, &zt_pts, *age);
                let z1 = interp(&t_pts, &zb_pts, *age);
                let v0 = interp(&t_pts, &vt_pts, *age);
                let v1 = interp(&t_pts, &vb_pts, *age);

                if !z0.is_finite() || !z1.is_finite() {
                    continue;
                }
                let (z0, z1, v0, v1) = if z1 < z0 {
                    (z1, z0, v1, v0)
                } else {
                    (z0, z1, v0, v1)
                };

                for (depth_index, depth) in depths.iter().enumerate() {
                    if *depth < z0 || *depth > z1 {
                        continue;
                    }
                    let value = if z1 > z0 {
                        v0 + (*depth - z0) / (z1 - z0) * (v1 - v0)
                    } else {
                        v0
                    };
                    field[row * n_depth + depth_index] = value as f32;
                }
            }

            let t_draw = linspace(t_pts[0], t_pts[t_pts.len() - 1], 200);
            let z_top_draw: Vec<f64> = t_draw.iter().map(|time| interp(&t_pts, &zt_pts, *time)).collect();
            let z_bot_draw: Vec<f64> = t_draw.iter().map(|time| interp(&t_pts, &zb_pts, *time)).collect();

            horizons.push(BurialHorizon {
                name: name.clone(),
                t: t_draw,
                z_top: z_top_draw,
                z_bot: z_bot_draw,
            });
        }

        horizons.sort_by(|a, b| layer_sort_key(&a.name).cmp(&layer_sort_key(&b.name)));

        let mut bytes = Vec::with_capacity(field.len() * 4);
        for value in &field {
            bytes.extend_from_slice(&value.to_le_bytes());
        }

        Ok(BurialPayload {
            prop: prop.to_string(),
            x,
            unit: property.unit.clone(),
            title: format!("{prop} — Burial Plot при X = {x:.0} m"),
            ages: age_fine,
            depths,
            field: bytes,
            n_age,
            n_depth,
            v_min: ranges.v_min,
            v_max: ranges.v_max,
            horizons,
        })
    }
}

fn sample_at_x(layer: &LayerRows, rows: &[(f64, usize)], x: f64) -> Option<Sample> {
    if rows.is_empty() {
        return None;
    }
    if x < rows[0].0 || x > rows[rows.len() - 1].0 {
        return None;
    }

    let mut index = rows.partition_point(|row| row.0 < x).saturating_sub(1);
    index = index.min(rows.len() - 1);
    let nearest = if index + 1 < rows.len() && x - rows[index].0 > rows[index + 1].0 - x {
        index + 1
    } else {
        index
    };
    let row = rows[nearest].1;

    Some(Sample {
        z_top: layer.z_top[row],
        z_bot: layer.z_bot[row],
        v_top: layer.v_top[row],
        v_bot: layer.v_bot[row],
    })
}

fn empty_burial(prop: &str, x: f64, ranges: &Ranges, unit: &str) -> BurialPayload {
    BurialPayload {
        prop: prop.to_string(),
        x,
        unit: unit.to_string(),
        title: format!("{prop} — Burial Plot при X = {x:.0} m"),
        ages: Vec::new(),
        depths: Vec::new(),
        field: Vec::new(),
        n_age: 0,
        n_depth: 0,
        v_min: ranges.v_min,
        v_max: ranges.v_max,
        horizons: Vec::new(),
    }
}

fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    if xs.len() == 1 {
        return ys[0];
    }
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    let index = xs.partition_point(|value| *value < x).saturating_sub(1);
    let next = (index + 1).min(xs.len() - 1);
    let span = xs[next] - xs[index];
    if span.abs() < f64::EPSILON {
        ys[index]
    } else {
        let weight = (x - xs[index]) / span;
        ys[index] + weight * (ys[next] - ys[index])
    }
}

fn linspace(start: f64, end: f64, count: usize) -> Vec<f64> {
    if count <= 1 {
        return vec![start];
    }
    let step = (end - start) / (count - 1) as f64;
    (0..count).map(|index| start + step * index as f64).collect()
}

fn layer_sort_key(name: &str) -> Vec<i64> {
    name.split(|character: char| !character.is_ascii_digit())
        .filter_map(|part| part.parse::<i64>().ok())
        .collect()
}

pub fn read_files(paths: &[PathBuf]) -> Result<Vec<FileBlob>, String> {
    let files = expand_paths(paths);
    let mut result = Vec::with_capacity(files.len());

    for file in files {
        let name = file
            .file_name()
            .and_then(|value| value.to_str())
            .ok_or_else(|| format!("некорректный путь {}", file.display()))?
            .to_string();
        let bytes = fs::read(&file)
            .map_err(|error| format!("не удалось прочитать {}: {error}", file.display()))?;
        result.push(FileBlob {
            name,
            data: base64::engine::general_purpose::STANDARD.encode(bytes),
        });
    }

    Ok(result)
}

pub fn expand_paths(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for path in paths {
        if path.is_dir() {
            if let Ok(entries) = fs::read_dir(path) {
                for entry in entries.flatten() {
                    let candidate = entry.path();
                    if candidate.is_file()
                        && candidate.extension().and_then(|value| value.to_str()) == Some("xlsx")
                        && !candidate
                            .file_name()
                            .and_then(|value| value.to_str())
                            .unwrap_or("")
                            .starts_with("~$")
                    {
                        files.push(candidate);
                    }
                }
            }
        } else if path.is_file()
            && path.extension().and_then(|value| value.to_str()) == Some("xlsx")
            && !path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or("")
                .starts_with("~$")
        {
            files.push(path.clone());
        }
    }
    files.sort();
    files.dedup();
    files
}

pub fn solve_model(
    paths: &[PathBuf],
    out_dir: Option<&Path>,
    calibrated: bool,
    gpu: bool,
) -> Result<SolveResult, String> {
    let files = expand_paths(paths);
    if files.is_empty() {
        return Err("не выбрано ни одного .xlsx файла".to_string());
    }

    let required = [
        "Depth.xlsx",
        "Lithology.xlsx",
        "Porosity.xlsx",
        "Tsurf.xlsx",
        "Heat_Flow_Basal.xlsx",
        "lithotype_properties.xlsx",
    ];
    for name in required {
        if !files
            .iter()
            .any(|path| path.file_name().and_then(|value| value.to_str()) == Some(name))
        {
            return Err(format!("для расчёта нужен {name}"));
        }
    }

    let output = match out_dir {
        Some(path) if !path.as_os_str().is_empty() => path.to_path_buf(),
        _ => {
            let first = &files[0];
            if first.is_dir() {
                first.clone()
            } else {
                first.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
            }
        }
    };
    fs::create_dir_all(&output)
        .map_err(|error| format!("не удалось создать {}: {error}", output.display()))?;

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|value| value.as_nanos())
        .unwrap_or(0);
    let temp = std::env::temp_dir().join(format!("basin_viewer_{stamp}"));
    fs::create_dir_all(&temp)
        .map_err(|error| format!("не удалось создать {}: {error}", temp.display()))?;

    let result = (|| {
        for file in &files {
            let name = file
                .file_name()
                .ok_or_else(|| format!("некорректный путь {}", file.display()))?;
            fs::copy(file, temp.join(name))
                .map_err(|error| format!("не удалось скопировать {}: {error}", file.display()))?;
        }

        let data = BasinData::load(&temp, None)?;
        let mut options = if calibrated {
            FieldOptions::calibrated()
        } else {
            FieldOptions::default()
        };
        options.gpu = gpu;
        let model = field2d::run_model(&data, &options)?;
        field2d::write_workbooks(&data, &model, &output)?;

        Ok(SolveResult {
            files: vec![
                output.join("Temperature_calc.xlsx").display().to_string(),
                output
                    .join("Sweeney_Burnham_1990_EASY_Ro_calc.xlsx")
                    .display()
                    .to_string(),
            ],
            out_dir: output.display().to_string(),
            engine: if gpu { "wgpu".to_string() } else { "cpu".to_string() },
        })
    })();

    let _ = fs::remove_dir_all(&temp);
    result
}
