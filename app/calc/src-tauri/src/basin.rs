use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use calamine::{open_workbook_auto, Data, Reader};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Lithotype {
    pub id: i64,
    pub name: String,
    pub rho_s: f64,
    pub lambda_20: f64,
    pub c20_kcal: f64,
    #[serde(rename = "c20_J")]
    pub c20_j: f64,
    #[serde(rename = "U_ppm")]
    pub u_ppm: f64,
    #[serde(rename = "Th_ppm")]
    pub th_ppm: f64,
    #[serde(rename = "K_pct")]
    pub k_pct: f64,
    #[serde(rename = "As")]
    pub as_: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct EasyRo {
    #[serde(rename = "E_kcal")]
    pub e_kcal: Vec<f64>,
    pub f: Vec<f64>,
    #[serde(rename = "A")]
    pub a: f64,
    #[serde(rename = "Rg_kcal")]
    pub rg_kcal: f64,
    #[serde(rename = "E_J")]
    pub e_j: Vec<f64>,
    #[serde(rename = "Rg_J")]
    pub rg_j: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Geometry {
    pub x: Vec<f64>,
    pub z_top: Vec<f64>,
    pub z_bot: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SnapshotEntry {
    pub layer: String,
    pub x: Vec<f64>,
    pub z_top: Vec<f64>,
    pub z_bot: Vec<f64>,
    pub lith: Vec<i64>,
    pub porosity: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BasinInfo {
    pub layers: Vec<String>,
    pub times: Vec<f64>,
    pub lithotypes: Vec<i64>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum CellDump {
    Number(f64),
    Text(String),
    Bool(bool),
    Null,
}

#[derive(Debug, Clone, Serialize)]
pub struct SheetDump {
    pub name: String,
    pub rows: Vec<Vec<CellDump>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WorkbookDump {
    pub sheets: Vec<SheetDump>,
}

#[derive(Debug, Clone, Default)]
struct Sheet {
    x: Vec<f64>,
    time: Vec<f64>,
    z_top: Vec<f64>,
    z_bot: Vec<f64>,
    z_aver: Vec<f64>,
    top: Vec<f64>,
    bot: Vec<f64>,
    aver: Vec<f64>,
}

#[derive(Debug)]
pub struct BasinData {
    pub layers: Vec<String>,
    pub times: Vec<f64>,
    pub lithotypes: BTreeMap<i64, Lithotype>,
    pub easy_ro: EasyRo,
    layer_times: HashMap<String, Vec<f64>>,
    depth: HashMap<String, Sheet>,
    lith: HashMap<String, Sheet>,
    poro: HashMap<String, Sheet>,
    heat_flow_book: HashMap<String, Sheet>,
    tsurf_book: HashMap<String, Sheet>,
}

fn read_property_book(path: &Path) -> Result<HashMap<String, Sheet>, String> {
    let mut workbook = open_workbook_auto(path)
        .map_err(|error| format!("Не удалось открыть {}: {error}", path.display()))?;

    let names = workbook.sheet_names().to_owned();
    let mut result = HashMap::new();

    for name in names {
        let range = workbook
            .worksheet_range(&name)
            .map_err(|error| format!("Лист {name} в {}: {error}", path.display()))?;

        let mut sheet = Sheet::default();

        for row in range.rows().skip(1) {
            if row.iter().all(|cell| matches!(cell, Data::Empty)) {
                continue;
            }

            sheet.x.push(cell_f64(row.get(0)));
            sheet.time.push(cell_f64(row.get(1)));
            sheet.z_top.push(cell_f64(row.get(2)));
            sheet.z_bot.push(cell_f64(row.get(3)));
            sheet.z_aver.push(cell_f64(row.get(4)));
            sheet.top.push(cell_f64(row.get(5)));
            sheet.bot.push(cell_f64(row.get(6)));
            sheet.aver.push(cell_f64(row.get(7)));
        }

        result.insert(name, sheet);
    }

    Ok(result)
}

fn read_lithotypes(path: &Path) -> Result<BTreeMap<i64, Lithotype>, String> {
    let mut workbook = open_workbook_auto(path)
        .map_err(|error| format!("Не удалось открыть {}: {error}", path.display()))?;

    let names = workbook.sheet_names().to_owned();
    let first = names
        .first()
        .ok_or_else(|| format!("В {} нет листов", path.display()))?
        .clone();

    let range = workbook
        .worksheet_range(&first)
        .map_err(|error| format!("Лист {first} в {}: {error}", path.display()))?;

    let mut result = BTreeMap::new();

    for row in range.rows().skip(1) {
        if row.iter().all(|cell| matches!(cell, Data::Empty)) {
            continue;
        }

        let id = match cell_f64_opt(row.get(0)) {
            Some(value) => value as i64,
            None => continue,
        };

        result.insert(
            id,
            Lithotype {
                id,
                name: cell_text(row.get(1)),
                rho_s: cell_f64(row.get(2)),
                lambda_20: cell_f64(row.get(3)),
                c20_kcal: cell_f64(row.get(4)),
                c20_j: cell_f64(row.get(5)),
                u_ppm: cell_f64(row.get(6)),
                th_ppm: cell_f64(row.get(7)),
                k_pct: cell_f64(row.get(8)),
                as_: cell_f64(row.get(9)),
            },
        );
    }

    Ok(result)
}

fn cell_f64_opt(cell: Option<&Data>) -> Option<f64> {
    match cell? {
        Data::Float(value) => Some(*value),
        Data::Int(value) => Some(*value as f64),
        Data::Bool(value) => Some(if *value { 1.0 } else { 0.0 }),
        Data::String(value) => value.trim().parse::<f64>().ok(),
        _ => None,
    }
}

fn cell_f64(cell: Option<&Data>) -> f64 {
    cell_f64_opt(cell).unwrap_or(f64::NAN)
}

fn cell_text(cell: Option<&Data>) -> String {
    match cell {
        Some(Data::String(value)) => value.clone(),
        Some(Data::Int(value)) => value.to_string(),
        Some(Data::Float(value)) => value.to_string(),
        Some(Data::Bool(value)) => value.to_string(),
        _ => String::new(),
    }
}

fn cell_dump(cell: &Data) -> CellDump {
    match cell {
        Data::Empty => CellDump::Null,
        Data::String(value) => CellDump::Text(value.clone()),
        Data::Float(value) => CellDump::Number(*value),
        Data::Int(value) => CellDump::Number(*value as f64),
        Data::Bool(value) => CellDump::Bool(*value),
        Data::DateTime(value) => CellDump::Text(format!("{value:?}")),
        Data::Error(value) => CellDump::Text(format!("{value:?}")),
        _ => CellDump::Null,
    }
}

pub fn dump_workbook(path: &Path) -> Result<WorkbookDump, String> {
    let mut workbook = open_workbook_auto(path)
        .map_err(|error| format!("Не удалось открыть {}: {error}", path.display()))?;

    let names = workbook.sheet_names().to_owned();
    let mut sheets = Vec::new();

    for name in names {
        let range = workbook
            .worksheet_range(&name)
            .map_err(|error| format!("Лист {name} в {}: {error}", path.display()))?;

        let rows = range
            .rows()
            .map(|row| row.iter().map(cell_dump).collect())
            .collect();

        sheets.push(SheetDump { name, rows });
    }

    Ok(WorkbookDump { sheets })
}

fn layer_sort_key(name: &str) -> Vec<i64> {
    name.replace("Layer_", "")
        .split('_')
        .filter_map(|part| part.parse::<i64>().ok())
        .collect()
}

fn unique_sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.retain(|value| value.is_finite());
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    values.dedup_by(|a, b| *a == *b);
    values
}

pub fn sekiguchi(t_k: f64, lambda_20: f64) -> f64 {
    1.84 + 358.0 * (1.0227 * lambda_20 - 1.882) * (1.0 / t_k - 0.00068)
}

pub fn waples(t_k: f64, c20_j: f64) -> f64 {
    let tc = t_k - 273.15;
    c20_j * (0.953 + 2.29e-3 * tc - 2.835e-6 * tc.powi(2) + 1.191e-9 * tc.powi(3))
}

pub fn effective_lambda(t_k: f64, lambda_20: f64, phi: f64, lambda_f: f64) -> f64 {
    let lambda_s = sekiguchi(t_k, lambda_20);
    lambda_s.powf(1.0 - phi) * lambda_f.powf(phi)
}

pub fn effective_rho_c(
    t_k: f64,
    c20_j: f64,
    rho_s: f64,
    phi: f64,
    rho_f: f64,
    c_f: f64,
) -> f64 {
    let c_s = waples(t_k, c20_j);
    (1.0 - phi) * rho_s * c_s + phi * rho_f * c_f
}

pub fn effective_a(as_: f64, phi: f64) -> f64 {
    (1.0 - phi) * as_
}

fn easy_ro() -> EasyRo {
    let e_kcal: Vec<f64> = (0..20).map(|index| 34.0 + 2.0 * index as f64).collect();
    let f = vec![
        0.03, 0.03, 0.04, 0.04, 0.05, 0.05, 0.06, 0.04, 0.04, 0.07, 0.06, 0.06, 0.06, 0.05,
        0.05, 0.04, 0.03, 0.02, 0.02, 0.01,
    ];
    let e_j = e_kcal.iter().map(|value| value * 4186.8).collect();

    EasyRo {
        e_kcal,
        f,
        a: 1.0e13,
        rg_kcal: 1.987e-3,
        e_j,
        rg_j: 8.314,
    }
}

impl BasinData {
    pub fn load(xlsx_dir: impl AsRef<Path>, lithotype_file: Option<&Path>) -> Result<Self, String> {
        let dir = xlsx_dir.as_ref();

        let depth = read_property_book(&dir.join("Depth.xlsx"))?;
        let lith = read_property_book(&dir.join("Lithology.xlsx"))?;
        let poro = read_property_book(&dir.join("Porosity.xlsx"))?;
        let heat_flow_book = read_property_book(&dir.join("Heat_Flow_Basal.xlsx"))?;
        let tsurf_book = read_property_book(&dir.join("Tsurf.xlsx"))?;

        let mut layers: Vec<String> = depth.keys().cloned().collect();
        layers.sort_by(|a, b| {
            layer_sort_key(a)
                .cmp(&layer_sort_key(b))
                .then_with(|| a.cmp(b))
        });

        let mut layer_times = HashMap::new();
        let mut all_times = Vec::new();

        for layer in &layers {
            if let Some(sheet) = depth.get(layer) {
                let times = unique_sorted(sheet.time.clone());
                all_times.extend(times.iter().copied());
                layer_times.insert(layer.clone(), times);
            }
        }

        let times = unique_sorted(all_times);

        let lithotype_path = match lithotype_file {
            Some(path) => path.to_path_buf(),
            None => dir.join("lithotype_properties.xlsx"),
        };

        let lithotypes = read_lithotypes(&lithotype_path)?;

        Ok(Self {
            layers,
            times,
            lithotypes,
            easy_ro: easy_ro(),
            layer_times,
            depth,
            lith,
            poro,
            heat_flow_book,
            tsurf_book,
        })
    }

    pub fn info(&self) -> BasinInfo {
        BasinInfo {
            layers: self.layers.clone(),
            times: self.times.clone(),
            lithotypes: self.lithotypes.keys().copied().collect(),
        }
    }

    pub fn layer_times(&self, layer: &str) -> Option<&[f64]> {
        self.layer_times.get(layer).map(Vec::as_slice)
    }

    pub fn layers_at(&self, time: f64) -> Vec<String> {
        self.layers
            .iter()
            .filter(|layer| {
                self.layer_times
                    .get(*layer)
                    .map(|times| times.iter().any(|value| *value == time))
                    .unwrap_or(false)
            })
            .cloned()
            .collect()
    }

    fn slice_indices(sheet: &Sheet, time: f64) -> Vec<usize> {
        sheet
            .time
            .iter()
            .enumerate()
            .filter_map(|(index, value)| if *value == time { Some(index) } else { None })
            .collect()
    }

    pub fn geometry(&self, layer: &str, time: f64) -> Result<Geometry, String> {
        let sheet = self
            .depth
            .get(layer)
            .ok_or_else(|| format!("Слой {layer} не найден"))?;

        let indices = Self::slice_indices(sheet, time);
        if indices.is_empty() {
            return Err(format!("Слой {layer} не существует в момент {time} Ma"));
        }

        Ok(Geometry {
            x: indices.iter().map(|index| sheet.x[*index]).collect(),
            z_top: indices.iter().map(|index| sheet.z_top[*index]).collect(),
            z_bot: indices.iter().map(|index| sheet.z_bot[*index]).collect(),
        })
    }

    pub fn lithology(&self, layer: &str, time: f64) -> Result<Vec<i64>, String> {
        let sheet = self
            .lith
            .get(layer)
            .ok_or_else(|| format!("Слой {layer} не найден"))?;

        let indices = Self::slice_indices(sheet, time);
        if indices.is_empty() {
            return Err(format!("Слой {layer} не существует в момент {time} Ma"));
        }

        Ok(indices
            .iter()
            .map(|index| sheet.aver[*index] as i64)
            .collect())
    }

    pub fn porosity(&self, layer: &str, time: f64) -> Result<Vec<f64>, String> {
        let sheet = self
            .poro
            .get(layer)
            .ok_or_else(|| format!("Слой {layer} не найден"))?;

        let indices = Self::slice_indices(sheet, time);
        if indices.is_empty() {
            return Err(format!("Слой {layer} не существует в момент {time} Ma"));
        }

        Ok(indices.iter().map(|index| sheet.aver[*index]).collect())
    }

    pub fn z_aver(&self, layer: &str, time: f64) -> Result<Vec<f64>, String> {
        let sheet = self
            .depth
            .get(layer)
            .ok_or_else(|| format!("Слой {layer} не найден"))?;

        let indices = Self::slice_indices(sheet, time);
        if indices.is_empty() {
            return Err(format!("Слой {layer} не существует в момент {time} Ma"));
        }

        Ok(indices.iter().map(|index| sheet.z_aver[*index]).collect())
    }

    pub fn tsurf(&self, time: f64) -> Result<(Vec<f64>, Vec<f64>), String> {
        let layers = self.layers_at(time);
        let top_layer = layers
            .first()
            .ok_or_else(|| format!("Нет слоёв в момент {time} Ma"))?;

        let sheet = self
            .tsurf_book
            .get(top_layer)
            .ok_or_else(|| format!("Слой {top_layer} не найден в Tsurf.xlsx"))?;

        let indices = Self::slice_indices(sheet, time);
        if indices.is_empty() {
            return Err(format!("Слой {top_layer} не существует в момент {time} Ma"));
        }

        Ok((
            indices.iter().map(|index| sheet.x[*index]).collect(),
            indices.iter().map(|index| sheet.aver[*index]).collect(),
        ))
    }

    pub fn heat_flow(&self, time: f64) -> Result<(Vec<f64>, Vec<f64>), String> {
        let layers = self.layers_at(time);
        let bottom_layer = layers
            .last()
            .ok_or_else(|| format!("Нет слоёв в момент {time} Ma"))?;

        let sheet = self
            .heat_flow_book
            .get(bottom_layer)
            .ok_or_else(|| format!("Слой {bottom_layer} не найден в Heat_Flow_Basal.xlsx"))?;

        let indices = Self::slice_indices(sheet, time);
        if indices.is_empty() {
            return Err(format!("Слой {bottom_layer} не существует в момент {time} Ma"));
        }

        Ok((
            indices.iter().map(|index| sheet.x[*index]).collect(),
            indices.iter().map(|index| sheet.aver[*index]).collect(),
        ))
    }

    pub fn get_lithotype(&self, code: i64) -> Result<&Lithotype, String> {
        self.lithotypes
            .get(&code)
            .ok_or_else(|| format!("Литотип {code} не найден в библиотеке"))
    }

    pub fn snapshot(&self, time: f64) -> Result<Vec<SnapshotEntry>, String> {
        let mut result = Vec::new();

        for layer in self.layers_at(time) {
            let geometry = self.geometry(&layer, time)?;
            result.push(SnapshotEntry {
                layer: layer.clone(),
                x: geometry.x,
                z_top: geometry.z_top,
                z_bot: geometry.z_bot,
                lith: self.lithology(&layer, time)?,
                porosity: self.porosity(&layer, time)?,
            });
        }

        Ok(result)
    }
}

pub fn lithotype_properties_path(dir: impl AsRef<Path>) -> PathBuf {
    dir.as_ref().join("lithotype_properties.xlsx")
}
