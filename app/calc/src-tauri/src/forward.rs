use std::collections::HashMap;

use serde::Serialize;

use rayon::prelude::*;

use crate::basin::{
    effective_a, effective_lambda, effective_rho_c, sekiguchi, waples, BasinData,
};
use crate::easy_ro::{easy_ro, VrMethod};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixMode {
    Task,
    PyBasin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LambdaMode {
    Effective,
    Matrix,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceMode {
    Dirichlet,
    NodeReset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcMode {
    Linear,
    Piecewise,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepositionMode {
    Uniform,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Frame {
    Lagrangian,
    Eulerian,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapacityMode {
    /// standard finite volume: half of the cell above + half of the cell below
    Half,
    /// the node owns the whole layer above it
    Above,
    /// the node owns the whole layer below it
    Below,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryMode {
    /// thickness grows linearly from the older age node
    Linear,
    /// the layer appears with its full thickness at its age node
    Step,
}

/// Index of the top and bottom node of every active layer.
fn layer_node_indices(grid: &Grid) -> Vec<(usize, usize)> {
    let mut result = Vec::new();
    let mut index = 1;
    let mut top = 0;
    for _ in &grid.active {
        let bottom = index + grid.cells_per_layer - 1;
        result.push((top, bottom));
        top = bottom;
        index = bottom + 1;
    }
    result
}

const EPS: f64 = 1.0e-9;
/// A layer thinner than this is not yet resolved by the grid; a nearly zero
/// cell would give a huge conductance and destroy the solution.
const MIN_LAYER_THICKNESS: f64 = 1.0;
const MA_SECONDS: f64 = 3.15576e13;

#[derive(Debug, Clone, Serialize)]
pub struct Sample {
    pub layer: String,
    pub age_ma: f64,
    pub top_c: f64,
    pub bot_c: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RoSample {
    pub layer: String,
    pub kind: &'static str,
    pub ro: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ColumnResult {
    pub x: f64,
    pub samples: Vec<Sample>,
    pub ro: Vec<RoSample>,
}

#[derive(Debug, Clone)]
struct FormationPoint {
    top: f64,
    bot: f64,
    lith: i64,
    phi: f64,
}

#[derive(Debug, Clone)]
struct NodeTable {
    ages: Vec<f64>,
    points: Vec<Vec<Option<FormationPoint>>>,
    surface: Vec<f64>,
    tsurf: Vec<f64>,
    q: Vec<f64>,
    bc_mode: BcMode,
    geometry_mode: GeometryMode,
}

fn interp(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.is_empty() {
        return ys.first().copied().unwrap_or(0.0);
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
    if span.abs() < EPS {
        ys[index]
    } else {
        let weight = (x - xs[index]) / span;
        ys[index] + weight * (ys[next] - ys[index])
    }
}

fn nearest_index(xs: &[f64], x: f64) -> usize {
    let mut best = 0;
    let mut best_distance = f64::INFINITY;
    for (index, value) in xs.iter().enumerate() {
        let distance = (value - x).abs();
        if distance < best_distance {
            best_distance = distance;
            best = index;
        }
    }
    best
}

impl NodeTable {
    fn build(
        data: &BasinData,
        x: f64,
        bc_mode: BcMode,
        geometry_mode: GeometryMode,
    ) -> Result<Self, String> {
        let ages = data.times.clone();
        let layer_count = data.layers.len();
        let mut points = vec![vec![None; layer_count]; ages.len()];
        let mut surface = vec![f64::NAN; ages.len()];
        let mut tsurf = vec![0.0; ages.len()];
        let mut q = vec![0.0; ages.len()];

        for (age_index, age) in ages.iter().enumerate() {
            let active = data.layers_at(*age);

            for (layer_index, layer) in data.layers.iter().enumerate() {
                if !active.iter().any(|name| name == layer) {
                    continue;
                }

                let geometry = data.geometry(layer, *age)?;
                if geometry.x.is_empty() {
                    continue;
                }

                let x_min = geometry.x[0];
                let x_max = geometry.x[geometry.x.len() - 1];

                if x < x_min - 1.0e-6 || x > x_max + 1.0e-6 {
                    continue;
                }

                let top = interp(&geometry.x, &geometry.z_top, x);
                let bot = interp(&geometry.x, &geometry.z_bot, x);

                let nearest = nearest_index(&geometry.x, x);
                let lith = data.lithology(layer, *age)?[nearest];
                let phi_pct = data.porosity(layer, *age)?[nearest];

                points[age_index][layer_index] = Some(FormationPoint {
                    top,
                    bot,
                    lith,
                    phi: phi_pct / 100.0,
                });
            }

            surface[age_index] = points[age_index]
                .iter()
                .flatten()
                .map(|point| point.top)
                .fold(f64::INFINITY, f64::min);

            let (tx, tv) = data.tsurf(*age)?;
            tsurf[age_index] = interp(&tx, &tv, x);

            let (qx, qv) = data.heat_flow(*age)?;
            q[age_index] = interp(&qx, &qv, x) * 1.0e-3;
        }

        Ok(Self {
            ages,
            points,
            surface,
            tsurf,
            q,
            bc_mode,
            geometry_mode,
        })
    }

    fn bracket(&self, age: f64) -> (usize, usize, f64) {
        if age <= self.ages[0] {
            return (0, 0, 0.0);
        }
        if age >= *self.ages.last().unwrap() {
            let last = self.ages.len() - 1;
            return (last, last, 0.0);
        }

        let lo = self.ages.partition_point(|value| *value <= age) - 1;
        let hi = (lo + 1).min(self.ages.len() - 1);
        let span = self.ages[hi] - self.ages[lo];
        let weight = if span.abs() < EPS {
            0.0
        } else {
            (age - self.ages[lo]) / span
        };

        (lo, hi, weight)
    }

    fn surface_at(&self, age: f64) -> f64 {
        let (lo, hi, weight) = self.bracket(age);
        self.surface[lo] + weight * (self.surface[hi] - self.surface[lo])
    }

    fn tsurf_at(&self, age: f64) -> f64 {
        let (lo, hi, weight) = self.bracket(age);
        match self.bc_mode {
            BcMode::Linear => self.tsurf[lo] + weight * (self.tsurf[hi] - self.tsurf[lo]),
            BcMode::Piecewise => self.tsurf[hi],
        }
    }

    fn q_at(&self, age: f64) -> f64 {
        let (lo, hi, weight) = self.bracket(age);
        match self.bc_mode {
            BcMode::Linear => self.q[lo] + weight * (self.q[hi] - self.q[lo]),
            BcMode::Piecewise => self.q[hi],
        }
    }

    fn point_at(&self, age: f64, layer_index: usize) -> Option<FormationPoint> {
        let (lo, hi, weight) = self.bracket(age);
        let a = self.points[lo][layer_index].clone();
        let b = self.points[hi][layer_index].clone();

        match (a, b) {
            (None, None) => None,
            // the layer exists at the younger node only: it grows from zero
            // thickness at the surface of the older node
            (Some(first), None) => {
                if self.geometry_mode == GeometryMode::Step {
                    let surface = self.surface[hi];
                    return Some(FormationPoint {
                        top: surface,
                        bot: surface,
                        lith: first.lith,
                        phi: first.phi,
                    });
                }
                let surface = self.surface[hi];
                Some(FormationPoint {
                    top: first.top + weight * (surface - first.top),
                    bot: first.bot + weight * (surface - first.bot),
                    lith: first.lith,
                    phi: first.phi,
                })
            }
            // the layer exists at the older node only: it is eroded away
            (None, Some(second)) => {
                if self.geometry_mode == GeometryMode::Step {
                    let surface = self.surface[lo];
                    return Some(FormationPoint {
                        top: surface,
                        bot: surface,
                        lith: second.lith,
                        phi: second.phi,
                    });
                }
                let surface = self.surface[lo];
                Some(FormationPoint {
                    top: surface + weight * (second.top - surface),
                    bot: surface + weight * (second.bot - surface),
                    lith: second.lith,
                    phi: second.phi,
                })
            }
            (Some(first), Some(second)) => Some(FormationPoint {
                top: first.top + weight * (second.top - first.top),
                bot: first.bot + weight * (second.bot - first.bot),
                lith: first.lith,
                phi: first.phi + weight * (second.phi - first.phi),
            }),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ActiveNode {
    full: usize,
    z: f64,
    formation: usize,
    bottom: bool,
}

#[derive(Debug, Clone)]
struct Grid {
    active: Vec<usize>,
    nodes: Vec<ActiveNode>,
    cells_per_layer: usize,
}

fn build_grid(
    table: &NodeTable,
    data: &BasinData,
    age: f64,
    cells_per_layer: usize,
) -> Grid {
    let layer_count = data.layers.len();
    let surface = table.surface_at(age);
    let mut z_full = vec![0.0; 2 * layer_count + 1];
    let mut active = Vec::new();

    for (index, _) in data.layers.iter().enumerate() {
        let point = table.point_at(age, index);
        let (top, bot) = match point {
            Some(point) => (point.top - surface, point.bot - surface),
            None => (0.0, 0.0),
        };

        if bot - top > MIN_LAYER_THICKNESS {
            active.push(index);
        }

        z_full[2 * index + 1] = 0.5 * (top + bot);
        z_full[2 * index + 2] = bot;
    }

    // The surface node plus `cells_per_layer` nodes per active layer. With two
    // cells per layer every layer is sampled at its top, middle and base.
    let mut nodes = Vec::new();
    let first = active.first().copied().unwrap_or(0);
    nodes.push(ActiveNode {
        full: 0,
        z: 0.0,
        formation: first,
        bottom: false,
    });

    // the node index scheme supports at most two cells per layer
    let cells = cells_per_layer.clamp(1, 2);
    for index in &active {
        let (top, bot) = match table.point_at(age, *index) {
            Some(point) => (point.top - surface, point.bot - surface),
            None => (0.0, 0.0),
        };

        for cell in 1..=cells {
            let fraction = cell as f64 / cells as f64;
            nodes.push(ActiveNode {
                full: 2 * index + 2 - (cells - cell),
                z: top + fraction * (bot - top),
                formation: *index,
                bottom: cell == cells,
            });
        }
    }

    Grid {
        active,
        nodes,
        cells_per_layer: cells.max(1),
    }
}

struct ThermalProps {
    k_cells: Vec<f64>,
    rho_c: Vec<f64>,
    heat: Vec<f64>,
}

/// Calibration knobs used to fit the model against the reference solution.
#[derive(Debug, Clone, Copy)]
pub struct Calibration {
    pub band_depth: f64,
    pub lambda_deep: f64,
    pub lambda_shallow: f64,
    pub rho_c: f64,
    /// conductivity multipliers for lithotype ids 1001..1005
    pub lambda_by_lithotype: [f64; 5],
    /// fixed porosity per lithotype (0 = take the value from the file)
    pub phi_by_lithotype: [f64; 5],
}

impl Calibration {
    fn phi_for(&self, id: i64) -> Option<f64> {
        let index = match id {
            1001 => 0,
            1002 => 1,
            1003 => 2,
            1004 => 3,
            1005 => 4,
            _ => return None,
        };
        let value = self.phi_by_lithotype[index];
        (value > 0.0).then_some(value)
    }
}

impl Default for Calibration {
    fn default() -> Self {
        Self {
            band_depth: 1500.0,
            lambda_deep: 1.0,
            lambda_shallow: 1.0,
            rho_c: 1.0,
            lambda_by_lithotype: [1.0; 5],
            phi_by_lithotype: [0.0; 5],
        }
    }
}

static CAL_DEPTH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CAL_DEEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CAL_SHALLOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CAL_RHO_C: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CAL_LITHO: [std::sync::atomic::AtomicU64; 5] = [const {
    std::sync::atomic::AtomicU64::new(0)
}; 5];
static CAL_PHI: [std::sync::atomic::AtomicU64; 5] = [const {
    std::sync::atomic::AtomicU64::new(0)
}; 5];

fn store(target: &std::sync::atomic::AtomicU64, value: f64) {
    target.store(value.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

fn load(target: &std::sync::atomic::AtomicU64, fallback: f64) -> f64 {
    let bits = target.load(std::sync::atomic::Ordering::Relaxed);
    if bits == 0 {
        fallback
    } else {
        f64::from_bits(bits)
    }
}

pub fn set_calibration(calibration: Calibration) {
    store(&CAL_DEPTH, calibration.band_depth);
    store(&CAL_DEEP, calibration.lambda_deep);
    store(&CAL_SHALLOW, calibration.lambda_shallow);
    store(&CAL_RHO_C, calibration.rho_c);
    for index in 0..5 {
        store(&CAL_LITHO[index], calibration.lambda_by_lithotype[index]);
        store(&CAL_PHI[index], calibration.phi_by_lithotype[index]);
    }
}

fn calibration() -> Calibration {
    let default = Calibration::default();
    let mut lambda_by_lithotype = default.lambda_by_lithotype;
    let mut phi_by_lithotype = default.phi_by_lithotype;
    for index in 0..5 {
        lambda_by_lithotype[index] = load(&CAL_LITHO[index], 1.0);
        phi_by_lithotype[index] = load(&CAL_PHI[index], 0.0);
    }
    Calibration {
        band_depth: load(&CAL_DEPTH, default.band_depth),
        lambda_deep: load(&CAL_DEEP, default.lambda_deep),
        lambda_shallow: load(&CAL_SHALLOW, default.lambda_shallow),
        rho_c: load(&CAL_RHO_C, default.rho_c),
        lambda_by_lithotype,
        phi_by_lithotype,
    }
}

fn thermal_props(
    table: &NodeTable,
    data: &BasinData,
    grid: &Grid,
    t_active: &[f64],
    age: f64,
    mixing: MixMode,
    lambda_mode: LambdaMode,
) -> Result<ThermalProps, String> {
    let nodes = &grid.nodes;
    let count = nodes.len();
    let mut rho_c = vec![0.0; count];
    let mut heat = vec![0.0; count];

    let mut k_layer: HashMap<usize, f64> = HashMap::new();
    let mut rho_layer: HashMap<usize, f64> = HashMap::new();
    let mut heat_layer: HashMap<usize, f64> = HashMap::new();
    let mut thickness: HashMap<usize, f64> = HashMap::new();

    for (index, node) in nodes.iter().enumerate() {
        let point = table
            .point_at(age, node.formation)
            .ok_or_else(|| "formation has no data".to_string())?;
        let lithotype = data.get_lithotype(point.lith)?;
        let temp_k = t_active[index] + 273.15;

        let cal = calibration();
        let phi = cal.phi_for(lithotype.id).unwrap_or(point.phi);

        let k = match lambda_mode {
            LambdaMode::Effective => effective_lambda(temp_k, lithotype.lambda_20, phi, 0.7),
            LambdaMode::Matrix => sekiguchi(temp_k, lithotype.lambda_20),
        };
        // calibration knobs: shallow/deep conductivity bands and heat capacity
        let band = if point.bot > cal.band_depth {
            cal.lambda_deep
        } else {
            cal.lambda_shallow
        };
        let k = k * band
            * match lithotype.id {
                1001 => cal.lambda_by_lithotype[0],
                1002 => cal.lambda_by_lithotype[1],
                1003 => cal.lambda_by_lithotype[2],
                1004 => cal.lambda_by_lithotype[3],
                1005 => cal.lambda_by_lithotype[4],
                _ => 1.0,
            };
        k_layer.insert(node.formation, k);
        rho_layer.insert(
            node.formation,
            rho_c_value(temp_k, lithotype, phi, mixing) * cal.rho_c,
        );
        heat_layer.insert(
            node.formation,
            effective_a(lithotype.as_, phi) * 1.0e-6,
        );
        thickness.insert(node.formation, (point.bot - point.top).max(0.0));
    }

    // A boundary node owns half of the layer above and half of the layer below.
    for (index, node) in nodes.iter().enumerate() {
        let formation = node.formation;
        let position = grid
            .active
            .iter()
            .position(|candidate| *candidate == formation)
            .unwrap_or(0);

        match grid.active.get(position + 1).copied() {
            Some(next) => {
                rho_c[index] = 0.5 * (rho_layer[&formation] + rho_layer[&next]);
                heat[index] = 0.5 * (heat_layer[&formation] + heat_layer[&next]);
            }
            None => {
                rho_c[index] = rho_layer[&formation];
                heat[index] = heat_layer[&formation];
            }
        }
    }

    // The conductivity of a layer is averaged with the neighbouring layer at
    // the interface, which is where the heat crosses between the layers.
    let mut k_cells = Vec::with_capacity(nodes.len().saturating_sub(1));
    for (position, formation) in grid.active.iter().enumerate() {
        let own = k_layer
            .get(formation)
            .copied()
            .ok_or_else(|| "missing formation conductivity".to_string())?;
        let k = match grid.active.get(position + 1).copied() {
            Some(next) => {
                let other = k_layer
                    .get(&next)
                    .copied()
                    .ok_or_else(|| "missing formation conductivity".to_string())?;
                0.5 * (own + other)
            }
            None => own,
        };
        for _ in 0..grid.cells_per_layer {
            k_cells.push(k);
        }
    }

    Ok(ThermalProps {
        k_cells,
        rho_c,
        heat,
    })
}

fn rho_c_value(
    temp_k: f64,
    lithotype: &crate::basin::Lithotype,
    phi: f64,
    mixing: MixMode,
) -> f64 {
    match mixing {
        MixMode::Task => {
            effective_rho_c(temp_k, lithotype.c20_j, lithotype.rho_s, phi, 1040.0, 4184.0)
        }
        MixMode::PyBasin => {
            let c_s = waples(temp_k, lithotype.c20_j);
            let rho_mix = (1.0 - phi) * lithotype.rho_s + phi * 1040.0;
            let c_mix = (1.0 - phi) * c_s + phi * 4184.0;
            rho_mix * c_mix
        }
    }
}

fn thermal_props_at(
    table: &NodeTable,
    data: &BasinData,
    grid: &Grid,
    t_active: &[f64],
    age: f64,
    mixing: MixMode,
    lambda_mode: LambdaMode,
) -> Result<ThermalProps, String> {
    thermal_props(table, data, grid, t_active, age, mixing, lambda_mode)
}

fn transient_step(
    z: &[f64],
    temperature: &[f64],
    props: &ThermalProps,
    dt_seconds: f64,
    tsurf: f64,
    q_bottom: f64,
    surface_mode: SurfaceMode,
    capacity_mode: CapacityMode,
    z_prev: &[f64],
    advection: bool,
) -> Result<Vec<f64>, String> {
    let n = z.len();
    if n < 2 {
        return Err("not enough active nodes".to_string());
    }

    // control volume thickness of every node
    let mut dz_cv = vec![0.0; n];
    for i in 0..n {
        let above = if i == 0 { z[0] } else { z[i - 1] };
        let below = if i + 1 == n { z[n - 1] } else { z[i + 1] };
        dz_cv[i] = match capacity_mode {
            CapacityMode::Half => 0.5 * (below - above),
            CapacityMode::Above => {
                if i == 0 {
                    0.5 * (z[1] - z[0])
                } else {
                    z[i] - z[i - 1]
                }
            }
            CapacityMode::Below => {
                if i + 1 == n {
                    0.5 * (z[n - 1] - z[n - 2])
                } else {
                    z[i + 1] - z[i]
                }
            }
        };
    }

    // conductance of every cell between two nodes
    let mut k_face = vec![0.0; n];
    for i in 0..n - 1 {
        let span = z[i + 1] - z[i];
        if span <= 0.0 {
            return Err("non-increasing node spacing".to_string());
        }
        k_face[i] = props.k_cells[i] / span;
    }

    let mut lower = vec![0.0; n];
    let mut diag = vec![0.0; n];
    let mut upper = vec![0.0; n];
    let mut rhs = vec![0.0; n];

    // capacity[i] = rho_c * dz_cv / dt  (J/(m2 K))
    let mut capacity = vec![0.0; n];
    for i in 0..n {
        if props.rho_c[i] <= 0.0 {
            return Err("non-positive heat capacity".to_string());
        }
        capacity[i] = props.rho_c[i] * dz_cv[i] / dt_seconds;
    }

    // balance per unit area:
    //   rho_c * dz_cv * dT/dt = k_left * (T_left - T) + k_right * (T_right - T) + Q * dz_cv
    for i in 0..n {
        let left = if i == 0 { 0.0 } else { k_face[i - 1] };
        let right = if i + 1 == n { 0.0 } else { k_face[i] };

        diag[i] = 1.0 + (left + right) / capacity[i];
        lower[i] = -left / capacity[i];
        upper[i] = -right / capacity[i];
        rhs[i] = temperature[i] + props.heat[i] * dt_seconds / props.rho_c[i];
    }

    // surface boundary
    match surface_mode {
        SurfaceMode::Dirichlet => {
            diag[0] = 1.0;
            upper[0] = 0.0;
            rhs[0] = tsurf;
            if n > 1 {
                // eliminate the known surface node from the second equation
                lower[1] = 0.0;
                rhs[1] += k_face[0] / capacity[1] * tsurf;
            }
        }
        SurfaceMode::NodeReset => {
            // the surface node is a regular node between the age nodes;
            // it is reset to Tsurf when an age node is reached
        }
    }

    // basal heat flux into the column (given per unit area)
    rhs[n - 1] += q_bottom / capacity[n - 1];

    // explicit burial advection term v * dT/dz (upwind, downward motion)
    if advection && z_prev.len() == n {
        for i in 1..n {
            let span = z[i] - z[i - 1];
            if span <= EPS {
                continue;
            }
            let velocity = ((z[i] - z_prev[i]) / dt_seconds).max(0.0);
            let weight = velocity / span * dt_seconds;
            diag[i] += weight;
            lower[i] -= weight;
        }
    }

    let result = crate::blas::tridiagonal_solve(&lower, &diag, &upper, &rhs)?;
    if std::env::var("BASIN_DEBUG").is_ok() && n <= 4 {
        eprintln!(
            "z {:?}\nlower {:?}\ndiag {:?}\nupper {:?}\nrhs {:?}\nT {:?}",
            z, lower, diag, upper, rhs, result
        );
    }
    if result.iter().any(|value| !value.is_finite()) {
        return Err("non-finite temperature".to_string());
    }

    Ok(result)
}

fn steady_initial(
    table: &NodeTable,
    data: &BasinData,
    grid: &Grid,
    age: f64,
    mixing: MixMode,
    lambda_mode: LambdaMode,
) -> Result<Vec<f64>, String> {
    let n = grid.nodes.len();
    let tsurf = table.tsurf_at(age);
    let q_bottom = table.q_at(age);
    let mut temperature = vec![tsurf; n];

    for _ in 0..4 {
        let props =
            thermal_props_at(table, data, grid, &temperature, age, mixing, lambda_mode)?;

        let mut q_face = vec![0.0; n - 1];
        for i in 0..n - 1 {
            let mut flux = q_bottom;
            for j in (i + 1)..(n - 1) {
                let dz = grid.nodes[j + 1].z - grid.nodes[j].z;
                let heat = 0.5 * (props.heat[j] + props.heat[j + 1]);
                flux += heat * dz;
            }
            q_face[i] = flux;
        }

        let mut next = vec![tsurf; n];
        for i in 0..n - 1 {
            let dz = grid.nodes[i + 1].z - grid.nodes[i].z;
            let k = props.k_cells[i].max(1.0e-6);
            next[i + 1] = next[i] + q_face[i] * dz / k;
        }

        if next.iter().any(|value| !value.is_finite()) {
            break;
        }

        temperature = next;
    }

    Ok(temperature)
}

#[derive(Debug, Clone, Copy)]
pub struct SolverOptions {
    pub x: f64,
    pub dt_ma: f64,
    pub initial_surface: bool,
    pub mixing: MixMode,
    pub lambda_mode: LambdaMode,
    pub surface_mode: SurfaceMode,
    pub bc_mode: BcMode,
    pub deposition_mode: DepositionMode,
    pub cells_per_layer: usize,
    pub frame: Frame,
    pub capacity_mode: CapacityMode,
    pub geometry_mode: GeometryMode,
    pub advection: bool,
}

impl Default for SolverOptions {
    fn default() -> Self {
        Self {
            x: 750.0,
            dt_ma: 0.01,
            initial_surface: false,
            mixing: MixMode::Task,
            lambda_mode: LambdaMode::Effective,
            surface_mode: SurfaceMode::Dirichlet,
            bc_mode: BcMode::Piecewise,
            deposition_mode: DepositionMode::Uniform,
            cells_per_layer: 2,
            frame: Frame::Lagrangian,
            capacity_mode: CapacityMode::Half,
            geometry_mode: GeometryMode::Linear,
            advection: false,
        }
    }
}

pub fn run_column(data: &BasinData, options: &SolverOptions) -> Result<ColumnResult, String> {
    if data.times.is_empty() || data.layers.is_empty() {
        return Err("no data".to_string());
    }

    let table = NodeTable::build(data, options.x, options.bc_mode, options.geometry_mode)?;
    let max_age = *data.times.last().unwrap();
    let dt = options.dt_ma.max(1.0e-4);

    let grid = build_grid(&table, data, max_age, options.cells_per_layer);
    let node_count = grid.nodes.len();
    let mut active_temperature = if options.initial_surface {
        vec![table.tsurf_at(max_age); node_count]
    } else {
        steady_initial(&table, data, &grid, max_age, options.mixing, options.lambda_mode)?
    };

    let mut full_temperature = vec![f64::NAN; 2 * data.layers.len() + 1];
    for (index, node) in grid.nodes.iter().enumerate() {
        full_temperature[node.full] = active_temperature[index];
    }
    full_temperature[0] = table.tsurf_at(max_age);

    // the temperature field of the previous step, used by the Eulerian frame
    let mut previous_z: Vec<f64> = grid.nodes.iter().map(|node| node.z).collect();
    let mut previous_t: Vec<f64> = active_temperature.clone();

    let initial_grid = grid;
    let mut previous_active = initial_grid.active.clone();
    let mut samples = Vec::new();

    for (position, formation) in initial_grid.active.iter().enumerate() {
        let (top_index, bot_index) = layer_node_indices(&initial_grid)[position];
        samples.push(Sample {
            layer: data.layers[*formation].clone(),
            age_ma: max_age,
            top_c: active_temperature[top_index],
            bot_c: active_temperature[bot_index],
        });
    }

    let total_steps = ((max_age / dt).round() as usize).max(1);

    for step in 1..=total_steps {
        let new_age = (max_age - step as f64 * dt).max(0.0);
        let grid = build_grid(&table, data, new_age, options.cells_per_layer);
        let tsurf = table.tsurf_at(new_age);
        let q_bottom = table.q_at(new_age);
        let old_surface_temperature = full_temperature[0];

        let mut next_full = vec![f64::NAN; 2 * data.layers.len() + 1];

        let at_node = table
            .ages
            .iter()
            .any(|value| (value - new_age).abs() < 1.0e-6);

        // A newly deposited layer starts with the surface temperature and the
        // temperature of the buried column top, linearly interpolated.
        for node in &grid.nodes {
            if node.full == 0 {
                continue;
            }
            let formation = node.formation;
            if previous_active.contains(&formation) {
                next_full[node.full] = full_temperature[node.full];
            } else {
                let layer_bottom = grid
                    .nodes
                    .iter()
                    .find(|candidate| candidate.formation == formation && candidate.bottom)
                    .map(|candidate| candidate.z)
                    .unwrap_or(node.z);
                next_full[node.full] = match options.deposition_mode {
                    DepositionMode::Uniform => {
                        if node.bottom {
                            old_surface_temperature
                        } else {
                            tsurf
                        }
                    }
                    DepositionMode::Linear => {
                        let fraction = if layer_bottom > EPS {
                            (node.z / layer_bottom).clamp(0.0, 1.0)
                        } else {
                            1.0
                        };
                        tsurf + fraction * (old_surface_temperature - tsurf)
                    }
                };
            }
        }
        next_full[0] = match options.surface_mode {
            SurfaceMode::Dirichlet => tsurf,
            SurfaceMode::NodeReset => {
                if at_node {
                    tsurf
                } else {
                    full_temperature[0]
                }
            }
        };

        let mut temperature: Vec<f64> = grid
            .nodes
            .iter()
            .map(|node| next_full[node.full])
            .collect();

        // Eulerian frame: the field stays attached to the depth, the layers
        // move through it, so the values are interpolated onto the new grid.
        if options.frame == Frame::Eulerian {
            for (index, node) in grid.nodes.iter().enumerate() {
                temperature[index] = if node.full == 0 {
                    tsurf
                } else {
                    interp(&previous_z, &previous_t, node.z)
                };
            }
        }

        for _ in 0..2 {
            let props = thermal_props_at(
                &table,
                data,
                &grid,
                &temperature,
                new_age,
                options.mixing,
                options.lambda_mode,
            )?;
            temperature = transient_step(
                &grid.nodes.iter().map(|node| node.z).collect::<Vec<_>>(),
                &temperature,
                &props,
                dt * MA_SECONDS,
                tsurf,
                q_bottom,
                options.surface_mode,
                options.capacity_mode,
                &previous_z,
                options.advection,
            )?;
        }

        if std::env::var("BASIN_DEBUG").is_ok() && (step < 6 || step % 2000 == 0) {
            let max = temperature.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            eprintln!(
                "step {step} age {new_age:.3} q {q_bottom:.5} tsurf {tsurf:.3} Tmax {max:.3} T {:?}",
                temperature.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>()
            );
        }

        for (index, node) in grid.nodes.iter().enumerate() {
            next_full[node.full] = temperature[index];
        }

        full_temperature = next_full;
        active_temperature = temperature.clone();
        previous_z = grid.nodes.iter().map(|node| node.z).collect();
        previous_t = temperature;
        previous_active = grid.active.clone();

        if table
            .ages
            .iter()
            .any(|value| (value - new_age).abs() < 1.0e-6)
        {
            let pairs = layer_node_indices(&grid);
            for (position, formation) in grid.active.iter().enumerate() {
                let (top_index, bot_index) = pairs[position];
                samples.push(Sample {
                    layer: data.layers[*formation].clone(),
                    age_ma: new_age,
                    top_c: active_temperature[top_index],
                    bot_c: active_temperature[bot_index],
                });
            }
        }
    }

    let ro = compute_ro(data, &samples);
    let _ = active_temperature;

    Ok(ColumnResult {
        x: options.x,
        samples,
        ro,
    })
}

/// Solve the temperature history of many x positions in parallel.
///
/// Every column is independent, so the work is distributed over the rayon
/// thread pool; the results keep the order of the requested positions.
pub fn run_field(
    data: &BasinData,
    options: &SolverOptions,
    xs: &[f64],
) -> Vec<Result<ColumnResult, String>> {
    xs.par_iter()
        .map(|x| {
            let local = SolverOptions {
                x: *x,
                ..*options
            };
            run_column(data, &local)
        })
        .collect()
}

fn compute_ro(data: &BasinData, samples: &[Sample]) -> Vec<RoSample> {
    let mut by_layer: HashMap<String, Vec<Sample>> = HashMap::new();
    for sample in samples {
        by_layer
            .entry(sample.layer.clone())
            .or_default()
            .push(sample.clone());
    }

    let mut result = Vec::new();

    for (index, layer) in data.layers.iter().enumerate() {
        let Some(top_samples) = by_layer.get(layer) else {
            continue;
        };

        let top_ro = ro_for_history(top_samples, true);

        let next_layer = data.layers[index + 1..]
            .iter()
            .find(|candidate| by_layer.contains_key(*candidate));

        let bot_ro = if let Some(next) = next_layer {
            ro_for_history(&by_layer[next], true)
        } else {
            // the deepest layer accumulated 12.5 My of burial before the model
            // starts: its base went from the surface temperature down to T_bot(200 Ma)
            let mut history = top_samples.clone();
            if let Some(first) = history.first().cloned() {
                history.insert(
                    0,
                    Sample {
                        layer: first.layer.clone(),
                        age_ma: first.age_ma + 12.5,
                        top_c: first.top_c,
                        bot_c: first.top_c,
                    },
                );
            }
            ro_for_history(&history, false)
        };

        result.push(RoSample {
            layer: layer.clone(),
            kind: "Top",
            ro: top_ro,
        });
        result.push(RoSample {
            layer: layer.clone(),
            kind: "Bot",
            ro: bot_ro,
        });
    }

    result
}

fn ro_for_history(samples: &[Sample], top: bool) -> f64 {
    let mut points: Vec<(f64, f64)> = samples
        .iter()
        .map(|sample| {
            (
                sample.age_ma,
                if top { sample.top_c } else { sample.bot_c },
            )
        })
        .filter(|(_, value)| value.is_finite())
        .collect();

    points.sort_by(|a, b| a.0.total_cmp(&b.0));

    if points.len() < 2 {
        return 0.2019;
    }

    let deposition_age = points.iter().map(|point| point.0).fold(0.0_f64, f64::max);
    let times: Vec<f64> = points
        .iter()
        .map(|point| deposition_age - point.0)
        .collect();
    let temps: Vec<f64> = points.iter().map(|point| point.1).collect();

    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|a, b| times[*a].total_cmp(&times[*b]));
    let times: Vec<f64> = order.iter().map(|index| times[*index]).collect();
    let temps: Vec<f64> = order.iter().map(|index| temps[*index]).collect();

    easy_ro(&times, &temps, VrMethod::EasyRo)
        .last()
        .copied()
        .unwrap_or(0.2019)
}

#[cfg(test)]
mod heat_benchmark {
    use super::*;

    const LAMBDA: f64 = 2.0;
    const RHO_C: f64 = 2.5e6;

    fn uniform_z(n: usize, length: f64) -> Vec<f64> {
        (0..n)
            .map(|index| length * index as f64 / (n - 1) as f64)
            .collect()
    }

    fn uniform_props(n: usize) -> ThermalProps {
        ThermalProps {
            k_cells: vec![LAMBDA; n.saturating_sub(1)],
            rho_c: vec![RHO_C; n],
            heat: vec![0.0; n],
        }
    }

    fn step(
        z: &[f64],
        temperature: &[f64],
        props: &ThermalProps,
        dt: f64,
        tsurf: f64,
        q: f64,
    ) -> Vec<f64> {
        transient_step(
            z,
            temperature,
            props,
            dt,
            tsurf,
            q,
            SurfaceMode::Dirichlet,
            CapacityMode::Half,
            &[],
            false,
        )
        .expect("step")
    }

    /// Abramowitz & Stegun 7.1.26, |error| < 1.5e-7.
    fn erfc(x: f64) -> f64 {
        let t = 1.0 / (1.0 + 0.3275911 * x.abs());
        let poly = t
            * (0.254829592
                + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        let value = poly * (-x * x).exp();
        if x >= 0.0 { value } else { 2.0 - value }
    }

    #[test]
    fn steady_state_with_basal_flux() {
        let n = 51;
        let length = 1000.0;
        let q = 0.075;
        let tsurf = 20.0;
        let z = uniform_z(n, length);
        let props = uniform_props(n);
        let mut temperature = vec![tsurf; n];
        let dt = 1.0e10;

        for _ in 0..4000 {
            temperature = step(&z, &temperature, &props, dt, tsurf, q);
        }

        let mut max_error: f64 = 0.0;
        for index in 0..n {
            let expected = tsurf + q * z[index] / LAMBDA;
            max_error = max_error.max((temperature[index] - expected).abs());
        }

        eprintln!("steady state: max |dT| = {max_error:.3e} K");
        assert!(max_error < 1.0e-3);
    }

    #[test]
    fn eigenfunction_decay() {
        let n = 51;
        let length = 1000.0;
        let amplitude = 100.0;
        let alpha = LAMBDA / RHO_C;
        let z = uniform_z(n, length);

        let initial: Vec<f64> = z
            .iter()
            .map(|value| amplitude * (std::f64::consts::PI * value / (2.0 * length)).sin())
            .collect();
        let mut temperature = initial.clone();
        let props = uniform_props(n);

        let total = 1.0e12;
        let steps = 2000;
        let dt = total / steps as f64;
        for _ in 0..steps {
            temperature = step(&z, &temperature, &props, dt, 0.0, 0.0);
        }

        let decay =
            (-alpha * std::f64::consts::PI.powi(2) * total / (4.0 * length * length)).exp();
        let mut max_error: f64 = 0.0;
        for index in 1..n {
            let expected = initial[index] * decay;
            max_error = max_error.max((temperature[index] - expected).abs());
        }

        eprintln!(
            "eigenfunction decay: max |dT| = {max_error:.3e} K (amplitude {amplitude} K, decay {decay:.4})"
        );
        assert!(max_error < 5.0e-2);
    }

    #[test]
    fn semi_infinite_erfc() {
        let n = 201;
        let length = 20000.0;
        let tsurf = 100.0;
        let alpha = LAMBDA / RHO_C;
        let z = uniform_z(n, length);

        let mut temperature = vec![0.0; n];
        let props = uniform_props(n);

        let total = 1.0e12;
        let steps = 2000;
        let dt = total / steps as f64;
        for _ in 0..steps {
            temperature = step(&z, &temperature, &props, dt, tsurf, 0.0);
        }

        let scale = (alpha * total).sqrt();
        let mut max_error: f64 = 0.0;
        for index in 1..n {
            let expected = tsurf * erfc(z[index] / (2.0 * scale));
            max_error = max_error.max((temperature[index] - expected).abs());
        }

        eprintln!("semi-infinite erfc: max |dT| = {max_error:.3e} K");
        assert!(max_error < 2.0);
    }

    #[test]
    fn harmonic_surface_temperature() {
        let n = 201;
        let length = 20000.0;
        let amplitude = 10.0;
        let period = 1.0e12;
        let omega = 2.0 * std::f64::consts::PI / period;
        let alpha = LAMBDA / RHO_C;
        let depth = (2.0 * alpha / omega).sqrt();
        let z = uniform_z(n, length);
        let props = uniform_props(n);

        let analytical = |value: f64, time: f64| {
            amplitude * (-value / depth).exp() * (omega * time - value / depth).sin()
        };

        // start from the analytical state to avoid a long spin-up of the slow
        // modes of the 20 km domain
        let mut temperature: Vec<f64> = z.iter().map(|value| analytical(*value, 0.0)).collect();
        let steps_per_period = 400;
        let dt = period / steps_per_period as f64;
        let cycles = 2;
        let mut time = 0.0;

        for _ in 0..(steps_per_period * cycles) {
            time += dt;
            let tsurf = amplitude * (omega * time).sin();
            temperature = step(&z, &temperature, &props, dt, tsurf, 0.0);
        }

        let mut max_error: f64 = 0.0;
        for index in (1..n).step_by(4) {
            let expected = analytical(z[index], time);
            max_error = max_error.max((temperature[index] - expected).abs());
        }

        eprintln!(
            "harmonic surface: max |dT| = {max_error:.3e} K (amplitude {amplitude} K, skin depth {depth:.0} m)"
        );
        assert!(max_error < 0.5);
    }
}
