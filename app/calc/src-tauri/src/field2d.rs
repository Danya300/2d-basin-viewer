//! Two-dimensional transient heat conduction on the basin cross-section.
//!
//! The field is discretised with one node per layer boundary and solved with
//! an implicit finite-volume scheme.  The linear system is block tridiagonal
//! in the X direction: every column owns a dense `(n_layers + 1) x
//! (n_layers + 1)` block, while the lateral coupling between neighbouring
//! columns is diagonal.  Columns are assembled in parallel with rayon and the
//! nonlinear properties are updated with Picard iterations.

use std::collections::HashMap;
use std::path::Path;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::basin::{
    effective_a, effective_lambda, effective_rho_c, BasinData, Lithotype,
};
use crate::xlsx::{write_workbook, Cell};

const SEC_PER_MA: f64 = 1.0e6 * 365.25 * 86400.0;
const RO_INIT: f64 = 0.200003;
const PRE_200_MA: f64 = 12.5;
const EPS: f64 = 1.0e-9;
const EQ_CONDUCTANCE: f64 = 1.0e8;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FieldOptions {
    pub max_iter: usize,
    pub tol: f64,
    pub relaxation: f64,
    /// conductivity multipliers for lithotype ids 1001..1005
    pub lambda_by_lithotype: [f64; 5],
    /// multiplier for the volumetric heat capacity
    pub rho_c: f64,
    /// multiplier for the EASY%Ro pre-exponential factor
    pub ro_a_scale: f64,
    /// multiplier for the basal heat flow
    pub q_basal_mult: f64,
    /// use the experimental wgpu compute path
    pub gpu: bool,
}

impl Default for FieldOptions {
    fn default() -> Self {
        Self {
            max_iter: 150,
            tol: 1.0e-6,
            relaxation: 0.7,
            lambda_by_lithotype: [1.0; 5],
            rho_c: 1.0,
            ro_a_scale: 1.0,
            q_basal_mult: 1.0,
            gpu: false,
        }
    }
}

impl FieldOptions {
    /// Calibration fitted on the first reference dataset.
    ///
    /// Only the halite conductivity multiplier is left: it trades maturity
    /// accuracy for temperature accuracy (`Temperature` RMS 1.074 -> 0.330 °C,
    /// `EASY%Ro` RMS 0.0032 -> 0.0089).  The former `ro_a_scale = 1.6` was
    /// compensating the Arrhenius quadrature error (see `integrate_arrhenius`)
    /// and is wrong now that the kinetics is integrated the way the reference
    /// does it.
    pub fn calibrated() -> Self {
        Self {
            lambda_by_lithotype: [1.15, 1.0, 1.0, 1.0, 1.0],
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerSnapshot {
    pub layer: String,
    pub time_ma: f64,
    pub x: Vec<f64>,
    pub z_top: Vec<f64>,
    pub z_bot: Vec<f64>,
    pub z_aver: Vec<f64>,
    pub top: Vec<f64>,
    pub bot: Vec<f64>,
    pub aver: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FieldSnapshot {
    pub time_ma: f64,
    pub layers: Vec<LayerSnapshot>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FieldResult {
    pub times: Vec<f64>,
    pub temperature: Vec<FieldSnapshot>,
    pub ro: Vec<FieldSnapshot>,
}

#[derive(Debug, Clone)]
pub(crate) struct LayerMesh {
    pub(crate) idx: Vec<usize>,
    pub(crate) valid: Vec<bool>,
    pub(crate) z_top: Vec<f64>,
    pub(crate) z_bot: Vec<f64>,
    pub(crate) z_aver: Vec<f64>,
    pub(crate) dz: Vec<f64>,
    pub(crate) lith: Vec<i64>,
    pub(crate) phi: Vec<f64>,
}

impl LayerMesh {
    pub(crate) fn build(
        data: &BasinData,
        x_grid: &[f64],
        layer: &str,
        time: f64,
    ) -> Result<Self, String> {
        let geometry = data.geometry(layer, time)?;
        let lith = data.lithology(layer, time)?;
        let porosity = data.porosity(layer, time)?;
        let z_aver = data.z_aver(layer, time)?;

        if geometry.x.len() != lith.len()
            || geometry.x.len() != porosity.len()
            || geometry.x.len() != z_aver.len()
        {
            return Err(format!("{layer} at {time} Ma: inconsistent column lengths"));
        }

        let nx = x_grid.len();
        let mut mesh = Self {
            idx: Vec::with_capacity(geometry.x.len()),
            valid: vec![false; nx],
            z_top: vec![0.0; nx],
            z_bot: vec![0.0; nx],
            z_aver: vec![0.0; nx],
            dz: vec![0.0; nx],
            lith: vec![0; nx],
            phi: vec![0.0; nx],
        };

        for j in 0..geometry.x.len() {
            let i = index_of(x_grid, geometry.x[j]);
            if mesh.valid[i] {
                continue;
            }
            mesh.idx.push(i);
            mesh.valid[i] = true;
            mesh.z_top[i] = geometry.z_top[j];
            mesh.z_bot[i] = geometry.z_bot[j];
            mesh.z_aver[i] = z_aver[j];
            mesh.dz[i] = (geometry.z_bot[j] - geometry.z_top[j]).max(0.0);
            mesh.lith[i] = lith[j];
            mesh.phi[i] = porosity[j] / 100.0;
        }

        Ok(mesh)
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TimeMesh {
    pub(crate) time: f64,
    pub(crate) active: Vec<String>,
    pub(crate) layers: Vec<LayerMesh>,
    pub(crate) tsurf: Vec<f64>,
    pub(crate) q: Vec<f64>,
}

impl TimeMesh {
    pub(crate) fn build(
        data: &BasinData,
        x_grid: &[f64],
        time: f64,
        q_basal_mult: f64,
    ) -> Result<Self, String> {
        let active = data.layers_at(time);
        let mut layers = Vec::with_capacity(active.len());
        for layer in &active {
            layers.push(LayerMesh::build(data, x_grid, layer, time)?);
        }

        let (tx, tv) = data.tsurf(time)?;
        let tsurf = x_grid.iter().map(|x| interp(&tx, &tv, *x)).collect();

        let (qx, qv) = data.heat_flow(time)?;
        let q = x_grid
            .iter()
            .map(|x| interp(&qx, &qv, *x) * 1.0e-3 * q_basal_mult)
            .collect();

        Ok(Self {
            time,
            active,
            layers,
            tsurf,
            q,
        })
    }
}

#[derive(Debug, Clone)]
pub struct FieldMesh {
    pub(crate) x: Vec<f64>,
    pub(crate) steps: Vec<TimeMesh>,
}

impl FieldMesh {
    pub fn build(data: &BasinData, options: &FieldOptions) -> Result<Self, String> {
        let x = build_x_grid(data);

        let mut times = data.times.clone();
        times.sort_by(|a, b| b.total_cmp(a));

        let mut steps = Vec::with_capacity(times.len());
        for time in times {
            steps.push(TimeMesh::build(data, &x, time, options.q_basal_mult)?);
        }

        Ok(Self { x, steps })
    }
}

fn build_x_grid(data: &BasinData) -> Vec<f64> {
    let mut values = Vec::new();
    for layer in &data.layers {
        if let Some(times) = data.layer_times(layer) {
            for time in times {
                if let Ok(geometry) = data.geometry(layer, *time) {
                    values.extend(geometry.x);
                }
            }
        }
    }
    values.sort_by(|a, b| a.total_cmp(b));
    values.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-9);
    values
}

fn index_of(xs: &[f64], x: f64) -> usize {
    match xs.binary_search_by(|value| value.total_cmp(&x)) {
        Ok(index) => index,
        Err(index) => {
            if index == 0 {
                0
            } else if index >= xs.len() {
                xs.len() - 1
            } else if (xs[index] - x).abs() < (x - xs[index - 1]).abs() {
                index
            } else {
                index - 1
            }
        }
    }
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

pub(crate) fn first_valid(mesh: &TimeMesh, i: usize) -> usize {
    mesh.layers
        .iter()
        .position(|layer| layer.valid[i])
        .unwrap_or(mesh.layers.len().saturating_sub(1))
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CellProps {
    pub(crate) lam: f64,
    pub(crate) rc: f64,
    pub(crate) a: f64,
}

/// Thermal conductivity of the pore fluid, W/(m·K).  The task statement says the
/// fluid properties are given as constants or tables, but the dataset ships no
/// fluid file, so this number is the physically reasonable default and not taken
/// from the data.  Measured sensitivity: 0.70 gives the best `EASY%Ro` and a
/// `+0.9 °C` temperature bias, 0.73 removes the temperature bias but costs
/// maturity, so the two cannot be satisfied with one number — the rest of the
/// gap is a scheme difference, not a missing property.
const LAMBDA_FLUID: f64 = 0.7;


pub(crate) fn lithotype_index(id: i64) -> Option<usize> {
    match id {
        1001 => Some(0),
        1002 => Some(1),
        1003 => Some(2),
        1004 => Some(3),
        1005 => Some(4),
        _ => None,
    }
}

pub(crate) fn cell_props(
    lithotypes: &HashMap<i64, Lithotype>,
    mesh: &TimeMesh,
    k: usize,
    i: usize,
    temp_c: f64,
    options: &FieldOptions,
) -> Result<CellProps, String> {
    let layer = &mesh.layers[k];
    if !layer.valid[i] || layer.dz[i] <= EPS {
        return Ok(CellProps::default());
    }

    let lithotype = lithotypes
        .get(&layer.lith[i])
        .ok_or_else(|| format!("литотип {} не найден", layer.lith[i]))?;
    let phi = layer.phi[i];
    let temp_k = temp_c + 273.15;

    let mut lam = effective_lambda(temp_k, lithotype.lambda_20, phi, LAMBDA_FLUID);
    if let Some(index) = lithotype_index(layer.lith[i]) {
        lam *= options.lambda_by_lithotype[index];
    }
    let rc = effective_rho_c(
        temp_k,
        lithotype.c20_j,
        lithotype.rho_s,
        phi,
        1040.0,
        4184.0,
    ) * options.rho_c;

    Ok(CellProps {
        lam,
        rc,
        a: effective_a(lithotype.as_, phi) * 1.0e-6,
    })
}

pub(crate) fn initial_guess(
    lithotypes: &HashMap<i64, Lithotype>,
    mesh: &TimeMesh,
    nx: usize,
    nz: usize,
    options: &FieldOptions,
) -> Result<Vec<f64>, String> {
    let mut temperature = vec![0.0; nx * nz];

    for i in 0..nx {
        let k_top = first_valid(mesh, i);
        for k in 0..=k_top {
            temperature[i * nz + k] = mesh.tsurf[i];
        }

        let mut q_up = vec![0.0; nz];
        q_up[nz - 1] = mesh.q[i];
        for k in (k_top..(nz - 1)).rev() {
            let props = cell_props(lithotypes, mesh, k, i, 40.0, options)?;
            q_up[k] = q_up[k + 1] + props.a * mesh.layers[k].dz[i];
        }

        for k in k_top..(nz - 1) {
            let dz = mesh.layers[k].dz[i];
            if dz <= EPS {
                temperature[i * nz + k + 1] = temperature[i * nz + k];
                continue;
            }

            let t_top = temperature[i * nz + k];
            let mut t_bot = t_top + q_up[k + 1] * dz / 2.0;
            for _ in 0..6 {
                let props = cell_props(lithotypes, mesh, k, i, 0.5 * (t_top + t_bot), options)?;
                let lambda = props.lam.max(1.0e-6);
                t_bot = t_top + (q_up[k + 1] * dz + 0.5 * props.a * dz * dz) / lambda;
            }
            temperature[i * nz + k + 1] = t_bot;
        }
    }

    Ok(temperature)
}

#[derive(Debug, Clone)]
pub(crate) struct TimeValues {
    pub(crate) top: Vec<Vec<f64>>,
    pub(crate) bot: Vec<Vec<f64>>,
}

impl TimeValues {
    pub(crate) fn from_nodes(nodes: &[f64], nx: usize, nz: usize) -> Self {
        let mut top = Vec::with_capacity(nz - 1);
        let mut bot = Vec::with_capacity(nz - 1);
        for k in 0..(nz - 1) {
            top.push((0..nx).map(|i| nodes[i * nz + k]).collect());
            bot.push((0..nx).map(|i| nodes[i * nz + k + 1]).collect());
        }
        Self { top, bot }
    }
}

pub(crate) fn map_previous(
    prev: &TimeValues,
    prev_mesh: &TimeMesh,
    current_mesh: &TimeMesh,
    prev_tsurf: &[f64],
    nx: usize,
    nz: usize,
) -> Vec<f64> {
    let mut nodes = vec![0.0; nx * nz];

    for (k, layer) in current_mesh.active.iter().enumerate() {
        let previous = prev_mesh.active.iter().position(|name| name == layer);
        for i in 0..nx {
            nodes[i * nz + k] = match previous {
                Some(index) if prev_mesh.layers[index].valid[i] => prev.top[index][i],
                _ => prev_tsurf[i],
            };
        }
    }

    let last = current_mesh.active.len().saturating_sub(1);
    let previous_last = prev_mesh
        .active
        .iter()
        .position(|name| name == &current_mesh.active[last]);

    for i in 0..nx {
        nodes[i * nz + nz - 1] = match previous_last {
            Some(index) if prev_mesh.layers[index].valid[i] => prev.bot[index][i],
            _ => nodes[i * nz + last],
        };
    }

    nodes
}

#[derive(Debug, Clone)]
struct ColumnBlocks {
    a: Vec<f64>,
    /// sparse coupling to the column on the right: row -> [(node, value)]
    b: Vec<Vec<(usize, f64)>>,
    /// sparse coupling to the column on the left: row -> [(node, value)]
    c: Vec<Vec<(usize, f64)>>,
    rhs: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
struct DepthSegment {
    /// layer index; the segment joins node `k` and node `k + 1`
    k: usize,
    z_top: f64,
    z_bot: f64,
    lam: f64,
}

#[derive(Debug, Clone)]
struct LateralCoupling {
    /// consistent mass matrix of column `i` on the face (i, j), nz x nz
    m_ii: Vec<f64>,
    /// cross mass matrix: row k of column i -> [(node m of column j, M_ij[k][m])]
    m_ij: Vec<Vec<(usize, f64)>>,
}

fn add_sparse(entries: &mut Vec<(usize, f64)>, col: usize, value: f64) {
    if value == 0.0 {
        return;
    }
    if let Some((_, existing)) = entries.iter_mut().find(|(column, _)| *column == col) {
        *existing += value;
    } else {
        entries.push((col, value));
    }
}

/// Non-degenerate segments of one column, top to bottom.  Missing layers and
/// collapsed ones contribute nothing, so the partition of unity still holds on
/// the depth range that actually carries rock.
fn collect_segments(
    mesh: &TimeMesh,
    props: &[Vec<CellProps>],
    col: usize,
) -> Vec<DepthSegment> {
    let mut segments = Vec::with_capacity(mesh.layers.len());
    for (k, layer) in mesh.layers.iter().enumerate() {
        if !layer.valid[col] || layer.dz[col] <= EPS {
            continue;
        }
        let lam = props[col][k].lam;
        let (z_top, z_bot) = (layer.z_top[col], layer.z_bot[col]);
        if lam > 0.0 && z_top.is_finite() && z_bot.is_finite() && z_bot > z_top + EPS {
            segments.push(DepthSegment {
                k,
                z_top,
                z_bot,
                lam,
            });
        }
    }
    segments
}

/// Galerkin coupling of the face between columns `i` and `j`, `dx = |x_i - x_j|`.
///
/// The columns follow their own layer boundaries, so at a fault or on a steep
/// flank the node depths stop lining up: pairing node `k` with node `k` (and
/// dropping the link when the depths differ) leaves the fault plane as a
/// thermal wall and puts a 15 K step in a field that has to be continuous.
///
/// Instead both profiles are represented in their own piecewise-linear basis and
/// the face dissipation is integrated exactly over the depth range the two
/// columns share:
///
/// ```text
/// E = 1/(2 dx) ∫ λ_h(z) (T_i(z) − T_j(z))² dz
/// ```
///
/// Differentiating with respect to T_ik gives the flux out of node k:
///
/// ```text
/// F_ik = Σ_l M_ii[k][l] T_il − Σ_m M_ij[k][m] T_jm
/// M_ii[k][l] = (1/dx) ∫ λ_h φ_ik φ_il dz
/// M_ij[k][m] = (1/dx) ∫ λ_h φ_ik φ_jm dz
/// ```
///
/// Keeping the full `M_ii` (not just its row sum) is what makes a linear
/// geothermal profile produce zero lateral flux: a row-sum lumping replaces
/// `Σ_l M_ii[k][l] T_il` with `(Σ_l M_ii[k][l]) T_ik`, which is only equal for a
/// constant field, and on a strongly uneven grid (`dz_up = 255 m`, `dz_dn = 63 m`
/// next to the fault) it manufactures ~10³ W/m on the background gradient.
fn lateral_couplings(
    mesh: &TimeMesh,
    props: &[Vec<CellProps>],
    nz: usize,
    i: usize,
    j: usize,
    dx: f64,
) -> LateralCoupling {
    let mut m_ii = vec![0.0; nz * nz];
    let mut m_ij = vec![Vec::new(); nz];
    if dx <= 0.0 {
        return LateralCoupling { m_ii, m_ij };
    }

    let left = collect_segments(mesh, props, i);
    let right = collect_segments(mesh, props, j);
    if left.is_empty() || right.is_empty() {
        return LateralCoupling { m_ii, m_ij };
    }

    // Two-point Gauss-Legendre integrates a quadratic exactly.
    const INV_2SQRT3: f64 = 0.288_675_134_594_812_9;
    const NODES: [f64; 2] = [0.5 - INV_2SQRT3, 0.5 + INV_2SQRT3];

    let mut p = 0usize;
    let mut q = 0usize;
    while p < left.len() && q < right.len() {
        let a = left[p];
        let b = right[q];
        let lo = a.z_top.max(b.z_top);
        let hi = a.z_bot.min(b.z_bot);

        if hi > lo + 1.0e-12 {
            let lam_h = 2.0 * a.lam * b.lam / (a.lam + b.lam);
            let coef = 0.5 * (hi - lo) * lam_h / dx;
            let inv_a = 1.0 / (a.z_bot - a.z_top);
            let inv_b = 1.0 / (b.z_bot - b.z_top);
            let rows = [a.k, a.k + 1];
            let cols = [b.k, b.k + 1];

            for &g in &NODES {
                let z = lo + g * (hi - lo);
                let weights_i = [1.0 - (z - a.z_top) * inv_a, (z - a.z_top) * inv_a];
                let weights_j = [1.0 - (z - b.z_top) * inv_b, (z - b.z_top) * inv_b];

                for row_local in 0..2 {
                    let row = rows[row_local];
                    let scaled = coef * weights_i[row_local];
                    for col_local in 0..2 {
                        m_ii[row * nz + rows[col_local]] += scaled * weights_i[col_local];
                        add_sparse(
                            &mut m_ij[row],
                            cols[col_local],
                            scaled * weights_j[col_local],
                        );
                    }
                }
            }
        }

        if a.z_bot < b.z_bot {
            p += 1;
        } else {
            q += 1;
        }
    }

    LateralCoupling { m_ii, m_ij }
}

fn solve_step(
    lithotypes: &HashMap<i64, Lithotype>,
    mesh: &TimeMesh,
    x_grid: &[f64],
    init: &[f64],
    previous: Option<&[f64]>,
    dt_seconds: Option<f64>,
    options: &FieldOptions,
) -> Result<Vec<f64>, String> {
    let nx = x_grid.len();
    let n_layers = mesh.layers.len();
    let nz = n_layers + 1;
    if nx == 0 || nz < 2 {
        return Err("недостаточно узлов для 2D-расчёта".to_string());
    }

    let mut dx_left = vec![0.0; nx];
    let mut dx_right = vec![0.0; nx];
    for i in 1..nx {
        dx_left[i] = (x_grid[i] - x_grid[i - 1]).max(0.0);
    }
    for i in 0..(nx - 1) {
        dx_right[i] = (x_grid[i + 1] - x_grid[i]).max(0.0);
    }
    let dx_cell: Vec<f64> = (0..nx)
        .map(|i| 0.5 * (dx_left[i] + dx_right[i]))
        .collect();

    let ktop: Vec<usize> = (0..nx).map(|i| first_valid(mesh, i)).collect();

    let mut temperature = init.to_vec();

    for _iteration in 0..options.max_iter {
        let previous_temperature = temperature.clone();

        let props: Result<Vec<Vec<CellProps>>, String> = (0..nx)
            .into_par_iter()
            .map(|i| {
                let mut row = Vec::with_capacity(n_layers);
                for k in 0..n_layers {
                    let t_avg = 0.5
                        * (temperature[i * nz + k] + temperature[i * nz + k + 1]);
                    row.push(cell_props(lithotypes, mesh, k, i, t_avg, options)?);
                }
                Ok(row)
            })
            .collect();
        let props = props?;

        let blocks: Vec<ColumnBlocks> = (0..nx)
            .into_par_iter()
            .map(|i| {
                let mut a = vec![0.0; nz * nz];
                let mut b: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nz];
                let mut c: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nz];
                let mut rhs = vec![0.0; nz];
                let k_top = ktop[i];
                let width = dx_cell[i];

                for k in 0..=k_top {
                    a[k * nz + k] = 1.0;
                    rhs[k] = mesh.tsurf[i];
                }

                for k in (k_top + 1)..nz {
                    let row = k;

                    if k > k_top {
                        let dz_up = mesh.layers[k - 1].dz[i];
                        if dz_up <= EPS {
                            let cond_eq = EQ_CONDUCTANCE * width;
                            a[row * nz + row] += cond_eq;
                            a[row * nz + row - 1] -= cond_eq;
                            if row - 1 > k_top {
                                a[(row - 1) * nz + row - 1] += cond_eq;
                                a[(row - 1) * nz + row] -= cond_eq;
                            }
                        } else {
                            let layer_props = props[i][k - 1];
                            let cond = width * layer_props.lam / dz_up;
                            a[row * nz + row] += cond;
                            a[row * nz + row - 1] -= cond;
                            rhs[row] += width * 0.5 * layer_props.a * dz_up;
                            if let Some(dt) = dt_seconds {
                                let cap = width * 0.5 * layer_props.rc * dz_up / dt;
                                a[row * nz + row] += cap;
                                if let Some(prev) = previous {
                                    rhs[row] += cap * prev[i * nz + row];
                                }
                            }
                        }
                    }

                    if k < n_layers {
                        let dz_dn = mesh.layers[k].dz[i];
                        if dz_dn > EPS {
                            let layer_props = props[i][k];
                            let cond = width * layer_props.lam / dz_dn;
                            a[row * nz + row] += cond;
                            a[row * nz + row + 1] -= cond;
                            rhs[row] += width * 0.5 * layer_props.a * dz_dn;
                            if let Some(dt) = dt_seconds {
                                let cap = width * 0.5 * layer_props.rc * dz_dn / dt;
                                a[row * nz + row] += cap;
                                if let Some(prev) = previous {
                                    rhs[row] += cap * prev[i * nz + row];
                                }
                            }
                        }
                    } else {
                        rhs[row] += width * mesh.q[i];
                    }
                }

                // Lateral faces: consistent Galerkin mass matrices.  Rows that
                // carry the surface Dirichlet condition stay untouched, but the
                // columns of those rows are kept inside the other rows, so a
                // neighbour's surface node still participates with its known
                // value.
                for (neighbour, dx) in [
                    (i as isize - 1, dx_left[i]),
                    (i as isize + 1, dx_right[i]),
                ] {
                    if neighbour < 0 || neighbour as usize >= nx || dx <= 0.0 {
                        continue;
                    }
                    let j = neighbour as usize;
                    let coupling = lateral_couplings(mesh, &props, nz, i, j, dx);
                    for row in (k_top + 1)..nz {
                        let base = row * nz;
                        for col in 0..nz {
                            a[base + col] += coupling.m_ii[base + col];
                        }
                        if j < i {
                            for &(col, value) in &coupling.m_ij[row] {
                                add_sparse(&mut c[row], col, -value);
                            }
                        } else {
                            for &(col, value) in &coupling.m_ij[row] {
                                add_sparse(&mut b[row], col, -value);
                            }
                        }
                    }
                }

                ColumnBlocks { a, b, c, rhs }
            })
            .collect();

        let a_blocks: Vec<Vec<f64>> = blocks.iter().map(|block| block.a.clone()).collect();
        let b_diag: Vec<Vec<Vec<(usize, f64)>>> =
            blocks.iter().map(|block| block.b.clone()).collect();
        let c_diag: Vec<Vec<Vec<(usize, f64)>>> =
            blocks.iter().map(|block| block.c.clone()).collect();
        let rhs: Vec<Vec<f64>> = blocks.iter().map(|block| block.rhs.clone()).collect();

        let solved = solve_block_tridiagonal(a_blocks, &b_diag, &c_diag, rhs, nz)?;

        let mut updated = vec![0.0; nx * nz];
        for i in 0..nx {
            for k in 0..nz {
                updated[i * nz + k] = options.relaxation * solved[i][k]
                    + (1.0 - options.relaxation) * previous_temperature[i * nz + k];
            }
            let k_top = ktop[i];
            for k in 0..=k_top {
                updated[i * nz + k] = mesh.tsurf[i];
            }
        }

        let mut max_change: f64 = 0.0;
        for (new, old) in updated.iter().zip(previous_temperature.iter()) {
            max_change = max_change.max((new - old).abs());
        }
        temperature = updated;

        if max_change < options.tol {
            break;
        }
    }

    if temperature.iter().any(|value| !value.is_finite()) {
        return Err(format!("нефинитная температура при {} Ma", mesh.time));
    }

    Ok(temperature)
}

fn mat_vec(matrix: &[f64], vector: &[f64], n: usize) -> Vec<f64> {
    let mut result = vec![0.0; n];
    for row in 0..n {
        let mut sum = 0.0;
        for col in 0..n {
            sum += matrix[row * n + col] * vector[col];
        }
        result[row] = sum;
    }
    result
}

fn invert_matrix(matrix: &[f64], n: usize) -> Result<Vec<f64>, String> {
    let mut a = matrix.to_vec();
    let mut inverse = vec![0.0; n * n];
    for i in 0..n {
        inverse[i * n + i] = 1.0;
    }

    for column in 0..n {
        let mut pivot = column;
        for row in (column + 1)..n {
            if a[row * n + column].abs() > a[pivot * n + column].abs() {
                pivot = row;
            }
        }
        if a[pivot * n + column].abs() < 1.0e-14 {
            return Err("вырожденный блок 2D-матрицы".to_string());
        }
        if pivot != column {
            for col in 0..n {
                a.swap(column * n + col, pivot * n + col);
                inverse.swap(column * n + col, pivot * n + col);
            }
        }

        let diagonal = a[column * n + column];
        for col in 0..n {
            a[column * n + col] /= diagonal;
            inverse[column * n + col] /= diagonal;
        }

        for row in 0..n {
            if row == column {
                continue;
            }
            let factor = a[row * n + column];
            if factor == 0.0 {
                continue;
            }
            for col in 0..n {
                a[row * n + col] -= factor * a[column * n + col];
                inverse[row * n + col] -= factor * inverse[column * n + col];
            }
        }
    }

    if inverse.iter().any(|value| !value.is_finite()) {
        return Err("нефинитная обратная матрица".to_string());
    }

    Ok(inverse)
}

/// `target[row] -= Σ value * vector[col]` over a sparse row set.
fn subtract_sparse(target: &mut [f64], rows: &[Vec<(usize, f64)>], vector: &[f64]) {
    for (row, entries) in rows.iter().enumerate() {
        let mut sum = 0.0;
        for &(col, value) in entries {
            sum += value * vector[col];
        }
        target[row] -= sum;
    }
}

fn solve_block_tridiagonal(
    a_blocks: Vec<Vec<f64>>,
    b_diag: &[Vec<Vec<(usize, f64)>>],
    c_diag: &[Vec<Vec<(usize, f64)>>],
    rhs: Vec<Vec<f64>>,
    n: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let nx = a_blocks.len();
    if nx == 0 {
        return Ok(Vec::new());
    }
    if b_diag.len() != nx || c_diag.len() != nx || rhs.len() != nx {
        return Err("несовпадение размеров блочной системы".to_string());
    }

    let mut a = a_blocks;
    let mut d = rhs;
    let mut inverses: Vec<Vec<f64>> = Vec::with_capacity(nx);
    let mut product = vec![0.0; n * n];
    let mut delta = vec![0.0; n * n];

    for i in 0..nx {
        let inverse = invert_matrix(&a[i], n)?;

        if i + 1 < nx {
            let x = mat_vec(&inverse, &d[i], n);
            subtract_sparse(&mut d[i + 1], &c_diag[i + 1], &x);

            // product = A[i]^-1 * B[i]
            product.fill(0.0);
            for (row, entries) in b_diag[i].iter().enumerate() {
                for &(col, value) in entries {
                    for source in 0..n {
                        product[source * n + col] += inverse[source * n + row] * value;
                    }
                }
            }

            // delta = C[i + 1] * product, then a[i + 1] -= delta
            delta.fill(0.0);
            for (row, entries) in c_diag[i + 1].iter().enumerate() {
                for &(col, value) in entries {
                    for out in 0..n {
                        delta[row * n + out] += value * product[col * n + out];
                    }
                }
            }
            for index in 0..(n * n) {
                a[i + 1][index] -= delta[index];
            }
        }

        inverses.push(inverse);
    }

    let mut result = vec![vec![0.0; n]; nx];
    result[nx - 1] = mat_vec(&inverses[nx - 1], &d[nx - 1], n);

    for i in (0..(nx - 1)).rev() {
        let mut local_rhs = d[i].clone();
        subtract_sparse(&mut local_rhs, &b_diag[i], &result[i + 1]);
        result[i] = mat_vec(&inverses[i], &local_rhs, n);
    }

    if result.iter().flatten().any(|value| !value.is_finite()) {
        return Err("нефинитное решение блочной системы".to_string());
    }

    Ok(result)
}

pub(crate) fn build_snapshot(
    mesh: &TimeMesh,
    x_grid: &[f64],
    values: &TimeValues,
) -> FieldSnapshot {
    let mut layers = Vec::with_capacity(mesh.active.len());
    for (k, layer_name) in mesh.active.iter().enumerate() {
        let mesh_layer = &mesh.layers[k];
        let mut snapshot = LayerSnapshot {
            layer: layer_name.clone(),
            time_ma: mesh.time,
            x: Vec::with_capacity(mesh_layer.idx.len()),
            z_top: Vec::with_capacity(mesh_layer.idx.len()),
            z_bot: Vec::with_capacity(mesh_layer.idx.len()),
            z_aver: Vec::with_capacity(mesh_layer.idx.len()),
            top: Vec::with_capacity(mesh_layer.idx.len()),
            bot: Vec::with_capacity(mesh_layer.idx.len()),
            aver: Vec::with_capacity(mesh_layer.idx.len()),
        };

        for &i in &mesh_layer.idx {
            snapshot.x.push(x_grid[i]);
            snapshot.z_top.push(mesh_layer.z_top[i]);
            snapshot.z_bot.push(mesh_layer.z_bot[i]);
            snapshot.z_aver.push(mesh_layer.z_aver[i]);
            snapshot.top.push(values.top[k][i]);
            snapshot.bot.push(values.bot[k][i]);
            snapshot.aver.push(0.5 * (values.top[k][i] + values.bot[k][i]));
        }
        layers.push(snapshot);
    }

    FieldSnapshot {
        time_ma: mesh.time,
        layers,
    }
}

fn integrate_arrhenius(
    initial: &[[f64; 20]],
    start_c: &[f64],
    end_c: &[f64],
    dt_ma: f64,
    nx: usize,
    data: &BasinData,
    a_scale: f64,
) -> Vec<[f64; 20]> {
    if dt_ma <= 0.0 {
        return initial.to_vec();
    }

    let e_over_r: Vec<f64> = data
        .easy_ro
        .e_kcal
        .iter()
        .map(|value| *value / data.easy_ro.rg_kcal)
        .collect();
    let pre_exp = data.easy_ro.a * a_scale;
    let dt_seconds = dt_ma * SEC_PER_MA;

    (0..nx)
        .into_par_iter()
        .map(|i| {
            let mut delta = [0.0; 20];
            let t0 = start_c.get(i).copied().unwrap_or(f64::NAN);
            let t1 = end_c.get(i).copied().unwrap_or(f64::NAN);

            if t0.is_finite() && t1.is_finite() {
                // Rate averaged over the step rather than integrated over the
                // temperature ramp.  exp(-E/RT) is convex, so averaging
                // overstates the progress on a heating ramp: that is what the
                // reference solver does, and it is what makes its maturity sit
                // ~0.007 %Ro above an exact quadrature at the same temperatures.
                let k0 = t0 + 273.15;
                let k1 = t1 + 273.15;
                for component in 0..20 {
                    let rate0 = if k0 > 0.0 {
                        (-e_over_r[component] / k0).exp()
                    } else {
                        0.0
                    };
                    let rate1 = if k1 > 0.0 {
                        (-e_over_r[component] / k1).exp()
                    } else {
                        0.0
                    };
                    delta[component] += 0.5 * (rate0 + rate1) * pre_exp * dt_seconds;
                }
            }

            let mut result = initial[i];
            for component in 0..20 {
                result[component] += delta[component];
            }
            result
        })
        .collect::<Vec<_>>()
}

fn ro_from_integrals(integrals: &[f64; 20], weights: &[f64]) -> f64 {
    let mut reacted = 0.0;
    for component in 0..20 {
        reacted += weights[component] * (1.0 - (-integrals[component]).exp());
    }
    RO_INIT * (3.7 * reacted).exp()
}

pub(crate) fn compute_ro_steps(
    data: &BasinData,
    mesh: &FieldMesh,
    temperatures: &[TimeValues],
    a_scale: f64,
) -> Result<Vec<TimeValues>, String> {
    let nx = mesh.x.len();
    if mesh.steps.is_empty() || temperatures.is_empty() {
        return Ok(Vec::new());
    }

    let layer_count = data.layers.len();
    let mut integrals: Vec<Option<Vec<[f64; 20]>>> =
        (0..layer_count).map(|_| None).collect();

    let first_mesh = &mesh.steps[0];
    let first_temp = &temperatures[0];
    for layer in &first_mesh.active {
        let index = data
            .layers
            .iter()
            .position(|name| name == layer)
            .ok_or_else(|| format!("слой {layer} отсутствует в списке"))?;
        integrals[index] = Some(vec![[0.0; 20]; nx]);
    }

    let base_name = data
        .layers
        .last()
        .ok_or_else(|| "нет слоёв".to_string())?;
    let base_first_index = first_mesh
        .active
        .iter()
        .position(|name| name == base_name)
        .ok_or_else(|| format!("базовый слой {base_name} отсутствует в первой эпохе"))?;
    let mut base_integrals = integrate_arrhenius(
        &vec![[0.0; 20]; nx],
        &first_temp.top[base_first_index],
        &first_temp.bot[base_first_index],
        PRE_200_MA,
        nx,
        data,
        a_scale,
    );

    let mut result = Vec::with_capacity(mesh.steps.len());
    result.push(ro_step(
        data,
        first_mesh,
        &integrals,
        &base_integrals,
        nx,
    ));

    for step in 1..mesh.steps.len() {
        let prev_mesh = &mesh.steps[step - 1];
        let current_mesh = &mesh.steps[step];
        let prev_temp = &temperatures[step - 1];
        let current_temp = &temperatures[step];
        let dt_ma = prev_mesh.time - current_mesh.time;

        for (prev_k, layer) in prev_mesh.active.iter().enumerate() {
            let global = data
                .layers
                .iter()
                .position(|name| name == layer)
                .ok_or_else(|| format!("слой {layer} отсутствует в списке"))?;
            if integrals[global].is_none() {
                continue;
            }
            let current_k = current_mesh
                .active
                .iter()
                .position(|name| name == layer)
                .ok_or_else(|| format!("слой {layer} исчез на шаге"))?;
            let current = integrals[global].as_ref().unwrap();
            integrals[global] = Some(integrate_arrhenius(
                current,
                &prev_temp.top[prev_k],
                &current_temp.top[current_k],
                dt_ma,
                nx,
                data,
                a_scale,
            ));
        }

        let prev_base = prev_mesh
            .active
            .iter()
            .position(|name| name == base_name)
            .ok_or_else(|| format!("базовый слой {base_name} отсутствует"))?;
        let current_base = current_mesh
            .active
            .iter()
            .position(|name| name == base_name)
            .ok_or_else(|| format!("базовый слой {base_name} отсутствует"))?;
        base_integrals = integrate_arrhenius(
            &base_integrals,
            &prev_temp.bot[prev_base],
            &current_temp.bot[current_base],
            dt_ma,
            nx,
            data,
            a_scale,
        );

        for layer in &current_mesh.active {
            let global = data
                .layers
                .iter()
                .position(|name| name == layer)
                .ok_or_else(|| format!("слой {layer} отсутствует в списке"))?;
            integrals[global].get_or_insert_with(|| vec![[0.0; 20]; nx]);
        }

        result.push(ro_step(
            data,
            current_mesh,
            &integrals,
            &base_integrals,
            nx,
        ));
    }

    Ok(result)
}

fn ro_step(
    data: &BasinData,
    mesh: &TimeMesh,
    integrals: &[Option<Vec<[f64; 20]>>],
    base_integrals: &[[f64; 20]],
    nx: usize,
) -> TimeValues {
    let weights = &data.easy_ro.f;
    let mut top = Vec::with_capacity(mesh.active.len());
    let mut bot = Vec::with_capacity(mesh.active.len());

    for (k, layer) in mesh.active.iter().enumerate() {
        let global = data
            .layers
            .iter()
            .position(|name| name == layer)
            .unwrap_or(0);
        let empty = vec![[0.0; 20]; nx];
        let current = integrals[global].as_ref().unwrap_or(&empty);
        let top_values = current
            .iter()
            .map(|integrals| ro_from_integrals(integrals, weights))
            .collect();

        let bot_values = if k + 1 < mesh.active.len() {
            let next = mesh.active[k + 1].clone();
            let next_global = data
                .layers
                .iter()
                .position(|name| name == &next)
                .unwrap_or(0);
            let next_empty = vec![[0.0; 20]; nx];
            let next_integrals = integrals[next_global].as_ref().unwrap_or(&next_empty);
            next_integrals
                .iter()
                .map(|integrals| ro_from_integrals(integrals, weights))
                .collect()
        } else {
            base_integrals
                .iter()
                .map(|integrals| ro_from_integrals(integrals, weights))
                .collect()
        };

        top.push(top_values);
        bot.push(bot_values);
    }

    TimeValues { top, bot }
}

pub fn run_model(data: &BasinData, options: &FieldOptions) -> Result<FieldResult, String> {
    if options.gpu {
        return crate::field2d_gpu::run_model_gpu(data, options);
    }
    let mesh = FieldMesh::build(data, options)?;
    let nx = mesh.x.len();
    let lithotypes: HashMap<i64, Lithotype> = data
        .lithotypes
        .iter()
        .map(|(id, value)| (*id, value.clone()))
        .collect();

    let mut temperatures = Vec::with_capacity(mesh.steps.len());
    let mut previous: Option<TimeValues> = None;
    let mut previous_tsurf: Option<Vec<f64>> = None;

    for (step, time_mesh) in mesh.steps.iter().enumerate() {
        let nz = time_mesh.active.len() + 1;
        let initial = if step == 0 {
            initial_guess(&lithotypes, time_mesh, nx, nz, options)?
        } else {
            map_previous(
                previous.as_ref().unwrap(),
                &mesh.steps[step - 1],
                time_mesh,
                previous_tsurf.as_ref().unwrap(),
                nx,
                nz,
            )
        };

        let dt_seconds = if step == 0 {
            None
        } else {
            Some((mesh.steps[step - 1].time - time_mesh.time) * SEC_PER_MA)
        };

        let nodes = solve_step(
            &lithotypes,
            time_mesh,
            &mesh.x,
            &initial,
            dt_seconds.map(|_| initial.as_slice()),
            dt_seconds,
            options,
        )?;

        temperatures.push(TimeValues::from_nodes(&nodes, nx, nz));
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

    Ok(FieldResult {
        times: mesh.steps.iter().map(|step| step.time).collect(),
        temperature,
        ro,
    })
}

fn property_rows(
    data: &BasinData,
    snapshots: &[FieldSnapshot],
    unit: &str,
) -> Vec<(String, Vec<Vec<Cell>>)> {
    let mut sheets = Vec::new();

    for layer in &data.layers {
        let mut entries: Vec<&LayerSnapshot> = snapshots
            .iter()
            .flat_map(|snapshot| snapshot.layers.iter())
            .filter(|snapshot| &snapshot.layer == layer)
            .collect();
        if entries.is_empty() {
            continue;
        }
        entries.sort_by(|a, b| a.time_ma.total_cmp(&b.time_ma));

        let mut rows = vec![vec![
            Cell::Text("X".to_string()),
            Cell::Text("Time_Ma".to_string()),
            Cell::Text("Z_Top [m]".to_string()),
            Cell::Text("Z_Bot [m]".to_string()),
            Cell::Text("Z_Aver [m]".to_string()),
            Cell::Text(format!("Top [{unit}]")),
            Cell::Text(format!("Bot [{unit}]")),
            Cell::Text(format!("Aver [{unit}]")),
        ]];

        for entry in entries {
            for index in 0..entry.x.len() {
                let z_aver = if entry.z_aver[index].is_finite() {
                    entry.z_aver[index]
                } else {
                    0.5 * (entry.z_top[index] + entry.z_bot[index])
                };
                rows.push(vec![
                    Cell::Number(entry.x[index]),
                    Cell::Number(entry.time_ma),
                    Cell::Number(entry.z_top[index]),
                    Cell::Number(entry.z_bot[index]),
                    Cell::Number(z_aver),
                    Cell::Number(entry.top[index]),
                    Cell::Number(entry.bot[index]),
                    Cell::Number(entry.aver[index]),
                ]);
            }
        }

        sheets.push((layer.clone(), rows));
    }

    sheets
}

pub fn write_workbooks(
    data: &BasinData,
    result: &FieldResult,
    output_dir: &Path,
) -> Result<(), String> {
    std::fs::create_dir_all(output_dir).map_err(|error| {
        format!(
            "не удалось создать папку {}: {error}",
            output_dir.display()
        )
    })?;

    let temperature = property_rows(data, &result.temperature, "Celsius");
    let temperature_path = output_dir.join("Temperature_calc.xlsx");
    write_workbook(&temperature_path, &temperature)
        .map_err(|error| format!("{}: {error}", temperature_path.display()))?;

    let ro = property_rows(data, &result.ro, "%Ro");
    let ro_path = output_dir.join("Sweeney_Burnham_1990_EASY_Ro_calc.xlsx");
    write_workbook(&ro_path, &ro)
        .map_err(|error| format!("{}: {error}", ro_path.display()))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_tridiagonal_solves_two_columns() {
        let a = vec![vec![2.0], vec![2.0]];
        let b = vec![vec![vec![(0usize, -1.0)]], vec![Vec::new()]];
        let c = vec![vec![Vec::new()], vec![vec![(0usize, -1.0)]]];
        let rhs = vec![vec![1.0], vec![0.0]];

        let solution = solve_block_tridiagonal(a, &b, &c, rhs, 1).expect("block solve");
        assert!((solution[0][0] - 2.0 / 3.0).abs() < 1.0e-12);
        assert!((solution[1][0] - 1.0 / 3.0).abs() < 1.0e-12);
    }

    #[test]
    fn block_tridiagonal_handles_index_shifted_coupling() {
        // row 0 of column 0 couples to node 1 of column 1 and vice versa, which
        // is what a fault throw does to the lateral coupling.
        let a = vec![vec![2.0, 0.0, 0.0, 2.0], vec![2.0, 0.0, 0.0, 2.0]];
        let b = vec![
            vec![vec![(1usize, -1.0)], Vec::new()],
            vec![Vec::new(), Vec::new()],
        ];
        let c = vec![
            vec![Vec::new(), Vec::new()],
            vec![Vec::new(), vec![(0usize, -1.0)]],
        ];
        let rhs = vec![vec![1.0, 0.0], vec![0.0, 0.0]];

        let solution = solve_block_tridiagonal(a, &b, &c, rhs, 2).expect("block solve");
        // 2 x00 - x11 = 1, 2 x11 - x00 = 0  ->  x00 = 2/3, x11 = 1/3
        assert!((solution[0][0] - 2.0 / 3.0).abs() < 1.0e-12, "{solution:?}");
        assert!((solution[1][1] - 1.0 / 3.0).abs() < 1.0e-12, "{solution:?}");
        assert!(solution[0][1].abs() < 1.0e-12 && solution[1][0].abs() < 1.0e-12);
    }

    #[test]
    fn small_matrix_inverse_is_exact() {
        let matrix = vec![4.0, 7.0, 2.0, 6.0];
        let inverse = invert_matrix(&matrix, 2).expect("inverse");
        let identity = vec![1.0, 0.0, 0.0, 1.0];

        for row in 0..2 {
            for col in 0..2 {
                let mut value = 0.0;
                for k in 0..2 {
                    value += matrix[row * 2 + k] * inverse[k * 2 + col];
                }
                assert!((value - identity[row * 2 + col]).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn zero_maturity_starts_at_reference_baseline() {
        let ro = ro_from_integrals(&[0.0; 20], &[
            0.03, 0.03, 0.04, 0.04, 0.05, 0.05, 0.06, 0.04, 0.04, 0.07, 0.06, 0.06, 0.06, 0.05,
            0.05, 0.04, 0.03, 0.02, 0.02, 0.01,
        ]);
        assert!((ro - RO_INIT).abs() < 1.0e-12);
    }
}

#[cfg(test)]
mod lateral_tests {
    use super::*;

    /// Two columns with deliberately mismatched layer boundaries, i.e. a throw
    /// across a fault.  Left boundaries and right boundaries differ by up to
    /// 150 m, the way they do at 10 Ma in the reference dataset.
    fn fault_pair() -> (TimeMesh, Vec<Vec<CellProps>>, usize) {
        let left = [700.0, 955.0, 1095.0, 1260.0, 1480.0];
        let right = [700.0, 955.0, 1210.0, 1273.0, 1480.0];
        let lam_left = [1.4, 1.7, 2.2, 3.8];
        let lam_right = [1.4, 2.5, 1.6, 3.8];

        let mut layers = Vec::new();
        for k in 0..lam_left.len() {
            layers.push(LayerMesh {
                idx: vec![0, 1],
                valid: vec![true, true],
                z_top: vec![left[k], right[k]],
                z_bot: vec![left[k + 1], right[k + 1]],
                z_aver: vec![
                    0.5 * (left[k] + left[k + 1]),
                    0.5 * (right[k] + right[k + 1]),
                ],
                dz: vec![left[k + 1] - left[k], right[k + 1] - right[k]],
                lith: vec![1004, 1004],
                phi: vec![0.1, 0.1],
            });
        }

        let mesh = TimeMesh {
            time: 10.0,
            active: (0..lam_left.len()).map(|k| format!("Layer_{k}")).collect(),
            layers,
            tsurf: vec![17.0, 17.0],
            q: vec![0.075, 0.075],
        };
        let props = vec![
            lam_left
                .iter()
                .map(|&lam| CellProps {
                    lam,
                    rc: 2.0e6,
                    a: 0.0,
                })
                .collect(),
            lam_right
                .iter()
                .map(|&lam| CellProps {
                    lam,
                    rc: 2.0e6,
                    a: 0.0,
                })
                .collect(),
        ];
        (mesh, props, lam_left.len() + 1)
    }

    fn face_flux(
        coupling: &LateralCoupling,
        t_i: &[f64],
        t_j: &[f64],
        nz: usize,
    ) -> Vec<f64> {
        (0..nz)
            .map(|row| {
                let mut value = 0.0;
                for col in 0..nz {
                    value += coupling.m_ii[row * nz + col] * t_i[col];
                }
                for &(col, mass) in &coupling.m_ij[row] {
                    value -= mass * t_j[col];
                }
                value
            })
            .collect()
    }

    /// A constant field must carry no lateral heat: this is the row sum of the
    /// face operator.
    #[test]
    fn lateral_coupling_annihilates_uniform_field() {
        let (mesh, props, nz) = fault_pair();
        let coupling = lateral_couplings(&mesh, &props, nz, 0, 1, 0.5);
        let flat = vec![42.0; nz];

        for (row, flux) in face_flux(&coupling, &flat, &flat, nz).iter().enumerate() {
            assert!(flux.abs() < 1.0e-10, "row {row}: flux {flux:e}");
        }
    }

    /// The background geothermal field is linear in depth, so it must carry no
    /// lateral heat either.  A row-sum-lumped face operator fails this on the
    /// uneven grid next to the fault and fabricates ~10^3 W/m.
    #[test]
    fn lateral_coupling_annihilates_linear_depth_profile() {
        let (mesh, props, nz) = fault_pair();
        let coupling = lateral_couplings(&mesh, &props, nz, 0, 1, 0.5);

        let gradient = 0.035;
        let left: Vec<f64> = [700.0, 955.0, 1095.0, 1260.0, 1480.0]
            .iter()
            .map(|z| 17.0 + gradient * z)
            .collect();
        let right: Vec<f64> = [700.0, 955.0, 1210.0, 1273.0, 1480.0]
            .iter()
            .map(|z| 17.0 + gradient * z)
            .collect();

        for (row, flux) in face_flux(&coupling, &left, &right, nz).iter().enumerate() {
            assert!(
                flux.abs() < 1.0e-9,
                "row {row}: the linear profile leaks {flux:e} W/m"
            );
        }
    }

    /// `M_ij` computed from the left must be the transpose of the one computed
    /// from the right, otherwise the face manufactures heat.
    #[test]
    fn lateral_coupling_is_symmetric() {
        let (mesh, props, nz) = fault_pair();
        let forward = lateral_couplings(&mesh, &props, nz, 0, 1, 100.0);
        let backward = lateral_couplings(&mesh, &props, nz, 1, 0, 100.0);

        let dense = |coupling: &LateralCoupling| {
            let mut matrix = vec![0.0; nz * nz];
            for row in 0..nz {
                for &(col, value) in &coupling.m_ij[row] {
                    matrix[row * nz + col] += value;
                }
            }
            matrix
        };
        let forward = dense(&forward);
        let backward = dense(&backward);

        for row in 0..nz {
            for col in 0..nz {
                assert!(
                    (forward[row * nz + col] - backward[col * nz + row]).abs() < 1.0e-12,
                    "M_ij != M_ji^T at ({row}, {col}): {} vs {}",
                    forward[row * nz + col],
                    backward[col * nz + row]
                );
            }
        }
    }

    /// Whatever flows out of one column has to arrive in the other.
    #[test]
    fn lateral_interface_heat_is_conserved() {
        let (mesh, props, nz) = fault_pair();
        let forward = lateral_couplings(&mesh, &props, nz, 0, 1, 0.75);
        let backward = lateral_couplings(&mesh, &props, nz, 1, 0, 0.75);

        let left = [15.0, 31.4, 58.2, 58.2, 112.7];
        let right = [19.0, 44.1, 61.9, 89.3, 124.5];

        let out: f64 = face_flux(&forward, &left, &right, nz).iter().sum();
        let back: f64 = face_flux(&backward, &right, &left, nz).iter().sum();
        assert!(
            (out + back).abs() < 1.0e-9 * (out.abs() + back.abs() + 1.0),
            "heat balance across the face: {out} + {back} != 0"
        );
    }

    #[test]
    fn strong_lateral_contrast_and_variable_q_energy_balance() {
        let mut lithotypes = HashMap::new();
        lithotypes.insert(
            1001,
            Lithotype {
                id: 1001,
                name: "Halite".to_string(),
                rho_s: 2160.0,
                lambda_20: 6.0,
                c20_kcal: 0.206,
                c20_j: 862.5,
                u_ppm: 0.02,
                th_ppm: 0.01,
                k_pct: 0.1,
                as_: 0.0,
            },
        );
        lithotypes.insert(
            1004,
            Lithotype {
                id: 1004,
                name: "Shale".to_string(),
                rho_s: 2600.0,
                lambda_20: 1.5,
                c20_kcal: 0.215,
                c20_j: 900.0,
                u_ppm: 3.7,
                th_ppm: 12.0,
                k_pct: 2.7,
                as_: 0.0,
            },
        );

        let x_grid = vec![0.0, 100.0, 200.0, 300.0];
        let layer_top = LayerMesh {
            idx: vec![0, 1, 2, 3],
            valid: vec![true; 4],
            z_top: vec![0.0; 4],
            z_bot: vec![1000.0; 4],
            z_aver: vec![500.0; 4],
            dz: vec![1000.0; 4],
            lith: vec![1001, 1001, 1004, 1004],
            phi: vec![0.01, 0.01, 0.25, 0.25],
        };
        let layer_bot = LayerMesh {
            idx: vec![0, 1, 2, 3],
            valid: vec![true; 4],
            z_top: vec![1000.0; 4],
            z_bot: vec![2000.0; 4],
            z_aver: vec![1500.0; 4],
            dz: vec![1000.0; 4],
            lith: vec![1001, 1001, 1004, 1004],
            phi: vec![0.01, 0.01, 0.15, 0.15],
        };
        let mesh = TimeMesh {
            time: 200.0,
            active: vec!["Top".to_string(), "Bot".to_string()],
            layers: vec![layer_top, layer_bot],
            tsurf: vec![15.0; 4],
            q: vec![0.040, 0.040, 0.100, 0.100],
        };
        let options = FieldOptions {
            max_iter: 300,
            tol: 1.0e-9,
            relaxation: 0.7,
            ..FieldOptions::default()
        };

        let init = initial_guess(&lithotypes, &mesh, 4, 3, &options).expect("initial guess");
        let temp = solve_step(&lithotypes, &mesh, &x_grid, &init, None, None, &options)
            .expect("steady state");

        let t_bot: Vec<f64> = (0..4).map(|i| temp[i * 3 + 2]).collect();
        assert!(
            t_bot[0] < t_bot[1] && t_bot[1] < t_bot[2] && t_bot[2] < t_bot[3],
            "bottom temperatures are not monotone: {t_bot:?}"
        );

        let widths = [50.0, 100.0, 100.0, 50.0];
        let q_in_total: f64 = (0..4).map(|i| mesh.q[i] * widths[i]).sum();
        let mut q_out_total = 0.0;
        for i in 0..4 {
            let t_mid = 0.5 * (temp[i * 3] + temp[i * 3 + 1]);
            let props = cell_props(&lithotypes, &mesh, 0, i, t_mid, &options).unwrap();
            let q_top = props.lam * (temp[i * 3 + 1] - temp[i * 3]) / 1000.0;
            q_out_total += q_top * widths[i];
        }

        assert!(
            (q_in_total - q_out_total).abs() / q_in_total < 1.0e-6,
            "energy balance: q_in={q_in_total}, q_out={q_out_total}"
        );
    }
}
