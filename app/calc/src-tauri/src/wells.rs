//! Well observation interpolation and RMSE for the inverse problem.
//!
//! The forward result is stored per layer and per X node; a well at (x, z)
//! is evaluated by interpolating layer boundaries/values in X and then
//! interpolating the resulting vertical profile in Z.

use serde::{Deserialize, Serialize};

use crate::field2d::{FieldResult, FieldSnapshot};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WellPointInput {
    pub well_name: String,
    pub x: f64,
    pub z: f64,
    pub t_obs: Option<f64>,
    pub ro_obs: Option<f64>,
    pub weight_t: f64,
    pub weight_ro: f64,
}

pub fn compute_well_rmse(result: &FieldResult, wells: &[WellPointInput]) -> (f64, f64) {
    let mut sum_t = 0.0;
    let mut weight_t = 0.0;
    let mut sum_ro = 0.0;
    let mut weight_ro = 0.0;

    for well in wells {
        // Well data in the task are given for the present day (0 Ma).
        let index = snapshot_index(result, 0.0);
        if result.temperature.is_empty() {
            continue;
        }
        let Some(temperature) = result.temperature.get(index) else {
            continue;
        };

        if let Some(observed) = well.t_obs {
            let calculated = extract_profile(temperature, well.x, &[well.z])[0];
            if calculated.is_finite() {
                let weight = if well.weight_t > 0.0 { well.weight_t } else { 1.0 };
                let error = calculated - observed;
                sum_t += weight * error * error;
                weight_t += weight;
            }
        }

        if let Some(observed) = well.ro_obs {
            let Some(ro) = result.ro.get(index) else {
                continue;
            };
            let calculated = extract_profile(ro, well.x, &[well.z])[0];
            if calculated.is_finite() {
                let weight = if well.weight_ro > 0.0 { well.weight_ro } else { 1.0 };
                let error = calculated - observed;
                sum_ro += weight * error * error;
                weight_ro += weight;
            }
        }
    }

    let rmse_t = if weight_t > 0.0 {
        (sum_t / weight_t).sqrt()
    } else {
        f64::NAN
    };
    let rmse_ro = if weight_ro > 0.0 {
        (sum_ro / weight_ro).sqrt()
    } else {
        f64::NAN
    };
    (rmse_t, rmse_ro)
}

fn snapshot_index(result: &FieldResult, target_time: f64) -> usize {
    result
        .times
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (*a - target_time)
                .abs()
                .total_cmp(&(*b - target_time).abs())
        })
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn extract_profile(snapshot: &FieldSnapshot, x: f64, z_points: &[f64]) -> Vec<f64> {
    let mut profile: Vec<(f64, f64)> = Vec::new();

    for layer in &snapshot.layers {
        let Some((left, right, weight)) = bracket(&layer.x, x) else {
            continue;
        };
        let z_top = lerp(layer.z_top[left], layer.z_top[right], weight);
        let z_bot = lerp(layer.z_bot[left], layer.z_bot[right], weight);
        let top = lerp(layer.top[left], layer.top[right], weight);
        let bot = lerp(layer.bot[left], layer.bot[right], weight);

        if !z_top.is_finite() || !z_bot.is_finite() || !top.is_finite() || !bot.is_finite() {
            continue;
        }
        if (z_bot - z_top).abs() < 1.0e-9 {
            profile.push((z_top, top));
        } else {
            profile.push((z_top, top));
            profile.push((z_bot, bot));
        }
    }

    if profile.is_empty() {
        return vec![f64::NAN; z_points.len()];
    }

    profile.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut zs: Vec<f64> = Vec::with_capacity(profile.len());
    let mut values: Vec<f64> = Vec::with_capacity(profile.len());
    for (z, value) in profile {
        if let Some(last) = zs.last() {
            if (z - *last).abs() < 1.0e-9 {
                if let Some(last_value) = values.last_mut() {
                    *last_value = value;
                }
                continue;
            }
        }
        zs.push(z);
        values.push(value);
    }

    z_points
        .iter()
        .map(|&z| interp(&zs, &values, z))
        .collect()
}

fn bracket(xs: &[f64], x: f64) -> Option<(usize, usize, f64)> {
    if xs.is_empty() {
        return None;
    }
    if xs.len() == 1 {
        if (x - xs[0]).abs() > 1.0e-9 {
            return None;
        }
        return Some((0, 0, 0.0));
    }
    if x < xs[0] - 1.0e-9 || x > xs[xs.len() - 1] + 1.0e-9 {
        return None;
    }
    if x <= xs[0] {
        return Some((0, 1, 0.0));
    }
    if x >= xs[xs.len() - 1] {
        return Some((xs.len() - 2, xs.len() - 1, 1.0));
    }

    let mut lo = 0usize;
    let mut hi = xs.len() - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if xs[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let span = xs[hi] - xs[lo];
    let weight = if span.abs() < 1.0e-12 {
        0.0
    } else {
        ((x - xs[lo]) / span).clamp(0.0, 1.0)
    };
    Some((lo, hi, weight))
}

fn lerp(a: f64, b: f64, weight: f64) -> f64 {
    a + (b - a) * weight
}

fn interp(zs: &[f64], values: &[f64], z: f64) -> f64 {
    if zs.is_empty() {
        return f64::NAN;
    }
    if z <= zs[0] {
        return values[0];
    }
    if z >= zs[zs.len() - 1] {
        return values[values.len() - 1];
    }

    let mut lo = 0usize;
    let mut hi = zs.len() - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if zs[mid] <= z {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let span = zs[hi] - zs[lo];
    if span.abs() < 1.0e-12 {
        values[lo]
    } else {
        lerp(values[lo], values[hi], (z - zs[lo]) / span)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field2d::{FieldSnapshot, LayerSnapshot};

    fn layer(
        name: &str,
        z_top: &[f64],
        z_bot: &[f64],
        top: &[f64],
        bot: &[f64],
    ) -> LayerSnapshot {
        LayerSnapshot {
            layer: name.to_string(),
            time_ma: 0.0,
            x: vec![0.0, 100.0],
            z_top: z_top.to_vec(),
            z_bot: z_bot.to_vec(),
            z_aver: z_top.iter().zip(z_bot).map(|(a, b)| 0.5 * (a + b)).collect(),
            top: top.to_vec(),
            bot: bot.to_vec(),
            aver: top.iter().zip(bot).map(|(a, b)| 0.5 * (a + b)).collect(),
        }
    }

    #[test]
    fn well_profile_is_bilinear() {
        let temperature = FieldSnapshot {
            time_ma: 0.0,
            layers: vec![
                layer(
                    "Layer_1",
                    &[0.0, 0.0],
                    &[1000.0, 1000.0],
                    &[10.0, 10.0],
                    &[30.0, 30.0],
                ),
                layer(
                    "Layer_2",
                    &[1000.0, 1000.0],
                    &[2000.0, 2000.0],
                    &[30.0, 30.0],
                    &[50.0, 50.0],
                ),
            ],
        };
        let ro = FieldSnapshot {
            time_ma: 0.0,
            layers: vec![
                layer(
                    "Layer_1",
                    &[0.0, 0.0],
                    &[1000.0, 1000.0],
                    &[0.2, 0.2],
                    &[0.4, 0.4],
                ),
                layer(
                    "Layer_2",
                    &[1000.0, 1000.0],
                    &[2000.0, 2000.0],
                    &[0.4, 0.4],
                    &[0.6, 0.6],
                ),
            ],
        };
        let result = FieldResult {
            times: vec![0.0],
            temperature: vec![temperature],
            ro: vec![ro],
        };

        let wells = vec![WellPointInput {
            well_name: "A".to_string(),
            x: 50.0,
            z: 1500.0,
            t_obs: Some(40.0),
            ro_obs: Some(0.5),
            weight_t: 1.0,
            weight_ro: 1.0,
        }];
        let (rmse_t, rmse_ro) = compute_well_rmse(&result, &wells);
        assert!(rmse_t < 1.0e-12, "temperature RMSE={rmse_t}");
        assert!(rmse_ro < 1.0e-12, "Ro RMSE={rmse_ro}");
    }
}
