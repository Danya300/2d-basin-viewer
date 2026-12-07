use serde::Serialize;

const MYR: f64 = 1.0e6 * 365.25 * 24.0 * 3600.0;
const R_CAL: f64 = 1.987;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum VrMethod {
    EasyRo,
    BasinRo,
}

#[derive(Debug, Clone, Serialize)]
pub struct RoPoint {
    pub age_ma: f64,
    pub ro: f64,
}

fn weights(method: VrMethod) -> [f64; 20] {
    match method {
        VrMethod::EasyRo => [
            0.03, 0.03, 0.04, 0.04, 0.05, 0.05, 0.06, 0.04, 0.04, 0.07, 0.06, 0.06, 0.06,
            0.05, 0.05, 0.04, 0.03, 0.02, 0.02, 0.01,
        ],
        VrMethod::BasinRo => [
            0.0185, 0.0143, 0.0569, 0.0478, 0.0497, 0.0344, 0.0344, 0.0322, 0.0282, 0.0062,
            0.1155, 0.1041, 0.1023, 0.0760, 0.0593, 0.0512, 0.0477, 0.0086, 0.0246, 0.0096,
        ],
    }
}

fn activation_energies() -> [f64; 20] {
    std::array::from_fn(|index| 34.0 + 2.0 * index as f64)
}

/// Sweeney & Burnham (1990) EASY%Ro using the original heating-rate
/// formulation (as implemented in PyBasin).
///
/// `times_my` are times in Myr since deposition, increasing and starting at 0.
/// `temps_c` are temperatures in degrees Celsius at the same times.
pub fn easy_ro(times_my: &[f64], temps_c: &[f64], method: VrMethod) -> Vec<f64> {
    let timesteps = times_my.len().min(temps_c.len());

    if timesteps == 0 {
        return Vec::new();
    }

    let weights = weights(method);
    let energies = activation_energies();
    let pre_exp = match method {
        VrMethod::EasyRo => 1.0e13,
        VrMethod::BasinRo => 60.9856_f64.exp() / MYR,
    };

    let temps_k: Vec<f64> = temps_c[..timesteps]
        .iter()
        .map(|value| value + 273.15)
        .collect();

    // I[i][j]
    let mut i_values = vec![vec![0.0; timesteps]; 20];
    let mut e_div_rt = vec![vec![0.0; timesteps]; 20];

    for component in 0..20 {
        for step in 0..timesteps {
            let t = temps_k[step];
            let ert = energies[component] * 1000.0 / (R_CAL * t);
            e_div_rt[component][step] = ert;

            let rational = (ert * ert + 2.334733 * ert + 0.250621)
                / (ert * ert + 3.330657 * ert + 1.681534);

            i_values[component][step] =
                pre_exp * t * (-ert).exp() * (1.0 - rational);
        }
    }

    let mut heating_rates = vec![0.0; timesteps];
    for step in 1..timesteps {
        let dt = (times_my[step] - times_my[step - 1]) * MYR;
        let dtemp = temps_k[step] - temps_k[step - 1];
        heating_rates[step] = if dt != 0.0 { dtemp / dt } else { 0.0 };
    }
    for rate in heating_rates.iter_mut() {
        if *rate == 0.0 {
            *rate = 1.0e-30;
        }
    }

    let mut delta_i = vec![vec![0.0; timesteps]; 20];

    for component in 0..20 {
        for step in 1..timesteps {
            delta_i[component][step] = delta_i[component][step - 1]
                + (i_values[component][step] - i_values[component][step - 1])
                    / heating_rates[step];
        }
    }

    let mut result = vec![0.0; timesteps];

    for step in 0..timesteps {
        let mut sum_reacted = 0.0;

        for component in 0..20 {
            let value = delta_i[component][step];
            let reacted = if value > 220.0 {
                weights[component]
            } else if value < 1.0e-20 {
                0.0
            } else {
                weights[component] * (1.0 - (-value).exp())
            };
            sum_reacted += reacted;
        }

        result[step] = match method {
            VrMethod::EasyRo => (-1.6 + 3.7 * sum_reacted).exp(),
            VrMethod::BasinRo => 0.2104 * (3.7 * sum_reacted).exp(),
        };
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_material_starts_at_easy_ro_baseline() {
        let ro = easy_ro(&[0.0, 1.0], &[20.0, 20.0], VrMethod::EasyRo);
        assert!((ro[0] - 0.2019).abs() < 1.0e-3);
    }

    #[test]
    fn heating_increases_ro() {
        let ro = easy_ro(&[0.0, 10.0, 20.0], &[20.0, 80.0, 120.0], VrMethod::EasyRo);
        assert!(ro[2] > ro[1]);
        assert!(ro[1] > ro[0]);
    }
}
