struct StepUniforms {
    nx: u32,
    nz: u32,
    n_layers: u32,
    n_candidates: u32,
    max_iter: u32,
    has_dt: u32,
    dt_seconds: f32,
    tol: f32,
    relaxation: f32,
    eq_conductance: f32,
    _pad0: u32,
    _pad1: u32,
};

struct CandidateTheta {
    lambda_mult: array<f32, 5>,
    rho_c_mult: f32,
    q_basal_mult: f32,
    ro_a_scale: f32,
};

struct Lithotype {
    lambda_20: f32,
    c20_j: f32,
    rho_s: f32,
    as_heat: f32,
};

@group(0) @binding(0) var<uniform> u: StepUniforms;
@group(0) @binding(1) var<storage, read> candidates: array<CandidateTheta>;
@group(0) @binding(2) var<storage, read> lithotypes: array<Lithotype>;

// packed_mesh:
// [0..nx] dx_left, [nx..2nx] dx_right, [2nx..3nx] dx_cell,
// [3nx..4nx] tsurf, [4nx..5nx] q_basal,
// [5nx..6nx] bitcast<f32>(ktop),
// [off_dz .. off_dz + cell_count] dz (layer-major),
// [off_phi ..] phi,
// [off_lith ..] bitcast<f32>(lith_idx),
// [off_z ..] z_node (column-major, i * nz + k)
@group(0) @binding(3) var<storage, read> mesh: array<f32>;
@group(0) @binding(4) var<storage, read> temp_prev: array<f32>;
@group(0) @binding(5) var<storage, read_write> temp_curr: array<f32>;

const MAX_NZ: u32 = 64u;
const EPS: f32 = 1e-6;

fn calc_props(
    lith_idx: u32,
    phi: f32,
    temp_c: f32,
    cand: CandidateTheta,
) -> vec3<f32> {
    let lt = lithotypes[lith_idx];
    let tk = max(temp_c + 273.15, 1.0);

    let lam_s = 1.84 + 358.0 * (1.0227 * lt.lambda_20 - 1.882) * (1.0 / tk - 0.00068);
    var lam = pow(max(lam_s, 0.05), 1.0 - phi) * pow(0.7, phi);
    if (lith_idx < 5u) {
        lam *= cand.lambda_mult[lith_idx];
    }

    let cs = lt.c20_j
        * (0.953 + 2.29e-3 * temp_c - 2.835e-6 * temp_c * temp_c
            + 1.191e-9 * temp_c * temp_c * temp_c);
    let rc = ((1.0 - phi) * lt.rho_s * cs + phi * 1040.0 * 4184.0) * cand.rho_c_mult;
    let a_gen = (1.0 - phi) * lt.as_heat * 1e-6;

    return vec3<f32>(lam, rc, a_gen);
}

var<workgroup> wg_max_diff: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn solve_step_main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let cand_id = wg_id.x;
    if (cand_id >= u.n_candidates) {
        return;
    }

    let cand = candidates[cand_id];
    let base_offset = cand_id * u.nx * u.nz;
    let cell_count = u.nx * u.n_layers;

    let off_dz = 6u * u.nx;
    let off_phi = off_dz + cell_count;
    let off_lith = off_phi + cell_count;
    let off_z = off_lith + cell_count;

    var sub: array<f32, MAX_NZ>;
    var diag: array<f32, MAX_NZ>;
    var sup: array<f32, MAX_NZ>;
    var rhs: array<f32, MAX_NZ>;
    var c_prime: array<f32, MAX_NZ>;
    var d_prime: array<f32, MAX_NZ>;
    var solved_col: array<f32, MAX_NZ>;

    let rounds = (u.nx + 127u) / 128u;

    for (var iter: u32 = 0u; iter < u.max_iter; iter++) {
        var local_diff: f32 = 0.0;

        // Uniform rounds: every thread executes exactly the same number of
        // storageBarrier calls.
        for (var round: u32 = 0u; round < rounds; round++) {
            let i = round * 128u + lid.x;

            if (i < u.nx) {
                let dx_l = mesh[i];
                let dx_r = mesh[u.nx + i];
                let width = mesh[2u * u.nx + i];
                let tsurf = mesh[3u * u.nx + i];
                let q_basal = mesh[4u * u.nx + i] * cand.q_basal_mult;
                let k_top = bitcast<u32>(mesh[5u * u.nx + i]);

                for (var k: u32 = 0u; k < u.nz; k++) {
                    sub[k] = 0.0;
                    diag[k] = 0.0;
                    sup[k] = 0.0;
                    rhs[k] = 0.0;
                }

                for (var k: u32 = 0u; k <= k_top; k++) {
                    diag[k] = 1.0;
                    rhs[k] = tsurf;
                }

                for (var k: u32 = k_top + 1u; k < u.nz; k++) {
                    let idx_up = (k - 1u) * u.nx + i;
                    let dz_up = mesh[off_dz + idx_up];

                    var h_up: f32 = 0.0;
                    var lam_up: f32 = 0.0;
                    var props_up = vec3<f32>(0.0, 0.0, 0.0);

                    if (dz_up <= EPS) {
                        let cond_eq = u.eq_conductance * width;
                        diag[k] += cond_eq;
                        sub[k] -= cond_eq;
                        if (k - 1u > k_top) {
                            diag[k - 1u] += cond_eq;
                            sup[k - 1u] -= cond_eq;
                        }
                    } else {
                        h_up = 0.5 * dz_up;
                        let t_avg = 0.5
                            * (temp_curr[base_offset + i * u.nz + k - 1u]
                                + temp_curr[base_offset + i * u.nz + k]);
                        props_up = calc_props(
                            bitcast<u32>(mesh[off_lith + idx_up]),
                            mesh[off_phi + idx_up],
                            t_avg,
                            cand,
                        );
                        lam_up = props_up.x;
                        let cond = width * lam_up / dz_up;
                        diag[k] += cond;
                        sub[k] -= cond;
                        rhs[k] += width * 0.5 * props_up.z * dz_up;
                        if (u.has_dt == 1u) {
                            let cap = width * 0.5 * props_up.y * dz_up / u.dt_seconds;
                            diag[k] += cap;
                            rhs[k] += cap * temp_prev[base_offset + i * u.nz + k];
                        }
                    }

                    var h_dn: f32 = 0.0;
                    var lam_dn: f32 = 0.0;
                    var props_dn = vec3<f32>(0.0, 0.0, 0.0);

                    if (k < u.n_layers) {
                        let idx_dn = k * u.nx + i;
                        let dz_dn = mesh[off_dz + idx_dn];
                        if (dz_dn > EPS) {
                            h_dn = 0.5 * dz_dn;
                            let t_avg = 0.5
                                * (temp_curr[base_offset + i * u.nz + k]
                                    + temp_curr[base_offset + i * u.nz + k + 1u]);
                            props_dn = calc_props(
                                bitcast<u32>(mesh[off_lith + idx_dn]),
                                mesh[off_phi + idx_dn],
                                t_avg,
                                cand,
                            );
                            lam_dn = props_dn.x;
                            let cond = width * lam_dn / dz_dn;
                            diag[k] += cond;
                            sup[k] -= cond;
                            rhs[k] += width * 0.5 * props_dn.z * dz_dn;
                            if (u.has_dt == 1u) {
                                let cap = width * 0.5 * props_dn.y * dz_dn / u.dt_seconds;
                                diag[k] += cap;
                                rhs[k] += cap * temp_prev[base_offset + i * u.nz + k];
                            }
                        }
                    } else {
                        rhs[k] += width * q_basal;
                    }

                    // Lateral coupling: harmonic mean of the current and
                    // neighbour column conductivities, same z-tolerance as CPU.
                    let h_i = h_up + h_dn;
                    if (h_i > 0.0) {
                        let lam_i = (h_up * lam_up + h_dn * lam_dn) / h_i;
                        let z_i = mesh[off_z + i * u.nz + k];

                        if (i > 0u && dx_l > 0.0) {
                            let j = i - 1u;
                            let k_top_j = bitcast<u32>(mesh[5u * u.nx + j]);
                            if (k > k_top_j) {
                                let idx_up_j = (k - 1u) * u.nx + j;
                                let dz_up_j = mesh[off_dz + idx_up_j];
                                var half_up_j: f32 = 0.0;
                                var lam_up_j: f32 = 0.0;
                                if (dz_up_j > EPS) {
                                    half_up_j = 0.5 * dz_up_j;
                                    let t_avg_j = 0.5
                                        * (temp_curr[base_offset + j * u.nz + k - 1u]
                                            + temp_curr[base_offset + j * u.nz + k]);
                                    lam_up_j = calc_props(
                                        bitcast<u32>(mesh[off_lith + idx_up_j]),
                                        mesh[off_phi + idx_up_j],
                                        t_avg_j,
                                        cand,
                                    ).x;
                                }

                                var half_dn_j: f32 = 0.0;
                                var lam_dn_j: f32 = 0.0;
                                if (k < u.n_layers) {
                                    let idx_dn_j = k * u.nx + j;
                                    let dz_dn_j = mesh[off_dz + idx_dn_j];
                                    if (dz_dn_j > EPS) {
                                        half_dn_j = 0.5 * dz_dn_j;
                                        let t_avg_j = 0.5
                                            * (temp_curr[base_offset + j * u.nz + k]
                                                + temp_curr[base_offset + j * u.nz + k + 1u]);
                                        lam_dn_j = calc_props(
                                            bitcast<u32>(mesh[off_lith + idx_dn_j]),
                                            mesh[off_phi + idx_dn_j],
                                            t_avg_j,
                                            cand,
                                        ).x;
                                    }
                                }

                                let h_j = half_up_j + half_dn_j;
                                let z_j = mesh[off_z + j * u.nz + k];
                                if (h_j > 0.0 && z_i == z_i && z_j == z_j
                                    && abs(z_i - z_j) <= 0.5 * min(h_i, h_j) + 1.0) {
                                    let lam_j = (half_up_j * lam_up_j + half_dn_j * lam_dn_j) / h_j;
                                    if (lam_j > 0.0) {
                                        let lam_h = 2.0 * lam_i * lam_j / (lam_i + lam_j);
                                        let cond = 0.5 * (h_i + h_j) * lam_h / dx_l;
                                        diag[k] += cond;
                                        rhs[k] += cond * temp_curr[base_offset + j * u.nz + k];
                                    }
                                }
                            }
                        }

                        if (i + 1u < u.nx && dx_r > 0.0) {
                            let j = i + 1u;
                            let k_top_j = bitcast<u32>(mesh[5u * u.nx + j]);
                            if (k > k_top_j) {
                                let idx_up_j = (k - 1u) * u.nx + j;
                                let dz_up_j = mesh[off_dz + idx_up_j];
                                var half_up_j: f32 = 0.0;
                                var lam_up_j: f32 = 0.0;
                                if (dz_up_j > EPS) {
                                    half_up_j = 0.5 * dz_up_j;
                                    let t_avg_j = 0.5
                                        * (temp_curr[base_offset + j * u.nz + k - 1u]
                                            + temp_curr[base_offset + j * u.nz + k]);
                                    lam_up_j = calc_props(
                                        bitcast<u32>(mesh[off_lith + idx_up_j]),
                                        mesh[off_phi + idx_up_j],
                                        t_avg_j,
                                        cand,
                                    ).x;
                                }

                                var half_dn_j: f32 = 0.0;
                                var lam_dn_j: f32 = 0.0;
                                if (k < u.n_layers) {
                                    let idx_dn_j = k * u.nx + j;
                                    let dz_dn_j = mesh[off_dz + idx_dn_j];
                                    if (dz_dn_j > EPS) {
                                        half_dn_j = 0.5 * dz_dn_j;
                                        let t_avg_j = 0.5
                                            * (temp_curr[base_offset + j * u.nz + k]
                                                + temp_curr[base_offset + j * u.nz + k + 1u]);
                                        lam_dn_j = calc_props(
                                            bitcast<u32>(mesh[off_lith + idx_dn_j]),
                                            mesh[off_phi + idx_dn_j],
                                            t_avg_j,
                                            cand,
                                        ).x;
                                    }
                                }

                                let h_j = half_up_j + half_dn_j;
                                let z_j = mesh[off_z + j * u.nz + k];
                                if (h_j > 0.0 && z_i == z_i && z_j == z_j
                                    && abs(z_i - z_j) <= 0.5 * min(h_i, h_j) + 1.0) {
                                    let lam_j = (half_up_j * lam_up_j + half_dn_j * lam_dn_j) / h_j;
                                    if (lam_j > 0.0) {
                                        let lam_h = 2.0 * lam_i * lam_j / (lam_i + lam_j);
                                        let cond = 0.5 * (h_i + h_j) * lam_h / dx_r;
                                        diag[k] += cond;
                                        rhs[k] += cond * temp_curr[base_offset + j * u.nz + k];
                                    }
                                }
                            }
                        }
                    }
                }

                // Thomas forward sweep
                c_prime[0] = sup[0] / diag[0];
                d_prime[0] = rhs[0] / diag[0];
                for (var k: u32 = 1u; k < u.nz; k++) {
                    let denom = diag[k] - sub[k] * c_prime[k - 1u];
                    if (k + 1u < u.nz) {
                        c_prime[k] = sup[k] / denom;
                    }
                    d_prime[k] = (rhs[k] - sub[k] * d_prime[k - 1u]) / denom;
                }

                // Thomas back substitution
                solved_col[u.nz - 1u] = d_prime[u.nz - 1u];
                for (var step_k: u32 = 1u; step_k < u.nz; step_k++) {
                    let k = u.nz - 1u - step_k;
                    solved_col[k] = d_prime[k] - c_prime[k] * solved_col[k + 1u];
                }
            }

            // All threads must reach these barriers the same number of times.
            storageBarrier();

            if (i < u.nx) {
                let k_top = bitcast<u32>(mesh[5u * u.nx + i]);
                let tsurf = mesh[3u * u.nx + i];
                for (var k: u32 = 0u; k < u.nz; k++) {
                    let old_val = temp_curr[base_offset + i * u.nz + k];
                    var new_val = tsurf;
                    if (k > k_top) {
                        new_val = u.relaxation * solved_col[k]
                            + (1.0 - u.relaxation) * old_val;
                    }
                    local_diff = max(local_diff, abs(new_val - old_val));
                    temp_curr[base_offset + i * u.nz + k] = new_val;
                }
            }

            storageBarrier();
        }

        wg_max_diff[lid.x] = local_diff;
        workgroupBarrier();

        for (var stride: u32 = 64u; stride > 0u; stride >>= 1u) {
            if (lid.x < stride) {
                wg_max_diff[lid.x] = max(wg_max_diff[lid.x], wg_max_diff[lid.x + stride]);
            }
            workgroupBarrier();
        }

        if (wg_max_diff[0] < u.tol) {
            break;
        }
    }
}
