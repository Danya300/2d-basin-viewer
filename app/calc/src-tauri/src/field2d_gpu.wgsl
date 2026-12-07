struct Uniforms {
    nx: u32,
    nz: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read> t_old: array<f32>;
@group(0) @binding(1) var<storage, read_write> t_new: array<f32>;
@group(0) @binding(2) var<storage, read> t_prev: array<f32>;
@group(0) @binding(3) var<storage, read> node: array<f32>;
@group(0) @binding(4) var<storage, read> column: array<f32>;
@group(0) @binding(5) var<uniform> u: Uniforms;

const MAX_NZ: u32 = 32u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u.nx) {
        return;
    }

    let ktop = u32(column[i * 3u]);
    let tsurf = column[i * 3u + 1u];
    let q = column[i * 3u + 2u];

    var cp: array<f32, 32>;
    var dp: array<f32, 32>;

    for (var k: u32 = 0u; k < u.nz; k = k + 1u) {
        let row = k * u.nx + i;

        var lower: f32 = 0.0;
        var diag: f32 = 1.0;
        var upper: f32 = 0.0;
        var rhs: f32 = tsurf;

        if (k > ktop) {
            let p = row * 8u;
            let cond_up = node[p + 0u];
            let cond_dn = node[p + 1u];
            let cap = node[p + 2u];
            let source = node[p + 3u];
            let cl = node[p + 4u];
            let cr = node[p + 5u];
            let tie = node[p + 6u];

            if (tie > 0.5) {
                lower = -1.0;
                diag = 1.0;
                upper = 0.0;
                rhs = 0.0;
            } else {
                lower = -cond_up;
                upper = -cond_dn;

                var r = source + cap * t_prev[row];
                if (cl > 0.0 && i > 0u) {
                    r = r + cl * t_old[row - 1u];
                }
                if (cr > 0.0 && i + 1u < u.nx) {
                    r = r + cr * t_old[row + 1u];
                }
                if (k + 1u == u.nz) {
                    r = r + q;
                }

                diag = cond_up + cond_dn + cap + cl + cr;
                if (diag <= 1e-12) {
                    diag = 1.0;
                    r = t_prev[row];
                }
                rhs = r;
            }
        }

        if (k == 0u) {
            let m = diag;
            cp[0] = upper / m;
            dp[0] = rhs / m;
        } else {
            let m = diag - lower * cp[k - 1u];
            cp[k] = upper / m;
            dp[k] = (rhs - lower * dp[k - 1u]) / m;
        }
    }

    var sol: array<f32, 32>;
    sol[u.nz - 1u] = dp[u.nz - 1u];
    for (var kk: u32 = u.nz - 1u; kk > 0u; kk = kk - 1u) {
        let k = kk - 1u;
        sol[k] = dp[k] - cp[k] * sol[k + 1u];
    }

    for (var k2: u32 = 0u; k2 < u.nz; k2 = k2 + 1u) {
        t_new[k2 * u.nx + i] = sol[k2];
    }
}
