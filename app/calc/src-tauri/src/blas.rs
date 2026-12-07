use std::ffi::c_int;

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const LAPACK_ROW_MAJOR: c_int = 101;

unsafe extern "C" {
    fn cblas_dgemm(
        layout: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *const f64,
        ldb: c_int,
        beta: f64,
        c: *mut f64,
        ldc: c_int,
    );

    fn LAPACKE_dgesv(
        matrix_layout: c_int,
        n: c_int,
        nrhs: c_int,
        a: *mut f64,
        lda: c_int,
        ipiv: *mut c_int,
        b: *mut f64,
        ldb: c_int,
    ) -> c_int;

    fn LAPACKE_dgtsv(
        matrix_layout: c_int,
        n: c_int,
        dl: *mut f64,
        d: *mut f64,
        du: *mut f64,
        du2: *mut f64,
        ipiv: *mut c_int,
        b: *mut f64,
    ) -> c_int;
}

pub fn dgemm(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
) -> Result<Vec<f64>, String> {
    if a.len() != m * k {
        return Err(format!("dgemm: A must have {} elements", m * k));
    }
    if b.len() != k * n {
        return Err(format!("dgemm: B must have {} elements", k * n));
    }

    let mut c = vec![0.0; m * n];

    unsafe {
        cblas_dgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            m as c_int,
            n as c_int,
            k as c_int,
            1.0,
            a.as_ptr(),
            k as c_int,
            b.as_ptr(),
            n as c_int,
            0.0,
            c.as_mut_ptr(),
            n as c_int,
        );
    }

    Ok(c)
}

pub fn dgesv(n: usize, a: &mut [f64], b: &mut [f64]) -> Result<(), i32> {
    if a.len() != n * n || b.len() != n {
        return Err(-1);
    }

    let mut ipiv = vec![0 as c_int; n];

    let nrhs = 1 as c_int;

    let status = unsafe {
        LAPACKE_dgesv(
            LAPACK_ROW_MAJOR,
            n as c_int,
            nrhs,
            a.as_mut_ptr(),
            n as c_int,
            ipiv.as_mut_ptr(),
            b.as_mut_ptr(),
            nrhs,
        )
    };

    if status == 0 {
        Ok(())
    } else {
        Err(status)
    }
}

/// Solves a tridiagonal system with partial pivoting (LAPACK dgtsv).
///
/// The plain Thomas algorithm loses all precision for matrices whose
/// constant mode is nearly singular, which happens when the diffusion terms
/// dominate the heat capacity terms by many orders of magnitude.
pub fn dgtsv(
    n: usize,
    lower: &[f64],
    diag: &[f64],
    upper: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if diag.len() != n || rhs.len() != n || lower.len() + 1 != n || upper.len() + 1 != n {
        return Err("dgtsv: bad matrix dimensions".to_string());
    }

    let mut dl = lower.to_vec();
    let mut d = diag.to_vec();
    let mut du = upper.to_vec();
    let mut du2 = vec![0.0; n.saturating_sub(2)];
    let mut ipiv = vec![0 as c_int; n];
    let mut b = rhs.to_vec();

    let status = unsafe {
        LAPACKE_dgtsv(
            LAPACK_ROW_MAJOR,
            n as c_int,
            dl.as_mut_ptr(),
            d.as_mut_ptr(),
            du.as_mut_ptr(),
            du2.as_mut_ptr(),
            ipiv.as_mut_ptr(),
            b.as_mut_ptr(),
        )
    };

    if status == 0 {
        Ok(b)
    } else {
        Err(format!("dgtsv failed with status {status}"))
    }
}

/// Solves a tridiagonal system.
///
/// The Thomas algorithm is used when the pivots are safe; otherwise the system
/// is solved through a dense LU with partial pivoting, which recovers the
/// accuracy for nearly singular constant modes.
pub fn tridiagonal_solve(
    lower: &[f64],
    diag: &[f64],
    upper: &[f64],
    rhs: &[f64],
) -> Result<Vec<f64>, String> {
    let n = diag.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if lower.len() != n || upper.len() != n || rhs.len() != n {
        return Err("tridiagonal_solve: bad matrix dimensions".to_string());
    }

    if let Some(result) = thomas(lower, diag, upper, rhs) {
        return Ok(result);
    }

    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = diag[i];
        if i > 0 {
            a[i * n + i - 1] = lower[i];
        }
        if i + 1 < n {
            a[i * n + i + 1] = upper[i];
        }
    }

    let mut b = rhs.to_vec();
    dgesv(n, &mut a, &mut b).map_err(|status| format!("dgesv failed with status {status}"))?;

    Ok(b)
}

/// Thomas algorithm; returns `None` when a pivot is too small to be safe.
fn thomas(lower: &[f64], diag: &[f64], upper: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    let n = diag.len();
    let scale = diag
        .iter()
        .chain(lower.iter())
        .chain(upper.iter())
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));

    let c = upper.to_vec();
    let mut d = rhs.to_vec();
    let mut b = diag.to_vec();

    for i in 1..n {
        if b[i - 1].abs() <= 1.0e-14 * scale {
            return None;
        }
        let factor = lower[i] / b[i - 1];
        b[i] -= factor * c[i - 1];
        d[i] -= factor * d[i - 1];
    }

    if b[n - 1].abs() <= 1.0e-14 * scale {
        return None;
    }

    let mut x = vec![0.0; n];
    x[n - 1] = d[n - 1] / b[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i];
    }

    if x.iter().any(|value| !value.is_finite()) {
        return None;
    }

    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dgemm_multiplies_matrices() {
        // [[1, 2], [3, 4]] * [[5, 6], [7, 8]] = [[19, 22], [43, 50]]
        let result = dgemm(2, 2, 2, &[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0])
            .expect("dgemm");
        assert_eq!(result, vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn dgesv_solves_system() {
        // 3x + 2y = 9, x + y = 3 -> x = 3, y = 0
        let mut a = vec![3.0, 2.0, 1.0, 1.0];
        let mut b = vec![9.0, 3.0];
        dgesv(2, &mut a, &mut b).expect("dgesv");
        assert!((b[0] - 3.0).abs() < 1e-12);
        assert!((b[1] - 0.0).abs() < 1e-12);
    }
}
