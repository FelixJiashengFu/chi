// SPDX-License-Identifier: Apache-2.0
//
// Krivy & Gruber (1976) Niggli cell reduction with the epsilon tolerances of
// Grosse-Kunstleve, Sauter & Adams (2004).
//
// Mirrors `chi.data.reader_common.niggli_reduce_cell` step for step in stack-
// allocated f64 arithmetic with zero heap allocations.

#[inline(always)]
fn dot3(u: [f64; 3], v: [f64; 3]) -> f64 {
    u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
}

#[inline(always)]
fn det3(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

#[inline(always)]
fn np_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[inline(always)]
fn metric(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> (f64, f64, f64, f64, f64, f64) {
    (
        dot3(a, a),
        dot3(b, b),
        dot3(c, c),
        2.0 * dot3(b, c),
        2.0 * dot3(a, c),
        2.0 * dot3(a, b),
    )
}

#[inline(always)]
fn sgn_eps(x: f64, half_eps: f64) -> i8 {
    if x > half_eps {
        1
    } else if x < -half_eps {
        -1
    } else {
        0
    }
}

#[inline(always)]
fn neg3(v: [f64; 3]) -> [f64; 3] {
    [-v[0], -v[1], -v[2]]
}

#[inline(always)]
fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

/// Reduce a single 3x3 lattice basis (row vectors `a, b, c`) to right-handed
/// Niggli-reduced form.
pub fn niggli_reduce_cell_3x3(cell: [[f64; 3]; 3], eps_factor: f64, max_iter: usize) -> [[f64; 3]; 3] {
    let mut a = cell[0];
    let mut b = cell[1];
    let mut c = cell[2];
    let vol = det3(a, b, c).abs();
    let eps = eps_factor * vol.powf(1.0 / 3.0);
    let half_eps = 0.5 * eps;

    let mut converged = false;
    for _ in 0..max_iter {
        let (mut ma, mut mb, mut mc, mut xi, mut eta, mut zeta) = metric(a, b, c);

        // step 1: order a, b
        if mb + eps < ma || ((ma - mb).abs() <= eps && xi.abs() > eta.abs() + eps) {
            let old_a = a;
            a = neg3(b);
            b = neg3(old_a);
            c = neg3(c);
            continue;
        }

        // step 2: order b, c
        if mc + eps < mb || ((mb - mc).abs() <= eps && eta.abs() > zeta.abs() + eps) {
            let old_b = b;
            a = neg3(a);
            b = neg3(c);
            c = neg3(old_b);
            continue;
        }

        // steps 3/4: signs of xi, eta, zeta -> all positive (type I) or all non-positive (type II)
        let l = sgn_eps(xi, half_eps);
        let m = sgn_eps(eta, half_eps);
        let n = sgn_eps(zeta, half_eps);
        let (i, j, k): (i8, i8, i8) = if l * m * n == 1 {
            (l, m, n)
        } else {
            let mut ii: i8 = 1;
            let mut jj: i8 = 1;
            let mut kk: i8 = 1;
            let mut r: Option<usize> = None;
            if l != -1 || m != -1 || n != -1 {
                for (idx, s) in [l, m, n].into_iter().enumerate() {
                    if s == 1 {
                        match idx {
                            0 => ii = -1,
                            1 => jj = -1,
                            _ => kk = -1,
                        }
                    } else if s == 0 {
                        r = Some(idx);
                    }
                }
                if ii * jj * kk == -1 {
                    if let Some(rr) = r {
                        match rr {
                            0 => ii = -1,
                            1 => jj = -1,
                            _ => kk = -1,
                        }
                    }
                }
            }
            (ii, jj, kk)
        };
        if (i, j, k) != (1, 1, 1) {
            a = scale3(a, i as f64);
            b = scale3(b, j as f64);
            c = scale3(c, k as f64);
            let m2 = metric(a, b, c);
            ma = m2.0;
            mb = m2.1;
            mc = m2.2;
            xi = m2.3;
            eta = m2.4;
            zeta = m2.5;
            let _ = mc;
        }

        // step 5
        if xi.abs() > mb + eps
            || ((xi - mb).abs() <= eps && 2.0 * eta < zeta - eps)
            || ((xi + mb).abs() <= eps && zeta < -eps)
        {
            let s = np_sign(xi);
            c = [c[0] - s * b[0], c[1] - s * b[1], c[2] - s * b[2]];
            continue;
        }

        // step 6
        if eta.abs() > ma + eps
            || ((eta - ma).abs() <= eps && 2.0 * xi < zeta - eps)
            || ((eta + ma).abs() <= eps && zeta < -eps)
        {
            let s = np_sign(eta);
            c = [c[0] - s * a[0], c[1] - s * a[1], c[2] - s * a[2]];
            continue;
        }

        // step 7
        if zeta.abs() > ma + eps
            || ((zeta - ma).abs() <= eps && 2.0 * xi < eta - eps)
            || ((zeta + ma).abs() <= eps && eta < -eps)
        {
            let s = np_sign(zeta);
            b = [b[0] - s * a[0], b[1] - s * a[1], b[2] - s * a[2]];
            continue;
        }

        // step 8
        let s = xi + eta + zeta + ma + mb;
        if s < -eps || (s.abs() <= eps && 2.0 * (ma + eta) + zeta > eps) {
            c = [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]];
            continue;
        }

        converged = true;
        break;
    }

    if !converged {
        return cell;
    }

    if det3(a, b, c) < 0.0 {
        [neg3(a), neg3(b), neg3(c)]
    } else {
        [a, b, c]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_cell_is_preserved() {
        let cell = [[5.43, 0.0, 0.0], [0.0, 5.43, 0.0], [0.0, 0.0, 5.43]];
        let out = niggli_reduce_cell_3x3(cell, 1e-5, 10000);
        let v_in = det3(cell[0], cell[1], cell[2]).abs();
        let v_out = det3(out[0], out[1], out[2]);
        assert!((v_out - v_in).abs() < 1e-10);
        let (ma, mb, mc, xi, eta, zeta) = metric(out[0], out[1], out[2]);
        assert!((ma - 5.43 * 5.43).abs() < 1e-10);
        assert!((mb - 5.43 * 5.43).abs() < 1e-10);
        assert!((mc - 5.43 * 5.43).abs() < 1e-10);
        assert!(xi.abs() < 1e-10 && eta.abs() < 1e-10 && zeta.abs() < 1e-10);
    }

    #[test]
    fn sheared_cell_reduces_to_same_niggli_metric() {
        let base = [[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.5, 1.0, 6.0]];
        let sheared = [
            [base[0][0] + 2.0 * base[1][0], base[0][1] + 2.0 * base[1][1], base[0][2] + 2.0 * base[1][2]],
            [base[1][0] - base[2][0], base[1][1] - base[2][1], base[1][2] - base[2][2]],
            base[2],
        ];
        let r1 = niggli_reduce_cell_3x3(base, 1e-5, 10000);
        let r2 = niggli_reduce_cell_3x3(sheared, 1e-5, 10000);
        let m1 = metric(r1[0], r1[1], r1[2]);
        let m2 = metric(r2[0], r2[1], r2[2]);
        assert!((m1.0 - m2.0).abs() < 1e-9);
        assert!((m1.1 - m2.1).abs() < 1e-9);
        assert!((m1.2 - m2.2).abs() < 1e-9);
        assert!((m1.3 - m2.3).abs() < 1e-9);
        assert!((m1.4 - m2.4).abs() < 1e-9);
        assert!((m1.5 - m2.5).abs() < 1e-9);
        assert!(det3(r2[0], r2[1], r2[2]) > 0.0);
    }
}
