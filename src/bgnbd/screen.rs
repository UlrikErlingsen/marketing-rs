// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! The exact score and Hessian of the BG/NBD mean log likelihood in the log parameters, the covariance of a fit
//! formed from that Hessian, and the Newton screen and the wall test of [`crate::fit_screen`] on BG/NBD's search box
//! and wall margin. "The status of a fit" in the module documentation of [`crate::bgnbd`] gives the derivation.

use super::{History, SEARCH_BOX, WALL_MARGIN};
pub(crate) use crate::fit_screen::Screen;
use crate::{cholesky, fit_screen};

/// The score and the Hessian of the weighted mean log likelihood in `(ln r, ln alpha, ln a, ln b)`.
pub(crate) type Derivatives = fit_screen::Derivatives<4>;

/// The sums over the first `n` purchase and dropout opportunities that the derivatives of one history need, for one
/// `n`. With `s = a + b`, each is a sum over `j = 0, ..., n - 1`.
#[derive(Clone, Copy, Debug, Default)]
struct Sums {
    /// `r / (r + j)`.
    r1: f64,
    /// `r j / (r + j)^2`.
    r2: f64,
    /// `1 / (s + j)`.
    a1: f64,
    /// `(b + j) / (s + j)^2`.
    a2: f64,
    /// `1 / (s + j)^2`.
    ab: f64,
    /// `1 / ((b + j) (s + j))`.
    b1: f64,
    /// `(j (a + j) - b^2) / ((b + j)^2 (s + j)^2)`.
    b2: f64,
    /// `1 / (s + 1 + j)`.
    c1: f64,
    /// `(b + 1 + j) / (s + 1 + j)^2`.
    c2: f64,
    /// `1 / (s + 1 + j)^2`.
    cb: f64,
    /// `1 / ((b + j) (s + 1 + j))`.
    d1: f64,
    /// `(j (a + 1 + j) - b^2) / ((b + j)^2 (s + 1 + j)^2)`.
    d2: f64,
}

/// The sums of [`Sums`] for every `n` in `needed` (sorted, without repeats), each formed once by running `j` from 0
/// up to the largest `n`. The work is proportional to that largest `n`, the largest repeat count of a counted
/// history.
fn prefix_sums(needed: &[u32], r: f64, a: f64, b: f64) -> Vec<Sums> {
    let s = a + b;
    let mut out = Vec::with_capacity(needed.len());
    let mut acc = Sums::default();
    let mut next = needed.iter().peekable();
    let mut j: u32 = 0;
    loop {
        while next.peek().is_some_and(|&&n| n == j) {
            out.push(acc);
            next.next();
        }
        if next.peek().is_none() {
            return out;
        }
        let jf = f64::from(j);
        let (rj, sj, bj, tj) = (r + jf, s + jf, b + jf, s + 1. + jf);
        acc.r1 += r / rj;
        acc.r2 += r * jf / (rj * rj);
        acc.a1 += 1. / sj;
        acc.a2 += bj / (sj * sj);
        acc.ab += 1. / (sj * sj);
        acc.b1 += 1. / (bj * sj);
        acc.b2 += (jf * (a + jf) - b * b) / (bj * bj * (sj * sj));
        acc.c1 += 1. / tj;
        acc.c2 += (bj + 1.) / (tj * tj);
        acc.cb += 1. / (tj * tj);
        acc.d1 += 1. / (bj * tj);
        acc.d2 += (jf * (a + 1. + jf) - b * b) / (bj * bj * (tj * tj));
        j += 1;
    }
}

/// `ln(1 + t / alpha)`, also when `t / alpha` overflows.
fn log1p_ratio(t: f64, alpha: f64) -> f64 {
    let ratio = t / alpha;
    if ratio.is_finite() {
        ratio.ln_1p()
    } else {
        (alpha + t).ln() - alpha.ln()
    }
}

/// The first and second derivatives of `ln G(x, t)` in `(ln r, ln alpha)`, as `(g_r, g_alpha, h_rr, h_ralpha,
/// h_alphaalpha)`, from the sums `r1 = sum r / (r + j)` and `r2 = sum r j / (r + j)^2` over `j < x`.
pub(super) fn purchase(x: f64, t: f64, r: f64, alpha: f64, r1: f64, r2: f64) -> [f64; 5] {
    let log = log1p_ratio(t, alpha);
    let at = alpha + t;
    [
        r1 - r * log,
        (r * t - x * alpha) / at,
        r2 - r * log,
        r * t / at,
        -((r + x) * alpha) * t / (at * at),
    ]
}

/// The score and the Hessian of `ln L` of one history at `(r, alpha, a, b)`, with `sums` the sums at `n = x` and
/// `shorter` those at `n = x - 1` (unused for `x = 0`).
fn history(
    h: History,
    [r, alpha, a, b]: [f64; 4],
    sums: &Sums,
    shorter: &Sums,
) -> ([f64; 4], [[f64; 4]; 4]) {
    let x = f64::from(h.repeat_purchases);
    let first = purchase(x, h.observed_age, r, alpha, sums.r1, sums.r2);
    if h.repeat_purchases == 0 {
        let g = [first[0], first[1], 0., 0.];
        let mut hm = [[0.; 4]; 4];
        hm[0][0] = first[2];
        hm[0][1] = first[3];
        hm[1][0] = first[3];
        hm[1][1] = first[4];
        return (g, hm);
    }
    let second = purchase(x, h.last_repeat_age, r, alpha, sums.r1, sums.r2);
    let s = a + b;
    let ab = a * b;
    // ln M(0, x): scores and Hessian in (ln a, ln b).
    let m0 = [
        -(a * sums.a1),
        ab * sums.b1,
        -(a * sums.a2),
        ab * sums.ab,
        ab * sums.b2,
    ];
    // ln M(1, x - 1) = ln(a / s) + sum over j < x - 1 of ln(b + j) - ln(s + 1 + j).
    let ratio = ab / (s * s);
    let c = a + 1.;
    let m1 = [
        b / s - a * shorter.c1,
        -(b / s) + b * c * shorter.d1,
        -ratio - a * shorter.c2,
        ratio + ab * shorter.cb,
        -ratio + b * c * shorter.d2,
    ];
    let g1 = [first[0], first[1], m0[0], m0[1]];
    let g2 = [second[0], second[1], m1[0], m1[1]];
    let block = |p: [f64; 5], m: [f64; 5]| {
        [
            [p[2], p[3], 0., 0.],
            [p[3], p[4], 0., 0.],
            [0., 0., m[2], m[3]],
            [0., 0., m[3], m[4]],
        ]
    };
    let (h1, h2) = (block(first, m0), block(second, m1));
    // The weights of the two branches: the second over the first is e^delta, with
    // delta = ln a - ln(b + x - 1) + (r + x) ln(1 + (T - tx) / (alpha + tx)).
    let gap = h.observed_age - h.last_repeat_age;
    let spread = (gap / (alpha + h.last_repeat_age)).ln_1p();
    // `b + (x - 1)` rounds once, also when `b` is small; `(b + x) - 1` would lose the low digits of `b`.
    let shifted = b + (x - 1.);
    let delta = a.ln() - shifted.ln() + (r + x) * spread;
    let (w1, w2) = (1. / (1. + delta.exp()), 1. / (1. + (-delta).exp()));
    // g1 - g2, each entry formed without cancellation.
    let diff = [
        -(r * spread),
        (r + x) * alpha * gap / ((alpha + h.observed_age) * (alpha + h.last_repeat_age)),
        -1.,
        b / shifted,
    ];
    let g = std::array::from_fn(|i| w1 * g1[i] + w2 * g2[i]);
    let w12 = w1 * w2;
    let hm = std::array::from_fn(|i| {
        std::array::from_fn(|j| w1 * h1[i][j] + w2 * h2[i][j] + w12 * diff[i] * diff[j])
    });
    (g, hm)
}

/// The score and Hessian of the weighted mean log likelihood over the relative weights at `z = (ln r, ln alpha, ln
/// a, ln b)`, on the histories as they are passed. A history whose relative weight is zero is skipped, as in the
/// fit's objective.
pub(crate) fn derivatives(
    z: [f64; 4],
    histories: &[History],
    relative: &[f64],
    total: f64,
) -> Derivatives {
    let p = z.map(f64::exp);
    let mut needed: Vec<u32> = histories
        .iter()
        .zip(relative)
        .filter(|(_, w)| **w > 0.)
        .flat_map(|(h, _)| [h.repeat_purchases, h.repeat_purchases.saturating_sub(1)])
        .collect();
    needed.sort_unstable();
    needed.dedup();
    let sums = prefix_sums(&needed, p[0], p[2], p[3]);
    let at = |n: u32| &sums[needed.binary_search(&n).unwrap()];
    let mut score = [0.; 4];
    let mut hessian = [[0.; 4]; 4];
    for (&h, &w) in histories.iter().zip(relative) {
        if w > 0. {
            let (g, hm) = history(
                h,
                p,
                at(h.repeat_purchases),
                at(h.repeat_purchases.saturating_sub(1)),
            );
            for i in 0..4 {
                score[i] += w * g[i];
                for j in 0..4 {
                    hessian[i][j] += w * hm[i][j];
                }
            }
        }
    }
    Derivatives {
        score: score.map(|v| v / total),
        hessian: hessian.map(|row| row.map(|v| v / total)),
    }
}

/// The covariance of `(ln r, ln alpha, ln a, ln b)` from the exact derivatives `d` of the weighted mean log
/// likelihood over the weight ratios, whose total is `total`, with `largest` the largest weight: the inverse of the
/// total observed information over the caller's weights, `I = -largest * total * d.hessian`, formed as
/// `((-d.hessian)^-1 / total) / largest`, entry by entry in that order. `None` when the crate's Cholesky solver
/// refuses `-d.hessian` (a lower-triangle entry that is not finite, a diagonal entry that is not positive, a pivot
/// that is not positive or not above the solver's relative floor, an inverse that is not finite, or a condition number
/// of the matrix scaled to a unit diagonal above its limit of `1e10`), or when an entry of the result is not finite.
/// "Weighted fits" and the documentation of `Fit::log_covariance` in [`crate::bgnbd`] give the rule and its accuracy.
pub(crate) fn covariance(d: &Derivatives, total: f64, largest: f64) -> Option<[[f64; 4]; 4]> {
    let information: Vec<f64> = d.hessian.iter().flatten().map(|v| -v).collect();
    let solver = cholesky::solver(4, &information).ok()?;
    let inverse = solver.inverse();
    let covariance: [[f64; 4]; 4] =
        std::array::from_fn(|i| std::array::from_fn(|j| inverse[4 * i + j] / total / largest));
    covariance
        .iter()
        .flatten()
        .all(|v| v.is_finite())
        .then_some(covariance)
}

/// The Newton screen of [`fit_screen::newton`] on the coordinates `free` of `z`, in [`SEARCH_BOX`].
pub(crate) fn newton(z: [f64; 4], d: &Derivatives, free: &[usize], tau: f64) -> Screen {
    fit_screen::newton(z, d, free, SEARCH_BOX, tau)
}

/// The wall test of [`fit_screen::on_a_wall`] with the walls of [`SEARCH_BOX`] and the margin [`WALL_MARGIN`].
pub(crate) fn on_a_wall(z: [f64; 4], d: &Derivatives, tau: f64) -> bool {
    fit_screen::on_a_wall(z, d, SEARCH_BOX, WALL_MARGIN, tau)
}
