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

//! The exact score and Hessian of the sBG mean log likelihood in the log parameters `z = (ln alpha, ln beta)`, the
//! covariance of a fit, and the Newton screen and the wall test of [`crate::fit_screen`] on the box and the wall margin of [`super::fit`].
//!
//! # The derivatives (derived here)
//!
//! The model is the shifted beta-geometric model of Fader and Hardie (2007), cited in the module documentation of
//! [`crate::sbg`]. The cohort has survivor counts `s_0 >= s_1 >= ... >= s_n` and `c_t = s_(t-1) - s_t` customers
//! who churn at renewal `t`. The probability that a customer still in the cohort after renewal `t - 1` churns at
//! renewal `t` is `alpha / (alpha + beta + t - 1)`. Grouping each customer's terms by renewal, as
//! `sbg::log_likelihood` does in its compensated form, gives
//!
//! ```text
//! -LL = sum over t = 1..n of  c_t ln(1 + b_t / alpha) + s_t ln(1 + alpha / b_t),   b_t = beta + t - 1:
//! ```
//!
//! a customer who churns at renewal `t` adds `ln(alpha / D_t)` with `D_t = alpha + b_t`, and every customer still
//! in the cohort after renewal `t` adds `ln(b_t / D_t)`. With `j = t - 1`, `p_t = alpha / D_t`, `q_t = b_t / D_t`,
//! `w_t = beta / D_t` and `r_t = beta / b_t`, and `u = ln alpha`, `v = ln beta`, so that `d alpha / du = alpha` and
//! `d b_t / dv = beta`:
//!
//! - `d p_t / du = p_t q_t`, `d q_t / du = -p_t q_t`, `d p_t / dv = -p_t w_t`, `d q_t / dv = p_t w_t`,
//!   `d w_t / dv = w_t (1 - w_t)` with `1 - w_t = (alpha + j) / D_t`, and `d r_t / dv = r_t (1 - r_t)` with
//!   `1 - r_t = j / b_t`.
//! - The score of `-LL`: in `u`, the sum of `s_t p_t - c_t q_t`; in `v`, the sum of `c_t w_t - s_t p_t r_t`.
//! - The Hessian of `-LL`: in `u` twice, the sum of `s_(t-1) p_t q_t` (as `s_t + c_t = s_(t-1)`); mixed, the sum of
//!   `-s_(t-1) p_t w_t`; in `v` twice, the sum of `c_t w_t (alpha + j) / D_t - s_t p_t r_t (1 - r_t - w_t)`, where
//!   `1 - r_t - w_t = j / b_t - beta / D_t = (j (alpha + j) - beta^2) / (b_t D_t)`.
//!
//! The mean log likelihood that the fit maximises is `l = LL / s_0`, so its score and Hessian are those of `-LL`
//! negated and divided by `s_0`. At `t = 1`, `r_1 = 1` exactly and the last piece is `s_1 p_1 w_1`.
//!
//! # Accuracy (derived here)
//!
//! No piece subtracts two rounded numbers except `j (alpha + j) - beta^2`, which is formed with one fused
//! multiply-add from the exact product `beta^2`. Each piece has a relative error of at most about `17 u` of its
//! magnitude (`u = 2^-53`), counting the conversion of a count to binary64, the sums `beta + j` and `alpha + b_t`
//! and every product and quotient; for the last piece the magnitude has `j (alpha + j) + beta^2` in place of the
//! difference. The pieces of each entry are added by a compensated (Neumaier) sum, which adds at most about
//! `2 u M + n u^2 M` with `M` the sum of the absolute values of the pieces, and the division by `s_0` adds `2 u`. So
//! each entry is within about `21 u M` of its exact value at the binary64 `alpha` and `beta`; a plain sum over
//! 10,000 periods could add about `n u M`. The sums cancel where the score is near zero, which it is at a maximum,
//! and the Hessian in `v` cancels where `j (alpha + j)` crosses `beta^2`; the bound is relative to `M` there, not
//! to the entry. Large `alpha` and `beta`, a tiny `beta` or `alpha + beta`, long cohorts and counts up to
//! `u64::MAX` change no step of this count: no piece overflows or underflows for `z` inside the search box and
//! counts that the likelihood accepts. The answer key `tests/fixtures/sbg_derivatives` in the crate's repository
//! checks each entry against two high-precision routes, with the bar `1e-14 M`.
//!
//! Near the line `alpha / (alpha + beta)` fixed with `alpha` and `beta` large, the likelihood depends almost only on
//! that ratio, and minus the Hessian is close to singular. Each entry is still within the bound above; whether the
//! screen can use the matrix is for the crate's Cholesky solver to decide, which refuses one whose condition number,
//! scaled to a unit diagonal, exceeds `1e10` ([`Screen::Unreliable`]).
//!
//! # The screen
//!
//! [`newton`] and [`on_a_wall`] are those of [`crate::fit_screen`] with the fit's box `(-12, 12)` and its wall
//! margin `1e-4`, and [`screen_tolerance`] is the tolerance `1e-10 (1 + |cost|)` of the search's own stopping rule on
//! its mean cost, minus the mean log likelihood.
//!
//! # The covariance (derived here)
//!
//! [`covariance`] inverts the Hessian of the total `-LL` without forming its determinant from the entries above. For
//! large `alpha` and `beta` that difference of two products loses about `beta^2` units in the last place.
//!
//! Write `N_t = s_(t-1)` for the customers at risk, `W_t = N_t p_t q_t`, `e_t = s_t p_t - c_t q_t` and
//! `h_t = 1 - r_t = j / b_t`. The logit of the churn probability of period `t` is `ln alpha - ln b_t`. Its gradient
//! in `(u, v)` is `(1, -r_t)`, and its only second derivative is `-r_t h_t`, in `v` twice. So the Hessian of `-LL` is
//!
//! ```text
//! sum of W_t [1, -r_t]' [1, -r_t]  +  [0, 0; 0, G],     G = - sum of e_t r_t h_t.
//! ```
//!
//! With `A = sum of W_t`, `m = (sum of W_t r_t) / A` and `V = sum of W_t (h_t - H)^2`, where `H = 1 - m` is the
//! weighted mean of `h_t`, eliminating `u` leaves the curvature `S = V + G` in `v`, and the inverse is
//!
//! ```text
//! var(v) = 1 / S,   cov(u, v) = m / S,   var(u) = 1 / A + m^2 / S.
//! ```
//!
//! `V` is a sum of squares, and its smallest terms keep their digits because `h_t` is formed as `j / b_t`, not as
//! `1 - r_t`. At the maximum of a cohort with two periods at risk each `e_t` is zero, so `G = 0` and
//! `S = W_1 W_2 h_2^2 / (W_1 + W_2)`: nothing cancels. With more periods `G` is small beside `V` when the model fits
//! the cohort. The rounding of `e_t` is a few units in the last place of `W_t`, which in `S` counts as `1 / h_t`, at
//! most about `beta`, times as much: about `1e-10` of `S` at the largest `beta` of the search box.

use crate::fit_screen;
pub(crate) use crate::fit_screen::Screen;

/// The box of the fit's search in each log parameter: the one copy, in the limit models' module.
pub(crate) use super::limits::SEARCH_BOX;
/// The distance from a wall of [`SEARCH_BOX`] within which the fit counts a coordinate as on that wall.
pub(crate) const WALL_MARGIN: f64 = 1e-4;

/// The score and the Hessian of the mean log likelihood in `(ln alpha, ln beta)`.
pub(crate) type Derivatives = fit_screen::Derivatives<2>;

/// A compensated sum (Neumaier's variant of Kahan's): the running sum and the rounding errors it has lost.
#[derive(Clone, Copy, Default)]
struct Sum {
    sum: f64,
    lost: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        self.lost += if self.sum.abs() >= x.abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }
    fn value(self) -> f64 {
        self.sum + self.lost
    }
}

/// The score and the Hessian of the mean log likelihood `LL / s_0` in `(ln alpha, ln beta)` at the given shapes,
/// for the survivor counts `s` (at least one count, `s[0] > 0`, not increasing; the caller has checked them). One
/// pass over the periods; the module documentation gives the formulas and their accuracy.
pub(crate) fn derivatives_at(alpha: f64, beta: f64, s: &[u64]) -> Derivatives {
    let (a, bt) = (alpha, beta);
    let (mut gu, mut gv) = (Sum::default(), Sum::default());
    let (mut huu, mut huv, mut hvv) = (Sum::default(), Sum::default(), Sum::default());
    for t in 1..s.len() {
        let before = s[t - 1];
        if before == 0 {
            // Nobody is at risk from here on; every later count is zero.
            break;
        }
        let (churned, stayed) = ((before - s[t]) as f64, s[t] as f64);
        let at_risk = before as f64;
        let j = (t - 1) as f64;
        let b = bt + j;
        let d = a + b;
        let (p, q, w, r) = (a / d, b / d, bt / d, bt / b);
        gu.add(stayed * p);
        gu.add(-(churned * q));
        gv.add(churned * w);
        let spr = stayed * p * r;
        gv.add(-spr);
        huu.add(at_risk * p * q);
        huv.add(-(at_risk * p * w));
        let aj = a + j;
        hvv.add(churned * w * aj / d);
        // j (alpha + j) - beta^2 with one rounding after the exact product beta^2.
        let numerator = (-bt).mul_add(bt, j * aj);
        hvv.add(-(spr * numerator / (b * d)));
    }
    let n = s[0] as f64;
    let mean = |x: Sum| -x.value() / n;
    let (gu, gv, huu, huv, hvv) = (mean(gu), mean(gv), mean(huu), mean(huv), mean(hvv));
    Derivatives {
        score: [gu, gv],
        hessian: [[huu, huv], [huv, hvv]],
    }
}

/// [`derivatives_at`] at the point `z = (ln alpha, ln beta)` of the search, with the shapes formed as the fit forms
/// them.
pub(crate) fn derivatives(z: [f64; 2], s: &[u64]) -> Derivatives {
    let p = super::Parameters::from_log(z);
    derivatives_at(p.alpha, p.beta, s)
}

/// The inverse of the Hessian of the negative total log likelihood in `(ln alpha, ln beta)` at the shapes `p`, for
/// survivor counts `s` as in [`derivatives_at`]. The module documentation derives it. `None` when the curvature `S`
/// that is left in `ln beta` is not positive or an entry is not finite.
pub(crate) fn covariance(p: super::Parameters, s: &[u64]) -> Option<[[f64; 2]; 2]> {
    // For each period with anyone at risk: W_t, r_t, h_t and e_t.
    let periods = || {
        s.windows(2)
            .take_while(|c| c[0] > 0)
            .enumerate()
            .map(|(j, c)| {
                let (j, b) = (j as f64, p.beta + j as f64);
                let d = p.alpha + b;
                let (churn, stay) = (p.alpha / d, b / d);
                let residual = c[1] as f64 * churn - (c[0] - c[1]) as f64 * stay;
                (c[0] as f64 * churn * stay, p.beta / b, j / b, residual)
            })
    };
    let [mut a, mut wr, mut wh, mut g] = [Sum::default(); 4];
    for (w, r, h, e) in periods() {
        a.add(w);
        wr.add(w * r);
        wh.add(w * h);
        g.add(-(e * r * h));
    }
    let a = a.value();
    let (mean, center) = (wr.value() / a, wh.value() / a);
    let (mut squares, mut rest) = (Sum::default(), Sum::default());
    for (w, _, h, _) in periods() {
        let x = h - center;
        squares.add(w * x * x);
        rest.add(w * x);
    }
    // `rest` is zero but for the rounding of the center, which this takes out of the sum of squares.
    let v = squares.value() - rest.value() * (rest.value() / a);
    let curvature = v + g.value();
    let both = mean / curvature;
    let covariance = [[1. / a + mean * both, both], [both, 1. / curvature]];
    (curvature > 0. && covariance.as_flattened().iter().all(|c| c.is_finite()))
        .then_some(covariance)
}

/// The tolerance `tau = 1e-10 (1 + |cost|)` of the Newton screen and the wall test, for the mean cost `cost` (minus
/// the mean log likelihood) at the search's end point: the tolerance of the search's own stopping rule on that
/// mean, so that the screen passes a point from which the quadratic model predicts no more gain than the search
/// could resolve.
pub(crate) fn screen_tolerance(cost: f64) -> f64 {
    1e-10 * (1. + cost.abs())
}

/// The Newton screen of [`fit_screen::newton`] on the coordinates `free` of `z`, in [`SEARCH_BOX`].
pub(crate) fn newton(z: [f64; 2], d: &Derivatives, free: &[usize], tau: f64) -> Screen {
    fit_screen::newton(z, d, free, SEARCH_BOX, tau)
}

/// Where two Newton steps from `z` lead, when both can be worked out and stay inside [`SEARCH_BOX`].
pub(crate) fn after_two_steps(mut z: [f64; 2], s: &[u64]) -> Option<[f64; 2]> {
    for _ in 0..2 {
        let d = derivatives(z, s);
        let information = d.hessian.as_flattened().iter().map(|h| -h);
        let solver = crate::cholesky::solver(2, &information.collect::<Vec<_>>()).ok()?;
        for (z, step) in z.iter_mut().zip(solver.solve(&d.score).ok()?) {
            *z += step;
            if !(SEARCH_BOX.0 < *z && *z < SEARCH_BOX.1) {
                return None;
            }
        }
    }
    Some(z)
}

/// The wall test of [`fit_screen::on_a_wall`] with the walls of [`SEARCH_BOX`] and the margin [`WALL_MARGIN`].
pub(crate) fn on_a_wall(z: [f64; 2], d: &Derivatives, tau: f64) -> bool {
    fit_screen::on_a_wall(z, d, SEARCH_BOX, WALL_MARGIN, tau)
}

/// The screen at the search's end point `z` with mean cost `cost`, on the counts `s`: the Newton screen on both
/// coordinates and the wall test, from one derivative pass and the tolerance of [`screen_tolerance`].
pub(crate) fn screen(z: [f64; 2], s: &[u64], cost: f64) -> (Screen, bool) {
    let d = derivatives(z, s);
    let tau = screen_tolerance(cost);
    (newton(z, &d, &[0, 1], tau), on_a_wall(z, &d, tau))
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/sbg_derivative_checks.rs"]
mod key_checks;

#[cfg(test)]
mod tests {
    use super::*;

    /// The mean log likelihood of the crate at `z`.
    fn mean(z: [f64; 2], s: &[u64]) -> f64 {
        super::super::log_likelihood(super::super::Parameters::from_log(z), s).unwrap()
            / s[0] as f64
    }

    /// The derivatives agree with central differences of the crate's own log likelihood, to the accuracy that the
    /// differences allow (step `h = 1e-4`, truncation of order `h^2` times the third derivative). This test shares
    /// no formula with the derivatives; the answer key checks them to far tighter bounds.
    #[test]
    fn derivatives_agree_with_differences_of_the_likelihood() {
        let cohorts: [&[u64]; 4] = [
            &[1000, 900, 821, 757, 704, 659, 621, 587],
            &[10, 7, 5],
            &[500, 500, 499, 400, 400, 120],
            &[1_000_000, 970_000, 942_000, 916_000, 891_000],
        ];
        let points = [[0., 0.], [-0.35, 0.17], [2., 3.], [-3., 1.], [5., 4.]];
        let h = 1e-4;
        for s in cohorts {
            for z in points {
                let d = derivatives(z, s);
                let at = |dz: [f64; 2]| mean([z[0] + dz[0], z[1] + dz[1]], s);
                let g = [
                    (at([h, 0.]) - at([-h, 0.])) / (2. * h),
                    (at([0., h]) - at([0., -h])) / (2. * h),
                ];
                let f0 = at([0., 0.]);
                let huu = (at([h, 0.]) - 2. * f0 + at([-h, 0.])) / (h * h);
                let hvv = (at([0., h]) - 2. * f0 + at([0., -h])) / (h * h);
                let huv = (at([h, h]) - at([h, -h]) - at([-h, h]) + at([-h, -h])) / (4. * h * h);
                let scale = 1.
                    + d.score
                        .iter()
                        .chain(d.hessian.iter().flatten())
                        .fold(0f64, |m, v| m.max(v.abs()));
                for (got, want) in [
                    (d.score[0], g[0]),
                    (d.score[1], g[1]),
                    (d.hessian[0][0], huu),
                    (d.hessian[0][1], huv),
                    (d.hessian[1][0], huv),
                    (d.hessian[1][1], hvv),
                ] {
                    assert!(
                        (got - want).abs() <= 1e-5 * scale,
                        "{s:?} {z:?}: {got:e} against {want:e}"
                    );
                }
            }
        }
    }

    /// Multiplying every count by a power of two scales every piece and the divisor exactly, so the mean
    /// derivatives keep their bits; the Hessian is symmetric by construction.
    #[test]
    fn a_common_power_of_two_factor_keeps_the_bits() {
        let s: Vec<u64> = vec![1000, 900, 821, 757, 704, 659, 621, 587];
        for z in [
            [0., 0.],
            [-11.9, 11.9],
            [11.9, -11.9],
            [11.9, 11.9],
            [-11.9, -11.9],
        ] {
            let d = derivatives(z, &s);
            assert_eq!(d.hessian[0][1].to_bits(), d.hessian[1][0].to_bits());
            for k in [1u32, 20, 40, 53] {
                let scaled: Vec<u64> = s.iter().map(|v| v << k).collect();
                let e = derivatives(z, &scaled);
                for (x, y) in d
                    .score
                    .iter()
                    .chain(d.hessian.iter().flatten())
                    .zip(e.score.iter().chain(e.hessian.iter().flatten()))
                {
                    assert_eq!(x.to_bits(), y.to_bits(), "{z:?} 2^{k}");
                }
            }
        }
    }

    /// Periods after the cohort is empty add nothing.
    #[test]
    fn periods_after_the_last_customer_add_nothing() {
        let short: [u64; 4] = [40, 25, 9, 0];
        let long: [u64; 7] = [40, 25, 9, 0, 0, 0, 0];
        for z in [[0.3, -0.2], [4., 9.]] {
            assert_eq!(derivatives(z, &short), derivatives(z, &long));
        }
    }

    /// The screen uses the fit's box `(-12, 12)` and wall margin `1e-4`: a quadratic model with its maximum at a
    /// chosen point passes only when that point lies strictly inside the box, and a coordinate counts as on a wall
    /// within the margin.
    #[test]
    fn the_screen_uses_the_box_and_the_margin_of_the_fit() {
        assert_eq!(SEARCH_BOX, (-12., 12.));
        assert_eq!(WALL_MARGIN, 1e-4);
        // l(z) = -(z - m)'(z - m) / 2 has the score m - z and the Hessian -I; the gain is |m - z|^2 / 2.
        let at = |z: [f64; 2], m: [f64; 2]| Derivatives {
            score: [m[0] - z[0], m[1] - z[1]],
            hessian: [[-1., 0.], [0., -1.]],
        };
        let z = [11.5, -11.5];
        assert_eq!(
            newton(z, &at(z, [11.75, -11.75]), &[0, 1], 1.),
            Screen::Pass
        );
        assert_eq!(
            newton(z, &at(z, [12.25, -11.75]), &[0, 1], 1.),
            Screen::Moves
        );
        assert_eq!(
            newton(z, &at(z, [11.75, -12.25]), &[0, 1], 1.),
            Screen::Moves
        );
        // A gain of 1/16 against a tolerance just below it.
        assert_eq!(
            newton(z, &at(z, [11.75, -11.75]), &[0, 1], 0.0625),
            Screen::Pass
        );
        assert_eq!(
            newton(z, &at(z, [11.75, -11.75]), &[0, 1], 0.0625f64.next_down()),
            Screen::Moves
        );
        // On the upper wall of ln alpha within the margin, with an outward score and the other coordinate at its
        // maximum; just outside the margin it is no wall.
        let on = [12. - 1e-4, 0.];
        assert!(on_a_wall(on, &at(on, [13., 0.]), 1e-10));
        assert!(!on_a_wall(on, &at(on, [11., 0.]), 1e-10));
        let off = [(12f64 - 1e-4).next_down(), 0.];
        assert!(!on_a_wall(off, &at(off, [13., 0.]), 1e-10));
        let low = [0., -12. + 1e-4];
        assert!(on_a_wall(low, &at(low, [0., -13.]), 1e-10));
    }

    /// At the end point of the fit's search on an ordinary cohort the screen passes and the wall test fails; on a
    /// cohort in which nobody leaves, the end point lies on a wall, minus the Hessian is not positive definite, and
    /// the wall test passes.
    #[test]
    fn the_screen_at_the_end_of_the_fit() {
        let end = |s: &[u64]| {
            let n = s[0] as f64;
            let starts = [[1f64, 1.], [0.5, 2.], [2., 5.], [0.2, 0.8]].map(|p| p.map(f64::ln));
            let objective = |z| {
                -super::super::log_likelihood(super::super::Parameters::from_log(z), s)
                    .unwrap_or(f64::NEG_INFINITY)
                    / n
            };
            crate::optimizer::minimize_counted(&starts, SEARCH_BOX, objective).0
        };
        let s = [1000, 900, 821, 757, 704, 659, 621, 587];
        let e = end(&s);
        assert_eq!(screen(e.x, &s, e.cost), (Screen::Pass, false));
        let s = [100, 100, 100];
        let e = end(&s);
        assert_eq!(screen(e.x, &s, e.cost), (Screen::Indefinite, true));
    }

    /// The wall test of [`screen`] uses the screen's own tolerance. At the end of the search on a cohort whose
    /// likelihood rises toward `alpha, beta -> 0` with their ratio fixed, `ln alpha` lies on its lower wall and the
    /// wall test passes. A step of `-1e-3` in `ln beta` keeps the score in `ln alpha` pointing out of the box but
    /// leaves a one-dimensional Newton gain in `ln beta` of about `1.2e-7`, far above the tolerance of about
    /// `1.7e-10`: the wall test fails there, although it passes with a tolerance above that gain.
    #[test]
    fn the_wall_test_of_the_screen_uses_the_screen_tolerance() {
        let s = [1000, 600, 600, 600];
        let n = s[0] as f64;
        let starts = [[1f64, 1.], [0.5, 2.], [2., 5.], [0.2, 0.8]].map(|p| p.map(f64::ln));
        let objective = |z| {
            -super::super::log_likelihood(super::super::Parameters::from_log(z), &s)
                .unwrap_or(f64::NEG_INFINITY)
                / n
        };
        let e = crate::optimizer::minimize_counted(&starts, SEARCH_BOX, objective).0;
        assert_eq!(e.x[0], SEARCH_BOX.0);
        assert_eq!(screen(e.x, &s, e.cost), (Screen::Moves, true));
        let z = [e.x[0], e.x[1] - 1e-3];
        let d = derivatives(z, &s);
        let tau = screen_tolerance(e.cost);
        let gain = d.score[1] * d.score[1] / (-2. * d.hessian[1][1]);
        assert!(d.score[0] < 0. && 1e2 * tau < gain && gain < 1e-6, "{d:?}");
        assert!(on_a_wall(z, &d, 1e-6));
        assert_eq!(screen(z, &s, e.cost), (Screen::Moves, false));
    }

    /// The compensated sum keeps the bits that an addition loses on both of its branches: where the running sum is
    /// the smaller addend and where it is the larger one.
    #[test]
    fn the_compensated_sum_keeps_the_lost_bits_on_both_branches() {
        let total = |xs: &[f64]| {
            let mut sum = Sum::default();
            xs.iter().for_each(|x| sum.add(*x));
            sum.value()
        };
        // The running sum 1 is the smaller addend when 1e100 comes in, and the rounded sum loses it.
        assert_eq!(total(&[1., 1e100, -1e100]), 1.);
        // The running sum 1e100 is the larger addend when 1 comes in.
        assert_eq!(total(&[1e100, 1., -1e100]), 1.);
    }

    /// The tolerance is the search's stopping tolerance on the mean cost.
    #[test]
    fn the_screen_tolerance_is_relative_to_one_plus_the_mean_cost() {
        assert_eq!(screen_tolerance(0.), 1e-10);
        assert_eq!(screen_tolerance(9.).to_bits(), (1e-10f64 * 10.).to_bits());
        assert_eq!(screen_tolerance(-9.).to_bits(), (1e-10f64 * 10.).to_bits());
    }
}
