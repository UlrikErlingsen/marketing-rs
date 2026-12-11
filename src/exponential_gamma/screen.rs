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

//! The exact score and Hessian of the exponential-gamma mean log likelihood in the search's coordinates, and the
//! Newton screen and the wall test of [`crate::fit_screen`] on the fit's search box and wall margin.
//!
//! The coordinates are those of the fit's search, `z = (ln r, ln(alpha / m))` with `m` the weighted mean time served
//! over the shares `s_i` (which sum to one), and the point is formed as the search forms it: `r = e^z0`,
//! `alpha = m e^z1`. With `x = t / alpha`, `L = ln(1 + x)`, `q = x / (1 + x) = t / (alpha + t)` and
//! `p = 1 / (1 + x) = alpha / (alpha + t)`, so that `dL / d ln alpha = -q` and `dq / d ln alpha = -q p`, a history
//! adds to the mean log likelihood `l = sum s_i (d_i (ln r - ln alpha) - (r + d_i) L_i)` (derived here):
//!
//! - an active customer, `-r L`: score `(-r L, r q)`, Hessian entries `-r L`, `r q` and `-r q p`;
//! - a cancellation, `ln r - ln alpha - (r + 1) L`: score `(1 - r L, r q - p)` (as `-1 + (r + 1) q = r q - p`), Hessian
//!   entries `-r L`, `r q` and `-(r + 1) q p`.
//!
//! Summed with the shares, with `D` the cancelled share:
//!
//! ```text
//! g0 = D - r SL           SL = sum s L      SQ = sum s q      SPc = sum over cancellations of s p
//! g1 = r SQ - SPc         SQP = sum s q p   SQPc = sum over cancellations of s q p
//! H00 = -r SL    H01 = H10 = r SQ    H11 = -(r SQP + SQPc)
//! ```
//!
//! Every sum is over nonnegative terms, and each entry has at most one subtraction, so the rounding error of an entry
//! is bounded relative to the sum of the absolute values of its terms. `q` and `p` are formed from `x` without
//! forming one as one minus the other. The answer key `tests/fixtures/exponential_gamma_derivatives` in the crate's
//! repository checks the entries against two routes at 100 digits that do not use these closed forms: numerical
//! differentiation and automatic differentiation of the likelihood.

use super::limits::TIE;
use super::{BOUNDS, History, log_ratio_sum};
use crate::fit_screen;
pub(crate) use crate::fit_screen::Screen;

/// The score and the Hessian of the weighted mean log likelihood in `(ln r, ln(alpha / m))`.
pub(crate) type Derivatives = fit_screen::Derivatives<2>;

/// The margin of the wall test: the margin of the fit's own test of a point at a bound of the search.
pub(crate) const WALL_MARGIN: f64 = 1e-4;

/// `(q, p) = (x / (1 + x), 1 / (1 + x))` for `x = t / alpha`, so `q = t / (alpha + t)` and `p = alpha / (alpha + t)`
/// with neither formed from the other. When `x` overflows, `q = 1` and `p = 0`; the exact `p` is then below
/// `1 / f64::MAX`.
fn fractions(t: f64, alpha: f64) -> (f64, f64) {
    let x = t / alpha;
    if x.is_finite() {
        let y = 1. + x;
        (x / y, 1. / y)
    } else {
        (1., 0.)
    }
}

/// The score and the Hessian of the weighted mean log likelihood at `z = (ln r, ln(alpha / m))`, for the fit's
/// `shares` (one per history, in the same order) and its weighted mean time served `scale` (`m`). A history whose
/// share is zero is skipped, as in the fit's objective.
pub(crate) fn derivatives(
    z: [f64; 2],
    histories: &[History],
    shares: &[f64],
    scale: f64,
) -> Derivatives {
    let r = z[0].exp();
    let alpha = scale * z[1].exp();
    let (mut cancelled, mut sl, mut sq, mut spc, mut sqp, mut sqpc) = (0., 0., 0., 0., 0., 0.);
    for (h, &s) in histories.iter().zip(shares) {
        if s <= 0. {
            continue;
        }
        let (q, p) = fractions(h.t, alpha);
        let qp = q * p;
        sl += s * log_ratio_sum(h.t, alpha);
        sq += s * q;
        sqp += s * qp;
        if h.cancelled {
            cancelled += s;
            spc += s * p;
            sqpc += s * qp;
        }
    }
    let rsq = r * sq;
    Derivatives {
        score: [cancelled - r * sl, rsq - spc],
        hessian: [[-(r * sl), rsq], [rsq, -(r * sqp + sqpc)]],
    }
}

/// The tolerance `tau = 1e-10 (1 + |l|)` of the Newton screen and the wall test, for the mean log likelihood `mean`
/// at the search's point: chosen on the scale of the search's stopping rule on that mean, and the same as the tie
/// margin of the limit models.
pub(crate) fn tolerance(mean: f64) -> f64 {
    TIE * (1. + mean.abs())
}

/// The Newton screen of [`fit_screen::newton`] on both coordinates of `z`, in the search's box `(-12, 12)`.
pub(crate) fn newton(z: [f64; 2], d: &Derivatives, tau: f64) -> Screen {
    fit_screen::newton(z, d, &[0, 1], BOUNDS, tau)
}

/// The wall test of [`fit_screen::on_a_wall`] with the walls of the search's box `(-12, 12)` and the margin
/// [`WALL_MARGIN`].
pub(crate) fn on_a_wall(z: [f64; 2], d: &Derivatives, tau: f64) -> bool {
    fit_screen::on_a_wall(z, d, BOUNDS, WALL_MARGIN, tau)
}

/// The Newton screen and the wall test at the search's end `z`, for the fit's `shares` and `scale` (`m`), with the
/// tolerance [`tolerance`] of the search's mean log likelihood `mean` there: the two answers the status of a fit reads.
pub(crate) fn judge(
    z: [f64; 2],
    histories: &[History],
    shares: &[f64],
    scale: f64,
    mean: f64,
) -> (Screen, bool) {
    let d = derivatives(z, histories, shares, scale);
    let tau = tolerance(mean);
    (newton(z, &d, tau), on_a_wall(z, &d, tau))
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/exponential_gamma_screen_checks.rs"]
mod checks;
