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

//! The exact score and Hessian of the gamma-gamma mean log likelihood in the log parameters, and the screen of a
//! search's point: the Newton screen and the wall test of [`crate::fit_screen`] on the search box `(-12, 12)`, then
//! the stall reasons. The fit applies the screen when no limit model decides its status ("The status of a fit" in
//! the module documentation of `gamma_gamma`).
//!
//! # The derivatives (derived here)
//!
//! The fit's objective is minus the weighted mean `sum f l` of the log density `l` of equation 1b on page 2 of
//! the 2013 note cited in `gamma_gamma`; `l` is written out below,
//! over its rows `(x, m, f)`: the amount `m` divided by the monetary scale and the weight `f` divided by the total
//! weight. The coordinates are `z = (ln p, ln q, ln v)`. Write `a = p x`, `s = a + q`, `t = x m / (v + x m)`, `1 - t =
//! v / (v + x m)` and `A = x (q m - p v) / (v + x m)`. Then
//!
//! `l = ln Gamma(s) - ln Gamma(a) - ln Gamma(q) + a ln t + q ln(1 - t) - ln m`.
//!
//! Since `d a / d ln p = a`, `d q / d ln q = q`, `d ln t / d ln v = -(1 - t)` and `d ln(1 - t) / d ln v = t`, with
//! `psi` the digamma function:
//!
//! - `l_p = a (psi(s) - psi(a) + ln t)`,
//! - `l_q = q (psi(s) - psi(q) + ln(1 - t))`,
//! - `l_v = q - s (1 - t) = A`.
//!
//! With `chi(z) = psi(z) - ln z`, `y_a = A / a` and `y_q = -A / q`, and since `s t - a = A` and `s (1 - t) - q = -A`,
//! `ln(s t / a) = ln(1 + y_a)` and `ln(s (1 - t) / q) = ln(1 + y_q)`, so
//!
//! - `l_p = a (chi(s) - chi(a)) + a ln(1 + y_a)`,
//! - `l_q = q (chi(s) - chi(q)) + q ln(1 + y_q)`.
//!
//! Where `|y| <= 1/2` the last term is formed as the search's score forms it, `a ln(1 + y_a) = A - a phi(y_a)` and
//! `q ln(1 + y_q) = -A - q phi(y_q)` with `phi(y) = y - ln(1 + y)` from its series; there `|a phi(y_a)| <= |A| / 2`,
//! and nothing cancels. Elsewhere it is `a` (or `q`) times the logarithm `ln(s m / (p (v + x m)))` (or
//! `ln(s v / (q (v + x m)))`), formed from significands as the search's terms form it, and not `A - a phi(y_a)`: for
//! a large `|y|` the two terms of that difference are each about `|A|`, far larger than their difference. (The
//! search's own score forms that difference there; it loses about `|A|` units of `2^-53` on such rows, for example on
//! the row `x = 4294967295`, `m = 1` at `p = v = e^11.9` and `q = e^-11.9`, where `|A|` is about `2.2e10` and
//! `q ln(1 + y_q)` about `2.4e-4`. The search and its polish are left as they are.)
//!
//! Differentiating once more, with `psi'(z) = chi'(z) + 1 / z` and `a^2 (1 / s - 1 / a) =
//! -a q / s`:
//!
//! - `l_pp = l_p + a^2 (chi'(s) - chi'(a)) - a q / s`,
//! - `l_pq = a q chi'(s) + a q / s`,
//! - `l_pv = -a (1 - t)`,
//! - `l_qq = l_q + q^2 (chi'(s) - chi'(q)) - a q / s`,
//! - `l_qv = q t`,
//! - `l_vv = d A / d ln v = -s t (1 - t)`, from `d (1 - t) / d ln v = t (1 - t)`.
//!
//! `chi'(z) = trigamma(z) - 1 / z` is positive and falls (`chi''(z) = psi''(z) + 1 / z^2 < 0`, since `-psi''(z) = sum
//! over k >= 0 of 2 / (z + k)^3` exceeds its integral `1 / z^2`), and `z^2 chi'(z) <= 1` (`trigamma(z) <= 1 / z^2 + 1 /
//! z`, the same comparison). So `a^2 chi'(s) <= a^2 chi'(a) <= 1`, `q^2 chi'(s) <= q^2 chi'(q) <= 1` and `a q chi'(s)
//! <= s^2 chi'(s) / 4 <= 1 / 4`: these terms are formed as `a (a chi')` and `a (q chi')` and cannot overflow. `a q / s`
//! is formed as `(a / s) q`, and `t` and `1 - t` as quotients of the significands of `x m` and `v` by `v + x m` (formed
//! on a common exponent, as the search's terms form it), each with its own power of two, which enters only when the
//! share is multiplied by `a`, `q` or `s`; so a share below the normal range keeps its digits. Each entry of a row is
//! then a sum of a few terms, each formed to within a few roundings of its own size (the differences `chi(s) - chi(a)`
//! and `chi'(s) - chi'(a)` to within a few roundings of `|chi|` and `chi'`, terms of size at most about one after their
//! factors `a` and `a^2`); where the terms cancel, as `l_p` and `a q / s` in `l_pp` can, the entry is accurate to a few
//! units of the largest term, not of itself. The answer key's magnitudes are these sizes. On a row where both `|y_a|`
//! and `|y_q|` are at most `1/2` the score is the search's score of that row with the sign changed, bit for bit. Each
//! entry is summed over the rows in row order. No finite difference enters.
//!
//! The answer key in `tests/fixtures/gamma_gamma_derivatives` of the crate's repository checks the score and the
//! Hessian against two routes at high precision.
//!
//! # The screen (this crate's own rule)
//!
//! At the search's point `z`, with its mean objective `cost = -sum f l` and whether the Nelder-Mead search met its
//! stopping rule:
//!
//! 1. A `cost` that is not finite: `Stalled(NonfiniteObjective)`; the derivatives are not formed.
//! 2. The search met its stopping rule and the Newton screen passes on all three coordinates: an interior maximum.
//!    The Newton screen passes when minus the Hessian is positive definite by the crate's Cholesky solver (which also
//!    refuses a matrix whose condition number, scaled to a unit diagonal, exceeds `1e10`), the Newton step `d =
//!    (-H)^-1 g` leaves every coordinate of `z + d` strictly inside `(-12, 12)`, and the predicted gain `g'd / 2`
//!    lies in `[0, tau]`.
//! 3. Otherwise, the wall test: at least one coordinate lies within the margin `1e-5` of a wall, the score points
//!    strictly out of the box at each such coordinate, and the Newton screen passes on the others: on a wall.
//! 4. Otherwise `Stalled`: `SolverExhausted` when the search did not meet its stopping rule; `UnstableScore` when
//!    the Newton screen found an entry that is not finite or a matrix the solver refuses as too ill-conditioned;
//!    `Nonstationary` otherwise (minus the Hessian is not positive definite, or the Newton step leaves the box or
//!    gains more than `tau`).
//!
//! **The gain tolerance** is `tau = 1e-10 (1 + |cost|)`. The Nelder-Mead search stops when the costs at the vertices
//! of its simplex agree within `1e-10 (1 + |cost|)` (and their coordinates within `1e-6`): that is the largest change
//! of the mean objective that its stopping rule treats as no change. A Newton step that predicts a gain of the mean
//! log likelihood within that tolerance is a gain the search's own rule cannot see, so the point is a maximum to the
//! search's tolerance; a larger predicted gain says the search stopped short by more than its tolerance. The gain is
//! on the same scale as the search's cost, the mean over the normalized weights, so `tau` needs no conversion. The
//! polish's acceptance allowance `1e-12 (1 + |cost|)` is not a stopping rule: it lets an accepted Newton step raise
//! the cost by a rounding error, and it says nothing about how far from a maximum the search ends; a polish that its
//! solver ends early leaves the search's point, which only the search's tolerance describes.
//!
//! **The wall margin** is `1e-5` in the log parameters. The search clamps every vertex into the box, and it stops only
//! when its vertices lie within `1e-6` of the best one, so a search whose maximum lies beyond a wall ends with that
//! coordinate within `1e-6` of the wall; `1e-5` is ten times that. It is the margin within which the fit has always
//! called a coordinate at a bound and within which the polish does not start. A point that the polish moved is judged
//! by the Newton screen. A real interior maximum within `1e-5` of a wall is still an
//! interior maximum: the Newton screen comes first.
//!
//! What the screen does not test: whether a higher point lies elsewhere in the box, and whether a limit model is
//! higher than the point; the identification rule and the limit models of `limits` decide that before the screen.
//!
//! What the wall test misses: it reads the sign of the score itself at a coordinate on a wall. Toward a limit the
//! likelihood rises along a ridge on which a coordinate on the wall moves together with a free one (`ln p` with
//! `ln v`, or `ln q` with `ln v`). A search that stops there with the free coordinates within `tau` of their best
//! values for the wall's value can still leave a score at the wall coordinate that points into the box, while the
//! slope along that coordinate with the free ones following, `g_w - H_wF H_FF^-1 g_F`, points out. Such a point is
//! then `Stalled(Nonstationary)` (or `Stalled(UnstableScore)` where the solver refuses the whole matrix), not on a
//! wall. The ignored test `screen_study` of the crate's repository prints both slopes for each such base.
//!
//! How often, an observation on that test's synthetic sample and not a bound (measured on Linux x86-64; the draws use
//! the platform's `ln`, `exp` and `cos`; run it with `cargo test --release --lib
//! gamma_gamma::screen::tests::screen_study -- --ignored --nocapture`): of its 66 bases whose best point, by a search
//! from 13 starts in the wider box `(-30, 30)`, lies more than 0.5 beyond the box and is higher than the search's
//! point, 11 were `Stalled(Nonstationary)` and 55 on a wall. That is 5 of the 44 such bases of its grid (models
//! drawn in cents, one spending rate, no spend variation, averages spread evenly) and 6 of the 22 such bases of its
//! part near a limit (3,000 and 10,000 customers drawn with `ln q` or `ln p` at 10.5, 11.5 and 12.5, averages as
//! drawn): about one in six. Two more bases of the grid, where
//! the wider search did not settle the question, were `Stalled(Nonstationary)` and `Stalled(UnstableScore)`. None
//! of its 147 bases with an interior maximum was stalled.
//!
//! Both statuses refuse the checked forecasts: a point the screen stalls is `Stalled`, and a point on a wall with no
//! limit model kept is `BoxLimited`. So the blind spot changes the name of the status, not the answers. Where a
//! limit model is kept, the limit model, not this screen, names the status.
//!
//! The answer key checks the derivatives; the largest error on its 88 cases is 0.16 of the bar
//! `(64 + n) (u M + 2^-1074)` of its README, an observation on that sample, which
//! `the_derivatives_meet_their_bar_on_the_key` prints.

use super::{BOUNDS, Parameters, Wide, chi, chi_prime, log_scaled, scale, split, terms};
use crate::StallReason;
use crate::fit_screen;
pub(crate) use crate::fit_screen::Screen;
use crate::parallel;

/// The score and the Hessian of the weighted mean log likelihood in `(ln p, ln q, ln v)`.
pub(crate) type Derivatives = fit_screen::Derivatives<3>;

/// The wall margin of the wall test, in the log parameters (see the module documentation).
pub(crate) const WALL_MARGIN: f64 = 1e-5;

/// The factor of `1 + |cost|` in the gain tolerance: the search's cost-spread tolerance.
pub(crate) const GAIN_FACTOR: f64 = 1e-10;

/// The gain tolerance `tau = 1e-10 (1 + |cost|)` for the mean objective `cost` at the search's point.
pub(crate) fn tolerance(cost: f64) -> f64 {
    GAIN_FACTOR * (1. + cost.abs())
}

/// A positive number as a factor and a power of two, `factor * 2^exponent`, so that a share far below the binary64
/// range keeps its digits until it is multiplied by a large factor.
type Scaled = (f64, i32);

/// `value * share` for a positive finite `value`, rounded once in the product of the significands and once more only
/// where the result is below the normal range.
fn times(value: f64, share: Scaled) -> f64 {
    let (vs, ve) = split(value);
    scale(vs * share.0, ve + share.1)
}

/// For one row: `t = x m / (v + x m)` and `1 - t = v / (v + x m)` as [`Scaled`] numbers, and `ln(1 + A / a) =
/// ln(s m / (p (v + x m)))` and `ln(1 - A / q) = ln(s v / (q (v + x m)))`. `v + x m` is formed as `terms` forms it,
/// from the significands of `x m` and `v` on a common exponent, so that nothing overflows; `t` and `1 - t` are the
/// quotients of the two significands by it, each with its own power of two, and each logarithm is that of a quotient
/// of significands plus a multiple of `ln 2`.
fn shares(p: Parameters, x: f64, m: Wide, s: f64) -> (Scaled, Scaled, f64, f64) {
    let (ps, pe) = split(p.p);
    let (qs, qe) = split(p.q);
    let (vs, ve) = split(p.v);
    let (xs, xe) = split(x);
    let (ss, se) = split(s);
    let product = xs * m.significand;
    let ex = xe + m.exponent;
    // A shift beyond 1100 bits leaves the smaller part below every rounding error, as in `terms`.
    let shift = |value: f64, by: i32| if by > 1100 { 0. } else { scale(value, -by) };
    let (denominator, ed) = if ex >= ve {
        (product + shift(vs, ex - ve), ex)
    } else {
        (shift(product, ve - ex) + vs, ve)
    };
    (
        (product / denominator, ex - ed),
        (vs / denominator, ve - ed),
        log_scaled(
            ss * m.significand / (ps * denominator),
            se + m.exponent - pe - ed,
        ),
        log_scaled(ss * vs / (qs * denominator), se + ve - qe - ed),
    )
}

/// The score and the Hessian of the log density of one row at the parameters `p`, with `chi(q)` and `chi'(q)` given.
/// `None` when the row's terms cannot be formed.
fn row(
    p: Parameters,
    x: f64,
    m: Wide,
    chi_q: f64,
    prime_q: f64,
) -> Option<([f64; 3], [[f64; 3]; 3])> {
    let t = terms(p, x, m)?;
    let (share, rest, shape_log, rate_log) = shares(p, x, m, t.s);
    let chi_s = chi(t.s);
    // `a ln(1 + A / a)` and `q ln(1 - A / q)`: where `|A / a| <= 1/2` (or `|A / q| <= 1/2`) as `A` less the series
    // of `phi`, exactly as the search's score forms it; elsewhere from the logarithm itself, since `A` and `a phi`
    // then cancel.
    let ya = t.deviation / t.a;
    let yq = -t.deviation / p.q;
    let g = [
        if ya.abs() <= 0.5 {
            t.a * (chi_s - chi(t.a)) + t.deviation - t.shape_deviance
        } else {
            t.a * (chi_s - chi(t.a)) + t.a * shape_log
        },
        if yq.abs() <= 0.5 {
            p.q * (chi_s - chi_q) - t.deviation - t.rate_deviance
        } else {
            p.q * (chi_s - chi_q) + p.q * rate_log
        },
        t.deviation,
    ];
    let prime_s = chi_prime(t.s);
    let harmonic = (t.a / t.s) * p.q;
    let pq = t.a * (p.q * prime_s) + harmonic;
    let pv = -times(t.a, rest);
    let qv = times(p.q, share);
    let h = [
        [
            g[0] + t.a * (t.a * (prime_s - chi_prime(t.a))) - harmonic,
            pq,
            pv,
        ],
        [pq, g[1] + p.q * (p.q * (prime_s - prime_q)) - harmonic, qv],
        [pv, qv, -times(t.s, (share.0 * rest.0, share.1 + rest.1))],
    ];
    Some((g, h))
}

/// A rough time of one [`row`] in nanoseconds. It only decides how many threads the sum starts.
const ROW_COST: u64 = 300;

/// The score and the Hessian of the weighted mean log likelihood `sum f l` at the parameters `p`, over the rows
/// `(x, m, f)` of the fit's objective, summed in row order. Every entry is `NaN` when a row's terms cannot be formed.
pub(crate) fn derivatives_at(p: Parameters, rows: &[(f64, Wide, f64)]) -> Derivatives {
    let mut score = [0.; 3];
    let mut hessian = [[0.; 3]; 3];
    let chi_q = chi(p.q);
    let prime_q = chi_prime(p.q);
    let formed = parallel::try_fold(
        rows.len(),
        ROW_COST,
        |i| row(p, rows[i].0, rows[i].1, chi_q, prime_q).ok_or(()),
        |k, (g, h)| {
            let fraction = rows[k].2;
            for i in 0..3 {
                score[i] += fraction * g[i];
                for j in 0..3 {
                    hessian[i][j] += fraction * h[i][j];
                }
            }
        },
    );
    if formed.is_err() {
        return Derivatives {
            score: [f64::NAN; 3],
            hessian: [[f64::NAN; 3]; 3],
        };
    }
    Derivatives { score, hessian }
}

/// [`derivatives_at`] at `z = (ln p, ln q, ln v)`.
pub(crate) fn derivatives(z: [f64; 3], rows: &[(f64, Wide, f64)]) -> Derivatives {
    derivatives_at(Parameters::from_log(z), rows)
}

/// What the screen says about a search's point (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// The search met its stopping rule and the Newton screen passes on all three coordinates.
    Interior,
    /// The wall test passes.
    Wall,
    /// Neither, for this reason.
    Stalled(StallReason),
}

/// The screen's verdict at the search's point `z`, with its mean objective `cost` and whether the search met its
/// stopping rule, `converged`, on the rows of the fit's objective.
pub(crate) fn screen(
    z: [f64; 3],
    cost: f64,
    converged: bool,
    rows: &[(f64, Wide, f64)],
) -> Verdict {
    if !cost.is_finite() {
        return Verdict::Stalled(StallReason::NonfiniteObjective);
    }
    decide(z, &derivatives(z, rows), converged, tolerance(cost))
}

/// The steps 2 to 4 of the screen from the derivatives `d` at `z` and the gain tolerance `tau`.
pub(crate) fn decide(z: [f64; 3], d: &Derivatives, converged: bool, tau: f64) -> Verdict {
    let newton = fit_screen::newton(z, d, &[0, 1, 2], BOUNDS, tau);
    if converged && newton == Screen::Pass {
        Verdict::Interior
    } else if fit_screen::on_a_wall(z, d, BOUNDS, WALL_MARGIN, tau) {
        Verdict::Wall
    } else if !converged {
        Verdict::Stalled(StallReason::SolverExhausted)
    } else if matches!(newton, Screen::NotFinite | Screen::Unreliable) {
        Verdict::Stalled(StallReason::UnstableScore)
    } else {
        Verdict::Stalled(StallReason::Nonstationary)
    }
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/gamma_gamma_screen_checks.rs"]
pub(super) mod tests;
