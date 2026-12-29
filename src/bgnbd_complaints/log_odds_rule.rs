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
//! A quadrature rule for `E[f(X)]`, `X ~ Beta(p, q)`, over the log odds `y = ln(X / (1 - X))`, for the steep functions
//! `f` of a complaints forecast: products of `(1 + z X)^(-m)` with large `z` or `m`.
//!
//! The density of `y` is smooth for all shapes, and the trapezoidal rule converges exponentially on it. Its error for
//! the density itself is known: with the step `h` the sum differs from one by at most
//! `2 sum_k |Gamma(p + i w) Gamma(q - i w) / (Gamma(p) Gamma(q))|` over `w = 2 pi k / h`, the characteristic function
//! of `y` there. The rest of `f` is analytic for `|Im y| < pi / 2` and at most one there in absolute value, but it can
//! move the law and make it narrower. [`largest_step`] solves for the step at which the first term for the narrowest
//! law is lost in rounding. This is derived here.
//!
//! Small shapes have a long tail, `e^(p y)` on the left. The points are therefore equal steps in a variable `s` with
//! `y = s - e^(-(s - low)) + e^(s - high)`, with `low` and `high` beyond the places where the density and `f` turn, so
//! that a tail of any length takes a few dozen points.
//!
//! A step for a narrow law and a wide range of log odds could need more points than there is memory. They are counted
//! before any is formed, and a law that needs more than [`MOST_POINTS`] is refused.
//!
//! All densities are taken relative to the one at the mode and the weights are divided by their sum, so that no gamma
//! function enters. The rule is calculated twice, on two sets of points that lie between each other. The two sums have
//! opposite errors, and they must agree within [`AGREEMENT`]. If they do not, the step is halved.

use crate::Error;
use crate::beta_binomial::ln1pm;

/// The largest relative difference between the sums on the two sets of points.
const AGREEMENT: f64 = 1.0 / (1u64 << 44) as f64;
/// The most times the step is halved.
const HALVINGS: u32 = 4;
/// The most points of a rule. A law near this limit has a shape of about `1e8` or more, and `f` moves it over a wide
/// range.
const MOST_POINTS: i64 = 1 << 20;
/// Points at which a term is below `e^(-CUT)` of the sum are left out.
const CUT: f64 = 38.0;

/// How the two shares `near + far = 1` change when the log odds of `near` rise by `d >= 0`: with
/// `w = near + far e^(-d)`, `w - 1`, `w`, and minus the changes of `ln near` and `ln far`, which are `ln w` and
/// `ln(far + near e^d)`. Each is formed without cancellation.
#[inline]
pub(super) fn moved(near: f64, far: f64, d: f64) -> (f64, f64, f64, f64) {
    let g = far * (-d).exp_m1();
    let (w, l) = if g > -0.5 {
        (1.0 + g, g.ln_1p())
    } else {
        let w = near + far * (-d).exp();
        (w, w.ln())
    };
    // `e^d` overflows beyond 709, where `far` has long been negligible.
    let fall = if d < 700.0 {
        (near * d.exp_m1()).ln_1p()
    } else {
        d + l
    };
    (g, w, l, fall)
}

/// A beta law seen from its mode in the log odds.
struct Law {
    p: f64,
    q: f64,
    /// The mode as `x` and as `1 - x`.
    x: f64,
    u: f64,
}

impl Law {
    fn new(p: f64, q: f64) -> Self {
        // `p / q` first, so that no sum overflows.
        let (x, u) = (1.0 / (1.0 + q / p), 1.0 / (1.0 + p / q));
        Self { p, q, x, u }
    }
    /// ln of the density at the log odds `d` above the mode, relative to the mode.
    fn height(&self, d: f64) -> f64 {
        let Self { p, q, x, u } = *self;
        let (a, b) = (u * (-d).exp_m1(), x * d.exp_m1());
        if a.abs() <= 0.5 && b.abs() <= 0.5 {
            // The first-order terms of `-p ln(1 + a) - q ln(1 + b)` add to a product of small numbers.
            let s = (0.5 * d).sinh();
            -(p * u * (4.0 * s * s) + p * ln1pm(a) + q * ln1pm(b))
        } else if d >= 0.0 {
            let (_, _, l, fall) = moved(x, u, d);
            -p * l - q * fall
        } else {
            let (_, _, l, fall) = moved(u, x, -d);
            -p * fall - q * l
        }
    }
    /// `x` and `1 - x` at the log odds `d` above the mode.
    fn shares(&self, d: f64) -> (f64, f64) {
        if d >= 0.0 {
            let (_, w, _, _) = moved(self.x, self.u, d);
            (self.x / w, self.u * (-d).exp() / w)
        } else {
            let (_, w, _, _) = moved(self.u, self.x, -d);
            (self.x * d.exp() / w, self.u / w)
        }
    }
    /// The distance from the mode, to the side `sign`, at which the density is `e^(-cut)` of the one at the mode.
    fn reach(&self, sign: f64, cut: f64) -> f64 {
        let mut far = 1e-3 / self.p.min(self.q).max(1.0).sqrt();
        while self.height(sign * far) > -cut && far < 1e300 {
            far *= 2.0;
        }
        let mut near = 0.5 * far;
        for _ in 0..12 {
            let middle = 0.5 * (near + far);
            if self.height(sign * middle) > -cut {
                near = middle;
            } else {
                far = middle;
            }
        }
        far
    }
}

/// The step at which the trapezoidal rule is right to `e^(-CUT)` for a beta law whose smaller shape is `p`: `2 pi / w`
/// with `ln |Gamma(p + i w) / Gamma(p)| = -CUT` for the leading terms of Stirling's series, whose left side is
/// `p ln(1 + w^2 / p^2) / 2 - w atan(w / p)`.
fn largest_step(p: f64) -> f64 {
    // The start is too large, and Newton's method on a convex function stays on that side.
    let mut w = (2.0 * CUT * p).sqrt() + CUT;
    for _ in 0..12 {
        let angle = (w / p).atan();
        w -= (w * angle - 0.5 * p * (w / p).powi(2).ln_1p() - CUT) / angle;
    }
    2.0 * std::f64::consts::PI / w
}

/// The first half step at which `reached` holds, which it does from there on.
///
/// # Errors
///
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) when it is [`MOST_POINTS`] or more away from the start.
fn first_point(reached: impl Fn(i64) -> bool) -> Result<i64, Error> {
    let (mut before, mut at) = (-MOST_POINTS, MOST_POINTS);
    if reached(before) || !reached(at) {
        return Err(Error::work_limit(
            "A beta law of this forecast is too narrow for its range of values.",
        ));
    }
    while at - before > 1 {
        let middle = before + (at - before) / 2;
        if reached(middle) {
            at = middle;
        } else {
            before = middle;
        }
    }
    Ok(at)
}

/// The exponents of `f` in `(1 + z X)^(-left)` and in `(1 + z (1 - X))^(-right)`, and the largest `z`.
#[derive(Clone, Copy)]
pub(super) struct Steepness {
    pub(super) left: f64,
    pub(super) right: f64,
    pub(super) z: f64,
    /// A bound of ln of the largest value of `f` over its smallest: the sum of `exponent ln(1 + z)` over its factors.
    pub(super) fall: f64,
}

/// The points of a rule as `x` and as `1 - x`, and their weights.
#[derive(Default)]
pub(super) struct Rule {
    pub(super) x: Vec<f64>,
    pub(super) rest: Vec<f64>,
    pub(super) weights: Vec<f64>,
}

/// The rule for `X ~ Beta(p, q)` and functions of the given steepness. It keeps every point that can matter to
/// `E[f(X)]`, except in a tail where the density is below `e^(-least)` of the one at the mode.
///
/// # Errors
///
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) when the two sums do not agree at the
/// smallest step, and [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) when it needs more than [`MOST_POINTS`].
pub(super) fn log_odds_rule(p: f64, q: f64, f: Steepness, least: f64) -> Result<Rule, Error> {
    rule_with_step(p, q, f, least, largest_step)
}

/// [`log_odds_rule`] with the first step from `first_step` of the largest curvature.
fn rule_with_step(
    p: f64,
    q: f64,
    f: Steepness,
    least: f64,
    first_step: impl Fn(f64) -> f64,
) -> Result<Rule, Error> {
    let law = Law::new(p, q);
    let mode = p.ln() - q.ln();
    let turn = if f.left + f.right > 0.0 {
        f.z.min(f64::MAX).ln_1p()
    } else {
        0.0
    };
    // The ends, as distances from the mode.
    let end = |sign: f64, exponent: f64| {
        if exponent == 0.0 {
            return law.reach(sign, CUT);
        }
        let (own, p, q) = if sign < 0.0 {
            (p, p, q + exponent)
        } else {
            (q, p + exponent, q)
        };
        // The other shape grows by the exponent. The move that is left is taken as at most the turn. The slope of `f`
        // in the log odds is at most its exponent, so a shape larger than that also bounds the move.
        let limit = if own > exponent {
            turn.min(-(-exponent / own).ln_1p())
        } else {
            turn
        };
        let shift = sign * ((p.ln() - q.ln()) - mode);
        let steep = shift + limit + Law::new(p, q).reach(sign, CUT);
        // `f` changes by at most a factor `e^fall`, so where the density is below `e^(-CUT - fall)` nothing is left.
        steep.min(law.reach(sign, least.min(CUT + f.fall)))
    };
    let (left, right) = (end(-1.0, f.left), end(1.0, f.right));
    // `f` falls or rises with `X`, so it moves the law to one side only: the shapes become at most `(p, q + left)` or
    // `(p + right, q)`. The curvature of ln of a beta density in the log odds is at its mode at most the smaller shape.
    // That of `ln(1 + z x)` is a difference of two values, `ln(1 + z)` apart, of the logistic density, whose slope is
    // below 1/10. So a large exponent of a small `z` bends the law by less than a tenth of the fall of `f`.
    let bend = |exponent: f64| exponent.min(f.fall);
    let curvature = p.min(q + bend(f.left)).max(q.min(p + bend(f.right)));
    let mut step = first_step(curvature);
    // Beyond these places the integrand is an exponential: the density turns where the smaller share is about
    // `1 / (p + q)`, and `f` between `1 / z` and `1 / (exponent z)`.
    let quiet = |exponent: f64| 4.0 + (p + q).ln_1p().max(exponent.ln_1p() + turn);
    let (low, high) = (-quiet(f.left), quiet(f.right));
    let start = mode.clamp(low, high);
    for _ in 0..=HALVINGS {
        // The point `j` half steps from the start: its distance from the mode, and `dy / ds`.
        let place = |j: i64| {
            let s = j as f64 * (0.5 * step);
            let (before, after) = ((low - start - s).exp(), (start - high + s).exp());
            ((start - mode) + s - before + after, 1.0 + before + after)
        };
        // The points are those from the left end to the first one beyond the right end.
        let first = first_point(|j| place(j).0 >= -left)?;
        let last = first_point(|j| place(j).0 > right)?;
        let mut rule = Rule::default();
        let count = ((last - first) / 2 + 1) as usize;
        for points in [&mut rule.x, &mut rule.rest, &mut rule.weights] {
            points.reserve_exact(count);
        }
        let (mut whole, mut between) = (0.0, 0.0);
        for j in (first..=last.min(0)).rev().chain(first.max(1)..=last) {
            let (d, slope) = place(j);
            let weight = slope * law.height(d).exp();
            if j % 2 == 0 {
                let (x, rest) = law.shares(d);
                rule.x.push(x);
                rule.rest.push(rest);
                rule.weights.push(weight);
                whole += weight;
            } else {
                between += weight;
            }
        }
        if (whole - between).abs() <= AGREEMENT * whole && whole.is_finite() {
            for weight in &mut rule.weights {
                *weight /= whole;
            }
            return Ok(rule);
        }
        step *= 0.5;
    }
    Err(Error::precision(
        "The quadrature rule of a beta law did not converge.",
    ))
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/bgnbd_complaints_rule_checks.rs"]
mod checks;
