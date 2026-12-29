//! Gamma-gamma repeat-purchase spending, with bounded unpenalized maximum likelihood.
//!
//! Richard Colombo and Weina Jiang, 1999, "A stochastic RFM model",
//! Journal of Interactive Marketing 13(3), 2-12,
//! DOI 10.1002/(SICI)1520-6653(199922)13:3<2::AID-DIR1>3.0.CO;2-H (not opened).
//! Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee, 2005,
//! "RFM and CLV: Using Iso-Value Curves for Customer Base Analysis", Journal of
//! Marketing Research 42(4), 415-430,
//! <https://doi.org/10.1509/jmkr.2005.42.4.415>, for the density of a
//! customer's average spend (equation 3 on page 419), its conditional mean
//! (equation 4 on page 419), and the independence of spend and frequency.
//! Peter S. Fader and Bruce G. S. Hardie, 2013, "The Gamma-Gamma Model of
//! Monetary Value", the authors' technical note, not peer reviewed: equations
//! 1a and 1b (the density of the average), 3 (the population mean) and 5 (the
//! conditional mean),
//! <https://www.brucehardie.com/notes/025/gamma_gamma.pdf>.
//! Symbols: the 2013 note writes the shape and rate of the customer-rate
//! distribution as `q` and `gamma`, and a customer's average spend over `x`
//! transactions as `z-bar`; this crate names the rate [`v`](Parameters::v) and
//! the average [`m`](History::m), while [`p`](Parameters::p),
//! [`q`](Parameters::q) and [`x`](History::x) keep their names.
//! Amounts are caller-prepared positive repeat-purchase averages in a single unit.
//! Frequency and latent spending level must be independent; spending is stationary.
//! A fit can qualify on a small base long before its spending estimates are
//! reliable; check held-out spending before relying on them.
//!
//! # Accuracy of `log_likelihood`
//!
//! [`log_likelihood`] evaluates equation 1b in a form, derived here, in which no
//! term is much larger than the result, so a large `p * x` or `q` costs no
//! accuracy. For example, `p = 1e4`, `q = 1 + 1e-9`, `v = 1e-8`, `x = 4e9` and
//! `m = 2` give `p * x = 4e13`; the binary64 number nearest to a 60-digit
//! evaluation of the log density is -10.596684742422346.
//!
//! ```
//! use marketing::gamma_gamma::{History, Parameters, log_likelihood};
//! let parameters = Parameters { p: 1e4, q: 1.0 + 1e-9, v: 1e-8 };
//! let l = log_likelihood(parameters, History::new(4_000_000_000, 2.0))?;
//! assert!((l + 10.596684742422346).abs() < 1e-14);
//! # Ok::<(), marketing::Error>(())
//! ```
//!
//! Observed on the answer key in the crate's repository
//! (`tests/fixtures/gamma_gamma_precision/`, 8,113 synthetic cases computed by two
//! independent routes at 60 digits or more): shapes from 1e-200 to the largest
//! binary64 number, repeat counts up to 4,294,967,295, amounts and rates from the
//! smallest subnormal number to the largest number, and averages at the mode of
//! large shapes. Every one of the 7,773 values inside the binary64 range was
//! answered with an absolute error of at most `11 * 2^-53 * (1 + |l| + |ln m| +
//! |ln v|)`, where `l` is the value; the tests allow 32 times `2^-53` times that
//! sum. The other 340 values are outside the binary64 range and are refused.
//! This is an observation on that sample, not a proof. [`fit`] sums the same
//! terms.
//!
//! ```
//! use marketing::gamma_gamma::{Parameters, conditional_mean, population_mean};
//! let parameters = Parameters { p: 2.0, q: 3.0, v: 4.0 };
//! assert!((population_mean(parameters)? - 4.0).abs() < 1e-12);
//! assert!((conditional_mean(parameters, 1, 2.0)? - 3.0).abs() < 1e-12);
//! # Ok::<(), marketing::Error>(())
//! ```
//!
//! # The status of a fit
//!
//! [`Fit::status`] says what the fit returns, as a [`FitStatus`]. The search of [`fit`] (its starts, the Nelder-Mead
//! search in the box `(-12, 12)` of the normalized log parameters and the Newton polish) decides the returned point
//! alone; the status is decided after it, from that point and from the two limit models of [`LimitModel`], in this
//! order:
//!
//! 1. `NotIdentified` when every history of positive weight has the same average `m`. Calculated averages that
//!    [differ by rounding alone](crate::panel#predictor-precision) are the same, and typed ones when they are equal.
//!    One history of positive weight is such a case. The likelihood then has no maximum: it rises
//!    without bound toward the point mass at that average, where every purchase of every customer has that value,
//!    and the two limit models forecast differently for a history with another average. No limit model is kept.
//! 2. The fit fits the two limit models, a common spend rate and no spend variation, on the amounts and weights as
//!    the caller gave them (not divided by the monetary scale): each has a closed-form center and a shape that
//!    solves a one-dimensional equation over `ln` shape in `(-40, 40)`, wider than the search box. It compares them
//!    with the total of the search's point:
//!    - `BoxLimited` when a limit model whose shape lies at an end of that range has a total strictly above the
//!      search's total: the likelihood rises beyond the box, toward a point or a limit that the fit does not hold.
//!    - Otherwise the leader is no spend variation when its total exceeds the rounded threshold
//!      `t + 1e-10 (W + |t|)` for common-rate total `t` and total weight `W`, and the common rate otherwise (or the only one inside its range).
//!      When the leader's total is strictly above the search's total: `AtModelLimit(CommonSpendRate)` or
//!      `AtModelLimit(NoSpendVariation)` when the leader is a local maximum of the full model by the test of its
//!      first-order term `T` (`T < 0`), and `BoxLimited` when the test does not show it (`T >= 0`, or `T` not a
//!      number). In the second case a finite point of the full model lies above the search's point, and with `T > 0`
//!      one lies above the leader, and the search did not reach it; the status is `BoxLimited` whether the search's
//!      point lies on a wall of the box or the screen of rule 4 would accept it as an interior maximum, because the fit
//!      then knows of a higher point than the one it returns. (Observed on the 264 gamma-gamma bases of the crate's
//!      repository that the ignored test `status_against_unconstrained_search_flags` fits: each of the 6 whose leader
//!      rises inward has its search's point on a wall, so the second case did not occur there.)
//!    - Otherwise no limit model is kept, and the search's point is judged by rules 3 and 4.
//! 3. `Stalled(NonfiniteObjective)` when the search's objective or the total log likelihood at its point is not
//!    finite.
//! 4. The screen of the search's point, with the exact score and Hessian: `InteriorMaximum` when the search met its
//!    stopping rule and the Newton screen passes on all three coordinates; otherwise `BoxLimited` when the wall test
//!    passes (a coordinate within `1e-5` of a wall, the score pointing out of the box there, and the Newton screen
//!    passing on the others); otherwise `Stalled` with `SolverExhausted` when the search did not meet its stopping
//!    rule, `UnstableScore` when a derivative is not finite or the crate's Cholesky solver refuses minus the Hessian
//!    as too ill-conditioned, and `Nonstationary` otherwise.
//!
//! The limit models, their fits, the test term `T`, the identification rule and the choice between the limit models
//! and the search's point are derived in the source file `src/gamma_gamma/limits.rs` of this crate, and the exact
//! derivatives, the Newton screen and the wall test in `src/gamma_gamma/screen.rs`.
//!
//! What the fit returns under each status. [`Fit::parameters`] are always the search's point, and
//! [`Fit::search_log_likelihood`] is its total. They are estimates under `InteriorMaximum` only. Under `AtModelLimit`
//! the estimates are those of [`Fit::limit_model`], the kept limit model with its own parameters in the caller's
//! amount unit, and [`Fit::parameters`] are where the search stopped, on the way to that limit or on a wall.
//! [`Fit::log_likelihood`] is the total of what the fit keeps: the limit model's under `AtModelLimit` and the
//! search's otherwise. [`Fit::converged`] is `true` exactly at `InteriorMaximum`. The checked means
//! [`Fit::population_mean`] and [`Fit::conditional_mean`] answer at `InteriorMaximum` from [`Fit::parameters`] and at
//! `AtModelLimit` from the kept limit model, with a warning that names the limit ("Means at a model limit" below), and
//! refuse at `BoxLimited`, `NotIdentified` and `Stalled` with a message that names the status.
//!
//! The limit models are fitted on the caller's amounts because the search's total is formed there too: the fit
//! evaluates it with the returned parameters on the amounts as given. In the model,
//! multiplying amounts by `k > 0` shifts the total log likelihood by `-W ln k`.
//! Changing amount or weight units can affect rounding, overflow, the search and
//! the choice of model. Even power-of-two scaling can round subnormal inputs or totals.
//!
//! # What the status does not show
//!
//! A kept limit model is a local maximum strictly above the search's point, and an interior maximum is a point the
//! screen accepts; a higher maximum elsewhere, which neither the search nor the limit models reach, is not excluded.
//! Observed on 300 unseen synthetic bases (every fourth of 1,200 bases across six families, seed `20261206`,
//! `tools/reference/gamma_gamma_limit_forecasts/oracle.py` in the crate's repository): an independent 24-start search
//! with 40-digit Newton polish, Hessian eigenvalue checks and 40-digit closed-form limit checks found 0 wrong
//! statuses (0 of 44 `AtModelLimit(CommonSpendRate)`, 0 of 115 `AtModelLimit(NoSpendVariation)`, 0 of 141
//! `InteriorMaximum`); an observation on that sample and a lower bound. The wall test reads the sign of the score at
//! a coordinate on a wall; on a ridge toward a limit, where a coordinate on the wall moves together with a free one,
//! the score there can point into the box while the likelihood rises out of it, and the point is then
//! `Stalled(Nonstationary)` rather than `BoxLimited`. Both refuse the checked means.
//!
//! # What each status means for the user
//!
//! - `InteriorMaximum`: the likelihood has a maximum inside the search box, and [`Fit::parameters`] are the estimates.
//!   The checked means are those of [`population_mean`] and [`conditional_mean`] at them, and carry no warning.
//! - `AtModelLimit(CommonSpendRate)`: the averages vary across customers no more than the variation of single purchases
//!   explains, so the data fit best a model in which every customer has the same expected spend per purchase. The
//!   checked means answer from [`LimitModel::CommonSpendRate`], with the warning: every customer, new or known, has
//!   the expected spend `p / rate`, whatever the customer's own average.
//! - `AtModelLimit(NoSpendVariation)`: the data fit best a model in which all of a customer's purchases have
//!   one value, as when every customer pays one price each time (a subscription plan, a fixed price). The checked means
//!   answer from [`LimitModel::NoSpendVariation`], with the warning: a known customer's expected spend is the
//!   customer's own average, and a new customer's is the mean of the customers' values, `scale / (q - 1)`, which exists
//!   only when `q > 1`.
//! - `BoxLimited`: the likelihood rises beyond the search box toward a point or a limit that the fit does not hold.
//!   The checked means refuse.
//! - `NotIdentified`: every customer of positive weight has the same average within rounding; the data fix it and
//!   nothing about how spending varies. The checked means refuse; the average itself is the only estimate.
//! - `Stalled`: the search ended at a point that is neither a maximum nor on a wall, or where the likelihood or its
//!   derivatives could not be evaluated reliably. The checked means refuse.
//!
//! A fit of six subscribers, each paying one plan price every time, keeps the limit model of no spend variation; a
//! known customer's mean is that customer's own price, and both means carry the warning (observed on Linux x86-64):
//!
//! ```
//! use marketing::gamma_gamma::{History, LimitModel, fit};
//! use marketing::{FitStatus, ModelLimit};
//! // (repeat purchases, average amount) of each subscriber.
//! let histories = [
//!     History::new(3, 9.99),
//!     History::new(12, 9.99),
//!     History::new(1, 14.99),
//!     History::new(6, 19.99),
//!     History::new(2, 14.99),
//!     History::new(24, 29.99),
//! ];
//! let attempt = fit(&histories)?;
//! assert_eq!(attempt.status(), FitStatus::AtModelLimit(ModelLimit::NoSpendVariation));
//! let known = attempt.conditional_mean(3, 9.99)?;
//! assert_eq!((known.mean, known.warning), (9.99, Some(ModelLimit::NoSpendVariation)));
//! let new = attempt.population_mean()?;
//! assert_eq!(new.warning, Some(ModelLimit::NoSpendVariation));
//! match attempt.limit_model() {
//!     Some(LimitModel::NoSpendVariation { q, scale, .. }) => assert_eq!(new.mean, scale / (q - 1.0)),
//!     other => panic!("{other:?}"),
//! }
//! assert!((new.mean - 16.642).abs() < 1e-3);
//! # Ok::<(), marketing::Error>(())
//! ```
//!
//! # Means at a model limit
//!
//! Under `AtModelLimit` the checked means are those of the kept limit model, from its own parameters
//! ([`Fit::limit_model`]), with [`FitMean::warning`] set to the limit. They are derived here from the means of the full
//! model, which the free functions evaluate: the expected spend per purchase of a customer with `x` repeat purchases
//! of average `m` is `p (v + x m) / (p x + q - 1)`, and that of a new customer `p v / (q - 1)` for `q > 1`
//! (equations 5 and 3 of the 2013 note, as cited above), each taken along the path to the limit with the limit
//! model's parameters held fixed.
//!
//! - A common spend rate: `q -> inf` with `v = q / rate`. The conditional mean is
//!   `(p / rate) (1 + x m rate / q) / (1 + (p x - 1) / q)`, which tends to `p / rate` and differs from it by
//!   `(p / rate) (x m rate - p x + 1) / q` to first order in `1 / q`; the population mean is `(p / rate) q / (q - 1)`,
//!   which tends to `p / rate` too and exists along the whole path from `q > 1` on. So both means are `p / rate`, the
//!   mean of a purchase gamma with shape `p` and the common rate, for every customer and every history: when the
//!   customers do not differ, a customer's own purchases say nothing about the next one. The fit's limit model has
//!   `rate = p / c` with `c` the purchase-weighted mean `sum w x m / sum w x` of the averages, so this mean is `c`
//!   to within two roundings beyond those of `c`.
//! - No spend variation: `p -> inf` with `v = scale / p`. The conditional mean is
//!   `(scale + p x m) / (p x + q - 1) = m + (scale - (q - 1) m) / (p x + q - 1)`, which tends to the customer's own
//!   average `m` for every `q`, at a rate of `1 / p`: when all of a customer's purchases have one value, the average of
//!   any number of them is that value. The population mean is `p v / (q - 1) = scale / (q - 1)` at every point of the
//!   path, the mean of the inverse gamma law of the customers' values; it exists only when `q > 1`, as it does for the
//!   full model, and for `q <= 1` the mean of a new customer is infinite. The careful option is taken there: the
//!   population mean refuses ("The gamma-gamma fit is AtModelLimit(NoSpendVariation) with q <= 1: ..."), and the
//!   conditional mean, which exists, answers.
//!
//! The means do not use [`Fit::parameters`], the point where the search stopped on its way to the limit or on a wall:
//! along the path the means move with the distance to the limit, so the means at that point would depend on where the
//! search stopped.
//!
//! Accuracy (derived here). `p / rate` is one division of two binary64 numbers, rounded once. `scale / (q - 1)`
//! rounds `q - 1` once for `q > 2` and not at all for `1 < q <= 2` (Sterbenz's lemma), and the quotient once, so it
//! lies within `2 * 2^-53` of the limit model's value relative to it, or within `2^-1074` where it is below the
//! normal range. The conditional mean of no spend variation is `m` as given. A mean above the binary64 range, or one
//! that rounds to zero, is refused with "mean overflowed or underflowed". The answer key in
//! `tests/fixtures/gamma_gamma_limit_forecasts` of the crate's repository checks these means at given limit models by
//! two routes (the closed forms above, and the full model's means far along the path), and at the limit models that
//! the fit keeps on synthetic bases in dollars and cents, subscription prices, prices with `q` below one and between
//! one and two, and amounts, weights and repeat counts at the ends of their ranges.
//!
//! What the warning means. The data reach the boundary of gamma-gamma, and the mean assumes that the simpler model
//! holds. The fit compares only the end of its search with the limit models ("The status of a fit"), so a limit can
//! be reported where a higher maximum exists that neither the search nor the limit models reach, and the mean can then
//! differ much from that of the higher maximum. This crate has not measured how well such a mean predicts
//! later spending, and states no accuracy claim for it.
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

use crate::Error;
use crate::cholesky;
use crate::close_fit::{self, typed_shape_is_at_most_one};
use crate::experiment::typed::whole_steps;
use crate::optimizer;
use crate::parallel;
use crate::{FitStatus, ModelLimit, StallReason};

mod limit_forecast;
mod limits;
mod screen;

const BOUNDS: (f64, f64) = (-12., 12.);
const STARTS: [[f64; 3]; 4] = [[1., 2., 1.], [2., 4., 2.], [0.5, 0.5, 1.], [4., 1., 0.5]];
const GRADIENT_STEP: f64 = 1e-4;

/// Gamma shapes `p`, `q` and rate-hyperdistribution rate `v`. All must be positive finite.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Parameters {
    /// Gamma shape of transaction amounts conditional on a customer rate.
    pub p: f64,
    /// Gamma shape of the population distribution of customer rates.
    pub q: f64,
    /// Gamma rate of the population distribution of customer rates, in amount units.
    pub v: f64,
}
impl Parameters {
    /// Check that `p`, `q` and `v` are all positive and finite.
    pub fn validate(self) -> Result<(), Error> {
        if [self.p, self.q, self.v]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
        {
            Ok(())
        } else {
            Err(input("parameters p, q and v must be positive and finite"))
        }
    }
    fn from_log(z: [f64; 3]) -> Self {
        let [p, q, v] = z.map(f64::exp);
        Self { p, q, v }
    }
}

/// `m` averages exactly the `x` repeat purchases, excluding the acquisition purchase.
/// A weight pools identical customers, not purchases. Zero-weight rows still validate.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct History {
    /// Positive number of repeat purchases after acquisition.
    pub x: u32,
    /// Positive average amount over exactly these repeat purchases.
    pub m: f64,
    /// Finite nonnegative customer pooling weight.
    #[cfg_attr(feature = "serde", serde(default = "crate::unit_weight"))]
    pub weight: f64,
}
impl History {
    /// Construct a repeat history with unit customer weight.
    pub fn new(x: u32, m: f64) -> Self {
        Self { x, m, weight: 1. }
    }
    /// The same history with frequency weight `weight`, for a fit of pooled histories.
    pub fn with_weight(self, weight: f64) -> Self {
        Self { weight, ..self }
    }
    /// Check that `x` is positive, that `m` is positive and finite, and that the
    /// weight is finite and nonnegative.
    pub fn validate(self) -> Result<(), Error> {
        validate_observation(self.x, self.m)?;
        if !self.weight.is_finite() || self.weight < 0. {
            return Err(input("pooling weight must be finite and nonnegative"));
        }
        Ok(())
    }
}
fn input(message: &'static str) -> Error {
    crate::Error::invalid(message)
}
fn validate_observation(x: u32, m: f64) -> Result<(), Error> {
    if x == 0 || !m.is_finite() || m <= 0. {
        return Err(input(
            "repeat frequency must be positive and its average must be positive finite; use population_mean for new customers",
        ));
    }
    Ok(())
}
fn finite_positive(value: f64) -> Result<f64, Error> {
    if value.is_finite() && value > 0. {
        Ok(value)
    } else {
        Err(crate::Error::out_of_range("mean overflowed or underflowed"))
    }
}
fn logadd(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

// Derived here: an evaluation of equation 1b of the 2013 note (equation (3) of
// Fader, Hardie and Lee 2005, "RFM and CLV", p. 419) that keeps every term small. With
// a = p x, s = a + q and t = x m / (v + x m), the log density is
//   -ln m - ln B(a, q) + a ln t + q ln(1 - t).
// Write ln Gamma(z) = (z - 1/2) ln z - z + ln sqrt(2 pi) + omega(z) for a, q
// and s. The terms of size z ln z then cancel exactly, and what is left is
//   -ln m + (ln a + ln q - ln s) / 2 - ln sqrt(2 pi)
//     + omega(s) - omega(a) - omega(q) - a phi(y_a) - q phi(y_q),
// with phi(y) = y - ln(1 + y) >= 0, y_a = s t / a - 1 = A / a,
// y_q = s (1 - t) / q - 1 = -A / q and A = x (q m - p v) / (v + x m).
// A is formed from an error-free difference of the two products, so no term
// is larger than the result by more than a factor of about ln m, ln v or the
// result itself. statrs's ln_beta, which subtracts ln Gamma values of size
// p x ln(p x), lost about p x ln(p x) units in the last place here.

/// A positive finite number as a significand in `[1, 2)` and a binary exponent,
/// so that products of amounts never overflow or underflow.
#[derive(Debug, Clone, Copy)]
struct Wide {
    significand: f64,
    exponent: i32,
}
impl Wide {
    fn new(value: f64) -> Self {
        let (significand, exponent) = split(value);
        Self {
            significand,
            exponent,
        }
    }
    fn divide(self, divisor: f64) -> Self {
        let (s, e) = split(divisor);
        let mut significand = self.significand / s;
        let mut exponent = self.exponent - e;
        if significand < 1. {
            significand *= 2.;
            exponent -= 1;
        }
        Self {
            significand,
            exponent,
        }
    }
    fn ln(self) -> f64 {
        log_scaled(self.significand, self.exponent)
    }
    /// The number as a binary64 value, rounded once; infinite or zero outside the binary64 range.
    fn value(self) -> f64 {
        scale(self.significand, self.exponent)
    }
    /// `self / other`, rounded once in the significand.
    fn over(self, other: Wide) -> Self {
        let mut significand = self.significand / other.significand;
        let mut exponent = self.exponent - other.exponent;
        if significand < 1. {
            significand *= 2.;
            exponent -= 1;
        }
        Self {
            significand,
            exponent,
        }
    }
    /// `self * factor` for a positive finite `factor`, rounded once in the significand.
    fn times(self, factor: f64) -> Self {
        let (s, e) = split(factor);
        let mut significand = self.significand * s;
        let mut exponent = self.exponent + e;
        if significand >= 2. {
            significand *= 0.5;
            exponent += 1;
        }
        Self {
            significand,
            exponent,
        }
    }
}
/// `ln(s * 2^e)` for a positive significand `s`.
fn log_scaled(significand: f64, exponent: i32) -> f64 {
    significand.ln() + f64::from(exponent) * std::f64::consts::LN_2
}
/// `2^k` for `-1022 <= k <= 1023`.
fn power_of_two(k: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}
/// `x * 2^k`, rounded once, as in C's `scalbn`.
fn scale(mut x: f64, mut k: i32) -> f64 {
    if k > 1023 {
        x *= power_of_two(1023);
        k -= 1023;
        if k > 1023 {
            x *= power_of_two(1023);
            k = (k - 1023).min(1023);
        }
    } else if k < -1022 {
        // Step by 2^-969 so that no intermediate result is rounded as a subnormal.
        x *= power_of_two(-969);
        k += 969;
        if k < -1022 {
            x *= power_of_two(-969);
            k = (k + 969).max(-1022);
        }
    }
    x * power_of_two(k)
}
/// A finite nonzero `x` as `s * 2^e` with `1 <= |s| < 2`, exactly.
fn split(x: f64) -> (f64, i32) {
    debug_assert!(x.is_finite() && x != 0.);
    let (x, bias) = if x.abs() < f64::MIN_POSITIVE {
        (x * power_of_two(64), -64)
    } else {
        (x, 0)
    };
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let significand = f64::from_bits((bits & !(0x7ff << 52)) | (1023 << 52));
    (significand, exponent + bias)
}

const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;
/// `B_2k / (2k (2k - 1))` for k = 1 to 10: the Stirling series of `omega`.
const STIRLING: [f64; 10] = [
    1. / 12.,
    -1. / 360.,
    1. / 1260.,
    -1. / 1680.,
    1. / 1188.,
    -691. / 360_360.,
    1. / 156.,
    -3617. / 122_400.,
    43_867. / 244_188.,
    -174_611. / 125_400.,
];
/// `B_2k / (2k)` for k = 1 to 8: the asymptotic series of `digamma(z) - ln z`.
const DIGAMMA: [f64; 8] = [
    1. / 12.,
    -1. / 120.,
    1. / 252.,
    -1. / 240.,
    1. / 132.,
    -691. / 32_760.,
    1. / 12.,
    -3617. / 8160.,
];
/// `ln(1 + 1/z)` without overflow for a tiny `z`.
fn log1p_reciprocal(z: f64) -> f64 {
    if z >= 1. {
        (1. / z).ln_1p()
    } else {
        z.ln_1p() - z.ln()
    }
}
/// `ln Gamma(z) - (z - 1/2) ln z + z - ln sqrt(2 pi)` for positive finite `z`.
/// Below 7 it steps up with `omega(z) = omega(z + 1) + (z + 1/2) ln(1 + 1/z) - 1`;
/// from 7 on it sums ten terms of the Stirling series.
fn omega(mut z: f64) -> f64 {
    let mut total = 0.;
    while z < 7. {
        total += (z + 0.5) * log1p_reciprocal(z) - 1.;
        z += 1.;
    }
    let r = 1. / z;
    let r2 = r * r;
    let series = STIRLING.iter().rev().fold(0., |acc, c| c + r2 * acc);
    total + r * series
}
/// `digamma(z) - ln z` for positive finite `z`, stepping up below 10 with
/// `chi(z) = chi(z + 1) + ln(1 + 1/z) - 1/z`.
fn chi(mut z: f64) -> f64 {
    let mut total = 0.;
    while z < 10. {
        total += log1p_reciprocal(z) - 1. / z;
        z += 1.;
    }
    let r = 1. / z;
    let r2 = r * r;
    let series = DIGAMMA.iter().rev().fold(0., |acc, c| c + r2 * acc);
    total - 0.5 * r - r2 * series
}
/// `B_2k` for k = 1 to 10: the asymptotic series of `trigamma(z) - 1/z - 1/(2 z^2)`.
const TRIGAMMA: [f64; 10] = [
    1. / 6.,
    -1. / 30.,
    1. / 42.,
    -1. / 30.,
    5. / 66.,
    -691. / 2730.,
    7. / 6.,
    -3617. / 510.,
    43_867. / 798.,
    -174_611. / 330.,
];
/// `chi'(z) = trigamma(z) - 1/z > 0` for positive finite `z`, stepping up below 10 with
/// `chi'(z) = chi'(z + 1) + 1 / (z^2 (z + 1))`, a sum of positive terms (derived here from
/// `trigamma(z) = trigamma(z + 1) + 1/z^2`). From 10 on it sums
/// `1/(2 z^2) + sum over k of B_2k / z^(2k + 1)` for k = 1 to 10.
fn chi_prime(mut z: f64) -> f64 {
    let mut total = 0.;
    while z < 10. {
        let r = 1. / z;
        total += r * r / (z + 1.);
        z += 1.;
    }
    let r = 1. / z;
    let r2 = r * r;
    let series = TRIGAMMA.iter().rev().fold(0., |acc, c| c + r2 * acc);
    total + r2 * (0.5 + r * series)
}
/// `1/(2j + 3)` for j = 0 to 17.
const ODD_RECIPROCALS: [f64; 18] = {
    let mut out = [0.; 18];
    let mut j = 0;
    while j < 18 {
        out[j] = 1. / (2 * j + 3) as f64;
        j += 1;
    }
    out
};
/// `y - ln(1 + y)` for `|y| <= 1/2`, from `r = y / (2 + y)`:
/// `2 r^2 / (1 - r) - 2 r^3 (1/3 + r^2/5 + r^4/7 + ...)`.
fn deviance_series(y: f64) -> f64 {
    debug_assert!(y.abs() <= 0.5);
    let r = y / (2. + y);
    let r2 = r * r;
    let tail = ODD_RECIPROCALS.iter().rev().fold(0., |acc, c| c + r2 * acc);
    2. * r2 / (1. - r) - 2. * r * r2 * tail
}
/// Two independent evaluations of [`deviance_series`] interleaved for instruction-level parallelism;
/// bit-identical to `(deviance_series(y1), deviance_series(y2))`.
#[inline(always)]
fn deviance_series_pair(y1: f64, y2: f64) -> (f64, f64) {
    debug_assert!(y1.abs() <= 0.5 && y2.abs() <= 0.5);
    let r1 = y1 / (2. + y1);
    let r2 = y2 / (2. + y2);
    let r1_2 = r1 * r1;
    let r2_2 = r2 * r2;
    let mut t1 = 0.;
    let mut t2 = 0.;
    for &c in ODD_RECIPROCALS.iter().rev() {
        t1 = c + r1_2 * t1;
        t2 = c + r2_2 * t2;
    }
    (
        2. * r1_2 / (1. - r1) - 2. * r1 * r1_2 * t1,
        2. * r2_2 / (1. - r2) - 2. * r2 * r2_2 * t2,
    )
}
/// Exact Veltkamp split of a significand `1 <= a < 2` into two 26-bit halves.
#[inline(always)]
fn veltkamp_split(a: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let c = SPLIT * a;
    let hi = c - (c - a);
    let lo = a - hi;
    (hi, lo)
}
/// Exact rounding error `a * b - fl(a * b)` for significands `1 <= a, b < 2`, matching
/// `a.mul_add(b, -high)` bit for bit without calling libm `fma` when hardware FMA is absent.
#[inline(always)]
fn two_prod_err(a: f64, a_hi: f64, a_lo: f64, b: f64, b_hi: f64, b_lo: f64, high: f64) -> f64 {
    #[cfg(target_feature = "fma")]
    {
        let _ = (a_hi, a_lo, b_hi, b_lo);
        a.mul_add(b, -high)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        let _ = (a, b);
        (((a_hi * b_hi - high) + a_hi * b_lo) + a_lo * b_hi) + a_lo * b_lo
    }
}
/// Shift a finite value down by `by >= 0` bits, flushing shifts above 1100 to zero.
#[inline(always)]
fn shift_right(value: f64, by: i32) -> f64 {
    debug_assert!(by >= 0);
    if by <= 1022 {
        value * power_of_two(-by)
    } else if by > 1100 {
        0.
    } else {
        scale(value, -by)
    }
}
/// Parameter-only parts hoisted once per likelihood or score evaluation.
#[derive(Clone, Copy)]
struct ParamPrep {
    p: Parameters,
    ps: f64,
    pe: i32,
    qs: f64,
    qe: i32,
    qs_hi: f64,
    qs_lo: f64,
    vs: f64,
    ve: i32,
    ep: i32,
    high_p: f64,
    low_p: f64,
}
impl ParamPrep {
    fn new(p: Parameters) -> Option<Self> {
        if !(p.p.is_finite()
            && p.p > 0.
            && p.q.is_finite()
            && p.q > 0.
            && p.v.is_finite()
            && p.v > 0.)
        {
            return None;
        }
        let (ps, pe) = split(p.p);
        let (qs, qe) = split(p.q);
        let (vs, ve) = split(p.v);
        let (qs_hi, qs_lo) = veltkamp_split(qs);
        let ep = pe + ve;
        let high_p = ps * vs;
        let low_p = ps.mul_add(vs, -high_p);
        Some(Self {
            p,
            ps,
            pe,
            qs,
            qe,
            qs_hi,
            qs_lo,
            vs,
            ve,
            ep,
            high_p,
            low_p,
        })
    }
}
/// Per-repeat-count parts shared by every row with the same `x` during one evaluation.
#[derive(Clone, Copy)]
struct XTerms {
    a: f64,
    xs: f64,
    xe: i32,
    ss: f64,
    ss_vs: f64,
    se_minus_pe: i32,
    se_ve_minus_qe: i32,
}
impl XTerms {
    #[inline(always)]
    fn new(pp: &ParamPrep, x: f64, xs: f64, xe: i32) -> Option<(Self, f64)> {
        let a = pp.p.p * x;
        let s = a + pp.p.q;
        if !s.is_finite() || a <= 0. {
            return None;
        }
        let (ss, se) = split(s);
        Some((
            Self {
                a,
                xs,
                xe,
                ss,
                ss_vs: ss * pp.vs,
                se_minus_pe: se - pp.pe,
                se_ve_minus_qe: se + pp.ve - pp.qe,
            },
            s,
        ))
    }
}
/// Per-repeat-count cached terms for log-density evaluations.
#[derive(Clone, Copy)]
struct XDensity {
    terms: XTerms,
    normalising: f64,
    corrections: f64,
}
impl XDensity {
    #[inline(always)]
    fn new(pp: &ParamPrep, x: f64, xs: f64, xe: i32, ln_q: f64, omega_q: f64) -> Option<Self> {
        let (terms, s) = XTerms::new(pp, x, xs, xe)?;
        let normalising = 0.5 * (terms.a.ln() + ln_q - s.ln()) - LN_SQRT_2PI;
        let corrections = omega(s) - omega(terms.a) - omega_q;
        Some(Self {
            terms,
            normalising,
            corrections,
        })
    }
}
/// Per-repeat-count cached terms for score evaluations.
#[derive(Clone, Copy)]
struct XScore {
    terms: XTerms,
    a_chi_diff: f64,
    q_chi_diff: f64,
}
impl XScore {
    #[inline(always)]
    fn new(pp: &ParamPrep, x: f64, xs: f64, xe: i32, chi_q: f64) -> Option<Self> {
        let (terms, s) = XTerms::new(pp, x, xs, xe)?;
        let chi_s = chi(s);
        Some(Self {
            a_chi_diff: terms.a * (chi_s - chi(terms.a)),
            q_chi_diff: pp.p.q * (chi_s - chi_q),
            terms,
        })
    }
}
/// Bit-identical row terms evaluation using hoisted parameter and repeat-count parts.
#[inline(always)]
fn terms_from_parts(
    pp: &ParamPrep,
    xt: &XTerms,
    ms: f64,
    me: i32,
    ms_hi: f64,
    ms_lo: f64,
) -> Option<(f64, f64, f64)> {
    let eq = pp.qe + me;
    let high_q = pp.qs * ms;
    let low_q = two_prod_err(pp.qs, pp.qs_hi, pp.qs_lo, ms, ms_hi, ms_lo, high_q);
    let (base, high_q, low_q, high_p, low_p) = if eq < pp.ep {
        let by = pp.ep - eq;
        if by <= 1022 {
            let f = power_of_two(-by);
            (pp.ep, high_q * f, low_q * f, pp.high_p, pp.low_p)
        } else if by > 1100 {
            (pp.ep, 0., 0., pp.high_p, pp.low_p)
        } else {
            (
                pp.ep,
                scale(high_q, -by),
                scale(low_q, -by),
                pp.high_p,
                pp.low_p,
            )
        }
    } else {
        let by = eq - pp.ep;
        if by <= 1022 {
            let f = power_of_two(-by);
            (eq, high_q, low_q, pp.high_p * f, pp.low_p * f)
        } else if by > 1100 {
            (eq, high_q, low_q, 0., 0.)
        } else {
            (
                eq,
                high_q,
                low_q,
                scale(pp.high_p, -by),
                scale(pp.low_p, -by),
            )
        }
    };
    let difference = high_q - high_p;
    let back = difference - high_q;
    let error = (high_q - (difference - back)) + (-high_p - back);
    let numerator = difference + (error + (low_q - low_p));
    let product = xt.xs * ms;
    let ex = xt.xe + me;
    let (denominator, ed) = if ex >= pp.ve {
        (product + shift_right(pp.vs, ex - pp.ve), ex)
    } else {
        (pp.vs + shift_right(product, pp.ve - ex), pp.ve)
    };
    let deviation = scale(xt.xs * numerator / denominator, xt.xe + base - ed);
    let ya = deviation / xt.a;
    let yq = -deviation / pp.p.q;
    let (shape_deviance, rate_deviance) = if ya.abs() <= 0.5 && yq.abs() <= 0.5 {
        let (pa, pq) = deviance_series_pair(ya, yq);
        (xt.a * pa, pp.p.q * pq)
    } else {
        let shape_deviance = if ya.abs() <= 0.5 {
            xt.a * deviance_series(ya)
        } else {
            deviation
                - xt.a * log_scaled(xt.ss * ms / (pp.ps * denominator), xt.se_minus_pe + me - ed)
        };
        let rate_deviance = if yq.abs() <= 0.5 {
            pp.p.q * deviance_series(yq)
        } else {
            -deviation
                - pp.p.q * log_scaled(xt.ss_vs / (pp.qs * denominator), xt.se_ve_minus_qe - ed)
        };
        (shape_deviance, rate_deviance)
    };
    (deviation.is_finite() && shape_deviance.is_finite() && rate_deviance.is_finite()).then_some((
        deviation,
        shape_deviance,
        rate_deviance,
    ))
}
/// The terms of the stable form of equation 1b for one history.
struct Terms {
    a: f64,
    s: f64,
    /// `A = x (q m - p v) / (v + x m)`, which is also `d l / d ln v`.
    deviation: f64,
    /// `a phi(A / a)`.
    shape_deviance: f64,
    /// `q phi(-A / q)`.
    rate_deviance: f64,
}
/// `None` when `p x` or `p x + q` is not finite or a term is not finite.
fn terms(p: Parameters, x: f64, m: Wide) -> Option<Terms> {
    let a = p.p * x;
    let s = a + p.q;
    if !s.is_finite() || a <= 0. {
        return None;
    }
    let (ps, pe) = split(p.p);
    let (qs, qe) = split(p.q);
    let (vs, ve) = split(p.v);
    let (xs, xe) = split(x);
    let ms = m.significand;
    // q m - p v from the exact products: each is a rounded part plus its error.
    let eq = qe + m.exponent;
    let mut high_q = qs * ms;
    let mut low_q = qs.mul_add(ms, -high_q);
    let ep = pe + ve;
    let mut high_p = ps * vs;
    let mut low_p = ps.mul_add(vs, -high_p);
    let base = eq.max(ep);
    // A shift beyond 1100 bits leaves the smaller product below every rounding error.
    let shift = |value: f64, by: i32| if by > 1100 { 0. } else { scale(value, -by) };
    if eq < base {
        (high_q, low_q) = (shift(high_q, base - eq), shift(low_q, base - eq));
    } else {
        (high_p, low_p) = (shift(high_p, base - ep), shift(low_p, base - ep));
    }
    let difference = high_q - high_p;
    let back = difference - high_q;
    let error = (high_q - (difference - back)) + (-high_p - back);
    let numerator = difference + (error + (low_q - low_p));
    // v + x m, with a common exponent.
    let product = xs * ms;
    let ex = xe + m.exponent;
    let (denominator, ed) = if ex >= ve {
        (product + shift(vs, ex - ve), ex)
    } else {
        (vs + shift(product, ve - ex), ve)
    };
    let deviation = scale(xs * numerator / denominator, xe + base - ed);
    let (ss, se) = split(s);
    // ln(1 + y) = ln(s m / (p (v + x m))) or ln(s v / (q (v + x m))), from the parts.
    let shape_log = || log_scaled(ss * ms / (ps * denominator), se + m.exponent - pe - ed);
    let rate_log = || log_scaled(ss * vs / (qs * denominator), se + ve - qe - ed);
    let ya = deviation / a;
    let yq = -deviation / p.q;
    let shape_deviance = if ya.abs() <= 0.5 {
        a * deviance_series(ya)
    } else {
        deviation - a * shape_log()
    };
    let rate_deviance = if yq.abs() <= 0.5 {
        p.q * deviance_series(yq)
    } else {
        -deviation - p.q * rate_log()
    };
    [deviation, shape_deviance, rate_deviance]
        .iter()
        .all(|v| v.is_finite())
        .then_some(Terms {
            a,
            s,
            deviation,
            shape_deviance,
            rate_deviance,
        })
}

// Equation 1b in the stable form above; NaN when it cannot be formed.
fn log_density(p: Parameters, x: f64, m: Wide) -> f64 {
    let Some(t) = terms(p, x, m) else {
        return f64::NAN;
    };
    let normalising = 0.5 * (t.a.ln() + p.q.ln() - t.s.ln()) - LN_SQRT_2PI;
    let corrections = omega(t.s) - omega(t.a) - omega(p.q);
    (normalising - m.ln()) + corrections - (t.shape_deviance + t.rate_deviance)
}

/// Log density of the observed customer average, conditional on repeat frequency.
/// The scalar value excludes the pooling weight. `q <= 1` remains valid here.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `p` fails
/// [`Parameters::validate`] or `h` fails [`History::validate`], and
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) when `p * x` or `p * x + q` is
/// nonfinite or when the log density or any of its terms is nonfinite. Known limit: a value
/// just above `-f64::MAX` can be refused although it is representable, when one of its terms
/// overflows; for example `p = 1.2e308`, `q = 5e307`, `v = 1`, `x = 1` and `m` from 280 to
/// 282 have log densities from about -1.7936e308 to -1.7971e308, and are refused.
pub fn log_likelihood(p: Parameters, h: History) -> Result<f64, Error> {
    p.validate()?;
    h.validate()?;
    let value = log_density(p, f64::from(h.x), Wide::new(h.m));
    if value.is_finite() {
        Ok(value)
    } else {
        Err(crate::Error::out_of_range("nonfinite log likelihood"))
    }
}

/// Expected average value for a new customer. Exists only when `q > 1`.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::population_mean`], which refuses a fit that did not qualify.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `p` fails
/// [`Parameters::validate`], [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent)
/// when `p.q <= 1`, and [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the mean
/// overflows or underflows `f64`.
pub fn population_mean(p: Parameters) -> Result<f64, Error> {
    p.validate()?;
    if p.q <= 1. {
        return Err(crate::Error::not_convergent(MEAN_NEEDS_Q));
    }
    finite_positive((p.p.ln() + p.v.ln() - (p.q - 1.).ln()).exp())
}

const MEAN_NEEDS_Q: &str = "population mean requires q > 1";
const MEAN_NEEDS_SHAPE: &str = "conditional mean requires p*x + q > 1";

/// `a + b` as the rounded sum and its exact rounding error (Knuth's TwoSum).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_part = s - a;
    (s, (a - (s - b_part)) + (b - b_part))
}

/// `p x + q - 1` for finite `a = p x` (rounded) and `a + q`, with the exact sign of the exact
/// value (zero when it is zero). Derived here.
///
/// `p x = a + a_low` exactly, from one fused multiply-add. This holds also where `p x` is below
/// about `2^-969`, where the rounding error of a product of two binary64 numbers can in general
/// fall below the smallest subnormal number: `x` is an integer, so `p x` and its rounding error
/// are multiples of `2^-1074`, and the error, below half a unit in the last place of `a`, fits in
/// 53 bits. Were `a_low` rounded there, nothing could cancel either: then `a < 0.5`, and `q` is
/// not one (the caller answers `q = 1` before), so `|q - 1| >= 2^-53` while `p x < 2^-969`.
/// When one of `a` and `q` lies in
/// `[0.5, 2]`, that one minus one is exact (Sterbenz), so the value is `head + other + a_low`
/// with all three exact. Two TwoSums give `s2 + e2 + e` exactly. Either `e2 = 0`, and one
/// rounding remains; or the second sum was inexact, so `|s2| >= |s| / 2` and
/// `|e + e2| <= 3 u |s2|` with `u = 2^-53`, and the final sum cannot cancel. The result is
/// then within `u (1 + 3 u)` of the value, relative to it. Otherwise `head = q - 1` is rounded
/// once, by at most `u |q - 1|`, and the value cannot cancel: when `a` and `q` are both below
/// 0.5 it is at most `-2^-53 + 2^-55`, which the rounding of `head` (at most `2^-54`) cannot
/// make positive, and when one of them is above 2 it is above one and above `|q - 1|`, so the
/// result is within `2 u (1 + 2 u)` of it.
fn shape_minus_one(p: f64, x: f64, q: f64, a: f64) -> f64 {
    let a_low = p.mul_add(x, -a);
    let (head, other) = if (0.5..=2.).contains(&a) {
        (a - 1., q)
    } else {
        (q - 1., a)
    };
    let (s, e) = two_sum(head, other);
    let (s2, e2) = two_sum(s, a_low);
    s2 + (e2 + e)
}

/// Expected future average given the same positive-frequency repeat history.
/// Exists only when `p*x + q > 1`. At `q=1` this is `m + v/x`.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::conditional_mean`], which refuses a fit that did not qualify.
///
/// Whether `p*x + q > 1` is decided in exact arithmetic on the arguments, also when
/// `p*x + q - 1` is far smaller than its terms. That difference is formed without cancellation: within about one
/// rounding of its exact value, relative to it, where it can cancel, and within about two elsewhere (derived here). For
/// `p = 0.003123562196147872`, `q = 0.00046009723268098263`, `v = 68.21390834569158`, `x = 320` and
/// `m = 384.2772843898582` it is `5.99e-17`, and the mean is 6.4156866048215981e18 to 17 digits. Where the direct
/// binary64 form `(p*x - 1) + q` or `(q - 1) + p*x` is within `2^-44` of that difference, relative to it, the mean is
/// computed from the direct form.
///
/// Numbers typed with few decimals are decided as they are typed: `p = 0.1`, `x = 3` and `q = 0.7` have no mean.
/// Numbers that were worked out are decided [as stored](crate#numbers-as-stored), and where `p*x + q` nearly
/// falls to 1, the answer can then be very large. [`Fit::conditional_mean`] refuses there.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for invalid
/// parameters or observations (`x == 0` or invalid `m`),
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `p * x` or `p * x + q` is
/// nonfinite or if the mean overflows or underflows `f64`, and
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) when `q != 1` and
/// `p * x + q <= 1`.
pub fn conditional_mean(p: Parameters, x: u32, m: f64) -> Result<f64, Error> {
    p.validate()?;
    validate_observation(x, m)?;
    let count = x;
    let x = f64::from(x);
    if p.q == 1. {
        return finite_positive(m + p.v / x);
    }
    let a = p.p * x;
    if !a.is_finite() || !(a + p.q).is_finite() {
        return Err(crate::Error::out_of_range("nonfinite posterior shape"));
    }
    // Form shape minus one without losing a tiny positive q when p*x is exactly one.
    let direct = if a >= 1. {
        (a - 1.) + p.q
    } else {
        (p.q - 1.) + a
    };
    let exact = shape_minus_one(p.p, x, p.q, a);
    if exact <= 0. || typed_shape_is_at_most_one(p.p, count, p.q) {
        return Err(crate::Error::not_convergent(MEAN_NEEDS_SHAPE));
    }
    let denominator = if (direct - exact).abs() <= DIRECT_SHAPE_AGREEMENT * exact {
        direct
    } else {
        exact
    };
    finite_positive((p.p.ln() + logadd(p.v.ln(), x.ln() + m.ln()) - denominator.ln()).exp())
}
/// `2^-44`: the relative agreement with the exact `p*x + q - 1` at which the direct binary64
/// form is kept.
const DIRECT_SHAPE_AGREEMENT: f64 = 256. * f64::EPSILON;

/// Numerical diagnostics of the search's point. [`Fit::status`] says what that point is; these fields describe the
/// arithmetic only and decide nothing.
#[derive(Debug, Clone)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Diagnostics {
    /// The side of the search box of `ln p`, `ln q` and the log of normalized `v`; a coordinate within
    /// 1e-5 of a bound counts as at it.
    pub bounds: [crate::Bound; 3],
    /// The objective re-evaluated at the search's point, the parameters in the caller's amount unit and the total
    /// log likelihood at them are all finite.
    pub finite_objective: bool,
    /// Central differences of the mean negative log likelihood in the normalized log parameters `(ln p, ln q,
    /// ln v)` at the search's point, step 1e-4; `None` when `finite_objective` is false or a difference is not
    /// finite. A diagnostic only: no status and no checked mean depends on it. The status uses the exact score and
    /// Hessian ("The status of a fit" in the module documentation).
    pub gradient: Option<[f64; 3]>,
    /// Sum of the supplied customer pooling weights.
    pub total_weight: f64,
    /// Weighted geometric mean of positive-weight amounts, used to normalize amounts.
    pub monetary_scale: f64,
}

/// A fitted candidate. Read [`Fit::status`] before using it; the checked means [`Fit::population_mean`] and
/// [`Fit::conditional_mean`] answer only at [`FitStatus::InteriorMaximum`] and at [`FitStatus::AtModelLimit`], where
/// they carry a warning that names the limit.
/// Fields are private so a forecast cannot bypass the status by modifying a fit.
///
/// ```compile_fail
/// let mut fit = marketing::gamma_gamma::fit(&[marketing::gamma_gamma::History::new(2, 10.)])?;
/// fit.status = marketing::FitStatus::InteriorMaximum;
/// # Ok::<(), marketing::Error>(())
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Fit {
    parameters: Parameters,
    log_likelihood: Option<f64>,
    search_log_likelihood: Option<f64>,
    status: FitStatus,
    limit_model: Option<LimitModel>,
    diagnostics: Diagnostics,
}
impl Fit {
    /// The point where the search stopped, in the original amount units, under every status. It is an estimate
    /// under [`FitStatus::InteriorMaximum`] only; under [`FitStatus::AtModelLimit`] the estimates are those of
    /// [`Fit::limit_model`].
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }
    /// The total weighted log likelihood of what the fit keeps, over the weights as given and in the original
    /// amount units: that of [`Fit::limit_model`] when the fit keeps one (under [`FitStatus::AtModelLimit`]), and
    /// otherwise [`Fit::search_log_likelihood`]. `None` only where the search's total is absent and no limit model
    /// is kept.
    pub fn log_likelihood(&self) -> Option<f64> {
        self.log_likelihood
    }
    /// The total weighted log likelihood at [`Fit::parameters`], the search's point, evaluated with
    /// [`log_likelihood`] in the original amount units, after averages that are equal within rounding count as one;
    /// absent when a history's log likelihood there is refused or the total is not finite or lies at the overflow edge
    /// of a search that met values it could not calculate. It equals [`Fit::log_likelihood`] unless the fit keeps a
    /// limit model, whose total is then strictly higher.
    pub fn search_log_likelihood(&self) -> Option<f64> {
        self.search_log_likelihood
    }
    /// How the fit's search ended and what the fit returns. A gamma-gamma fit reports
    /// [`FitStatus::NotIdentified`], [`FitStatus::AtModelLimit`] with [`ModelLimit::CommonSpendRate`] or
    /// [`ModelLimit::NoSpendVariation`], [`FitStatus::InteriorMaximum`], [`FitStatus::BoxLimited`] or
    /// [`FitStatus::Stalled`] with any [`StallReason`]. "The status of a fit" in the module documentation gives
    /// the four status rules in order.
    pub fn status(&self) -> FitStatus {
        self.status
    }
    /// Whether [`Fit::status`] is [`FitStatus::InteriorMaximum`].
    ///
    /// Returns `true` only when the search met its stopping rule, no limit model is kept, and the exact Newton screen
    /// accepts the search's point (including points within `1e-5` of a wall when the wall test does not apply and
    /// the screen accepts the interior quadratic maximum); `false` under [`FitStatus::AtModelLimit`] (although
    /// that status is qualified and its checked means answer from [`Fit::limit_model`]), [`FitStatus::BoxLimited`],
    /// [`FitStatus::NotIdentified`], or [`FitStatus::Stalled`].
    pub fn converged(&self) -> bool {
        self.status == FitStatus::InteriorMaximum
    }
    /// The limit model that the fit keeps, with its own parameters in the original amount units: `Some` exactly
    /// under [`FitStatus::AtModelLimit`], whose limit [`LimitModel::limit`] names. Its shape can lie beyond the
    /// search box of [`Fit::parameters`]; its parameters are its own estimates, not those of the full model.
    pub fn limit_model(&self) -> Option<LimitModel> {
        self.limit_model
    }
    /// Return the numerical checks for this candidate.
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
    /// Whether the checked means answer: [`Fit::status`] is [`FitStatus::InteriorMaximum`] or
    /// [`FitStatus::AtModelLimit`] with its matching [`Fit::limit_model`], and the fit's own numbers are finite.
    pub fn is_qualified(&self) -> bool {
        self.qualified().is_ok()
    }
    /// The fit's own numbers, checked before a checked mean: `Ok(None)` under [`FitStatus::InteriorMaximum`], where
    /// the means are those of [`Fit::parameters`], and `Ok(Some(model))` under [`FitStatus::AtModelLimit`], where they
    /// are those of the kept limit model `model`; the refusal of the status otherwise.
    fn qualified(&self) -> Result<Option<LimitModel>, Error> {
        let kept = match self.status {
            FitStatus::InteriorMaximum => None,
            FitStatus::AtModelLimit(limit) => Some(
                self.limit_model
                    .filter(|model| model.limit() == limit)
                    .ok_or(crate::Error::not_qualified_with(
                        NO_LIMIT_MODEL,
                        self.status,
                    ))?,
            ),
            status => return Err(crate::Error::not_qualified_with(refusal(status), status)),
        };
        // At a model limit the search's own point and objective decide nothing: the limit model's total does.
        let search = kept.is_some()
            || (self.parameters.validate().is_ok() && self.diagnostics.finite_objective);
        if !search
            || self.log_likelihood.is_none_or(|v| !v.is_finite())
            || !self.diagnostics.total_weight.is_finite()
            || self.diagnostics.total_weight <= 0.
            || !self.diagnostics.monetary_scale.is_finite()
            || self.diagnostics.monetary_scale <= 0.
        {
            return Err(crate::Error::not_qualified_with(INVALID, self.status));
        }
        Ok(kept)
    }
    /// The expected average spend per purchase of a new customer, with the warning that names a model limit.
    ///
    /// The mean divides by `q - 1`. Do not use it when `q` is near 1: a few customers then decide it. A fitted `q`
    /// within one billionth of 1 counts as 1 and has no mean.
    ///
    /// Under [`FitStatus::InteriorMaximum`]: [`population_mean`] at [`Fit::parameters`], with
    /// [`FitMean::warning`] `None`. Under [`FitStatus::AtModelLimit`]: the population mean of [`Fit::limit_model`],
    /// from that model's own parameters, with the warning `Some(limit)`: `p / rate` for
    /// [`LimitModel::CommonSpendRate`], and `scale / (q - 1)` for [`LimitModel::NoSpendVariation`], which exists only
    /// when `q > 1` ("Means at a model limit" in the module documentation derives both and states their accuracy).
    ///
    /// Errors: at [`FitStatus::BoxLimited`], [`FitStatus::NotIdentified`] and every [`FitStatus::Stalled`] a message
    /// that begins "The gamma-gamma fit is" and names the status (for example "The gamma-gamma fit is BoxLimited:
    /// ..."); "The gamma-gamma fit is AtModelLimit(NoSpendVariation) with q <= 1: ..." when that limit model's `q` is
    /// at most one; "The gamma-gamma fit has a parameter, a total or a weight that is not positive and finite; ..."
    /// for a fit whose numbers are not finite; "The gamma-gamma fit names a model limit but does not hold a limit
    /// model of that limit; ..." and "The gamma-gamma limit model has a parameter that is not positive and finite;
    /// ..." for a fit built by hand inside the crate; under `InteriorMaximum` every error of [`population_mean`]; and
    /// "mean overflowed or underflowed" when a limit model's mean is outside the binary64 range.
    pub fn population_mean(&self) -> Result<FitMean, Error> {
        Ok(match self.qualified()? {
            None if !crate::close_fit::above_one(self.parameters.q) => {
                return Err(crate::Error::not_convergent(MEAN_NEEDS_Q));
            }
            None => FitMean {
                mean: population_mean(self.parameters)?,
                warning: None,
            },
            Some(model) => FitMean {
                mean: limit_forecast::population_mean(model)?,
                warning: Some(model.limit()),
            },
        })
    }
    /// The expected future average spend per purchase of a customer with `x` repeat purchases of average `m`, with
    /// the warning that names a model limit.
    ///
    /// Under [`FitStatus::InteriorMaximum`]: [`conditional_mean`] at [`Fit::parameters`], with
    /// [`FitMean::warning`] `None`. Under [`FitStatus::AtModelLimit`]: the conditional mean of [`Fit::limit_model`],
    /// with the warning `Some(limit)`: `p / rate` for every history under [`LimitModel::CommonSpendRate`], and `m`
    /// itself under [`LimitModel::NoSpendVariation`] ("Means at a model limit" in the module documentation). A
    /// history is checked as [`conditional_mean`] checks it under every status at which it answers. A fitted
    /// `p x + q` within one billionth of 1 counts as 1 and has no mean.
    ///
    /// Errors: as for [`Fit::population_mean`], except that no spend variation with `q <= 1` answers; the refusal of
    /// an invalid history, "repeat frequency must be positive and its average must be positive finite; ..."; and
    /// under `InteriorMaximum` every error of [`conditional_mean`].
    pub fn conditional_mean(&self, x: u32, m: f64) -> Result<FitMean, Error> {
        Ok(match self.qualified()? {
            None => {
                let mean = conditional_mean(self.parameters, x, m)?;
                let Parameters { p, q, .. } = self.parameters;
                if !crate::close_fit::above_one(p * f64::from(x) + q) {
                    return Err(crate::Error::not_convergent(MEAN_NEEDS_SHAPE));
                }
                FitMean {
                    mean,
                    warning: None,
                }
            }
            Some(model) => FitMean {
                mean: limit_forecast::conditional_mean(model, x, m)?,
                warning: Some(model.limit()),
            },
        })
    }
}

/// What [`Fit::population_mean`] and [`Fit::conditional_mean`] return: the mean, and the warning that names a model
/// limit when the mean is that of a limit model.
///
/// The struct is `#[non_exhaustive]`: it cannot be built outside this crate, and later versions may add fields.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FitMean {
    /// The expected average spend per purchase, in the caller's amount unit. Under [`FitStatus::InteriorMaximum`] it
    /// is that of [`population_mean`] or [`conditional_mean`] at [`Fit::parameters`]; under
    /// [`FitStatus::AtModelLimit`] it is that of [`Fit::limit_model`], from that model's own parameters ("Means at a
    /// model limit" in the module documentation).
    pub mean: f64,
    /// `None` for a mean at an interior maximum. Under [`FitStatus::AtModelLimit`], the limit that the status names:
    /// the data reach the boundary of gamma-gamma at that simpler model, and the mean assumes that the simpler model
    /// holds: under [`ModelLimit::CommonSpendRate`] that every customer has the same expected spend per purchase,
    /// so a customer's own average does not move the forecast; under [`ModelLimit::NoSpendVariation`] that every
    /// purchase of a customer has the same value, so the customer's own average is the forecast. The fit compares
    /// only the end of its search with the limit models, so a model limit can be reported where a higher maximum
    /// exists that neither the search nor the limit models reach ("The status of a fit" in the module
    /// documentation).
    pub warning: Option<ModelLimit>,
}

/// The refusal of the checked means at a status under which they do not answer: [`FitStatus::BoxLimited`],
/// [`FitStatus::NotIdentified`] and every [`FitStatus::Stalled`]. The checked means answer at the other two.
fn refusal(status: FitStatus) -> &'static str {
    match status {
        FitStatus::NotIdentified => NOT_IDENTIFIED,
        FitStatus::BoxLimited => {
            "The gamma-gamma fit is BoxLimited: the likelihood rises beyond the search box, toward a point or a limit \
             that the fit does not hold; no forecast is available."
        }
        FitStatus::Stalled(StallReason::SolverExhausted) => {
            "The gamma-gamma fit is Stalled(SolverExhausted): the search did not meet its stopping rule; no forecast \
             is available."
        }
        FitStatus::Stalled(StallReason::Nonstationary) => {
            "The gamma-gamma fit is Stalled(Nonstationary): the Newton screen does not accept the search's point as a \
             maximum; no forecast is available."
        }
        FitStatus::Stalled(StallReason::UnstableScore) => {
            "The gamma-gamma fit is Stalled(UnstableScore): the derivatives at the search's point could not be \
             judged reliably; no forecast is available."
        }
        FitStatus::Stalled(StallReason::NonfiniteObjective) => {
            "The gamma-gamma fit is Stalled(NonfiniteObjective): the likelihood at the search's point is not finite; \
             no forecast is available."
        }
        FitStatus::InteriorMaximum | FitStatus::AtModelLimit(_) => INVALID,
    }
}
/// The refusal of the checked means of a fit whose status is [`FitStatus::NotIdentified`].
const NOT_IDENTIFIED: &str = "The gamma-gamma fit is NotIdentified: every customer of positive weight has the same \
     average spend within rounding, so the likelihood has no maximum and the data do not fix how spending varies; no \
     forecast is available.";
/// The refusal of the checked means of a fit that names a model limit and holds no limit model of that limit; only a
/// fit changed by hand inside the crate can.
const NO_LIMIT_MODEL: &str = "The gamma-gamma fit names a model limit but does not hold a limit model of that limit; \
     no forecast is available.";
/// The refusal of the checked means of an `InteriorMaximum` or `AtModelLimit` fit whose numbers are not finite; only a
/// fit changed by hand inside the crate can have them.
const INVALID: &str = "The gamma-gamma fit has a parameter, a total or a weight that is not positive and finite; no \
     forecast is available.";

/// A limit model of gamma-gamma: a simpler law of the averages that the full model approaches
/// as two of its parameters run to the edge of their range together, with its own parameters in
/// the caller's amount unit.
///
/// In the model a customer's purchases are gamma with shape `p` and a rate `nu` of the customer,
/// and the rates `nu` across customers are gamma with shape `q` and rate `v`. Each limit below is
/// derived here from equation 1b of the 2013 note (the density of the average `m` over `x` repeat
/// purchases); the answer key in `tests/fixtures/gamma_gamma_limit_models` of the crate's
/// repository checks each limit density against equation 1b far along the path named.
///
/// [`Fit::limit_model`] returns the limit model that a fit keeps, under [`FitStatus::AtModelLimit`]; "The status of
/// a fit" in the module documentation says when.
///
/// The enum and its variants are `#[non_exhaustive]`: a `match` needs a wildcard arm, and a value
/// cannot be built outside this crate.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum LimitModel {
    /// Every customer has the same spending rate: `q` and `v` grow without bound with
    /// `q / v = rate` fixed, so the law of the rates has mean `rate` and a spread that goes to
    /// zero. The `x` purchases of every customer are then gamma with shape `p` and this one rate,
    /// and the average `m` is gamma with shape `p x` and rate `x rate`. The mean spend per
    /// purchase is `p / rate` for every customer.
    #[non_exhaustive]
    CommonSpendRate {
        /// Gamma shape of a purchase amount.
        p: f64,
        /// The rate of every customer, in reciprocal amount units.
        rate: f64,
    },
    /// All of a customer's purchases have the same value: `p` grows without bound and `v` goes to
    /// zero with `p v = scale` fixed. A purchase of a customer with rate `nu` has mean `p / nu` and
    /// a spread relative to that mean of `1 / sqrt(p)`, which goes to zero. The average `m` is then
    /// the customer's own mean `p / nu`, whatever `x` is, and since `nu / p` is gamma with shape
    /// `q` and rate `p v`, the averages are inverse gamma with shape `q` and scale `scale`.
    #[non_exhaustive]
    NoSpendVariation {
        /// Shape of the inverse gamma law of the customers' mean spend.
        q: f64,
        /// Scale of the inverse gamma law of the customers' mean spend, in amount units.
        scale: f64,
    },
}

impl LimitModel {
    /// The limit that this model stands for: [`ModelLimit::CommonSpendRate`] or
    /// [`ModelLimit::NoSpendVariation`].
    pub fn limit(&self) -> ModelLimit {
        match self {
            Self::CommonSpendRate { .. } => ModelLimit::CommonSpendRate,
            Self::NoSpendVariation { .. } => ModelLimit::NoSpendVariation,
        }
    }
}

/// Run the checks that [`fit`] runs on the histories before its search: at least one history, every history
/// valid by [`History::validate`], and a finite positive total weight. A fit can still refuse later,
/// for example when a normalized weight underflows.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) when `histories` is empty,
/// any element fails [`History::validate`], or the total pooling weight is not positive finite.
pub fn validate_histories(histories: &[History]) -> Result<(), Error> {
    if histories.is_empty() {
        return Err(input("no repeat-purchase histories"));
    }
    for &h in histories {
        h.validate()?;
    }
    let weight: f64 = histories.iter().map(|h| h.weight).sum();
    if !weight.is_finite() || weight <= 0. {
        return Err(input("total pooling weight must be positive finite"));
    }
    Ok(())
}

/// The total weighted log likelihood of `histories` at `p`, summed as [`fit`] sums
/// [`Fit::log_likelihood`]: each positive weight as a share of the total weight times
/// [`log_likelihood`], in the order of the rows, then times the total weight. At the parameters of a fit
/// whose log likelihood is present it matches that value up to rounding. It runs [`validate_histories`] first.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) when `p` or `histories`
/// is invalid, [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any positive-weight
/// history's likelihood refuses, and
/// [`ErrorKind::LikelihoodNotComputable`](crate::ErrorKind::LikelihoodNotComputable) when the weighted
/// total is not finite.
pub fn total_log_likelihood(p: Parameters, histories: &[History]) -> Result<f64, Error> {
    p.validate()?;
    validate_histories(histories)?;
    let weight: f64 = histories.iter().map(|h| h.weight).sum();
    let value = weighted_total(p, histories, weight)?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(crate::Error::likelihood(
            "The model likelihood could not be calculated. Check for weights or values too large to calculate with.",
        ))
    }
}

/// One slot of the stack direct-mapped cache for [`weighted_total`]. `x == 0` marks an empty slot.
#[derive(Clone, Copy)]
struct XCacheSlot {
    x: u32,
    density: XDensity,
}
impl XCacheSlot {
    const EMPTY: Self = Self {
        x: 0,
        density: XDensity {
            terms: XTerms {
                a: 0.,
                xs: 0.,
                xe: 0,
                ss: 0.,
                ss_vs: 0.,
                se_minus_pe: 0,
                se_ve_minus_qe: 0,
            },
            normalising: 0.,
            corrections: 0.,
        },
    };
}

/// Evaluate one history's log density using precomputed parameter and repeat-count terms.
#[inline(always)]
fn log_density_prepared(
    pp: &ParamPrep,
    xd: &XDensity,
    m: Wide,
    ms_hi: f64,
    ms_lo: f64,
    ln_m: f64,
) -> f64 {
    let Some((_, shape_deviance, rate_deviance)) =
        terms_from_parts(pp, &xd.terms, m.significand, m.exponent, ms_hi, ms_lo)
    else {
        return f64::NAN;
    };
    (xd.normalising - ln_m) + xd.corrections - (shape_deviance + rate_deviance)
}

/// The weighted mean log likelihood over the positive weights, times the total weight.
fn weighted_total(p: Parameters, histories: &[History], weight: f64) -> Result<f64, Error> {
    p.validate()?;
    let Some(pp) = ParamPrep::new(p) else {
        return Err(crate::Error::out_of_range("nonfinite log likelihood"));
    };
    let ln_q = p.q.ln();
    let omega_q = omega(p.q);
    let mut sum = 0.;
    if histories.len() <= 8 {
        for &h in histories.iter().filter(|h| h.weight > 0.) {
            h.validate()?;
            let x = f64::from(h.x);
            let (xs, xe) = split(x);
            let Some(xd) = XDensity::new(&pp, x, xs, xe, ln_q, omega_q) else {
                return Err(crate::Error::out_of_range("nonfinite log likelihood"));
            };
            let m = Wide::new(h.m);
            let (ms_hi, ms_lo) = veltkamp_split(m.significand);
            let ll = log_density_prepared(&pp, &xd, m, ms_hi, ms_lo, m.ln());
            if !ll.is_finite() {
                return Err(crate::Error::out_of_range("nonfinite log likelihood"));
            }
            sum += (h.weight / weight) * ll;
        }
    } else {
        let mut cache = [XCacheSlot::EMPTY; 256];
        for &h in histories.iter().filter(|h| h.weight > 0.) {
            h.validate()?;
            let slot = &mut cache[(h.x & 255) as usize];
            if slot.x != h.x {
                let x = f64::from(h.x);
                let (xs, xe) = split(x);
                let Some(xd) = XDensity::new(&pp, x, xs, xe, ln_q, omega_q) else {
                    return Err(crate::Error::out_of_range("nonfinite log likelihood"));
                };
                slot.x = h.x;
                slot.density = xd;
            }
            let m = Wide::new(h.m);
            let (ms_hi, ms_lo) = veltkamp_split(m.significand);
            let ll = log_density_prepared(&pp, &slot.density, m, ms_hi, ms_lo, m.ln());
            if !ll.is_finite() {
                return Err(crate::Error::out_of_range("nonfinite log likelihood"));
            }
            sum += (h.weight / weight) * ll;
        }
    }
    Ok(sum * weight)
}

/// One normalized positive-weight row prepared once per [`fit`] with invariants hoisted.
#[derive(Clone, Copy)]
struct PreparedRow {
    ms: f64,
    ms_hi: f64,
    ms_lo: f64,
    ln_m: f64,
    fraction: f64,
    me: i32,
    x_idx: u32,
}

/// One distinct repeat count present in the fit's rows, with `split(x)` precomputed.
#[derive(Clone, Copy)]
struct UniqueX {
    x: f64,
    xs: f64,
    xe: i32,
}

/// Precomputed row layout for [`fit`].
struct PreparedRows {
    rows: Vec<PreparedRow>,
    unique_x: Vec<UniqueX>,
}

/// Per-repeat-count tables of [`PreparedRows`], reused between evaluations. Each thread has its own.
#[derive(Default)]
struct Scratch {
    density: Vec<XDensity>,
    score: Vec<XScore>,
}

/// A rough time of one row of the objective in nanoseconds. It only decides how many threads a sum starts.
const ROW_COST: u64 = 25;

/// A rough time of one row of the fit of a limit model in nanoseconds, for the same use.
const LIMIT_ROW_COST: u64 = 100;

impl PreparedRows {
    fn from_normalized(rows: &[(f64, Wide, f64)]) -> Self {
        let mut small_idx = [u32::MAX; 513];
        let mut large_idx: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
        let mut unique_x: Vec<UniqueX> = Vec::new();
        let mut prepared = Vec::with_capacity(rows.len());
        for &(x, m, fraction) in rows {
            let xu = x as u32;
            let x_idx = if f64::from(xu) == x && xu <= 512 {
                let slot = &mut small_idx[xu as usize];
                if *slot == u32::MAX {
                    let idx = unique_x.len() as u32;
                    let (xs, xe) = split(x);
                    unique_x.push(UniqueX { x, xs, xe });
                    *slot = idx;
                }
                *slot
            } else {
                *large_idx.entry(x.to_bits()).or_insert_with(|| {
                    let idx = unique_x.len() as u32;
                    let (xs, xe) = split(x);
                    unique_x.push(UniqueX { x, xs, xe });
                    idx
                })
            };
            let (ms_hi, ms_lo) = veltkamp_split(m.significand);
            prepared.push(PreparedRow {
                ms: m.significand,
                ms_hi,
                ms_lo,
                ln_m: m.ln(),
                fraction,
                me: m.exponent,
                x_idx,
            });
        }
        Self {
            rows: prepared,
            unique_x,
        }
    }

    fn mean_cost(&self, scratch: &mut Scratch, p: Parameters) -> f64 {
        let Some(pp) = ParamPrep::new(p) else {
            return f64::NAN;
        };
        let ln_q = p.q.ln();
        let omega_q = omega(p.q);
        let xs = &mut scratch.density;
        xs.clear();
        for ux in &self.unique_x {
            let Some(xd) = XDensity::new(&pp, ux.x, ux.xs, ux.xe, ln_q, omega_q) else {
                return f64::NAN;
            };
            xs.push(xd);
        }
        let xs = &*xs;
        let mut sum = 0.;
        let finite = parallel::try_fold(
            self.rows.len(),
            ROW_COST,
            |i| {
                let row = &self.rows[i];
                let xd = &xs[row.x_idx as usize];
                let (_, shape_deviance, rate_deviance) =
                    terms_from_parts(&pp, &xd.terms, row.ms, row.me, row.ms_hi, row.ms_lo)
                        .ok_or(())?;
                Ok::<f64, ()>(
                    (xd.normalising - row.ln_m) + xd.corrections - (shape_deviance + rate_deviance),
                )
            },
            |i, ll| sum += self.rows[i].fraction * ll,
        );
        if finite.is_err() {
            return f64::NAN;
        }
        -sum
    }

    fn score(&self, scratch: &mut Scratch, p: Parameters) -> [f64; 3] {
        let Some(pp) = ParamPrep::new(p) else {
            return [f64::NAN; 3];
        };
        let chi_q = chi(p.q);
        let xs = &mut scratch.score;
        xs.clear();
        for ux in &self.unique_x {
            let Some(xsc) = XScore::new(&pp, ux.x, ux.xs, ux.xe, chi_q) else {
                return [f64::NAN; 3];
            };
            xs.push(xsc);
        }
        let xs = &*xs;
        let mut gradient = [0.; 3];
        let finite = parallel::try_fold(
            self.rows.len(),
            ROW_COST,
            |i| {
                let row = &self.rows[i];
                let xsc = &xs[row.x_idx as usize];
                let (deviation, shape_deviance, rate_deviance) =
                    terms_from_parts(&pp, &xsc.terms, row.ms, row.me, row.ms_hi, row.ms_lo)
                        .ok_or(())?;
                Ok::<_, ()>([
                    xsc.a_chi_diff + deviation - shape_deviance,
                    xsc.q_chi_diff - deviation - rate_deviance,
                    deviation,
                ])
            },
            |i, g| {
                for (total, g) in gradient.iter_mut().zip(g) {
                    *total -= self.rows[i].fraction * g;
                }
            },
        );
        if finite.is_err() {
            return [f64::NAN; 3];
        }
        gradient
    }
}

/// The histories, with one average where the averages of positive weight differ by rounding alone.
fn with_one_average(histories: &[History]) -> std::borrow::Cow<'_, [History]> {
    let counted = || histories.iter().filter(|h| h.weight > 0.);
    let averages: Vec<f64> = counted().map(|h| h.m).collect();
    match close_fit::level(&averages) {
        Some(level)
            if averages.iter().any(|&m| m != level)
                && !close_fit::beyond_decimals(averages.iter().copied())
                && whole_steps([&averages]).is_none() =>
        {
            let one = |h: &History| History {
                m: if h.weight > 0. { level } else { h.m },
                ..*h
            };
            histories.iter().map(one).collect()
        }
        _ => histories.into(),
    }
}

/// Unpenalized multistart ML in log parameters with bounds `[-12, 12]`.
/// Amounts use their weighted geometric mean as scale; `v` is transformed back.
/// Starts in normalized units: `[1,2,1]`, `[2,4,2]`, `[0.5,0.5,1]`, `[4,1,0.5]`.
/// Each start uses the bounded Nelder-Mead solver, 3000 iterations, 0.2 simplex step,
/// log-coordinate spread <1e-6 and cost spread <1e-10*(1+abs(cost)).
/// A converged candidate more than 1e-5 inside the bounds then takes at most ten Newton
/// steps on the analytic score, each kept only when it lowers the largest score entry and
/// does not raise the cost by more than 1e-12*(1+abs(cost)); the fit's diagnostics are
/// computed at the point where these steps end.
/// The fit then fits the two limit models and decides its status by the rules of "The status
/// of a fit" in the module documentation; the status does not move the search's point. A fit
/// at every status is returned, and its checked means answer only at
/// [`FitStatus::InteriorMaximum`] and, with a warning, at [`FitStatus::AtModelLimit`].
/// Customers with the same `(x, m)` can share one row whose [`weight`](History::weight) is
/// their number: that row adds its weight times its log likelihood, the same total in exact
/// arithmetic as separate rows (derived here), so grouping changes the fit only by rounding
/// and lowers its cost.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for empty or invalid
/// histories or a non-positive/nonfinite total weight;
/// [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) when a normalized pooling weight
/// underflows to zero; and [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) when the
/// monetary scale is not positive finite, when the fitted rate `v` overflows or underflows in the
/// original amount units, or when a kept limit model's rate or scale overflows or underflows in
/// those units (`"the fitted limit model's rate or scale is too large or too small for a binary64
/// number in these amount units; rescale the amounts"`).
pub fn fit(histories: &[History]) -> Result<Fit, Error> {
    validate_histories(histories)?;
    let histories = &with_one_average(histories)[..];
    let weight: f64 = histories.iter().map(|h| h.weight).sum();
    let mut log_scale = 0.;
    for h in histories.iter().filter(|h| h.weight > 0.) {
        let fraction = h.weight / weight;
        if fraction == 0. {
            return Err(crate::Error::below_normal_unvalued(
                "normalized pooling weight underflowed",
            ));
        }
        log_scale += fraction * h.m.ln();
    }
    let scale = finite_positive(log_scale.exp())?;
    let rows = normalized_rows(histories, scale, weight);
    let prepared = PreparedRows::from_normalized(&rows);
    let search = parallel::minimize(
        &STARTS.map(|p| p.map(f64::ln)),
        BOUNDS,
        ROW_COST.saturating_mul(200 * rows.len() as u64),
        Scratch::default,
        |scratch, z| prepared.mean_cost(scratch, Parameters::from_log(z)),
    );
    let (solution, penalised) = (search.solution, search.penalised);
    let scratch = std::cell::RefCell::new(Scratch::default());
    let objective =
        |z: [f64; 3]| prepared.mean_cost(&mut scratch.borrow_mut(), Parameters::from_log(z));
    let solution = polish_with_score(solution, &objective, |z| {
        prepared.score(&mut scratch.borrow_mut(), Parameters::from_log(z))
    });
    finish_counted(
        solution, penalised, scale, weight, histories, &rows, objective,
    )
}
// Analytic derivatives of equation 1b with respect to log(p), log(q), log(v),
// derived here in the terms of the stable form, with chi(z) = digamma(z) - ln z:
//   d/d ln p = a (chi(s) - chi(a)) + A - a phi(A / a),
//   d/d ln q = q (chi(s) - chi(q)) - A - q phi(-A / q),
//   d/d ln v = A.
// Rows are (frequency, normalized average, normalized customer weight).
#[cfg(all(test, repository_tests))]
fn score(z: [f64; 3], rows: &[(f64, Wide, f64)]) -> [f64; 3] {
    score_at(Parameters::from_log(z), rows)
}
/// [`score`] at the parameters `p`.
#[cfg(all(test, repository_tests))]
fn score_at(p: Parameters, rows: &[(f64, Wide, f64)]) -> [f64; 3] {
    let mut gradient = [0.; 3];
    let chi_q = chi(p.q);
    for &(x, m, fraction) in rows {
        let Some(t) = terms(p, x, m) else {
            return [f64::NAN; 3];
        };
        let chi_s = chi(t.s);
        let g = [
            t.a * (chi_s - chi(t.a)) + t.deviation - t.shape_deviance,
            p.q * (chi_s - chi_q) - t.deviation - t.rate_deviance,
            t.deviation,
        ];
        for (total, g) in gradient.iter_mut().zip(g) {
            *total -= fraction * g;
        }
    }
    gradient
}

/// The largest absolute entry, zero for no entries.
fn largest_magnitude(v: &[f64]) -> f64 {
    v.iter().fold(0., |m: f64, x| m.max(x.abs()))
}

// At most ten Newton polishing steps on a converged interior simplex candidate.
// Differentiate the analytic score at step 1e-4; solve only Hessians that the crate's
// solver accepts, which refuses a matrix that is not positive definite or whose scaled
// condition number is above its accuracy limit; a refusal ends the polishing.
// Backtrack at most 32 halvings. Accept only a finite lower score norm and an objective
// no larger than the old one plus 1e-12*(1+abs(cost)), to allow for rounding.
#[cfg(all(test, repository_tests))]
fn polish(
    solution: optimizer::Solution<3>,
    rows: &[(f64, Wide, f64)],
    objective: &impl Fn([f64; 3]) -> f64,
) -> optimizer::Solution<3> {
    polish_with_score(solution, objective, |z| score(z, rows))
}

fn polish_with_score(
    mut solution: optimizer::Solution<3>,
    objective: &impl Fn([f64; 3]) -> f64,
    score_fn: impl Fn([f64; 3]) -> [f64; 3],
) -> optimizer::Solution<3> {
    if !solution.converged
        || solution
            .x
            .iter()
            .any(|z| *z <= BOUNDS.0 + 1e-5 || *z >= BOUNDS.1 - 1e-5)
    {
        return solution;
    }
    let mut cost = objective(solution.x);
    if !cost.is_finite() {
        return solution;
    }
    let mut gradient = score_fn(solution.x);
    for _ in 0..10 {
        let norm = largest_magnitude(&gradient);
        if !gradient.iter().all(|v| v.is_finite()) || norm <= 1e-9 {
            break;
        }
        // Row-major; column `axis` is the central difference of the score along `axis`.
        let mut hessian = [0.; 9];
        for axis in 0..3 {
            let (mut plus, mut minus) = (solution.x, solution.x);
            plus[axis] += GRADIENT_STEP;
            minus[axis] -= GRADIENT_STEP;
            let (up, down) = (score_fn(plus), score_fn(minus));
            for row in 0..3 {
                hessian[row * 3 + axis] = (up[row] - down[row]) / (2. * GRADIENT_STEP);
            }
        }
        let hessian: [f64; 9] =
            std::array::from_fn(|k| (hessian[k] + hessian[(k % 3) * 3 + k / 3]) * 0.5);
        if !hessian.iter().all(|v| v.is_finite()) {
            break;
        }
        let Ok(direction) = cholesky::solver(3, &hessian).and_then(|s| s.solve(&gradient)) else {
            break;
        };
        let mut accepted = false;
        let mut step = 1.;
        for _ in 0..32 {
            let next = std::array::from_fn(|i| solution.x[i] - step * direction[i]);
            if next
                .iter()
                .all(|v| v.is_finite() && *v > BOUNDS.0 && *v < BOUNDS.1)
            {
                let next_cost = objective(next);
                let next_score = score_fn(next);
                if next_cost.is_finite()
                    && next_score.iter().all(|v| v.is_finite())
                    && next_cost <= cost + 1e-12 * (1. + cost.abs())
                    && largest_magnitude(&next_score) < norm
                {
                    solution.x = next;
                    cost = next_cost;
                    solution.cost = cost;
                    gradient = next_score;
                    accepted = true;
                    break;
                }
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    solution
}

/// The rows of the fit's objective: `(x, m / scale, weight / total)` for the histories of positive weight.
fn normalized_rows(histories: &[History], scale: f64, weight: f64) -> Vec<(f64, Wide, f64)> {
    histories
        .iter()
        .filter(|h| h.weight > 0.)
        .map(|h| {
            (
                f64::from(h.x),
                Wide::new(h.m).divide(scale),
                h.weight / weight,
            )
        })
        .collect()
}

#[cfg(all(test, repository_tests))]
fn finish_fit(
    solution: optimizer::Solution<3>,
    scale: f64,
    weight: f64,
    histories: &[History],
    objective: impl Fn([f64; 3]) -> f64,
) -> Result<Fit, Error> {
    let rows = normalized_rows(histories, scale, weight);
    finish_counted(solution, 0, scale, weight, histories, &rows, objective)
}

/// The status from the identification rule (`all_equal`, every average of positive weight the same), the choice
/// of [`limits::choose`], whether the search's objective and total are finite, and the screen's verdict at the
/// search's point, which is formed only when the rules before it leave the point to the screen. The rules apply in
/// the order of "The status of a fit" in the module documentation.
fn decide_status(
    all_equal: bool,
    choice: &limits::Choice,
    finite: bool,
    verdict: impl FnOnce() -> screen::Verdict,
) -> FitStatus {
    use limits::Choice;
    if all_equal {
        return FitStatus::NotIdentified;
    }
    match choice {
        Choice::Limit(kept) => FitStatus::AtModelLimit(match kept.fit.kind {
            limits::Kind::CommonSpendRate => ModelLimit::CommonSpendRate,
            limits::Kind::NoSpendVariation => ModelLimit::NoSpendVariation,
        }),
        Choice::RisesInward | Choice::BeyondRange => FitStatus::BoxLimited,
        Choice::Search if !finite => FitStatus::Stalled(StallReason::NonfiniteObjective),
        Choice::Search => match verdict() {
            screen::Verdict::Interior => FitStatus::InteriorMaximum,
            screen::Verdict::Wall => FitStatus::BoxLimited,
            screen::Verdict::Stalled(reason) => FitStatus::Stalled(reason),
        },
    }
}

/// The two limit models fitted on the histories of positive weight as the caller gave them (a monetary scale of
/// one: "The status of a fit" in the module documentation says why), with their totals over the weights as given,
/// and the choice of [`limits::choose`] against the search's total `search`.
fn choose_limit(histories: &[History], weight: f64, search: f64) -> limits::Choice {
    let rows: Vec<_> = histories
        .iter()
        .filter(|h| h.weight > 0.)
        .map(|h| (f64::from(h.x), Wide::new(h.m), h.weight / weight))
        .collect();
    let kinds = [
        limits::Kind::CommonSpendRate,
        limits::Kind::NoSpendVariation,
    ];
    let fitted = parallel::map(
        kinds.len(),
        LIMIT_ROW_COST.saturating_mul(rows.len() as u64),
        || (),
        |(), i| {
            limits::fit(kinds[i], &rows).map(|fit| limits::Fitted {
                fit,
                total: fit.total(weight, 1.),
            })
        },
    );
    limits::choose(fitted[0], fitted[1], search, weight)
}

fn finish_counted(
    solution: optimizer::Solution<3>,
    penalised: usize,
    scale: f64,
    weight: f64,
    histories: &[History],
    rows: &[(f64, Wide, f64)],
    objective: impl Fn([f64; 3]) -> f64,
) -> Result<Fit, Error> {
    // The actual objective is re-evaluated independently of the optimizer convergence flag.
    let actual = objective(solution.x);
    let normalized = Parameters::from_log(solution.x);
    let parameters = Parameters {
        v: normalized.v * scale,
        ..normalized
    };
    if !parameters.v.is_finite() || parameters.v == 0. {
        return Err(crate::Error::out_of_range(
            "the fitted rate v is too large or too small for a binary64 number in these amount units; rescale the amounts",
        ));
    }
    let log_likelihood = if parameters.validate().is_ok() {
        weighted_total(parameters, histories, weight)
            .ok()
            .filter(|v| v.is_finite() && !optimizer::at_overflow_edge(penalised, *v))
    } else {
        None
    };
    let finite = actual.is_finite() && solution.cost.is_finite() && log_likelihood.is_some();
    let gradient = if finite {
        let g = std::array::from_fn(|i| {
            let (mut plus, mut minus) = (solution.x, solution.x);
            plus[i] += GRADIENT_STEP;
            minus[i] -= GRADIENT_STEP;
            (objective(plus) - objective(minus)) / (2. * GRADIENT_STEP)
        });
        g.iter().all(|v| v.is_finite()).then_some(g)
    } else {
        None
    };
    let bounds = crate::Bound::of(solution.x, BOUNDS, 1e-5, true);
    let search_log_likelihood = log_likelihood;
    let all_equal = limits::averages_all_equal(histories);
    let choice = if all_equal {
        limits::Choice::Search
    } else {
        choose_limit(histories, weight, search_log_likelihood.unwrap_or(f64::NAN))
    };
    let status = decide_status(all_equal, &choice, finite, || {
        screen::screen(solution.x, solution.cost, solution.converged, rows)
    });
    let (limit_model, log_likelihood) = match (status, choice) {
        (FitStatus::AtModelLimit(_), limits::Choice::Limit(kept)) => {
            let Some(model) = kept.fit.public(1.) else {
                return Err(crate::Error::out_of_range(
                    "the fitted limit model's rate or scale is too large or too small for a binary64 number in these amount units; rescale the amounts",
                ));
            };
            (Some(model), Some(kept.total))
        }
        _ => (None, search_log_likelihood),
    };
    Ok(Fit {
        parameters,
        log_likelihood,
        search_log_likelihood,
        status,
        limit_model,
        diagnostics: Diagnostics {
            bounds,
            finite_objective: finite,
            gradient,
            total_weight: weight,
            monetary_scale: scale,
        },
    })
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/gamma_gamma_checks.rs"]
mod tests;

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/gamma_gamma_status_checks.rs"]
mod status_tests;

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/gamma_gamma_limit_forecast_checks.rs"]
mod limit_forecast_tests;
