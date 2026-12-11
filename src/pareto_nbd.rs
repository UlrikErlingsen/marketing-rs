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

//! Continuous-time Pareto/NBD repeat purchases with permanent dropout.
//!
//! Active customers purchase at a stationary Poisson rate and drop out at an
//! independent exponential rate. Independent Gamma distributions describe
//! population variation in these two rates. Acquisition is time zero; repeat
//! counts exclude acquisition. Rates `alpha` and `beta` use the history time unit.
//!
//! The likelihood is an ordered event-history density without parameter-free
//! summary factors. Posterior prediction uses purchase rate `alpha + T` and
//! dropout rate `beta + T`. A customer with no repeats can already have dropped
//! out; its activity probability is generally below one. This differs from a
//! purchase-triggered dropout model. Finite-horizon prediction allows `s = 1`
//! and uses its continuous limit.
//!
//! # Status of the fit
//!
//! The fixed-parameter functions, [`log_likelihood`], [`predict`] and
//! [`discounted_expected_purchases`], are checked in the crate's repository
//! against independent answer keys: 52 fixed cases of the likelihood and the
//! forecasts, computed with mpmath at 70 digits and checked by a separate
//! 95-digit calculation, and 406 cases of the discounted expected transactions,
//! computed by two routes at 60 and 90 digits. The key of the likelihood also
//! holds one fit of 1,000 customers simulated from the model. Each call of the discounted
//! expected transactions also computes a bound on its own error and refuses
//! above `1e-9` relative (see below).
//!
//! [`fit`] is experimental in this version. Its statuses mean:
//!
//! - [`FitStatus::InteriorMaximum`](crate::FitStatus::InteriorMaximum): the solver converged at an interior point, its two
//!   central-difference steps agree and the largest score is at most `2e-5`.
//!   This is a local result; it does not prove a global maximum.
//! - [`FitStatus::BoxLimited`](crate::FitStatus::BoxLimited): the best point the search found lies within `1e-3` of the edge
//!   of the search region in at least one log parameter. It is not a
//!   maximum-likelihood estimate, and [`Fit::predict`] and
//!   [`Fit::discounted_expected_purchases`] refuse it.
//! - [`FitStatus::Stalled`](crate::FitStatus::Stalled)`(`[`StallReason::SolverExhausted`](crate::StallReason::SolverExhausted)`)` and `Stalled(Nonstationary)`: the solver's checks failed, and the
//!   checked methods refuse as well.
//!
//! A caller can rely on this: the reported log likelihood is this module's
//! likelihood at the returned parameters, evaluated again in the caller's
//! units, and only an `InteriorMaximum` fit gives checked forecasts. A caller cannot
//! rely on a returned point maximizing the likelihood, on a `BoxLimited` point
//! describing the customers, or on ordinary customer data giving an `InteriorMaximum`
//! fit. On poorly identified cohorts or tight purchase clusters, the bounded search can
//! stop at a box bound (such as `alpha` reaching its lower limit `exp(-9)` times the largest
//! positive-weight observed age on rapid-repeat histories) or fail qualification. The fit
//! measures times in units of that largest age, so a uniform change of time unit does not
//! move the `alpha` limit.
//!
//! # Sources
//!
//! For the model, this crate cites the journal article by Schmittlein, Morrison and Colombo,
//! 1987, "Counting Your Customers: Who-Are They and What Will They Do Next?",
//! *Management Science* 33(1), 1-24,
//! [doi:10.1287/mnsc.33.1.1](https://doi.org/10.1287/mnsc.33.1.1). Not opened. The
//! explicit likelihood follows Fader and Hardie's note below.
//!
//! The explicit likelihood as computed here and the conditional expectation
//! follow a technical note of November 2005 by Peter S. Fader and Bruce G. S.
//! Hardie, ["A Note on Deriving the Pareto/NBD Model and Related
//! Expressions"](https://brucehardie.com/notes/009/pareto_nbd_derivations_2005-11-05.pdf).
//! The note is not peer reviewed. The note's
//! equation 41 prints `(alpha + t)^(r + x + 1)`, with the forecast horizon `t`.
//! Equation 34, the probability of being active at `T`, and the rearranged
//! expression that follows equation 41 use `alpha + T`, with the observation age
//! `T`. This crate uses `alpha + T`.
//!
//! Symbols: this crate's [`History`] names the history
//! [`repeat_purchases`](History::repeat_purchases),
//! [`last_repeat_age`](History::last_repeat_age) and
//! [`observed_age`](History::observed_age): both ages run from acquisition, and
//! neither is the time since the last purchase. The note writes the history as
//! `(x, t_x, T)`, and [`observed_age`](History::observed_age) is the note's `T`.
//! The parameters [`r`](Parameters::r), [`alpha`](Parameters::alpha),
//! [`s`](Parameters::s) and [`beta`](Parameters::beta) keep the note's names.
//!
//! # What the model assumes, and what the data must show
//!
//! While active, a customer buys at random times, as a Poisson process.
//! When customers buy at nearly fixed intervals over short histories, the
//! Poisson assumption does not hold and forecasts can overestimate future
//! purchases, especially for slower buyers; use a longer history and check
//! held-out predictions. When purchase rates hardly differ between customers,
//! [`r`](Parameters::r) runs to its
//! upper bound and the fit is not qualified (status
//! [`FitStatus::BoxLimited`](crate::FitStatus::BoxLimited)); the
//! data then do not determine how much purchase rates differ.
//!
//! On a small customer base the fit can end at a parameter bound, and even a
//! qualified fit can be unreliable before sample size and history length
//! stabilize; check a held-out period before relying on a forecast.
//!
//! # Discounted expected transactions
//!
//! [`discounted_expected_purchases`] returns the discounted expected
//! transactions (DET) of one history: standing at the observation age `T`, the
//! present value of the expected future purchases over an infinite horizon,
//! discounted continuously at rate `delta` per unit of the history time unit.
//! The quantity, its name and its closed form are stated in the journal article
//! by Fader, Hardie and Lee, 2005, "RFM and CLV: Using Iso-Value Curves for
//! Customer Base Analysis", *Journal of Marketing Research* 42(4), 415-430,
//! [doi:10.1509/jmkr.2005.42.4.415](https://doi.org/10.1509/jmkr.2005.42.4.415):
//! equation (2) on page 418 gives
//! `DET = alpha^r beta^s delta^(s-1) Gamma(r+x+1) Psi(s, s; delta (beta+T)) / (Gamma(r) (alpha+T)^(r+x+1) L)`,
//! with `Psi` the confluent hypergeometric function of the second kind (written `U` in DLMF) and `L`
//! the likelihood of the history, equation (A1) on page 428. Its definition is
//! equations (A3) to (A5) on page 428, and the integral behind the `Psi` term
//! is equation (A10) on page 429. The article calls `r` and `alpha` the shape
//! and scale parameter of the gamma distribution of purchase rates, and `s`
//! and `beta` those of the dropout rates (page 427, assumptions 3 and 4). They
//! are this module's [`Parameters`] fields of the same names: `alpha` and `beta`
//! enter the gamma densities as in `alpha^r lambda^(r-1) exp(-alpha lambda) / Gamma(r)`,
//! the form in which the article's equations (A1) and (A9) hold. Its `x`, `t_x`
//! and `T` are the [`History`] fields `repeat_purchases`, `last_repeat_age` and `observed_age`. The article converts a
//! yearly discount rate `d` to `delta = ln(1 + d)`, or `ln(1 + d) / k` for data
//! recorded in `k` periods a year (page 428).
//!
//! This module evaluates an equivalent form, derived here from equation (2) of
//! the article. Dividing equation (2) by the probability of being active at
//! `T`, the first term of `L` over `L`, cancels every gamma function and power
//! of `alpha` and `beta`, and with
//! `U(s, s, z) = z^(1-s) exp(z) E_s(z)` (F. W. J. Olver et al., eds., *NIST Digital
//! Library of Mathematical Functions*, <https://dlmf.nist.gov/>, Release 1.2.8 of
//! 2026-09-15, equation 8.19.16; written `Psi` above) it becomes
//! `DET = P(active) * (r + x) / (alpha + T) * (beta + T) * F(s, delta (beta + T))`,
//! where `F(s, z) = exp(z) E_s(z)`: for a customer active at `T`, the posterior
//! mean purchase rate times the posterior mean of `1 / (mu + delta)`, times the
//! probability of being active. `P(active)` is the activity probability that
//! [`predict`] returns, from this module's likelihood, and `F` comes from the
//! crate's shared evaluation of `exp(z) E_s(z)`. The factors are combined in
//! logarithms. Because `Psi` itself is never formed, an error in `z` is not
//! amplified by `|1 - s| + 1`.
//!
//! Error bound (derived here for this crate's implementation): the relative error
//! is at most `1e-9`. Each call computes a bound on it from
//! four parts: the rounding of the scaled inputs of the likelihood, `alpha`,
//! `beta`, `t_x` and `T` divided by the largest of `alpha`, `beta` and `T`, which
//! moves the logarithm of total over active likelihood by at most about
//! `3 * f64::EPSILON * (r + x + s + 1)`; the error of that logarithm from the
//! sizes of the terms that the likelihood adds and from its adaptive Gauss-Legendre quadrature
//! (8- and 16-point panels accepted when they agree to this crate's `2e-12` tolerance,
//! taken as the quadrature error); the bound of the shared function, at most `1e-12`;
//! and the rounding of the logarithmic combination. The call refuses when the bound
//! exceeds `1e-9`. That refusal is a guard and rarely applies to a value in the
//! normal range: a bound above `1e-9` needs a logarithm of total over active
//! likelihood near `3.5e5`, so `P(active)` is below `exp(-3.5e5)`, and the other
//! factors are far too small to bring the value back into the normal range.
//!
//! Admitted range: everything that [`log_likelihood`] supports (see below),
//! finite `alpha + T` and `beta + T`, and `2^-1000 <= delta * (beta + T) <= 2^1000`.
//! `delta` must be positive and finite. A value is refused when `alpha + T` or
//! `beta + T` overflows even if it would be representable, as [`predict`]
//! refuses such a history at a positive horizon. At horizon zero [`predict`]
//! returns the activity probability and two zeros without forming these sums,
//! so it answers where this value refuses. As `delta` falls toward zero, the value tends to the expected number of
//! all future transactions when `s > 1`, and grows without bound when `s <= 1`,
//! where that number is infinite; below the admitted range the call returns an
//! error. A result outside the normal binary64 range also returns an error.
//!
//! # Numerical support
//!
//! Positive finite parameters and valid times are necessary but do not guarantee
//! numerical support. Evaluation requires `r >= 1e-8`, `s >= 1e-8`, and
//! `r + x + s <= 10000`, with the sum formed as `(r + x) + s` in binary64. Each
//! limit refuses with its own text; when an input breaks more than one, the
//! first of these names it:
//!
//! - `r < 1e-8`: "Pareto/NBD purchase-rate shape r is below 1e-8, the smallest
//!   value for which this crate evaluates the model. Check that r is the
//!   intended value."
//! - `s < 1e-8`: "Pareto/NBD dropout-rate shape s is below 1e-8, the smallest
//!   value for which this crate evaluates the model. Check that s is the
//!   intended value."
//! - `r + x + s > 10000`: "Pareto/NBD shape r plus the customer's repeat
//!   purchase count x plus shape s is above 10,000, the largest total for which
//!   this crate evaluates the model. Check that x counts one customer's repeat
//!   purchases and that r and s are the intended values."
//!
//! [`log_likelihood`], [`predict`] and [`discounted_expected_purchases`] can
//! return these texts. [`fit`] refuses the total limit with texts of its own
//! (see Fitting). [`Fit::predict`] and [`Fit::discounted_expected_purchases`]
//! refuse the total limit with a text of their own, since the fit chose the
//! shapes: "Pareto/NBD fitted shapes r and s plus this customer's repeat
//! purchase count x exceed 10,000, the largest total for which this crate
//! evaluates the model. Check that x counts one customer's repeat purchases." A
//! fit's shapes are at least `exp(-9)`, so these two methods never meet the
//! shape limits. After scaling times by `max(alpha, beta, T)`, each of
//! `alpha`, `beta`, and `T` must be at least `1e-150`. A positive last-purchase
//! age must survive scaling. Unsupported arithmetic and positive-output
//! underflow return [`crate::Error`].
//!
//! The dropout integral uses a logarithmic change of variable with positive
//! Gauss-Legendre panels. Independent 8- and 16-point rules must agree to relative
//! `2e-12`. The transformed interval is at most 700; subdivision depth is at most
//! 12 and the shared panel budget is 4096. These are floating-point error checks,
//! not interval bounds or a uniform accuracy guarantee.
//!
//! # Fitting
//!
//! [`fit`] scales the largest positive-weight observation age to one. Four fixed
//! starts and one final restart minimize mean negative weighted log likelihood.
//! Log parameters stay within `[-9, 9]`; each solver start allows 3000 iterations.
//! Resource limits are 20000 rows, 40000 objective evaluations and 100 million
//! row evaluations. The row limit counts rows, rows of weight zero included, not
//! customers. Customers with the same history can share one row whose
//! [`weight`](History::weight) is their number: that row adds its weight times its
//! log likelihood to the objective, where separate rows add the log likelihood
//! once per customer, the same total in exact arithmetic (derived here),
//! so grouping changes the fit only by rounding and lowers its cost. Invalid
//! zero-weight rows still refuse the fit.
//!
//! A fit in which no customer with a positive weight has a repeat purchase
//! refuses at once, before the search, with an error that says to wait until
//! some customers have bought again. This is derived here from the model's
//! assumptions: a customer
//! with no repeat purchase contributes the probability of no purchase before
//! `T`, which rises toward one as the purchase rate falls toward zero, whatever
//! the dropout parameters. Such data have no maximum of the likelihood inside
//! the parameter space and carry no information about dropout. One customer
//! with a repeat purchase and a positive weight is enough to start the search.
//!
//! A candidate the solver tries that breaks the evaluation limit
//! `r + x + s <= 10000` for a row of positive weight gets an infinite cost, and
//! the search goes on; rows of weight zero are not evaluated. The point the fit
//! qualifies, and the points of its central differences, must meet the limit
//! for every row of positive weight; otherwise the fit refuses with one of two
//! texts of its own.
//!
//! - A point of the central differences goes past the limit while the search's
//!   best point meets it: "Pareto/NBD fit cannot check its result: at the best
//!   point the search found, shape r plus shape s plus the largest repeat
//!   purchase count x is so close to 10,000, the largest total for which this
//!   crate evaluates the model, that the fit's numerical check of that point
//!   goes past it. Either a customer has nearly 10,000 repeat purchases, or
//!   r + s is so large that the fitted purchase rates or dropout rates barely
//!   vary between customers. The Pareto/NBD fit is experimental in this
//!   version; another model of this crate, such as BG/NBD, can be tried."
//! - No point the search tries meets the limit: "Pareto/NBD fit cannot evaluate
//!   the model on these data: a customer with a positive weight has 10,000 or
//!   more repeat purchases, so shape r plus that count plus shape s is above
//!   10,000, the largest total for which this crate evaluates the model, at
//!   every point the search can try. Check that x counts one customer's repeat
//!   purchases." Derived here from the code: the search then finds no point it
//!   can evaluate and returns its first start, `r = s = 0.5`, where
//!   `0.5 + x + 0.5 > 10000` holds exactly when `x >= 10000`; and such a row
//!   breaks the limit at every point, since the shapes are at least `exp(-9)`.
//!
//! A fit that includes a customer with `x` near 10000 can therefore refuse even
//! where a nearby boundary result exists, because central differences multiply a
//! shape by up to `exp(1e-4)` and can cross `r + x + s > 10000` (even for smaller
//! `x` when the solver moves toward large `r` or `s`). On ordinary customer bases the
//! first text appears with small counts, when the search moves toward large `r`
//! and `s` (see Status of the fit).
//!
//! The meaning of large shapes in the first text is derived here from the
//! model's gamma distributions: a gamma distribution with shape `k` has a
//! standard deviation of `1 / sqrt(k)` times its mean, so a shape above 2,500
//! gives purchase rates (shape `r`) or dropout rates (shape `s`) whose standard
//! deviation is below 2% of their mean. The first text means that a point of
//! the central differences, which multiplies one shape by at most `exp(1e-4)`,
//! has `r + x + s` above 10,000 for a count `x` of the data; at the best point
//! `r + s` is then above `(10000 - x) exp(-1e-4)`. When the largest count is
//! below 5,000, `r + s` is therefore above 5,000 at the best point, and at least
//! one of the two shapes is above 2,500.
//!
//! The fit's shapes stay within `exp(-9)` and `exp(9)`, and its central
//! differences move them by a factor of at most `exp(1e-4)`, so a fit never
//! returns the two texts for a shape below `1e-8`. Its final evaluation in the
//! caller's units uses the shapes and counts of the qualified point, so it
//! never meets the total limit either.
//!
//! A fit near the row limit is slow. The work limit allows up to 100 million row
//! evaluations, so a fit can take several minutes.
//!
//! A candidate needs an interior solution and a stationary objective to qualify.
//! Two central-difference steps, `1e-4` and `5e-5`, must agree within `2e-6`.
//! The maximum absolute mean-objective score must not exceed `2e-5`; a candidate
//! within `1e-3` of a log bound fails qualification. Only a qualified [`Fit`]
//! permits its checked [`Fit::predict`] method. Its read-only evaluation count
//! counts solver objective calls; diagnostic and caller-unit checks are separate.
//! Local multistart optimization does not establish a global maximum or identify
//! the population parameters. This module does not estimate covariance or intervals.
//!
//! ```
//! use marketing::pareto_nbd::{History, Parameters, discounted_expected_purchases};
//! let parameters = Parameters { r: 0.8, alpha: 12., s: 0.4, beta: 25. };
//! let history = History::new(4, 20., 36.);
//! let delta = 0.15f64.ln_1p() / 52.; // 15 % a year, with weekly time units
//! let det = discounted_expected_purchases(parameters, history, delta)?;
//! assert!(det > 0.);
//! # Ok::<(), marketing::Error>(())
//! ```
//!
//! ```
//! use marketing::pareto_nbd::{History, Parameters, predict};
//! let parameters = Parameters { r: 1., alpha: 2., s: 1., beta: 2. };
//! let history = History::new(0, 0., 2.);
//! let prediction = predict(parameters, history, 4.)?;
//! assert!((prediction.probability_active - 0.4).abs() < 1e-10);
//! # Ok::<(), marketing::Error>(())
//! ```
mod fitting;
mod integral;
use crate::{Error, exponential_integral};
pub use fitting::{Diagnostics, Fit, fit, total_log_likelihood, validate_histories};
use statrs::function::gamma::ln_gamma;

/// Independent Gamma purchase and dropout rates, with positive finite parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Parameters {
    /// Gamma purchase-rate shape, positive and finite.
    pub r: f64,
    /// Gamma purchase-rate parameter in the history time unit.
    pub alpha: f64,
    /// Gamma permanent-dropout-rate shape, positive and finite.
    pub s: f64,
    /// Gamma dropout-rate parameter in the history time unit.
    pub beta: f64,
}
impl Parameters {
    /// Check finite positive parameters; evaluation also enforces numerical support.
    pub fn validate(self) -> Result<(), Error> {
        if [self.r, self.alpha, self.s, self.beta]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(error("parameters must be positive and finite"));
        }
        Ok(())
    }
    fn from_log(z: [f64; 4]) -> Self {
        let [r, alpha, s, beta] = z.map(f64::exp);
        Self { r, alpha, s, beta }
    }
}

/// A customer active at time zero. All times use the same unit.
///
/// [`weight`](History::weight) is a likelihood weight: it counts the customers that share this
/// history in [`fit`], not transactions. Every forecast of one history ignores
/// it and answers for one customer. For a row that stands for several customers,
/// multiply the forecast by the weight to get their total.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct History {
    /// `x`: the number of repeat purchases after acquisition. The first purchase is not counted.
    pub repeat_purchases: u32,
    /// `t_x`: the age at the last repeat purchase, measured from acquisition; zero when
    /// `repeat_purchases` is zero.
    pub last_repeat_age: f64,
    /// `T`: the positive age at the end of the observation period, measured from acquisition.
    pub observed_age: f64,
    /// Nonnegative customer pooling weight, ignored by fixed-history outputs.
    #[cfg_attr(feature = "serde", serde(default = "crate::unit_weight"))]
    pub weight: f64,
}
impl History {
    /// A history of weight 1: `repeat_purchases` repeat purchases after acquisition, the last at age
    /// `last_repeat_age` (zero when there is none), observed up to age `observed_age`. Both ages are
    /// measured from acquisition, in the time unit of the forecast horizon.
    ///
    /// `last_repeat_age` is not the time since the last purchase. A history built with that time
    /// in its place, `observed_age - last_repeat_age` where the age belongs, is still valid input
    /// and returns a different, wrong answer without an error.
    pub fn new(repeat_purchases: u32, last_repeat_age: f64, observed_age: f64) -> Self {
        Self {
            repeat_purchases,
            last_repeat_age,
            observed_age,
            weight: 1.,
        }
    }
    /// The same history with frequency weight `weight`, for a fit of pooled histories.
    pub fn with_weight(self, weight: f64) -> Self {
        Self { weight, ..self }
    }
    /// Check time ordering, the zero-repeat convention and finite nonnegative weight.
    pub fn validate(self) -> Result<(), Error> {
        if !self.last_repeat_age.is_finite()
            || !self.observed_age.is_finite()
            || self.last_repeat_age < 0.
            || self.last_repeat_age > self.observed_age
            || self.observed_age <= 0.
            || !self.weight.is_finite()
            || self.weight < 0.
            || (self.repeat_purchases == 0 && self.last_repeat_age != 0.)
        {
            return Err(error(
                "history requires 0<=tx<=T, T>0, x=0 implies tx=0, and finite nonnegative weight",
            ));
        }
        Ok(())
    }
}

/// Activity probability and purchase means over a finite future horizon.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Prediction {
    /// Posterior probability of being active at the observation cutoff.
    pub probability_active: f64,
    /// Expected future purchases conditional on being active at the cutoff.
    pub expected_if_active: f64,
    /// Expected future purchases, including possible prior dropout.
    pub expected_purchases: f64,
}
fn error(message: &'static str) -> Error {
    crate::Error::invalid(message)
}
fn finite(value: f64) -> Result<f64, Error> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(crate::Error::precision(
            "arithmetic exceeds supported accuracy/range",
        ))
    }
}
fn logadd(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

// Return log of the active likelihood and log of total/active. Scale times to
// avoid powers of dimensional quantities; retain -x*ln(scale) in the density.
fn components(p: Parameters, h: History) -> Result<(f64, f64), Error> {
    components_detail(p, h).map(|c| (c.active, c.ratio))
}

/// The two logarithms of [`components`], with a bound on the absolute error of the second.
struct Components {
    active: f64,
    ratio: f64,
    /// Bound on the absolute error of `ratio`, the logarithm of total over active likelihood.
    ratio_error: f64,
}

/// Refusal when the purchase-rate shape `r` is below `1e-8`.
const SHAPE_R_BELOW_LIMIT: &str = "Pareto/NBD purchase-rate shape r is below 1e-8, the smallest value for which \
     this crate evaluates the model. Check that r is the intended value.";
/// Refusal when the dropout-rate shape `s` is below `1e-8`.
const SHAPE_S_BELOW_LIMIT: &str = "Pareto/NBD dropout-rate shape s is below 1e-8, the smallest value for which \
     this crate evaluates the model. Check that s is the intended value.";
/// Refusal when `r + x + s`, computed as `(r + x) + s` in binary64, is above 10,000.
const TOTAL_ABOVE_LIMIT: &str = "Pareto/NBD shape r plus the customer's repeat purchase count x plus shape s is \
     above 10,000, the largest total for which this crate evaluates the model. Check that x counts one \
     customer's repeat purchases and that r and s are the intended values.";

/// The quadrature accepts a panel when its 16- and 8-point rules agree to this relative tolerance; the bound of
/// `ratio` takes that agreement as the quadrature's relative error.
const QUADRATURE_AGREEMENT: f64 = 2e-12;

// The arithmetic of `active` and `ratio` stays as it is, so that their bits do not change; the error bound is
// computed alongside from the same intermediate values.
fn components_detail(p: Parameters, h: History) -> Result<Components, Error> {
    p.validate()?;
    h.validate()?;
    let k = p.r + f64::from(h.repeat_purchases);
    // The three limits of numerical support, each with its own text; when an input breaks more than one, the
    // first in this order names it.
    if p.r < 1e-8 {
        return Err(crate::Error::precision(SHAPE_R_BELOW_LIMIT));
    }
    if p.s < 1e-8 {
        return Err(crate::Error::precision(SHAPE_S_BELOW_LIMIT));
    }
    if k + p.s > 1e4 {
        return Err(crate::Error::precision(TOTAL_ABOVE_LIMIT));
    }
    let scale = p.alpha.max(p.beta).max(h.observed_age);
    let (alpha, beta, t, tx) = (
        p.alpha / scale,
        p.beta / scale,
        h.observed_age / scale,
        h.last_repeat_age / scale,
    );
    if alpha.min(beta).min(t) < 1e-150 || (h.last_repeat_age > 0. && tx == 0.) {
        return Err(crate::Error::precision(
            "time ratios exceed supported numerical accuracy",
        ));
    }
    let rising = if h.repeat_purchases <= 128 {
        (0..h.repeat_purchases)
            .map(|i| (p.r + f64::from(i)).ln())
            .sum::<f64>()
    } else {
        ln_gamma(k) - ln_gamma(p.r)
    };
    let active = finite(
        rising
            - f64::from(h.repeat_purchases) * (scale.ln() + (alpha + t).ln())
            - p.r * (t / alpha).ln_1p()
            - p.s * (t / beta).ln_1p(),
    )?;
    // The log ratio is a scale-free function of six rounded numbers: alpha, beta, tx and t divided by `scale`, and
    // the sums alpha + tx and beta + tx below. Each carries one rounding of relative size at most EPSILON / 2.
    // Writing the ratio as ln(1 + D/A), with D the dropout term over A the active term, its derivative with respect
    // to the logarithm of each number is at most k for alpha, s + 1 for beta, k + 2 s for t, and about
    // 1.6 (k + s + 1) for tx, through the lower end of the dropout integral; together at most about 6 times
    // (EPSILON / 2) (k + s + 1). This error does not shrink with 1 - P(active), so it is added whole. When the
    // scaled tx and t round to the same number although tx < t, the true ratio is at most about
    // s (t - tx) / (beta + t), below EPSILON s, which the same term covers.
    let input_rounding = 3. * f64::EPSILON * (k + p.s + 1.);
    if tx == t {
        return Ok(Components {
            active,
            ratio: 0.,
            ratio_error: if h.last_repeat_age < h.observed_age {
                input_rounding
            } else {
                0.
            },
        });
    }
    let a = alpha + tx;
    let b = beta + tx;
    let width = t - tx;
    // Positive integral after u=tx+c*expm1(v). Choose c to resolve both
    // initial logarithmic slopes and never integrate a narrow endpoint spike.
    let c = a.min(b).min(a / k).min(b / (p.s + 1.));
    let end = (width / c).ln_1p();
    let integral = integral::integrate(end, |v| {
        let displacement = c * v.exp_m1();
        (v - k * (displacement / a).ln_1p() - (p.s + 1.) * (displacement / b).ln_1p()).exp()
    })?;
    let log_da = p.s.ln() + c.ln() - b.ln()
        + integral.ln()
        + k * (width / a).ln_1p()
        + p.s * (width / b).ln_1p();
    let ratio = finite(logadd(0., log_da))?;
    // Each term of `log_da` and each exponent inside the integral carries a few roundings relative to its own
    // size; the exponents inside are at most `end + k ln(1 + width/a) + (s + 1) ln(1 + width/b)`. Four
    // `f64::EPSILON` per unit of these sizes covers them, and the quadrature adds its agreement. An error `e` in
    // `log_da` moves `ratio = ln(1 + exp(log_da))` by at most `e * (1 - exp(-ratio))`.
    let sizes = p.s.ln().abs()
        + c.ln().abs()
        + b.ln().abs()
        + integral.ln().abs()
        + end
        + 2. * (k * (width / a).ln_1p() + (p.s + 1.) * (width / b).ln_1p());
    let log_da_error = QUADRATURE_AGREEMENT + 4. * f64::EPSILON * sizes;
    let ratio_error = log_da_error * -(-ratio).exp_m1() + f64::EPSILON * ratio + input_rounding;
    Ok(Components {
        active,
        ratio,
        ratio_error,
    })
}

/// Log likelihood of the ordered repeat-event history, without parameter-free
/// summary-statistic factors. Scaling all times and both rates by `c` changes
/// the log likelihood by `-x * ln(c)`. Weight does not multiply this single-history value.
///
/// Returns an error for invalid input, a shape or count outside numerical
/// support (`r` below `1e-8`, `s` below `1e-8`, or `r + x + s` above 10,000,
/// each with its own text, quoted in the [module documentation](self#numerical-support)),
/// unsupported time ratios, nonfinite arithmetic, or quadrature work or
/// accuracy exhaustion.
pub fn log_likelihood(p: Parameters, h: History) -> Result<f64, Error> {
    let (active, ratio) = components(p, h)?;
    finite(active + ratio)
}

/// Expected purchases over a finite future horizon, allowing every positive `s`.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::predict`], which refuses a fit that did not qualify.
///
/// A zero horizon returns zero purchase means. Activity probability still comes
/// from the observation history. Returns an error for an invalid horizon, any
/// unsupported likelihood calculation, nonfinite arithmetic, or underflow of
/// a positive activity probability or purchase mean. The unsupported likelihood
/// calculations include the three limits of numerical support, `r` below `1e-8`,
/// `s` below `1e-8` and `r + x + s` above 10,000, each with its own text, quoted
/// in the [module documentation](self#numerical-support); they refuse at every
/// horizon, zero included. History weight is ignored.
pub fn predict(p: Parameters, h: History, horizon: f64) -> Result<Prediction, Error> {
    if !horizon.is_finite() || horizon < 0. {
        return Err(error("horizon must be finite and nonnegative"));
    }
    let (_, ratio) = components(p, h)?;
    let probability_active = (-ratio).exp();
    if probability_active == 0. {
        return Err(crate::Error::below_normal_unvalued(
            "active probability underflows supported range",
        ));
    }
    if horizon == 0. {
        return Ok(Prediction {
            probability_active,
            expected_if_active: 0.,
            expected_purchases: 0.,
        });
    }
    let b = finite(p.beta + h.observed_age)?;
    let a = finite(p.alpha + h.observed_age)?;
    let z = finite(horizon / b)?.ln_1p();
    let w = (1. - p.s) * z;
    // expm1(w)/w has a continuous limit of one, including s=1.
    let correction = if w == 0. { 1. } else { w.exp_m1() / w };
    let log_mean =
        (p.r + f64::from(h.repeat_purchases)).ln() - a.ln() + b.ln() + z.ln() + correction.ln();
    let expected_if_active = finite(log_mean.exp())?;
    let expected_purchases = finite((log_mean - ratio).exp())?;
    if expected_if_active <= 0. || expected_purchases <= 0. {
        return Err(crate::Error::below_normal_unvalued(
            "positive prediction underflows supported range",
        ));
    }
    Ok(Prediction {
        probability_active,
        expected_if_active,
        expected_purchases,
    })
}

/// Largest relative error bound that [`discounted_expected_purchases`] accepts. See the module documentation.
const DET_TOLERANCE: f64 = 1e-9;

/// Discounted expected transactions (DET) of one history at continuous discount rate `delta`, standing at the
/// observation age `T`: the present value of the expected future purchases over an infinite horizon, with
/// purchases discounted continuously at rate `delta` per unit of the history time unit.
/// `continuous_rate` is a continuous discount rate per unit of time, written `delta` in the
/// formulas here: a payment `u` time units later counts `exp(-delta * u)` as much. A rate `d` per
/// period converts to `ln(1 + d)`.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::discounted_expected_purchases`], which refuses a fit that did not qualify.
///
/// Returns an error for an invalid `delta`, any unsupported likelihood calculation, a value of
/// `delta * (beta + T)` outside `2^-1000` to `2^1000`, an error bound above `1e-9` relative, or a result outside
/// the normal binary64 range. The unsupported likelihood calculations include the three limits of numerical
/// support, `r` below `1e-8`, `s` below `1e-8` and `r + x + s` above 10,000, each with its own text, quoted in the
/// [module documentation](self#numerical-support). History weight is ignored.
pub fn discounted_expected_purchases(
    p: Parameters,
    h: History,
    continuous_rate: f64,
) -> Result<f64, Error> {
    let (value, bound) = discounted_with_bound(p, h, continuous_rate)?;
    // A guard that no value in the normal range reaches: a bound above 1e-9 needs a log ratio of the likelihood
    // near 3.5e5, so P(active) < exp(-3.5e5), and the other factors cannot bring the value back into the normal
    // range. The test `the_bound_guard_refuses_with_its_own_message` reaches it with a value far below that range.
    if bound.is_nan() || bound > DET_TOLERANCE {
        return Err(crate::Error::precision(
            "discounted expected transactions cannot be bounded within their tolerance",
        ));
    }
    if !value.is_finite() || value < f64::MIN_POSITIVE {
        return Err(crate::Error::out_of_range(
            "discounted expected transactions exceed the supported range",
        ));
    }
    Ok(value)
}

/// The discounted expected transactions before the range check, with a bound on their relative error.
fn discounted_with_bound(p: Parameters, h: History, delta: f64) -> Result<(f64, f64), Error> {
    if !delta.is_finite() || delta <= 0. {
        return Err(error("discount rate must be finite and positive"));
    }
    let c = components_detail(p, h)?;
    let a = finite(p.alpha + h.observed_age)?;
    let b = finite(p.beta + h.observed_age)?;
    let z = delta * b;
    if !(exponential_integral::SMALLEST_Z..=exponential_integral::LARGEST_Z).contains(&z) {
        return Err(crate::Error::out_of_range(
            "delta * (beta + T) must lie between 2^-1000 and 2^1000",
        ));
    }
    // F = exp(z) E_s(z) with z = delta (beta + T); (beta + T) F is the posterior mean of 1 / (mu + delta) for a
    // customer active at T.
    let f = exponential_integral::evaluate(p.s, z)?;
    let k = p.r + f64::from(h.repeat_purchases);
    let logs = [k.ln(), a.ln(), b.ln(), f.value.ln()];
    let log_value = (logs[0] - logs[1]) + (logs[2] + logs[3]) - c.ratio;
    // Rounding of each logarithm and of the sums, relative to their sizes; the rounding of alpha + T, beta + T
    // and delta (beta + T), whose effect on F has relative condition number at most one; and the final exp.
    let combination =
        2. * f64::EPSILON * (logs.iter().map(|v| v.abs()).sum::<f64>() + c.ratio + log_value.abs())
            + 6. * f64::EPSILON;
    Ok((log_value.exp(), c.ratio_error + f.bound + combination))
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/pareto_nbd_det_bound.rs"]
mod det_bound;
