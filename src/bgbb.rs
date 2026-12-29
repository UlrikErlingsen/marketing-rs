//! BG/BB for binary purchase opportunities in a noncontractual setting.
//!
//! Supply `n` observed opportunities after acquisition, `x` opportunities with
//! a purchase and the last purchase opportunity `tx`. Multiple purchases in one
//! opportunity count once. All customers need a consistent opportunity definition.
//! With no purchases, `tx` must be zero.
//! Weights pool identical histories. Single-history equations ignore the weight.
//!
//! [`fit`] divides every weight by the largest weight before any sum, pools the
//! ratios of identical histories, adds the log likelihood of each pooled history
//! times its pooled ratio, and divides that sum by the total of the ratios. The
//! search therefore sees a weighted mean. Sorting each history's ratios
//! before summing makes pooling independent of input order. The reported
//! total uses the caller's weight scale and must be finite.
//!
//! Valid rows whose ratios round to zero are omitted from the search.
//! Equal positive weights give unit ratios. Common scaling can change
//! the computed ratios, even for a power of two if a weight rounds in
//! the subnormal range. See `tests/weighted_fits.rs` for sample comparisons.
//!
//! # The status of a fit
//!
//! [`fit`] returns a [`Fit`] whose [`Fit::status`] tells how
//! the search ended and whether the fit is qualified to forecast. The rules run in this order:
//!
//! 1. **Identification.** The four parameters `(alpha, beta, gamma, delta)` are not identified
//!    when no counted history has a purchase (`x = 0` for every counted row) or when no counted
//!    history has more than two observed opportunities (`n <= 2` for every counted row, since all
//!    six histories with `n <= 2` depend on at most three moments). In either case `fit` reports
//!    [`FitStatus::NotIdentified`] with [`Fit::limit_model`] `None` and [`Fit::converged`] `false`.
//! 2. **Limit models and multi-start search.** On identified data, `fit` first runs the bounded
//!    Nelder–Mead search of `[-12, 12]^4`, fits every possible limit model among the 15 models
//!    below, and runs a bounded trust-region Newton search of the full model from the Nelder–Mead
//!    end, starts placed at log-parameter depth `3` from the origin along each fitted limit
//!    model's path (clamped to `[-12, 12]^4`), eight fixed interior and corner-regime starts, 12
//!    Halton starts over `[ln 0.02, ln 50]^4`, and 8 wide-box Halton starts over
//!    `[ln 0.001, ln 1000]^4`. For finite starting mean log likelihood `f0`, Newton
//!    must beat the rounded threshold `f0 + 1e-10 * (1 + |f0|)`. A nonfinite `f0`
//!    skips this test. The candidate must also lower the stored cost when finite.
//!    The cost check uses the pooled evaluation or, if nonfinite, the negative
//!    Newton objective.
//! 3. **Model limit comparison.** If the best fitted limit model has a strictly higher weighted
//!    mean log likelihood than the search's point (and if a strictly simpler limit model nested
//!    in it reaches the rounded cutoff `best - 1e-10 * (1 + |best|)` and beats the search,
//!    keeping the simpler nested model), `fit` reports [`FitStatus::AtModelLimit`] with
//!    [`LimitModel::limit`], stores the kept [`LimitModel`] in [`Fit::limit_model`], sets
//!    [`Fit::log_likelihood`] to the limit model's total, and sets [`Fit::converged`] to `false`.
//! 4. **Newton screen and wall test.** Otherwise `fit` evaluates the analytic score and Hessian of
//!    the weighted mean log likelihood in `(ln alpha, ln beta, ln gamma, ln delta)` at the
//!    search's point. If the search met its stopping rule and the Newton screen accepts a strict
//!    local maximum inside `[-12, 12]^4`, `fit` reports [`FitStatus::InteriorMaximum`] with
//!    [`Fit::converged`] `true`. Otherwise, if a coordinate sits within `1e-4` of a box wall with
//!    an outward or flat score, `fit` reports [`FitStatus::BoxLimited`]; else [`FitStatus::Stalled`]
//!    with [`StallReason::SolverExhausted`], [`StallReason::UnstableScore`], or
//!    [`StallReason::Nonstationary`].
//!
//! # The limit models
//!
//! Writing Fader, Hardie and Shang (2010), equation (5), in terms of the purchase-side moments
//! `M_P(x, k) = E[p^x (1 - p)^k]` and dropout-side moments `M_Q(i, k) = E[q^i (1 - q)^k]`,
//!
//! `L(x, tx, n) = M_P(x, n - x) M_Q(0, n) + sum_{j = tx}^{n - 1} M_P(x, j - x) M_Q(1, j)`,
//!
//! replacing either or both Beta mixing laws by a boundary law yields 15 limit models on
//! identified data: [`Purchase`] in `{Beta, Common, Polarized, Certain}` paired with [`Dropout`]
//! in `{Beta, Common, Polarized, Never}`, excluding `(Beta, Beta)`. The two degenerate laws
//! `p = 0` and `q = 1` assign probability zero to every history with `x >= 1` and therefore never
//! occur on identified data. [`LimitModel::limit`] maps a kept limit model to its dropout
//! [`ModelLimit`] (`NoDropout`, `CommonDropout`, or `PolarizedDropout`) when dropout is at a
//! limit, and otherwise to its purchase [`ModelLimit`] (`CommonPurchaseRate`, `PolarizedPurchase`,
//! or `CertainPurchase`).
//!
//! # Forecasts at a model limit
//!
//! [`Fit::predict`] and [`Fit::discounted_expected_purchases`] return [`FitForecast<T>`],
//! carrying the forecast `value` and an `Option<ModelLimit>` `warning`. Under
//! [`FitStatus::InteriorMaximum`] they use the free function and set
//! `warning` to `None`. Under [`FitStatus::AtModelLimit`] they evaluate the kept [`Fit::limit_model`]
//! directly with `warning: Some(limit)`:
//!
//! - `probability_active_next_opportunity = M_P(x, n - x) M_Q(0, n + 1) / L(x, tx, n)` (computed
//!   in log space, with closed forms for `Never`, `Polarized`, `(Common, Common)`, `Certain`, and
//!   `Polarized` purchase with `x > 0`, and `scale_by_alive` preserving relative accuracy even
//!   when `probability_active_next_opportunity` underflows the normal binary64 range).
//! - Posterior active purchase mean `E[p | alive at n, h]` is `(alpha + x) / (alpha + beta + n)`
//!   for `Purchase::Beta`, `p` for `Purchase::Common`, `1` (if `x > 0`) or `0` (if `x = 0`) for
//!   `Purchase::Polarized`, and `1` for `Purchase::Certain`.
//! - Over `m` future periods, expected purchases are `alive * p_post * H(m)`, where `H(m)` is
//!   `m` for `Never` and `Polarized` dropout, `(1 - (1 - q)^m) / q` for `Common` dropout, and the
//!   Beta survival sum for `Beta` dropout.
//! - Discounted expected remaining transactions at per-period discount `d` are
//!   `alive * p_post / d` (`Never` and `Polarized` dropout), `alive * p_post / (d + q)` (`Common`
//!   dropout), and the `2F1` series up to 20,000 terms after the first or the Euler Beta-integral evaluator at
//!   smaller discounts (`Beta` dropout, matching [`discounted_expected_purchases`]).
//! - Histories with probability zero under the kept limit model (for example `x < tx` under
//!   `Purchase::Certain` or `0 < x < n` under `(Purchase::Polarized, Dropout::Never)`), invalid
//!   limit-model parameters, and unqualified statuses (`NotIdentified`, `BoxLimited`, `Stalled`)
//!   are refused.
//!
//! A direct likelihood or fixed-probability calculation takes `n - tx`
//! historical recurrence steps. A request over 1,000,000 steps returns an error
//! before any step. A fit counts the historical recurrence steps (`n - tx` over
//! distinct counted histories with a nonzero pooled relative weight) actually
//! performed across every phase of the fit: the Nelder–Mead search, the
//! limit-model searches, the multi-start trust-region Newton search, any winner
//! re-evaluation, the limit refinement, the kept-limit check, and the
//! analytic-derivative screen. [`fit`] enforces the default ceiling of
//! 4,000,000,000 steps (`FitOptions::default()`), and [`fit_with_options`] lets
//! the caller set [`FitOptions::max_work_steps`]. When an evaluation or history
//! step would exceed that budget, the fit stops immediately and returns
//! [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit). The threads of the
//! feature `parallel` draw on the same count of steps, so together they never
//! take more than the budget.
//!
//! On Linux x86-64, `sim_100000_365` in `tests/fixtures/bgbb_fit_budget` of the
//! crate's repository (100,000 customers over 365 periods) takes 3,022,055,214
//! steps, and `sim_10000_1095` (10,000 over 1,095 periods) 2,810,008,206. The
//! search can take a different number of evaluations on another platform.
//!
//! The sum of `n - tx` across distinct histories bounds the work of one full
//! evaluation. It cannot tell you whether the entire fit will finish. To raise
//! the ceiling, pass a larger [`FitOptions::max_work_steps`] to [`fit_with_options`].
//!
//! A forecast takes `future_periods + 2 * (n - tx)` recurrence steps. A request
//! over 1,000,000 steps returns an error before any step, with no partial
//! forecast; admitted forecasts keep their arithmetic. The discounted expected
//! residual transactions apply the same historical work rule with no future
//! periods, sum the hypergeometric series for up to 20,000 terms after the
//! first. The free function can switch early to Euler integration if the remaining
//! work looks too large at step 64 or 512. The historical work limit
//! does not change the arithmetic or summation order of an admitted calculation.
//!
//! Each second beta shape of the likelihood is formed as `beta` plus an exact
//! integer, `beta + (n - x)`, `beta + (tx - x)` and `beta + ((tx - x) + j)`, so
//! `beta` is added to the integer difference and never to one of the larger
//! counts first. For extreme histories
//! with `opportunities` near `u32::MAX` (`~4.29e9`) and a recent last purchase
//! (`n - tx <= 1,000,000`), double-double log-beta ratios avoid `n ln n`
//! cancellation in `log_likelihood` (measured `2.9e-15` absolute difference
//! against 100-digit decimal arithmetic, `3.1e-15` against exact binary64
//! inputs, `< 1` ULP at `n = 4,294,967,295, tx = 4,293,967,295, x = 1` with
//! the parameters `1.204, 0.750, 0.657, 2.783` of Fader, Hardie and Shang
//! 2010, Table 4, p. 1093).
//!
//! While active, each customer has constant purchase probability p. Permanent
//! dropout occurs before each opportunity with probability q. Independent beta
//! distributions describe heterogeneity in p and q. Changing opportunities,
//! seasonality, reactivation and purchase volumes/spend are outside this model.
//! Sparse or short histories can leave four parameters unidentified. A converged
//! optimizer does not establish model validity; inspect held-out performance.
//!
//! P(alive) means entering the next opportunity after its dropout decision. Even
//! a purchase in the final observed opportunity does not imply probability one.
//! Forecasts count purchase opportunities, not transactions, units or money.
//! The crate makes no accuracy claim for extreme parameter magnitudes. With
//! supplied parameters below about 1e-300 or above 1e6 a returned value can be
//! wrong in every digit: `alpha = gamma = delta = 1e-300` and `beta = 1e300`
//! with `n = tx = x = 1` return 1.0 expected purchases in one period, where the
//! model's value is 1e-300. Application-specific minimum customer/opportunity
//! counts are not included.
//!
//! A fit can qualify on a small base or short history before individual-customer or
//! cohort forecasts stabilize; check held-out predictions before relying on extrapolation.
//!
//! Source: Peter S. Fader, Bruce G. S. Hardie and Jen Shang (2010), Customer-Base
//! Analysis in a Discrete-Time Noncontractual Setting, *Marketing Science*
//! 29(6), 1086–1108. <https://doi.org/10.1287/mksc.1100.0580>. The beta
//! distribution of the purchase probability is equation (1) on page 1088, and
//! that of the dropout probability equation (2) on page 1089. The probability of
//! one history before mixing is equation (4) and the likelihood equation (5),
//! both on page 1089; the sum over histories with their counts is equation (6)
//! on page 1090. The probability of being alive at opportunity `n + 1` is
//! equation (11) on page 1090, and the expected purchases in the next `n*`
//! opportunities equation (13) on page 1091. [`predict`] sums that expectation
//! term by term instead of evaluating the closed form of equation (13); the
//! answer keys check the values. The discounted expected residual transactions
//! are stated in its equation (14) on page 1091 and derived in its Appendix A.7,
//! equations (A12) and (A13), on pages 1105 to 1106; see
//! [`discounted_expected_purchases`].
//!
//! Symbols: the article writes the number of opportunities in the calibration
//! period as `n`, the number with a purchase as `x`, and the opportunity of the
//! last purchase as `t_x`; this crate's [`History`] names them
//! [`opportunities`](History::opportunities),
//! [`repeat_purchases`](History::repeat_purchases) and
//! [`last_repeat_opportunity`](History::last_repeat_opportunity). The article
//! writes a customer's purchase probability as `p` and the dropout probability
//! as theta (its assumptions 2 and 3). The arguments `p` and `q` of
//! [`history_probability_no_heterogeneity`] and
//! [`probability_active_next_opportunity_no_heterogeneity`] are the article's
//! `p` and theta.
//! [`alpha`](Parameters::alpha) and [`beta`](Parameters::beta) are the shapes of
//! the beta distribution of `p`, and [`gamma`](Parameters::gamma) and
//! [`delta`](Parameters::delta) those of theta. The article's `n*`, the number of
//! future opportunities, is the argument `future_periods` of [`predict`] and the
//! argument `horizon` of [`Fit::predict`].
//!
//! ```
//! use marketing::bgbb::{self, History, Parameters};
//! let p = Parameters { alpha: 1.8, beta: 2.4, gamma: 1.2, delta: 4.1 };
//! let h = History::new(6, 4, 2);
//! let result = bgbb::predict(p, h, 5)?;
//! assert!(result.expected_purchases.is_finite());
//! # Ok::<(), marketing::Error>(())
//! ```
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

use crate::parallel;
use crate::{FitStatus, ModelLimit, StallReason};
use statrs::function::beta::checked_ln_beta;
use std::collections::BTreeMap;

mod discounted;
mod limit_forecast;
mod limits;
mod screen;

pub use limits::{Dropout, LimitModel, Purchase};

const MAX_HISTORICAL_WORK: u64 = 1_000_000;
const MAX_FORECAST_WORK: u64 = 1_000_000;
const DEFAULT_FIT_WORK_STEPS: u64 = 4_000_000_000;
pub(crate) const SEARCH_BOX: (f64, f64) = (-12., 12.);
pub(crate) const WALL_MARGIN: f64 = 1e-4;
pub(crate) const KEEP_MARGIN: f64 = 1e-10;

fn invalid(message: &'static str) -> crate::Error {
    crate::Error::invalid(message)
}
/// Log beta function. A shape that is not positive gives NaN, which every caller reports as an error, never a
/// beta-function panic. No validated input reaches this case. Validated parameters are positive and finite, and
/// every shape is a positive parameter, or the correctly rounded sum of one or two positive parameters and a
/// non-negative integer. Such a sum is at least as large as its largest positive term, so it cannot round to zero
/// or below. The guard stays in case a later change forms a shape by subtraction again.
fn ln_beta(a: f64, b: f64) -> f64 {
    if a > 0.0 && b > 0.0 && (a.is_subnormal() || b.is_subnormal() || a.max(b) >= 1e5) {
        return discounted::log_beta_stirling(a, b);
    }
    checked_ln_beta(a, b).unwrap_or(f64::NAN)
}
#[derive(Debug, Clone, Copy)]
/// Positive model parameters; functions validate them before calculation.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Parameters {
    /// First beta shape for active purchase probability.
    pub alpha: f64,
    /// Second beta shape for active purchase probability.
    pub beta: f64,
    /// First shape of the beta dropout-probability distribution.
    pub gamma: f64,
    /// Second shape of the beta dropout-probability distribution.
    pub delta: f64,
}
impl Parameters {
    /// Check that model parameters and their required sums are positive and finite.
    pub fn validate(self) -> Result<(), crate::Error> {
        if [
            self.alpha,
            self.beta,
            self.gamma,
            self.delta,
            self.alpha + self.beta,
            self.gamma + self.delta,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
        {
            Err(invalid("BG/BB parameters must be positive and finite."))
        } else {
            Ok(())
        }
    }
    fn from_log(z: [f64; 4]) -> Self {
        let [alpha, beta, gamma, delta] = z.map(f64::exp);
        Self {
            alpha,
            beta,
            gamma,
            delta,
        }
    }
}
#[derive(Debug, Clone, Copy)]
/// One summarized history, with an optional frequency weight.
///
/// Symbols: Fader, Hardie and Shang (2010) write the history with `n`, `t_x` and `x`. Here `n` is
/// `opportunities`, `t_x` is `last_repeat_opportunity` and `x` is `repeat_purchases`. Opportunities
/// are counted from acquisition; `last_repeat_opportunity` is not the number of opportunities since
/// the last purchase.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct History {
    /// `n`: the number of observed purchase opportunities after acquisition.
    pub opportunities: u32,
    /// `t_x`: the opportunity of the last repeat purchase, counted from acquisition; zero when
    /// `repeat_purchases` is zero.
    pub last_repeat_opportunity: u32,
    /// `x`: the number of opportunities after acquisition that contain a purchase.
    pub repeat_purchases: u32,
    /// Finite nonnegative frequency weight, for total log likelihoods and fits of pooled histories.
    #[cfg_attr(feature = "serde", serde(default = "crate::unit_weight"))]
    pub weight: f64,
}
impl History {
    /// A history of weight 1: `opportunities` opportunities observed after acquisition,
    /// `repeat_purchases` of them with a purchase, the last at opportunity `last_repeat_opportunity`
    /// (zero when there is none).
    ///
    /// Use the index of the last repeat opportunity. Counting opportunities since that
    /// purchase instead can pass validation and silently change the forecast.
    pub fn new(opportunities: u32, last_repeat_opportunity: u32, repeat_purchases: u32) -> Self {
        Self {
            opportunities,
            last_repeat_opportunity,
            repeat_purchases,
            weight: 1.,
        }
    }
    /// The same history with frequency weight `weight`, for a fit of pooled histories.
    pub fn with_weight(self, weight: f64) -> Self {
        Self { weight, ..self }
    }
    /// Check history dimensions, consistency and finite input ranges.
    pub fn validate(self) -> Result<(), crate::Error> {
        if self.opportunities == 0
            || self.repeat_purchases > self.last_repeat_opportunity
            || self.last_repeat_opportunity > self.opportunities
            || (self.repeat_purchases == 0 && self.last_repeat_opportunity != 0)
        {
            return Err(invalid(
                "Require n >= 1, 0 <= x <= tx <= n, and tx = 0 when x = 0.",
            ));
        }
        if !self.weight.is_finite() || self.weight < 0. {
            return Err(invalid("BG/BB weights must be finite and nonnegative."));
        }
        Ok(())
    }
}
#[derive(Debug, Clone)]
/// A bounded maximum-likelihood attempt. Its fields are private, so that a fit cannot be edited into one
/// that qualifies; read them with the methods, and use the checked forecast methods [`Fit::predict`] and
/// [`Fit::discounted_expected_purchases`], which answer at an interior maximum and, with a warning, at a
/// model limit ("Forecasts at a model limit" in the module documentation).
///
/// ```compile_fail
/// let mut fit = marketing::bgbb::fit(&[marketing::bgbb::History::new(3, 2, 1)])?;
/// fit.status = marketing::FitStatus::InteriorMaximum;
/// # Ok::<(), marketing::Error>(())
/// ```
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Fit {
    parameters: Parameters,
    log_likelihood: f64,
    status: FitStatus,
    limit_model: Option<LimitModel>,
    search_log_likelihood: f64,
    diagnostics: Diagnostics,
    distinct_histories: usize,
}

/// What a checked forecast of [`Fit`] returns: the forecast value, and the warning that names a model limit when the
/// forecast comes from a kept limit model.
///
/// The struct is `#[non_exhaustive]`: it cannot be built outside this crate, and later versions may add fields.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FitForecast<T> {
    /// The forecast. Under [`FitStatus::InteriorMaximum`] it is that of the free function of the same name at
    /// [`Fit::parameters`]. Under [`FitStatus::AtModelLimit`] it is that of [`Fit::limit_model`], from
    /// that model's own parameters ("Forecasts at a model limit" in the module documentation).
    pub value: T,
    /// `None` for a forecast at an interior maximum. Under [`FitStatus::AtModelLimit`], the limit that the status
    /// names: the data reach the boundary of BG/BB at that simpler model, the forecast assumes that the simpler
    /// model holds, and [`Fit::limit_model`], not [`Fit::parameters`], gives the forecast.
    pub warning: Option<ModelLimit>,
}

/// Work budget for [`fit_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct FitOptions {
    /// Maximum historical recurrence steps (`n - tx` over visited counted histories) performed
    /// across all phases of the fit (likelihood evaluations, limit-model searches, trust-region
    /// Newton searches, winner re-evaluation, limit refinement, kept-limit check, and derivative
    /// screen). Defaults to `4_000_000_000`.
    pub max_work_steps: u64,
}

impl FitOptions {
    /// Create fit options with the supplied historical recurrence step budget.
    pub fn new(max_work_steps: u64) -> Self {
        Self { max_work_steps }
    }
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            max_work_steps: DEFAULT_FIT_WORK_STEPS,
        }
    }
}

/// The search diagnostics of a BG/BB fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Diagnostics {
    /// The side of the search box of `ln alpha`, `ln beta`, `ln gamma` and `ln delta`, from -12 to 12; a
    /// coordinate within 1e-4 of a bound counts as at it.
    pub bounds: [crate::Bound; 4],
    /// Total likelihood and derivative-kernel evaluations performed across all phases of the fit
    /// (Nelder–Mead search, limit-model searches, trust-region Newton searches, winner
    /// re-evaluation, limit refinement, kept-limit check, and derivative screen).
    pub evaluations: usize,
    /// Historical recurrence steps (`n - tx` over visited counted histories) actually performed
    /// across all phases of the fit.
    pub work_steps: u64,
}
#[derive(Debug, Clone, Copy)]
/// Conditional activity probability and expected purchases.
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Prediction {
    /// Probability of entering the next opportunity after its dropout decision.
    pub probability_active_next_opportunity: f64,
    /// Expected number of purchased opportunities in the future horizon.
    pub expected_purchases: f64,
}
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
/// Discounted expected residual transactions, with the terms summed and a bound on the omitted tail.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiscountedTransactions {
    /// Present value of the purchased opportunities expected after the last observed one.
    pub value: f64,
    /// Terms of the hypergeometric series summed, the first included. When the
    /// series does not meet the stopping tolerance within the series budget and the
    /// Euler Beta-integral fallback runs, this is `0`.
    pub series_terms: u32,
    /// Computed tail bound or integral error estimate, in the units of [`Self::value`].
    /// On the series path (`series_terms > 0`), this is an exact-arithmetic bound on
    /// omitted series terms times the leading factor, excluding summation rounding and
    /// leading-factor rounding. The series targets a relative tail of `1e-17` for
    /// [`discounted_expected_purchases`] and interior [`Fit::discounted_expected_purchases`]
    /// (evaluated in 106-bit double-double arithmetic), and `2e-14`
    /// for `Dropout::Beta` limit-model [`Fit::discounted_expected_purchases`] (evaluated in
    /// binary64). On the Euler integral fallback (`series_terms == 0`, when the series
    /// does not settle within the series budget), this is the error estimate of the
    /// mean approximation, moment expansion or adaptive Gauss-Kronrod quadrature
    /// scaled by the leading factor (target `2e-17` relative,
    /// admitted up to `1e-11` times the value). Closed-form limit evaluations
    /// (`Dropout::Never`, `Dropout::Polarized`, `Dropout::Common`, or zero-activity
    /// histories) return `series_terms == 0` and `remaining_upper_bound == 0.0`.
    pub remaining_upper_bound: f64,
}
#[cfg(test)]
/// The second shape of each beta function in the likelihood: `beta + (n - x)` for the path that stays alive,
/// `beta + (tx - x)` for the first dropout path and `beta + ((tx - x) + j)` for path `j + 1` of the dropout
/// recurrence.
///
/// The integers are added first and beta last. They are exact in binary64, so every shape is one correctly
/// rounded sum of beta and a non-negative integer, and a small beta keeps its digits. Summed from left to right,
/// `beta + n` would be rounded before `x` is taken away, so a beta below the spacing of numbers near `n` would
/// vanish. `h` must be valid, so that `x <= tx <= n`.
fn beta_shapes(beta: f64, h: History, j: f64) -> [f64; 3] {
    let unbought_to_tx = f64::from(h.last_repeat_opportunity - h.repeat_purchases);
    [
        beta + f64::from(h.opportunities - h.repeat_purchases),
        beta + unbought_to_tx,
        beta + (unbought_to_tx + j),
    ]
}

/// Double-double (106-bit) arithmetic for BG/BB likelihood, forecast, and discounted sums.
///
/// # References
///
/// - T. J. Dekker (1971), "A Floating-Point Technique for Extending the
///   Available Precision", *Numerische Mathematik* 18(3), 224–242,
///   <https://doi.org/10.1007/BF01397083>.
/// - D. E. Knuth (1997, not opened), *The Art of Computer Programming, Volume 2:
///   Seminumerical Algorithms*, 3rd ed., Addison-Wesley.
/// - J. R. Shewchuk (1997), "Adaptive Precision Floating-Point Arithmetic and
///   Fast Robust Geometric Predicates", *Discrete & Computational Geometry*
///   18(3), 305–363, <https://doi.org/10.1007/PL00009321>.
/// - M. Joldes, J.-M. Muller, and V. Popescu (2017, not opened), "Tight and Rigorous Error
///   Bounds for Basic Building Blocks of Double-Word Arithmetic", *ACM
///   Transactions on Mathematical Software* 44(2), Article 15,
///   <https://doi.org/10.1145/3121432>.
///
/// Shewchuk §2.3, Theorems 6 and 7 give the two summation algorithms.
/// Dekker §§4–7 and the appendix give the split, product and double-length arithmetic.
/// The Stirling coefficients follow [DLMF 5.11.1](https://dlmf.nist.gov/5.11#E1).
pub(crate) mod dd {
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Dd {
        pub(crate) hi: f64,
        pub(crate) lo: f64,
    }

    pub(crate) const ZERO: Dd = Dd { hi: 0.0, lo: 0.0 };
    pub(crate) const ONE: Dd = Dd { hi: 1.0, lo: 0.0 };
    pub(crate) const LN2: Dd = Dd {
        hi: std::f64::consts::LN_2,
        lo: 2.319_046_813_846_299_6e-17,
    };
    /// The share of its parts below which a difference is what 32-digit arithmetic leaves of zero.
    pub(crate) const NOTHING_LEFT: f64 = 1e-26;
    pub(crate) const TAU: Dd = Dd {
        hi: std::f64::consts::TAU,
        lo: 2.449_293_598_294_706_4e-16,
    };
    const LN_TAU: Dd = Dd {
        hi: 1.837_877_066_409_345_6,
        lo: -7.756_588_316_134_483e-17,
    };
    const LN2_2: f64 = 5.707_708_438_416_212e-34;

    const STIRLING_COEFFS: [Dd; 14] = [
        Dd {
            hi: 0.08333333333333333,
            lo: 4.625929269271485e-18,
        },
        Dd {
            hi: -0.002777777777777778,
            lo: 1.0601087908747154e-19,
        },
        Dd {
            hi: 0.0007936507936507937,
            lo: 6.883823317368282e-22,
        },
        Dd {
            hi: -0.0005952380952380953,
            lo: 5.36938218754726e-20,
        },
        Dd {
            hi: 0.0008417508417508417,
            lo: 3.6870174889237694e-20,
        },
        Dd {
            hi: -0.0019175269175269176,
            lo: 1.0675702776872475e-19,
        },
        Dd {
            hi: 0.00641025641025641,
            lo: 2.2240044563805217e-19,
        },
        Dd {
            hi: -0.029550653594771242,
            lo: 4.861760957508855e-19,
        },
        Dd {
            hi: 0.17964437236883057,
            lo: -6.401600482710946e-19,
        },
        Dd {
            hi: -1.3924322169059011,
            lo: 1.5837056989230303e-17,
        },
        Dd {
            hi: 13.402864044168393,
            lo: -6.154114101993966e-16,
        },
        Dd {
            hi: -156.84828462600203,
            lo: 9.391823141715389e-15,
        },
        Dd {
            hi: 2193.1033333333335,
            lo: -1.3339255626002948e-13,
        },
        Dd {
            hi: -36108.77125372499,
            lo: 5.897583353514365e-13,
        },
    ];

    const INV_ODD: [Dd; 11] = [
        Dd { hi: 1.0, lo: 0.0 },
        Dd {
            hi: 0.3333333333333333,
            lo: 1.850371707708594e-17,
        },
        Dd {
            hi: 0.2,
            lo: -1.1102230246251566e-17,
        },
        Dd {
            hi: 0.14285714285714285,
            lo: 7.93016446160826e-18,
        },
        Dd {
            hi: 0.1111111111111111,
            lo: 6.1679056923619804e-18,
        },
        Dd {
            hi: 0.09090909090909091,
            lo: -2.523234146875356e-18,
        },
        Dd {
            hi: 0.07692307692307693,
            lo: -4.270088556250602e-18,
        },
        Dd {
            hi: 0.06666666666666667,
            lo: 9.251858538542971e-19,
        },
        Dd {
            hi: 0.058823529411764705,
            lo: 8.163404592832033e-19,
        },
        Dd {
            hi: 0.05263157894736842,
            lo: 2.921639538487254e-18,
        },
        Dd {
            hi: 0.047619047619047616,
            lo: 2.64338815386942e-18,
        },
    ];

    const INV_FACT: [Dd; 14] = [
        Dd { hi: 1.0, lo: 0.0 },
        Dd { hi: 0.5, lo: 0.0 },
        Dd {
            hi: 0.16666666666666666,
            lo: 9.25185853854297e-18,
        },
        Dd {
            hi: 0.041666666666666664,
            lo: 2.3129646346357427e-18,
        },
        Dd {
            hi: 0.008333333333333333,
            lo: 1.1564823173178714e-19,
        },
        Dd {
            hi: 0.001388888888888889,
            lo: -5.300543954373577e-20,
        },
        Dd {
            hi: 0.0001984126984126984,
            lo: 1.7209558293420705e-22,
        },
        Dd {
            hi: 2.48015873015873e-05,
            lo: 2.1511947866775882e-23,
        },
        Dd {
            hi: 2.7557319223985893e-6,
            lo: -1.858393274046472e-22,
        },
        Dd {
            hi: 2.755731922398589e-7,
            lo: 2.3767714622250297e-23,
        },
        Dd {
            hi: 2.505210838544172e-8,
            lo: -1.448814070935912e-24,
        },
        Dd {
            hi: 2.08767569878681e-09,
            lo: -1.20734505911326e-25,
        },
        Dd {
            hi: 1.6059043836821613e-10,
            lo: 1.2585294588752098e-26,
        },
        Dd {
            hi: 1.1470745597729725e-11,
            lo: 2.0655512752830745e-28,
        },
    ];

    const LN_INV_R: [f64; 32] = [
        0.9846153846153847,
        0.9552238805970149,
        0.927536231884058,
        0.9014084507042254,
        0.8767123287671232,
        0.8533333333333334,
        0.8311688311688312,
        0.810126582278481,
        0.7901234567901234,
        0.7710843373493976,
        0.7529411764705882,
        0.735632183908046,
        0.7191011235955056,
        0.7032967032967034,
        0.6881720430107527,
        0.6736842105263158,
        0.6597938144329897,
        0.6464646464646465,
        0.6336633663366337,
        0.6213592233009708,
        0.6095238095238096,
        0.5981308411214953,
        0.5871559633027523,
        0.5765765765765766,
        0.5663716814159292,
        0.5565217391304348,
        0.5470085470085471,
        0.5378151260504201,
        0.5289256198347108,
        0.5203252032520326,
        0.512,
        0.5039370078740157,
    ];

    const DD_LN_INV: [Dd; 32] = [
        Dd {
            hi: 0.015504186535965199,
            lo: -3.2783210228924137e-19,
        },
        Dd {
            hi: 0.04580953603129422,
            lo: 1.6823639049745016e-19,
        },
        Dd {
            hi: 0.07522342123758752,
            lo: -4.195880720316434e-18,
        },
        Dd {
            hi: 0.10379679368164355,
            lo: -3.195893222617445e-18,
        },
        Dd {
            hi: 0.13157635778871932,
            lo: 1.112300087972959e-17,
        },
        Dd {
            hi: 0.15860503017663852,
            lo: 2.583386492298558e-18,
        },
        Dd {
            hi: 0.18492233849401193,
            lo: -7.384679440503435e-18,
        },
        Dd {
            hi: 0.21056476910734964,
            lo: 1.136310596906137e-17,
        },
        Dd {
            hi: 0.23556607131276697,
            lo: -2.394337149518734e-18,
        },
        Dd {
            hi: 0.259957524436926,
            lo: 2.4167516341742964e-17,
        },
        Dd {
            hi: 0.2837681731306446,
            lo: -6.448868003452105e-18,
        },
        Dd {
            hi: 0.3070250352949119,
            lo: 1.5578716077124932e-18,
        },
        Dd {
            hi: 0.32975328637246804,
            lo: -2.5633554999431966e-17,
        },
        Dd {
            hi: 0.3519764231571781,
            lo: 2.0005853013367377e-17,
        },
        Dd {
            hi: 0.373716409793584,
            lo: -2.449917382477111e-18,
        },
        Dd {
            hi: 0.394993808240869,
            lo: 7.437680769362324e-18,
        },
        Dd {
            hi: 0.415827895143711,
            lo: -5.793440801214822e-18,
        },
        Dd {
            hi: 0.43623676677491796,
            lo: 2.4182887316590065e-17,
        },
        Dd {
            hi: 0.4562374334815876,
            lo: 9.07916350878553e-18,
        },
        Dd {
            hi: 0.475845904869964,
            lo: 2.5043069845040313e-17,
        },
        Dd {
            hi: 0.4950772667978514,
            lo: 1.2508730752094332e-17,
        },
        Dd {
            hi: 0.5139457511022344,
            lo: -2.4537074021915265e-18,
        },
        Dd {
            hi: 0.5324647988694717,
            lo: 5.4596227307139745e-17,
        },
        Dd {
            hi: 0.5506471179526623,
            lo: -1.3720677478685045e-17,
        },
        Dd {
            hi: 0.5685047353526688,
            lo: -4.0389558221668317e-17,
        },
        Dd {
            hi: 0.5860490450035782,
            lo: -4.272669638447342e-17,
        },
        Dd {
            hi: 0.6032908514380841,
            lo: 2.0348397202878346e-17,
        },
        Dd {
            hi: 0.6202404097518576,
            lo: 3.4764762563436685e-18,
        },
        Dd {
            hi: 0.6369074622370692,
            lo: 2.6473983119023558e-17,
        },
        Dd {
            hi: 0.6533012720127456,
            lo: -3.7864752792363655e-17,
        },
        Dd {
            hi: 0.6694306539426292,
            lo: 7.420657727561746e-18,
        },
        Dd {
            hi: 0.6853040030989195,
            lo: -4.8209665191998585e-17,
        },
    ];

    impl Dd {
        #[inline(always)]
        pub(crate) fn from_f64(x: f64) -> Self {
            Self { hi: x, lo: 0.0 }
        }
    }

    #[inline(always)]
    pub(crate) fn two_sum(a: f64, b: f64) -> Dd {
        let s = a + b;
        if !s.is_finite() {
            return Dd { hi: s, lo: 0.0 };
        }
        let bb = s - a;
        let err = (a - (s - bb)) + (b - bb);
        Dd { hi: s, lo: err }
    }

    /// `a - b`, exact unless it overflows.
    #[inline(always)]
    pub(crate) fn two_diff(a: f64, b: f64) -> Dd {
        two_sum(a, -b)
    }

    #[inline(always)]
    pub(crate) fn quick_two_sum(a: f64, b: f64) -> Dd {
        let s = a + b;
        if !s.is_finite() {
            return Dd { hi: s, lo: 0.0 };
        }
        let err = b - (s - a);
        Dd { hi: s, lo: err }
    }

    #[cold]
    #[inline(never)]
    fn two_prod_fallback(a: f64, b: f64, p: f64) -> Dd {
        Dd {
            hi: p,
            lo: a.mul_add(b, -p),
        }
    }

    #[inline(always)]
    fn two_prod_norm(a: f64, b: f64) -> Dd {
        const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
        let p = a * b;
        let ca = SPLIT * a;
        let a_hi = ca - (ca - a);
        let a_lo = a - a_hi;
        let cb = SPLIT * b;
        let b_hi = cb - (cb - b);
        let b_lo = b - b_hi;
        let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
        Dd { hi: p, lo: err }
    }

    #[inline(always)]
    pub(crate) fn two_prod(a: f64, b: f64) -> Dd {
        let p = a * b;
        if p == 0.0 {
            return ZERO;
        }
        let pa = p.abs();
        if (1e-290..=1e298).contains(&pa) && a.abs() <= 1e298 && b.abs() <= 1e298 {
            two_prod_norm(a, b)
        } else {
            two_prod_fallback(a, b, p)
        }
    }

    #[inline(always)]
    pub(crate) fn neg(a: Dd) -> Dd {
        Dd {
            hi: -a.hi,
            lo: -a.lo,
        }
    }

    #[inline(always)]
    pub(crate) fn add(a: Dd, b: Dd) -> Dd {
        let s = two_sum(a.hi, b.hi);
        let t = two_sum(a.lo, b.lo);
        let c = s.lo + t.hi;
        let v = quick_two_sum(s.hi, c);
        let w = t.lo + v.lo;
        quick_two_sum(v.hi, w)
    }

    #[inline(always)]
    pub(crate) fn sub(a: Dd, b: Dd) -> Dd {
        add(a, neg(b))
    }

    #[inline(always)]
    pub(crate) fn add_f64(a: Dd, b: f64) -> Dd {
        let s = two_sum(a.hi, b);
        quick_two_sum(s.hi, s.lo + a.lo)
    }

    #[inline(always)]
    pub(crate) fn sub_f64(a: Dd, b: f64) -> Dd {
        add_f64(a, -b)
    }

    #[inline(always)]
    pub(crate) fn mul(a: Dd, b: Dd) -> Dd {
        let p = two_prod(a.hi, b.hi);
        let err = a.hi * b.lo + a.lo * b.hi + a.lo * b.lo;
        quick_two_sum(p.hi, p.lo + err)
    }

    #[inline(always)]
    pub(crate) fn mul_norm(a: Dd, b: Dd) -> Dd {
        let p = two_prod_norm(a.hi, b.hi);
        let err = a.hi * b.lo + a.lo * b.hi + a.lo * b.lo;
        quick_two_sum(p.hi, p.lo + err)
    }

    #[inline(always)]
    pub(crate) fn mul_f64(a: Dd, b: f64) -> Dd {
        let p = two_prod(a.hi, b);
        quick_two_sum(p.hi, p.lo + a.lo * b)
    }

    #[inline(always)]
    fn mul_f64_norm(a: Dd, b: f64) -> Dd {
        let p = two_prod_norm(a.hi, b);
        quick_two_sum(p.hi, p.lo + a.lo * b)
    }

    #[inline]
    pub(crate) fn mul_pow2(mut x: f64, mut exp: i32) -> f64 {
        while exp > 512 {
            x *= f64::from_bits(0x5ff0_0000_0000_0000); // 2^512
            exp -= 512;
        }
        while exp < -512 {
            x *= f64::from_bits(0x1ff0_0000_0000_0000); // 2^-512
            exp += 512;
        }
        if exp != 0 {
            let scale = f64::from_bits(((1023 + exp) as u64) << 52);
            x *= scale;
        }
        x
    }

    #[inline]
    pub(crate) fn mul_pow2_dd(a: Dd, exp: i32) -> Dd {
        if exp == 0 || (a.hi == 0.0 && a.lo == 0.0) {
            return a;
        }
        let hi = mul_pow2(a.hi, exp);
        let lo = if hi.is_finite() {
            mul_pow2(a.lo, exp)
        } else {
            0.0
        };
        Dd { hi, lo }
    }

    /// Normalize nonzero positive or negative `a` so `|m.hi|` lies in `[1.0, 2.0)` with `a = m * 2^exp`.
    #[inline]
    pub(crate) fn normalize_pow2(a: Dd) -> (Dd, i32) {
        if a.hi == 0.0 {
            return (ZERO, 0);
        }
        let bits = a.hi.abs().to_bits();
        let biased = (bits >> 52) as i32;
        if biased != 0 {
            let e = biased - 1023;
            (mul_pow2_dd(a, -e), e)
        } else {
            let up = mul_pow2_dd(a, 64);
            let ubits = up.hi.abs().to_bits();
            let e = ((ubits >> 52) as i32) - 1023;
            (mul_pow2_dd(up, -e), e - 64)
        }
    }

    /// The square root of `x >= 0`: one Newton step from the rounded root.
    pub(crate) fn sqrt(x: Dd) -> Dd {
        if x.hi <= 0.0 {
            return ZERO;
        }
        let root = x.hi.sqrt();
        let left = sub(x, two_prod(root, root)).hi;
        quick_two_sum(root, left / (2.0 * root))
    }

    #[inline(always)]
    pub(crate) fn div(a: Dd, b: Dd) -> Dd {
        if b.hi.is_infinite() && a.hi.is_finite() {
            return ZERO;
        }
        let q1 = a.hi / b.hi;
        let r = sub(a, mul_f64(b, q1));
        let q2 = r.hi / b.hi;
        quick_two_sum(q1, q2)
    }

    #[inline(always)]
    pub(crate) fn div_fast(a: Dd, b: Dd) -> Dd {
        if b.hi.is_infinite() && a.hi.is_finite() {
            return ZERO;
        }
        let q1 = a.hi / b.hi;
        let r = sub(a, mul_f64_norm(b, q1));
        let q2 = r.hi / b.hi;
        quick_two_sum(q1, q2)
    }

    #[inline]
    pub(crate) fn div_norm(a: Dd, b: Dd) -> Dd {
        if b.hi.is_infinite() && a.hi.is_finite() {
            return ZERO;
        }
        if !a.hi.is_finite() || !b.hi.is_finite() || b.hi == 0.0 {
            return div(a, b);
        }
        let ah = a.hi.abs();
        let bh = b.hi.abs();
        if (1e-250..=1e250).contains(&ah) && (1e-250..=1e250).contains(&bh) {
            let q = a.hi / b.hi;
            if (1e-250..=1e250).contains(&q.abs()) {
                return div(a, b);
            }
        }
        if a.hi == 0.0 {
            return ZERO;
        }
        let (ma, ea) = normalize_pow2(a);
        let (mb, eb) = normalize_pow2(b);
        mul_pow2_dd(div(ma, mb), ea - eb)
    }

    fn ln_1p_small(r: Dd) -> Dd {
        if r.hi == 0.0 && r.lo == 0.0 {
            return ZERO;
        }
        if r.hi.abs() < 1e-18 {
            let r2 = mul(r, r);
            return sub(r, mul_pow2_dd(r2, -1));
        }
        let u = div_fast(r, add_f64(r, 2.0));
        let u2 = mul_norm(u, u);
        let start = if r.hi.abs() <= 0.016 { 8 } else { 10 };
        let mut s = INV_ODD[start];
        for k in (0..start).rev() {
            s = add(mul_norm(s, u2), INV_ODD[k]);
        }
        mul_pow2_dd(mul_norm(u, s), 1)
    }

    pub(crate) fn ln_1p(r: Dd) -> Dd {
        if r.hi.abs() <= 0.03125 {
            return ln_1p_small(r);
        }
        ln(add_f64(r, 1.0))
    }

    pub(crate) fn ln(x: Dd) -> Dd {
        if (x.hi - 1.0).abs() <= 0.015625 {
            return ln_1p_small(sub_f64(x, 1.0));
        }
        let (m, e) = normalize_pow2(x);
        let idx = (((m.hi - 1.0) * 32.0) as usize).min(31);
        let mr = mul_f64(m, LN_INV_R[idx]);
        let t = sub_f64(mr, 1.0);
        let base = add(ln_1p_small(t), DD_LN_INV[idx]);
        if e == 0 {
            base
        } else {
            add(base, mul_f64(LN2, f64::from(e)))
        }
    }

    /// Overflow- and underflow-safe `ln(num / den)` for `num > 0, den > 0`.
    pub(crate) fn ln_norm_ratio(num: Dd, den: Dd) -> Dd {
        let (mut mn, mut en) = normalize_pow2(num);
        let (md, ed) = normalize_pow2(den);
        let mut diff = en - ed;
        let mut q = div(mn, md);
        if diff == -1 && q.hi > 1.5 {
            mn = mul_pow2_dd(mn, -1);
            q = div(mn, md);
            diff = 0;
        } else if diff == 1 && q.hi < 0.75 {
            mn = mul_pow2_dd(mn, 1);
            q = div(mn, md);
            diff = 0;
        }
        let _ = &mut en;
        let lq = ln(q);
        if diff == 0 {
            lq
        } else {
            add(lq, mul_f64(LN2, f64::from(diff)))
        }
    }

    /// Compute `ln(1 + num / den)` cleanly for `num >= 0, den > 0` across all exponent ratios.
    pub(crate) fn ln_1p_ratio(num: Dd, den: Dd) -> Dd {
        if num.hi.is_nan() || den.hi.is_nan() {
            return Dd {
                hi: f64::NAN,
                lo: f64::NAN,
            };
        }
        if num.hi <= 0.0 {
            return ZERO;
        }
        let (mn, en) = normalize_pow2(num);
        let (md, ed) = normalize_pow2(den);
        let sh = en - ed;
        // num <= 0.25 * den iff sh < -2 or (sh == -2 and mn <= md)
        if sh < -2 || (sh == -2 && (mn.hi < md.hi || (mn.hi == md.hi && mn.lo <= md.lo))) {
            let r_scaled = div(mn, md);
            if sh < -60 {
                if sh < -960 {
                    // Preserve subnormal representation if inside binary64 exponent range.
                    return Dd {
                        hi: mul_pow2(r_scaled.hi, sh),
                        lo: 0.0,
                    };
                }
                let r = mul_pow2_dd(r_scaled, sh);
                if sh < -180 {
                    return r;
                }
                let r2 = mul(r, r);
                return sub(r, mul_pow2_dd(r2, -1));
            }
            return ln_1p(mul_pow2_dd(r_scaled, sh));
        }
        // den <= 0.25 * num iff sh > 2 or (sh == 2 and md <= mn)
        if sh > 2 || (sh == 2 && (md.hi < mn.hi || (md.hi == mn.hi && md.lo <= mn.lo))) {
            return add(ln_norm_ratio(num, den), ln_1p_ratio(den, num));
        }
        // 0.25 < num / den < 4.0: scale both into ~[0.25, 8)
        let num_s = mul_pow2_dd(mn, sh);
        let den_s = md;
        ln(div(add(den_s, num_s), den_s))
    }

    /// Compute `coeff * ln(1 + num / den)` cleanly without subnormal precision loss when `num << den`.
    fn mul_ln_1p_ratio(coeff: Dd, num: Dd, den: Dd) -> Dd {
        if coeff.hi.is_nan() || num.hi.is_nan() || den.hi.is_nan() {
            return Dd {
                hi: f64::NAN,
                lo: f64::NAN,
            };
        }
        if coeff.hi == 0.0 || num.hi <= 0.0 {
            return ZERO;
        }
        let (mn, en) = normalize_pow2(num);
        let (md, ed) = normalize_pow2(den);
        let sh = en - ed;
        if sh < -60 {
            let (mc, ec) = normalize_pow2(coeff);
            let r_scaled = div(mn, md);
            let (rm, re) = normalize_pow2(r_scaled);
            let r_exp = sh + re;
            let rm_ln = if r_exp < -180 {
                rm
            } else {
                sub(rm, mul_pow2_dd(mul(rm, rm), r_exp - 1))
            };
            return mul_pow2_dd(mul(mc, rm_ln), ec + r_exp);
        }
        mul(coeff, ln_1p_ratio(num, den))
    }

    /// Reduce `x` via `k = round(x / ln(2))`, returning `(v, k)` where `exp(x) = v * 2^k` and `v in [1, 2)`.
    pub(crate) fn exp_scaled(x: Dd) -> (Dd, i32) {
        let kf = (x.hi / LN2.hi).round();
        let p0 = two_prod(LN2.hi, kf);
        let p1 = two_prod(LN2.lo, kf);
        let p2 = LN2_2 * kf;
        let t0 = two_sum(x.hi, -p0.hi);
        let t1 = two_sum(t0.hi, -p0.lo);
        let t2 = two_sum(t1.hi, -p1.hi);
        let rem_lo = ((x.lo + t0.lo + t1.lo + t2.lo) - p1.lo) - p2;
        let r = quick_two_sum(t2.hi, rem_lo);

        let s = mul_pow2_dd(r, -4);
        let mut poly = INV_FACT[13];
        for i in (0..13).rev() {
            poly = add(mul(poly, s), INV_FACT[i]);
        }
        let mut v = add_f64(mul(poly, s), 1.0);
        for _ in 0..4 {
            v = mul(v, v);
        }
        let (vn, ve) = normalize_pow2(v);
        (vn, (kf as i32) + ve)
    }

    pub(crate) fn exp(x: Dd) -> Dd {
        if x.hi.is_nan() {
            return Dd {
                hi: f64::NAN,
                lo: f64::NAN,
            };
        }
        if x.hi > 709.782_712_893_384 {
            return Dd {
                hi: f64::INFINITY,
                lo: 0.0,
            };
        }
        if x.hi < -746.0 {
            return ZERO;
        }
        let (vn, e) = exp_scaled(x);
        mul_pow2_dd(vn, e)
    }

    #[inline]
    pub(crate) fn stirling_sum(z: Dd) -> Dd {
        if !z.hi.is_finite() {
            return if z.hi.is_infinite() && z.hi.is_sign_positive() {
                ZERO
            } else {
                Dd {
                    hi: f64::NAN,
                    lo: f64::NAN,
                }
            };
        }
        let inv_z = div_norm(ONE, z);
        let inv_z2 = mul(inv_z, inv_z);
        let mut s = STIRLING_COEFFS[13];
        for k in (0..13).rev() {
            s = add(mul(s, inv_z2), STIRLING_COEFFS[k]);
        }
        mul(s, inv_z)
    }

    /// Evaluate `S(z) - S(z + h)` for `z >= 24.0` and `h > 0` without cancellation.
    pub(crate) fn delta_s(z: Dd, h: Dd) -> Dd {
        if !z.hi.is_finite() || h.hi.is_nan() {
            return if z.hi.is_infinite() && z.hi.is_sign_positive() && !h.hi.is_nan() && h.hi >= 0.0
            {
                ZERO
            } else {
                Dd {
                    hi: f64::NAN,
                    lo: f64::NAN,
                }
            };
        }
        if h.hi <= 0.0 {
            return ZERO;
        }
        let u = add(z, h);
        if !u.hi.is_finite() {
            return stirling_sum(z);
        }
        if h.hi > 0.25 * z.hi {
            return sub(stirling_sum(z), stirling_sum(u));
        }
        let a = div_norm(ONE, z);
        let b = div_norm(ONE, u);
        let d1 = mul(div_norm(h, z), b);
        let mut dp = d1;
        let mut ap = a;
        let mut res = ZERO;
        for c in STIRLING_COEFFS {
            res = add(res, mul(c, dp));
            dp = add(mul(b, dp), mul(ap, d1));
            ap = mul(ap, a);
            dp = add(mul(b, dp), mul(ap, d1));
            ap = mul(ap, a);
        }
        res
    }

    #[inline]
    fn dd_min(a: Dd, b: Dd) -> Dd {
        if a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo) {
            a
        } else {
            b
        }
    }

    fn l1_direct(x: Dd, y: Dd, m: u32) -> Dd {
        if m == 0 {
            return ZERO;
        }
        if m == 1 {
            return neg(ln_1p_ratio(y, x));
        }
        let xy = add(x, y);
        if m <= 64 && x.hi >= 1e-11 && y.hi >= 1e-4 * x.hi && add_f64(xy, f64::from(m)).hi <= 1e11 {
            let mut pn = x;
            let mut pd = xy;
            let mut exp_diff = 0i32;
            for k in 1..m {
                let kf = f64::from(k);
                pn = mul_norm(pn, add_f64(x, kf));
                pd = mul_norm(pd, add_f64(xy, kf));
                if (k & 15) == 15 && k + 1 < m {
                    let (mn, e1) = normalize_pow2(pn);
                    let (md, e2) = normalize_pow2(pd);
                    pn = mn;
                    pd = md;
                    exp_diff += e2 - e1;
                }
            }
            let lq = ln_norm_ratio(pd, pn);
            return if exp_diff == 0 {
                neg(lq)
            } else {
                neg(add(lq, mul_f64(LN2, f64::from(exp_diff))))
            };
        }
        let mut acc = ZERO;
        for k in 0..m {
            let xk = add_f64(x, f64::from(k));
            acc = sub(acc, ln_1p_ratio(y, xk));
        }
        acc
    }

    fn l1_asymptotic(big_x: Dd, y: Dd, big_m: u32) -> Dd {
        let m_dd = Dd::from_f64(f64::from(big_m));
        // Scale down by 0.25 inside invariant dimensionless ratios when big_x or y is near f64::MAX
        // so sx + sy + sm cannot overflow.
        let (sx, sy, sm) = if y.hi > 1e300 || big_x.hi > 1e300 {
            (
                mul_pow2_dd(big_x, -2),
                mul_pow2_dd(y, -2),
                mul_pow2_dd(m_dd, -2),
            )
        } else {
            (big_x, y, m_dd)
        };
        let sx_plus_sy = add(sx, sy);
        let sx_plus_sm = add(sx, sm);
        let sum_all = add(sx_plus_sy, sm);
        let t1 = neg(mul_ln_1p_ratio(y, sm, sx_plus_sy));
        let t2 = neg(mul_ln_1p_ratio(m_dd, sy, sx_plus_sm));

        let small = dd_min(sy, sm);
        let large = if small.hi == sy.hi && small.lo == sy.lo {
            sm
        } else {
            sy
        };
        let (smn, esm) = normalize_pow2(small);
        let (sxn, esx) = normalize_pow2(sx);
        let (lgn, elg) = normalize_pow2(large);
        let (san, esa) = normalize_pow2(sum_all);
        let r_mant = mul(div(smn, sxn), div(lgn, san));
        let (rm, re_adj) = normalize_pow2(r_mant);
        let r_exp = (esm - esx) + (elg - esa) + re_adj;
        let x_minus_half = sub_f64(big_x, 0.5);
        let t3 = if r_exp < -60 {
            let (xmh, exmh) = normalize_pow2(x_minus_half);
            let rm_ln = if r_exp < -180 {
                rm
            } else {
                sub(rm, mul_pow2_dd(mul(rm, rm), r_exp - 1))
            };
            mul_pow2_dd(mul(xmh, rm_ln), r_exp + exmh)
        } else {
            mul(x_minus_half, ln_1p_ratio(mul_pow2_dd(rm, r_exp), ONE))
        };

        let ds = if y.hi <= m_dd.hi {
            sub(delta_s(big_x, y), delta_s(add(big_x, m_dd), y))
        } else {
            sub(delta_s(big_x, m_dd), delta_s(add(big_x, y), m_dd))
        };
        sub(add(add(t1, t2), t3), ds)
    }

    /// Evaluate `num / (num + other)` in `(0, 1]` without overflow or premature underflow.
    pub(crate) fn prob_frac(num: Dd, other: Dd) -> Dd {
        if other.hi <= 0.0 {
            return ONE;
        }
        if num.hi <= 0.0 {
            return ZERO;
        }
        let (mn, en) = normalize_pow2(num);
        let (mo, eo) = normalize_pow2(other);
        let diff = en - eo;
        if diff > 120 {
            return ONE;
        }
        if diff < -120 {
            let q = div(mn, mo);
            if diff < -960 {
                return Dd {
                    hi: mul_pow2(q.hi, diff),
                    lo: 0.0,
                };
            }
            return mul_pow2_dd(q, diff);
        }
        if diff >= 0 {
            let mo_s = mul_pow2_dd(mo, -diff);
            div(mn, add(mn, mo_s))
        } else {
            let mn_s = mul_pow2_dd(mn, diff);
            div(mn_s, add(mn_s, mo))
        }
    }

    /// Evaluate `ln(B(x + m, y) / B(x, y)) <= 0` for `x > 0, y > 0`, integer `m >= 0`.
    pub(crate) fn l1_beta_ratio(x: Dd, y: Dd, m: u32) -> Dd {
        if m == 0 {
            return ZERO;
        }
        if m <= 16
            || (x.hi < 24.0 && m <= 24)
            || (m <= 64
                && x.hi >= 1e-11
                && y.hi >= 1e-4 * x.hi
                && add_f64(add(x, y), f64::from(m)).hi <= 1e11)
        {
            return l1_direct(x, y, m);
        }
        if x.hi >= 24.0 {
            return l1_asymptotic(x, y, m);
        }
        let mut s = (24.0 - x.hi).ceil() as u32;
        if s > m {
            s = m;
        }
        while s < m && add_f64(x, f64::from(s)).hi < 24.0 {
            s += 1;
        }
        let rem = l1_direct(x, y, s);
        let big_x = add_f64(x, f64::from(s));
        let big_m = m - s;
        if big_m == 0 {
            return rem;
        }
        add(rem, l1_asymptotic(big_x, y, big_m))
    }

    /// Evaluate `ln(B(a + da, b + db) / B(a, b)) <= 0` for `a > 0, b > 0`, integers `da, db >= 0`.
    pub(crate) fn log_beta_ratio(a: Dd, b: Dd, da: u32, db: u32) -> Dd {
        let p1 = l1_beta_ratio(a, b, da);
        let p2 = l1_beta_ratio(b, add_f64(a, f64::from(da)), db);
        add(p1, p2)
    }

    /// Cancellation-free `ln B(a, b)` for positive finite `a, b` with finite `a + b`.
    pub(crate) fn log_beta(mut a: Dd, mut b: Dd) -> Dd {
        let mut result = ZERO;
        while a.hi < 24.0 {
            result = add(result, ln_1p_ratio(b, a));
            a = add_f64(a, 1.0);
        }
        while b.hi < 24.0 {
            result = add(result, ln_1p_ratio(a, b));
            b = add_f64(b, 1.0);
        }
        let log_tot = if a.hi > 1e300 || b.hi > 1e300 {
            add(
                mul_f64(LN2, 2.0),
                ln(add(mul_pow2_dd(a, -2), mul_pow2_dd(b, -2))),
            )
        } else {
            ln(add(a, b))
        };
        let t1 = mul_ln_1p_ratio(sub_f64(a, 0.5), b, a);
        let t2 = mul_ln_1p_ratio(sub_f64(b, 0.5), a, b);
        let pref = mul_pow2_dd(sub(LN_TAU, log_tot), -1);
        let ds = if a.hi >= b.hi {
            add(delta_s(a, b), stirling_sum(b))
        } else {
            add(delta_s(b, a), stirling_sum(a))
        };
        add(sub(result, add(t1, t2)), add(pref, ds))
    }
}
/// Historical dropout paths visited by one likelihood or fixed-probability
/// evaluation. `h` must be valid, so that `last_repeat_opportunity <= opportunities`.
fn historical_work(h: History) -> u64 {
    u64::from(h.opportunities - h.last_repeat_opportunity)
}
fn check_work(work: u64, limit: u64, message: &'static str) -> Result<(), crate::Error> {
    if work > limit {
        Err(crate::Error::work_limit(message))
    } else {
        Ok(())
    }
}
fn check_historical_work(h: History) -> Result<(), crate::Error> {
    check_work(
        historical_work(h),
        MAX_HISTORICAL_WORK,
        "BG/BB history exceeds the 1000000-step work budget.",
    )
}
fn fit_work_limit_error() -> crate::Error {
    crate::Error::work_limit(
        "BG/BB fit exceeds its historical recurrence work budget. Pool observation periods \
         (for example daily into weekly) or set a higher `max_work_steps` with \
         `bgbb::fit_with_options`.",
    )
}

/// A rough time of one recurrence step of one history in nanoseconds. It only decides how many threads are started.
pub(crate) const STEP_COST: u64 = 25;

/// A rough time of one history of the objective without its recurrence steps in nanoseconds, for the same use.
const ROW_COST: u64 = 300;

/// The recurrence steps of one fit, counted for all its threads together.
#[derive(Debug)]
struct Steps {
    limit: u64,
    count: std::sync::Mutex<StepCount>,
    /// Signalled when an evaluation gives back the steps it did not take.
    returned: std::sync::Condvar,
    /// The steps taken, counted where they are taken.
    #[cfg(test)]
    taken: std::sync::atomic::AtomicU64,
}

#[derive(Debug, Default)]
struct StepCount {
    /// Steps taken or set aside. Never above the limit.
    used: u64,
    /// Evaluations under way that have set steps aside.
    open: usize,
}

impl Steps {
    fn count(&self) -> std::sync::MutexGuard<'_, StepCount> {
        self.count.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn after(&self, count: &StepCount, steps: u64) -> Option<u64> {
        count.used.checked_add(steps).filter(|&n| n <= self.limit)
    }

    /// The count once `steps` more fit, or a refusal when they never will. While an evaluation elsewhere holds steps
    /// that it may give back, this waits for it: no evaluation waits while it holds any.
    fn room(
        &self,
        steps: u64,
    ) -> Result<(std::sync::MutexGuard<'_, StepCount>, u64), crate::Error> {
        let mut count = self.count();
        loop {
            if let Some(next) = self.after(&count, steps) {
                return Ok((count, next));
            }
            if count.open == 0 {
                return Err(fit_work_limit_error());
            }
            count = self.returned.wait(count).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// One task's share in the work budget of a fit. The tasks of a fit draw on one count of steps, so together they never
/// take more than the limit, on any number of threads.
#[derive(Debug)]
pub(crate) struct WorkBudget {
    steps: std::sync::Arc<Steps>,
    /// Steps set aside for the evaluation under way, so that its histories need no lock.
    held: Option<u64>,
    evaluations: usize,
}

impl WorkBudget {
    fn new(limit: u64) -> Self {
        Self {
            steps: std::sync::Arc::new(Steps {
                limit,
                count: std::sync::Mutex::default(),
                returned: std::sync::Condvar::new(),
                #[cfg(test)]
                taken: std::sync::atomic::AtomicU64::new(0),
            }),
            held: None,
            evaluations: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn unlimited() -> Self {
        Self::new(u64::MAX)
    }

    pub(crate) fn record_evaluation(&mut self) {
        self.evaluations += 1;
    }

    /// Starts an evaluation of at most `most` steps whose first history takes `first`. Refuses, without counting the
    /// evaluation, when the first history does not fit.
    pub(crate) fn start_evaluation(&mut self, first: u64, most: u64) -> Result<(), crate::Error> {
        self.finish_evaluation();
        let mut count = self.steps.count();
        if let Some(next) = self.steps.after(&count, most) {
            count.used = next;
            count.open += 1;
            drop(count);
            self.held = Some(most);
        } else {
            drop(count);
            drop(self.steps.room(first)?);
        }
        self.record_evaluation();
        Ok(())
    }

    /// Gives back the steps that the evaluation did not take.
    pub(crate) fn finish_evaluation(&mut self) {
        if let Some(rest) = self.held.take() {
            let mut count = self.steps.count();
            count.used -= rest;
            count.open -= 1;
            drop(count);
            self.steps.returned.notify_all();
        }
    }

    pub(crate) fn charge_steps(&mut self, steps: u64) -> Result<(), crate::Error> {
        if let Some(rest) = self.held.and_then(|held| held.checked_sub(steps)) {
            self.held = Some(rest);
        } else {
            let (mut count, next) = self.steps.room(steps)?;
            count.used = next;
        }
        #[cfg(test)]
        self.steps
            .taken
            .fetch_add(steps, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// The share of one task: it draws on the same count of steps, and its evaluations start at zero.
    pub(crate) fn part(&self) -> Self {
        Self {
            steps: std::sync::Arc::clone(&self.steps),
            held: None,
            evaluations: 0,
        }
    }

    /// Adds the evaluations of a finished task.
    pub(crate) fn absorb(&mut self, evaluations: usize) {
        self.evaluations += evaluations;
    }

    /// The steps taken by all tasks, once none is under way.
    pub(crate) fn used(&self) -> u64 {
        self.steps.count().used
    }

    pub(crate) fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// The steps counted where they are taken.
    #[cfg(test)]
    fn taken(&self) -> u64 {
        self.steps.taken.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for WorkBudget {
    fn drop(&mut self) {
        self.finish_evaluation();
    }
}

struct LikelihoodState {
    ll: dd::Dd,
    stay_over_l: dd::Dd,
    log_stay_over_l: dd::Dd,
}

#[cold]
fn nan_likelihood_state() -> LikelihoodState {
    let nan = dd::Dd {
        hi: f64::NAN,
        lo: f64::NAN,
    };
    LikelihoodState {
        ll: nan,
        stay_over_l: nan,
        log_stay_over_l: nan,
    }
}

fn add_scaled_pos_to_neg_log(neg: dd::Dd, mant: dd::Dd, exp2: i32) -> dd::Dd {
    if exp2 >= -960 {
        dd::add(neg, dd::ln_1p(dd::mul_pow2_dd(mant, exp2)))
    } else if exp2 >= -1080 {
        dd::add_f64(neg, dd::mul_pow2(mant.hi, exp2))
    } else {
        neg
    }
}

fn zero_purchase_complement(p: Parameters, n: u32, force: bool) -> Option<(dd::Dd, i32)> {
    let a = dd::Dd::from_f64(p.alpha);
    let b = dd::Dd::from_f64(p.beta);
    let g = dd::Dd::from_f64(p.gamma);
    let d = dd::Dd::from_f64(p.delta);
    let ab = dd::add(a, b);
    let gd = dd::add(g, d);

    let (ma, ea) = dd::normalize_pow2(a);
    let (mab, eab) = dd::normalize_pow2(ab);
    let r1 = dd::div(ma, mab);
    let (md, ed) = dd::normalize_pow2(d);
    let (mgd, egd) = dd::normalize_pow2(gd);
    let r2 = dd::div(md, mgd);
    let (f_mant, fe) = dd::normalize_pow2(dd::mul(r1, r2));
    let first_exp = (ea - eab) + (ed - egd) + fe;

    if !force {
        let under_half = if first_exp < -32 {
            true
        } else if first_exp > 0 {
            false
        } else {
            f64::from(n) * dd::mul_pow2(f_mant.hi, first_exp) <= 0.5
        };
        if !under_half {
            return None;
        }
    }

    let mut sum = dd::ONE;
    let fast_j = ab.hi <= 1e95 && gd.hi <= 1e95 && f64::from(n) <= 1e95;
    if n > 1 {
        let u1 = b;
        let v1 = dd::add_f64(ab, 1.0);
        let u2 = dd::add_f64(d, 1.0);
        let v2 = dd::add_f64(gd, 1.0);
        let mut term = dd::mul(dd::div_norm(u1, v1), dd::div_norm(u2, v2));
        sum = dd::add(sum, term);
        if n > 2 && f64::from(n - 2) * term.hi > 1e-35 * sum.hi {
            if fast_j {
                for j in 1..(n - 1) {
                    let jf = f64::from(j);
                    let num1 = dd::add_f64(b, jf);
                    let den1 = dd::add_f64(ab, jf + 1.0);
                    let num2 = dd::add_f64(d, jf + 1.0);
                    let den2 = dd::add_f64(gd, jf + 1.0);
                    let step = dd::div_fast(dd::mul_norm(num1, num2), dd::mul_norm(den1, den2));
                    term = dd::mul_norm(term, step);
                    sum = dd::add(sum, term);
                    if f64::from((n - 2) - j) * term.hi <= 1e-35 * sum.hi {
                        break;
                    }
                }
            } else {
                for j in 1..(n - 1) {
                    let jf = f64::from(j);
                    let num1 = dd::add_f64(b, jf);
                    let den1 = dd::add_f64(ab, jf + 1.0);
                    let num2 = dd::add_f64(d, jf + 1.0);
                    let den2 = dd::add_f64(gd, jf + 1.0);
                    term = dd::mul(
                        term,
                        dd::mul(dd::div_norm(num1, den1), dd::div_norm(num2, den2)),
                    );
                    sum = dd::add(sum, term);
                    if f64::from((n - 2) - j) * term.hi <= 1e-35 * sum.hi {
                        break;
                    }
                }
            }
        }
    }
    let (sm, se) = dd::normalize_pow2(dd::mul(f_mant, sum));
    Some((sm, first_exp + se))
}

fn likelihood_core<const NEED_STAY: bool>(p: Parameters, h: History) -> LikelihoodState {
    let a = dd::Dd::from_f64(p.alpha);
    let b = dd::Dd::from_f64(p.beta);
    let g = dd::Dd::from_f64(p.gamma);
    let d = dd::Dd::from_f64(p.delta);
    let n = h.opportunities;
    let tx = h.last_repeat_opportunity;
    let x = h.repeat_purchases;

    if x == 0
        && let Some((sm, tot_exp)) = zero_purchase_complement(p, n, false)
    {
        let ll = if tot_exp >= -960 {
            dd::ln_1p(dd::neg(dd::mul_pow2_dd(sm, tot_exp)))
        } else {
            dd::Dd {
                hi: -dd::mul_pow2(sm.hi, tot_exp),
                lo: 0.0,
            }
        };
        if !NEED_STAY {
            return LikelihoodState {
                ll,
                stay_over_l: dd::ZERO,
                log_stay_over_l: dd::ZERO,
            };
        }
        let log_stay = dd::add(
            dd::log_beta_ratio(a, b, 0, n),
            dd::log_beta_ratio(g, d, 0, n),
        );
        if !ll.hi.is_finite() || !log_stay.hi.is_finite() {
            return nan_likelihood_state();
        }
        let diff = dd::sub(log_stay, ll);
        if !diff.hi.is_finite() {
            return nan_likelihood_state();
        }
        let log_stay_over_l = if diff.hi > 0.0 { dd::ZERO } else { diff };
        let stay_over_l = dd::exp(log_stay_over_l);
        return LikelihoodState {
            ll,
            stay_over_l,
            log_stay_over_l,
        };
    }

    let p_min = p.alpha.min(p.beta).min(p.gamma).min(p.delta);
    let p_max = p.alpha.max(p.beta).max(p.gamma).max(p.delta);
    if n <= 16 && (1e-2..=1e3).contains(&p_min) && p_max <= 1e3 {
        let mut p_num = dd::ONE;
        let mut p_den = dd::ONE;
        let ab = dd::add(a, b);
        for k in 0..x {
            let kf = f64::from(k);
            p_num = dd::mul_norm(p_num, dd::add_f64(a, kf));
            p_den = dd::mul_norm(p_den, dd::add_f64(ab, kf));
        }
        let ab_x = dd::add_f64(ab, f64::from(x));
        for k in 0..(tx - x) {
            let kf = f64::from(k);
            p_num = dd::mul_norm(p_num, dd::add_f64(b, kf));
            p_den = dd::mul_norm(p_den, dd::add_f64(ab_x, kf));
        }
        let gd = dd::add(g, d);
        for k in 0..tx {
            let kf = f64::from(k);
            p_num = dd::mul_norm(p_num, dd::add_f64(d, kf));
            p_den = dd::mul_norm(p_den, dd::add_f64(gd, kf));
        }
        let p_common = dd::div_fast(p_num, p_den);
        if n == tx {
            return LikelihoodState {
                ll: dd::ln(p_common),
                stay_over_l: dd::ONE,
                log_stay_over_l: dd::ZERO,
            };
        }
        let m = n - tx;
        let b_tx_x = dd::add_f64(b, f64::from(tx - x));
        let ab_tx = dd::add_f64(ab, f64::from(tx));
        let d_tx = dd::add_f64(d, f64::from(tx));
        let gd_tx = dd::add_f64(gd, f64::from(tx));

        let mut stay = dd::ONE;
        let mut t = dd::div_fast(g, gd_tx);
        let mut sum_drop = t;
        for j in 0..m {
            let jf = f64::from(j);
            let num_prod = dd::mul_norm(dd::add_f64(b_tx_x, jf), dd::add_f64(d_tx, jf));
            let den_ab = dd::add_f64(ab_tx, jf);
            let den_gd = dd::add_f64(gd_tx, jf);
            stay = dd::mul_norm(stay, dd::div_fast(num_prod, dd::mul_norm(den_ab, den_gd)));
            if j + 1 < m {
                t = dd::mul_norm(
                    t,
                    dd::div_fast(num_prod, dd::mul_norm(den_ab, dd::add_f64(den_gd, 1.0))),
                );
                sum_drop = dd::add(sum_drop, t);
            }
        }
        let total_factor = dd::add(stay, sum_drop);
        let l_val = dd::mul_norm(p_common, total_factor);
        let mut ll = dd::ln(l_val);
        if x == 0
            && l_val.hi > 0.5
            && let Some((sm, tot_exp)) = zero_purchase_complement(p, n, true)
        {
            let any_dd = dd::mul_pow2_dd(sm, tot_exp);
            if any_dd.hi <= 0.6 {
                ll = dd::ln_1p(dd::neg(any_dd));
            }
        }
        if !NEED_STAY {
            return LikelihoodState {
                ll,
                stay_over_l: dd::ZERO,
                log_stay_over_l: dd::ZERO,
            };
        }
        let stay_over_l = dd::div_fast(stay, total_factor);
        let log_stay_over_l = dd::neg(dd::ln_1p_ratio(sum_drop, stay));
        return LikelihoodState {
            ll,
            stay_over_l,
            log_stay_over_l,
        };
    }

    if n == tx {
        let log_stay = dd::add(
            dd::log_beta_ratio(a, b, x, n - x),
            dd::l1_beta_ratio(d, g, n),
        );
        return LikelihoodState {
            ll: log_stay,
            stay_over_l: dd::ONE,
            log_stay_over_l: dd::ZERO,
        };
    }

    let m = n - tx;
    let a_x = dd::add_f64(a, f64::from(x));
    let b_tx_x = dd::add_f64(b, f64::from(tx - x));
    let ab_tx = dd::add(a, dd::add_f64(b, f64::from(tx)));
    let d_tx = dd::add_f64(d, f64::from(tx));
    let gd_tx1 = dd::add_f64(dd::add(g, d_tx), 1.0);

    let p_a = dd::l1_beta_ratio(a, b, x);
    let p_b1 = dd::l1_beta_ratio(b, a_x, tx - x);
    let p_b2 = dd::l1_beta_ratio(b_tx_x, a_x, m);
    let p_g1 = dd::l1_beta_ratio(d, g, tx);
    let p_g2 = dd::l1_beta_ratio(d_tx, g, m);
    let ln_g_frac = dd::neg(dd::ln_1p_ratio(d_tx, g));

    let log_stay = dd::add(dd::add(p_a, dd::add(p_b1, p_b2)), dd::add(p_g1, p_g2));
    let log_t0 = dd::add(dd::add(p_a, p_b1), dd::add(p_g1, ln_g_frac));
    let d0 = dd::sub(dd::sub(ln_g_frac, p_b2), p_g2);
    let ln_sum_t = eval_ln_sum_t::<NEED_STAY>(b_tx_x, ab_tx, d_tx, gd_tx1, m);
    finish_likelihood::<NEED_STAY>(p, n, x, log_stay, log_t0, d0, ln_sum_t)
}

#[inline]
fn eval_ln_sum_t<const NEED_STAY: bool>(
    b_tx_x: dd::Dd,
    ab_tx: dd::Dd,
    d_tx: dd::Dd,
    gd_tx1: dd::Dd,
    m: u32,
) -> dd::Dd {
    if m <= 1 {
        return dd::ZERO;
    }
    let mut sum_t = dd::ONE;
    let mut t = dd::mul(dd::div_norm(b_tx_x, ab_tx), dd::div_norm(d_tx, gd_tx1));
    sum_t = dd::add(sum_t, t);
    let fast_m = b_tx_x.hi <= 1e95
        && ab_tx.hi <= 1e95
        && d_tx.hi <= 1e95
        && gd_tx1.hi <= 1e95
        && f64::from(m) <= 1e95;
    let tail_tol = if NEED_STAY { 1e-35 } else { 1e-26 };
    if m > 2 && f64::from(m - 2) * t.hi > tail_tol * sum_t.hi {
        if fast_m {
            let mut j = 1u32;
            let end = m - 1;
            if ab_tx.hi <= 1e10 && gd_tx1.hi <= 1e10 && end <= 100_000_000 {
                #[inline(always)]
                fn pair(
                    b_tx_x: dd::Dd,
                    ab_tx: dd::Dd,
                    d_tx: dd::Dd,
                    gd_tx1: dd::Dd,
                    jf: f64,
                ) -> (dd::Dd, dd::Dd, dd::Dd) {
                    let n0 = dd::mul_norm(dd::add_f64(b_tx_x, jf), dd::add_f64(d_tx, jf));
                    let d0 = dd::mul_norm(dd::add_f64(ab_tx, jf), dd::add_f64(gd_tx1, jf));
                    let j1 = jf + 1.0;
                    let n1 = dd::mul_norm(dd::add_f64(b_tx_x, j1), dd::add_f64(d_tx, j1));
                    let d1 = dd::mul_norm(dd::add_f64(ab_tx, j1), dd::add_f64(gd_tx1, j1));
                    (
                        dd::mul_norm(n0, n1),
                        dd::mul_norm(d0, d1),
                        dd::mul_norm(n0, dd::add(d1, n1)),
                    )
                }
                while j + 8 <= end {
                    let jf = f64::from(j);
                    let (n01, d01, s01) = pair(b_tx_x, ab_tx, d_tx, gd_tx1, jf);
                    let (n23, d23, s23) = pair(b_tx_x, ab_tx, d_tx, gd_tx1, jf + 2.0);
                    let d03 = dd::mul_norm(d01, d23);
                    let n03 = dd::mul_norm(n01, n23);
                    let s03 = dd::add(dd::mul_norm(s01, d23), dd::mul_norm(n01, s23));

                    let (n45, d45, s45) = pair(b_tx_x, ab_tx, d_tx, gd_tx1, jf + 4.0);
                    let (n67, d67, s67) = pair(b_tx_x, ab_tx, d_tx, gd_tx1, jf + 6.0);
                    let d47 = dd::mul_norm(d45, d67);
                    let n47 = dd::mul_norm(n45, n67);
                    let s47 = dd::add(dd::mul_norm(s45, d67), dd::mul_norm(n45, s67));

                    let d07 = dd::mul_norm(d03, d47);
                    let n07 = dd::mul_norm(n03, n47);
                    let s07 = dd::add(dd::mul_norm(s03, d47), dd::mul_norm(n03, s47));
                    let q = dd::div_fast(t, d07);
                    sum_t = dd::add(sum_t, dd::mul_norm(q, s07));
                    t = dd::mul_norm(q, n07);
                    j += 8;
                    if j >= end || f64::from((m - 1) - j) * t.hi <= tail_tol * sum_t.hi {
                        j = end;
                        break;
                    }
                }
            }
            while j < end {
                let jf = f64::from(j);
                let num1 = dd::add_f64(b_tx_x, jf);
                let den1 = dd::add_f64(ab_tx, jf);
                let num2 = dd::add_f64(d_tx, jf);
                let den2 = dd::add_f64(gd_tx1, jf);
                let step = dd::div_fast(dd::mul_norm(num1, num2), dd::mul_norm(den1, den2));
                t = dd::mul_norm(t, step);
                sum_t = dd::add(sum_t, t);
                if f64::from((m - 2) - j) * t.hi <= tail_tol * sum_t.hi {
                    break;
                }
                j += 1;
            }
        } else {
            for j in 1..(m - 1) {
                let jf = f64::from(j);
                let num1 = dd::add_f64(b_tx_x, jf);
                let den1 = dd::add_f64(ab_tx, jf);
                let num2 = dd::add_f64(d_tx, jf);
                let den2 = dd::add_f64(gd_tx1, jf);
                t = dd::mul(
                    t,
                    dd::mul(dd::div_norm(num1, den1), dd::div_norm(num2, den2)),
                );
                sum_t = dd::add(sum_t, t);
                if f64::from((m - 2) - j) * t.hi <= tail_tol * sum_t.hi {
                    break;
                }
            }
        }
    }
    dd::ln(sum_t)
}

#[inline]
fn finish_likelihood<const NEED_STAY: bool>(
    p: Parameters,
    n: u32,
    x: u32,
    log_stay: dd::Dd,
    log_t0: dd::Dd,
    d0: dd::Dd,
    ln_sum_t: dd::Dd,
) -> LikelihoodState {
    if log_stay.hi.is_nan() || log_t0.hi.is_nan() || d0.hi.is_nan() || ln_sum_t.hi.is_nan() {
        return nan_likelihood_state();
    }
    let r = if !d0.hi.is_finite() || !ln_sum_t.hi.is_finite() {
        dd::Dd::from_f64(d0.hi + ln_sum_t.hi)
    } else {
        dd::add(d0, ln_sum_t)
    };
    if r.hi.is_nan() {
        return nan_likelihood_state();
    }
    if !r.hi.is_finite() {
        if r.hi == f64::NEG_INFINITY {
            if !log_stay.hi.is_finite() {
                return nan_likelihood_state();
            }
            return LikelihoodState {
                ll: log_stay,
                stay_over_l: dd::ONE,
                log_stay_over_l: dd::ZERO,
            };
        }
        if !log_t0.hi.is_finite() || !ln_sum_t.hi.is_finite() {
            return nan_likelihood_state();
        }
        let ll = dd::add(log_t0, ln_sum_t);
        if !ll.hi.is_finite() {
            return nan_likelihood_state();
        }
        return LikelihoodState {
            ll,
            stay_over_l: dd::ZERO,
            log_stay_over_l: dd::neg(r),
        };
    }
    if r.hi <= 0.0 {
        if !log_stay.hi.is_finite() {
            return nan_likelihood_state();
        }
        let (ll, stay_over_l, log_stay_over_l) = if r.hi >= -650.0 {
            let er = dd::exp(r);
            let ln1p_er = dd::ln_1p(er);
            let ll = dd::add(log_stay, ln1p_er);
            if NEED_STAY {
                (ll, dd::div(dd::ONE, dd::add_f64(er, 1.0)), dd::neg(ln1p_er))
            } else {
                (ll, dd::ZERO, dd::ZERO)
            }
        } else if r.hi >= -760.0 {
            let (em, ee) = dd::exp_scaled(r);
            let ll = add_scaled_pos_to_neg_log(log_stay, em, ee);
            let log_stay_over_l = if ee >= -960 {
                dd::neg(dd::mul_pow2_dd(em, ee))
            } else {
                dd::ZERO
            };
            (ll, dd::ONE, log_stay_over_l)
        } else {
            (log_stay, dd::ONE, dd::ZERO)
        };
        LikelihoodState {
            ll,
            stay_over_l,
            log_stay_over_l,
        }
    } else {
        let (emr, ln1p_emr) = if r.hi <= 650.0 {
            let emr = dd::exp(dd::neg(r));
            (emr, dd::ln_1p(emr))
        } else {
            (dd::ZERO, dd::ZERO)
        };
        let mut ll = dd::add(log_t0, dd::add(ln_sum_t, ln1p_emr));
        if !ll.hi.is_finite() {
            return nan_likelihood_state();
        }
        if x == 0
            && ll.hi > -0.69
            && log_stay.hi.is_finite()
            && -ll.hi < 1e-4 * -log_stay.hi
            && let Some((sm, tot_exp)) = zero_purchase_complement(p, n, true)
        {
            let any_dd = if tot_exp >= -960 {
                dd::mul_pow2_dd(sm, tot_exp)
            } else {
                dd::Dd {
                    hi: dd::mul_pow2(sm.hi, tot_exp),
                    lo: 0.0,
                }
            };
            if any_dd.hi <= 0.6 {
                ll = if tot_exp >= -960 {
                    dd::ln_1p(dd::neg(any_dd))
                } else {
                    dd::neg(any_dd)
                };
            }
        }
        if !NEED_STAY {
            return LikelihoodState {
                ll,
                stay_over_l: dd::ZERO,
                log_stay_over_l: dd::ZERO,
            };
        }
        if r.hi <= 650.0 {
            let log_stay_over_l = dd::neg(dd::add(r, ln1p_emr));
            let stay_over_l = dd::div(emr, dd::add_f64(emr, 1.0));
            LikelihoodState {
                ll,
                stay_over_l,
                log_stay_over_l,
            }
        } else if r.hi <= 760.0 {
            let (em, ee) = dd::exp_scaled(dd::neg(r));
            let stay_over_l = if ee >= -960 {
                dd::mul_pow2_dd(em, ee)
            } else {
                dd::Dd {
                    hi: dd::mul_pow2(em.hi, ee),
                    lo: 0.0,
                }
            };
            LikelihoodState {
                ll,
                stay_over_l,
                log_stay_over_l: dd::neg(r),
            }
        } else {
            LikelihoodState {
                ll,
                stay_over_l: dd::ZERO,
                log_stay_over_l: dd::neg(r),
            }
        }
    }
}

// Consecutive dropout paths use beta recurrences. No allocation or gamma calls per path.
fn likelihood(p: Parameters, h: History) -> f64 {
    likelihood_core::<false>(p, h).ll.hi
}
/// Log likelihood for one history, ignoring its frequency weight.
///
/// It is the likelihood of one order of purchases, not of the summary: see
/// [`history_probability_no_heterogeneity`].
///
/// At most 1,000,000 historical dropout paths are admitted. A longer history
/// returns an error before the recurrence starts; the limit does not change the
/// arithmetic of an admitted history.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `p` fails
/// [`Parameters::validate`] or `h` fails [`History::validate`];
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if
/// `h.opportunities - h.last_repeat_opportunity > 1_000_000`; and
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the log likelihood is
/// nonfinite.
pub fn log_likelihood(p: Parameters, h: History) -> Result<f64, crate::Error> {
    p.validate()?;
    h.validate()?;
    check_historical_work(h)?;
    let value = likelihood(p, h);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(crate::Error::out_of_range("Non-finite BG/BB likelihood."))
    }
}
/// The steps one [`predict`] call is counted as: two for every possible dropout path of the history and
/// one for every requested opportunity. The sum stays far below `u64::MAX`. `h` must be valid, so that
/// `last_repeat_opportunity <= opportunities`.
fn forecast_work(h: History, future_periods: u32) -> u64 {
    2 * historical_work(h) + u64::from(future_periods)
}
/// The one admission rule for the work budget.
fn check_forecast_work(h: History, future_periods: u32) -> Result<(), crate::Error> {
    check_work(
        forecast_work(h, future_periods),
        MAX_FORECAST_WORK,
        "BG/BB forecast exceeds the 1000000-step work budget.",
    )
}
fn exp_to_f64(x: dd::Dd) -> f64 {
    if x.hi.is_nan() {
        f64::NAN
    } else if x.hi > 709.782_712_893_384 {
        f64::INFINITY
    } else if x.hi < -1100.0 {
        0.0
    } else if x.hi >= -650.0 {
        dd::exp(x).hi
    } else {
        let (m, e) = dd::exp_scaled(x);
        dd::mul_pow2(m.hi, e)
    }
}
#[inline(always)]
fn validate_and_clamp_alive(alive_raw: f64) -> Result<f64, crate::Error> {
    if !alive_raw.is_finite() || !(0. ..=1. + 1e-10).contains(&alive_raw) {
        return Err(crate::Error::out_of_range("Non-finite BG/BB forecast."));
    }
    Ok(alive_raw.clamp(0.0, 1.0))
}
/// Evaluate fixed parameters over the supplied nonnegative future horizon.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::predict`], which refuses a fit that did not qualify.
///
/// At most 1,000,000 recurrence steps are admitted per call. Work is counted as
/// `future_periods + 2 * (history.opportunities - history.last_repeat_opportunity)`, because the forecast evaluates
/// the historical dropout likelihood twice. A request over that limit returns
/// an error before either recurrence starts. It returns no partial probability
/// or purchase forecast. Accepted calls keep their original summation order.
///
/// # Errors
///
/// Invalid parameters or history give `InvalidInput`. Exceeding the work budget
/// gives `WorkLimit`. A nonfinite result or an activity probability outside
/// `[0, 1 + 1e-10]` gives `OutOfRange`.
pub fn predict(p: Parameters, h: History, future_periods: u32) -> Result<Prediction, crate::Error> {
    p.validate()?;
    h.validate()?;
    check_forecast_work(h, future_periods)?;
    let st = likelihood_core::<true>(p, h);
    if !st.ll.hi.is_finite() || st.log_stay_over_l.hi.is_nan() {
        return Err(crate::Error::out_of_range("Non-finite BG/BB forecast."));
    }
    let a = dd::Dd::from_f64(p.alpha);
    let b = dd::Dd::from_f64(p.beta);
    let g = dd::Dd::from_f64(p.gamma);
    let d = dd::Dd::from_f64(p.delta);
    let n = f64::from(h.opportunities);

    let d_n = dd::add_f64(d, n);
    let frac_surv = dd::prob_frac(d_n, g);
    let a_x = dd::add_f64(a, f64::from(h.repeat_purchases));
    let b_nx = dd::add_f64(b, f64::from(h.opportunities - h.repeat_purchases));
    let frac_buy = dd::prob_frac(a_x, b_nx);

    let (alive_dd, alive_is_normal) =
        if st.log_stay_over_l.hi >= -650.0 && st.stay_over_l.hi >= 1e-250 && frac_surv.hi >= 1e-250
        {
            (dd::mul(st.stay_over_l, frac_surv), true)
        } else {
            let log_surv = dd::neg(dd::ln_1p_ratio(g, d_n));
            let log_alive = dd::add(st.log_stay_over_l, log_surv);
            let alive_val = exp_to_f64(log_alive);
            (dd::Dd::from_f64(alive_val), false)
        };
    let alive = validate_and_clamp_alive(alive_dd.hi)?;

    let expected = if future_periods == 0 {
        0.0
    } else {
        let mut term = dd::ONE;
        let mut sum_future = dd::ONE;
        if future_periods > 1 {
            let d_n1 = dd::add_f64(d_n, 1.0);
            let gd_n1 = dd::add(g, d_n1);
            let normal_den =
                gd_n1.hi.is_finite() && gd_n1.hi <= 1e95 && f64::from(future_periods) <= 1e95;
            if normal_den {
                let end = future_periods - 1;
                let mut k = 0u32;
                if gd_n1.hi <= 1e10 && d_n1.hi >= 1e-10 && end <= 100_000_000 {
                    #[inline(always)]
                    fn pair(d_n1: dd::Dd, gd_n1: dd::Dd, kf: f64) -> (dd::Dd, dd::Dd, dd::Dd) {
                        let a0 = dd::add_f64(d_n1, kf);
                        let b0 = dd::add_f64(gd_n1, kf);
                        let a1 = dd::add_f64(d_n1, kf + 1.0);
                        let b1 = dd::add_f64(gd_n1, kf + 1.0);
                        (
                            dd::mul_norm(a0, a1),
                            dd::mul_norm(b0, b1),
                            dd::mul_norm(a0, dd::add(b1, a1)),
                        )
                    }
                    while k + 8 <= end && term.hi >= 1e-250 {
                        let kf = f64::from(k);
                        let (n01, d01, s01) = pair(d_n1, gd_n1, kf);
                        let (n23, d23, s23) = pair(d_n1, gd_n1, kf + 2.0);
                        let d03 = dd::mul_norm(d01, d23);
                        let n03 = dd::mul_norm(n01, n23);
                        let s03 = dd::add(dd::mul_norm(s01, d23), dd::mul_norm(n01, s23));

                        let (n45, d45, s45) = pair(d_n1, gd_n1, kf + 4.0);
                        let (n67, d67, s67) = pair(d_n1, gd_n1, kf + 6.0);
                        let d47 = dd::mul_norm(d45, d67);
                        let n47 = dd::mul_norm(n45, n67);
                        let s47 = dd::add(dd::mul_norm(s45, d67), dd::mul_norm(n45, s67));

                        let d07 = dd::mul_norm(d03, d47);
                        let n07 = dd::mul_norm(n03, n47);
                        let s07 = dd::add(dd::mul_norm(s03, d47), dd::mul_norm(n03, s47));

                        let inv_d07 = dd::div_fast(dd::ONE, d07);
                        sum_future =
                            dd::add(sum_future, dd::mul_norm(term, dd::mul_norm(s07, inv_d07)));
                        term = dd::mul_norm(term, dd::mul_norm(n07, inv_d07));
                        k += 8;
                        if f64::from(end - k) * term.hi <= 1e-35 * sum_future.hi {
                            k = end;
                            break;
                        }
                    }
                }
                while k < end {
                    let kf = f64::from(k);
                    let num = dd::add_f64(d_n1, kf);
                    let den = dd::add_f64(gd_n1, kf);
                    term = dd::mul_norm(term, dd::div_fast(num, den));
                    sum_future = dd::add(sum_future, term);
                    k += 1;
                    if f64::from(end - k) * term.hi <= 1e-35 * sum_future.hi {
                        break;
                    }
                }
            } else {
                for k in 0..(future_periods - 1) {
                    let kf = f64::from(k);
                    let num = dd::add_f64(d_n1, kf);
                    let den = dd::add_f64(gd_n1, kf);
                    term = dd::mul(term, dd::div_norm(num, den));
                    sum_future = dd::add(sum_future, term);
                    if f64::from((future_periods - 2) - k) * term.hi <= 1e-35 * sum_future.hi {
                        break;
                    }
                }
            }
        }
        if alive_is_normal && frac_buy.hi >= 1e-250 {
            let lead_dd = dd::mul(alive_dd, frac_buy);
            if lead_dd.hi >= 1e-250 {
                dd::mul(lead_dd, sum_future).hi
            } else {
                let log_lead = dd::sub(
                    dd::sub(st.log_stay_over_l, dd::ln_1p_ratio(g, d_n)),
                    dd::ln_1p_ratio(b_nx, a_x),
                );
                exp_to_f64(dd::add(log_lead, dd::ln(sum_future)))
            }
        } else {
            let log_lead = dd::sub(
                dd::sub(st.log_stay_over_l, dd::ln_1p_ratio(g, d_n)),
                dd::ln_1p_ratio(b_nx, a_x),
            );
            exp_to_f64(dd::add(log_lead, dd::ln(sum_future)))
        }
    };

    if !expected.is_finite() {
        return Err(crate::Error::out_of_range("Non-finite BG/BB forecast."));
    }
    Ok(Prediction {
        probability_active_next_opportunity: alive,
        expected_purchases: expected,
    })
}

/// Discounted expected residual transactions (DERT) of one history at the per-period discount rate `rate_per_period`:
/// the present value, standing at the end of opportunity `n`, of the purchased opportunities expected from
/// opportunity `n + 1` on, over an infinite horizon. A purchase at opportunity `n + k` is discounted by
/// `(1 + rate_per_period)^k`, so the first future purchase counts at the end of its period, discounted once. For an
/// annual rate `r` with `m` opportunities a year, `rate_per_period = (1 + r)^(1/m) - 1`. History weight is ignored.
/// This function takes supplied parameters and does not check a fit. For fitted parameters use
/// [`Fit::discounted_expected_purchases`], which refuses a fit that did not qualify.
///
/// Stated in Fader, Hardie and Shang (2010), equation (14) on page 1091, and derived in the article's Appendix A.7,
/// equations (A12) and (A13):
///
/// `B(alpha + x + 1, beta + n - x) / B(alpha, beta) * B(gamma, delta + n + 1) / (B(gamma, delta) (1 + rate_per_period)) * 2F1(1, delta + n + 1; gamma + delta + n + 1; 1 / (1 + rate_per_period)) / L`,
///
/// where `L` is the likelihood of the history, as in [`log_likelihood`]. When the defining power series in
/// `z = 1 / (1 + rate_per_period)` reaches its truncation tolerance (`remaining <= 1e-17 * sum`, where each
/// term `t` gives a geometric tail bound `t / rate_per_period` in real arithmetic) within 20,000 terms
/// after the first, this function returns the direct
/// series sum with `series_terms` equal to the number of summed terms and `remaining_upper_bound` equal to the
/// computed tail bound times the leading factor. The series can also end early at a work estimate.
/// For slow series (such as daily opportunities at 1%
/// a year, `rate_per_period = 2.73e-5`, or hourly opportunities at `1.1e-5` and below), the function evaluates
/// `z * 2F1(1, b; b + gamma; z)` by Euler's integral. NIST DLMF [15.6.1](https://dlmf.nist.gov/15.6#E1)
/// gives the normalized function. Multiply by `Gamma(b + gamma)` as in
/// [15.2.1 and 15.2.2](https://dlmf.nist.gov/15.2). When a bound permits it, the solver uses
/// the mean or a short expansion in central moments of the Beta distribution. Otherwise it uses
/// adaptive 7/15-point Gauss-Kronrod quadrature in log-odds coordinates with an analytic left-tail
/// expansion. The integral path sets `series_terms` to zero and reports the estimated error
/// in `remaining_upper_bound`.
/// This function has no finite-horizon form;
/// [`predict`] gives the undiscounted expected purchases over a finite number of opportunities.
///
/// # Errors
///
/// Invalid parameters or history and a nonpositive or nonfinite discount give
/// `InvalidInput`. More than 500,000 periods after the last purchase gives
/// `WorkLimit`. A discount for which `1 / (1 + rate_per_period)` rounds to one
/// or failure to meet the integration tolerance gives `InsufficientPrecision`.
/// A forecast or quadrature step outside numerical range gives `OutOfRange`.
pub fn discounted_expected_purchases(
    p: Parameters,
    h: History,
    rate_per_period: f64,
) -> Result<DiscountedTransactions, crate::Error> {
    p.validate()?;
    h.validate()?;
    check_discount(rate_per_period)?;
    check_forecast_work(h, 0)?;
    let st = likelihood_core::<true>(p, h);
    if !st.ll.hi.is_finite() || st.log_stay_over_l.hi.is_nan() {
        return Err(crate::Error::out_of_range(
            "Non-finite discounted BG/BB forecast.",
        ));
    }
    let a = dd::Dd::from_f64(p.alpha);
    let b = dd::Dd::from_f64(p.beta);
    let g = dd::Dd::from_f64(p.gamma);
    let d = dd::Dd::from_f64(p.delta);
    let n = f64::from(h.opportunities);

    let d_n = dd::add_f64(d, n);
    let gd_n = dd::add(g, d_n);
    let a_x = dd::add_f64(a, f64::from(h.repeat_purchases));
    let b_nx = dd::add_f64(b, f64::from(h.opportunities - h.repeat_purchases));
    let z_dd = dd::div_norm(dd::ONE, dd::add_f64(dd::ONE, rate_per_period));
    let rate_dd = dd::Dd::from_f64(rate_per_period);

    let log_lead = dd::sub(
        dd::sub(st.log_stay_over_l, dd::ln_1p_ratio(g, d_n)),
        dd::ln_1p_ratio(b_nx, a_x),
    );
    let log_factor = dd::sub(log_lead, dd::ln_1p_ratio(rate_dd, dd::ONE));

    let factor_dd = if st.log_stay_over_l.hi >= -650.0 {
        let frac_surv = dd::prob_frac(d_n, g);
        let frac_buy = dd::prob_frac(a_x, b_nx);
        dd::mul(dd::mul(st.stay_over_l, frac_surv), dd::mul(frac_buy, z_dd))
    } else {
        dd::ZERO
    };

    let fast_dert =
        gd_n.hi.is_finite() && gd_n.hi <= 1e95 && rate_per_period <= 1e50 && z_dd.hi >= 1e-55;
    let can_batch8 = fast_dert && gd_n.hi <= 1e10 && d_n.hi >= 1e-10 && z_dd.hi >= 1e-10;
    const DERT_SERIES_REL_TOL: f64 = 1e-17;
    let stop_thresh = 2.0 * DERT_SERIES_REL_TOL * rate_per_period;
    let (mut term, mut sum) = (dd::ONE, dd::ONE);
    #[inline(always)]
    fn pair_dert(d_n: dd::Dd, gd_n: dd::Dd, z_dd: dd::Dd, jf: f64) -> (dd::Dd, dd::Dd, dd::Dd) {
        let a0 = dd::mul_norm(dd::add_f64(d_n, jf), z_dd);
        let b0 = dd::add_f64(gd_n, jf);
        let a1 = dd::mul_norm(dd::add_f64(d_n, jf + 1.0), z_dd);
        let b1 = dd::add_f64(gd_n, jf + 1.0);
        (
            dd::mul_norm(a0, a1),
            dd::mul_norm(b0, b1),
            dd::mul_norm(a0, dd::add(b1, a1)),
        )
    }
    let mut j = 1u32;
    while j <= discounted::SERIES_SWITCH_CAP {
        let jf = f64::from(j);
        // The step ratios increase and stay below 1. Their first value bounds
        // all eight from below, while the sum can gain at most eight current terms.
        // Batch only if even the last step cannot meet the stopping rule.
        if can_batch8
            && j + 7 <= discounted::SERIES_SWITCH_CAP
            && !(j <= 64 && j + 7 >= 64)
            && !(j <= 512 && j + 7 >= 512)
            && term.hi >= 1e-250
        {
            let step_lb = ((d_n.hi + jf) / (gd_n.hi + jf)) * z_dd.hi;
            let s2 = step_lb * step_lb;
            let s4 = s2 * s2;
            let s8 = s4 * s4;
            if 0.95 * term.hi * s8 > stop_thresh * (sum.hi + 8.0 * term.hi) {
                let (n01, d01, s01) = pair_dert(d_n, gd_n, z_dd, jf);
                let (n23, d23, s23) = pair_dert(d_n, gd_n, z_dd, jf + 2.0);
                let d03 = dd::mul_norm(d01, d23);
                let n03 = dd::mul_norm(n01, n23);
                let s03 = dd::add(dd::mul_norm(s01, d23), dd::mul_norm(n01, s23));

                let (n45, d45, s45) = pair_dert(d_n, gd_n, z_dd, jf + 4.0);
                let (n67, d67, s67) = pair_dert(d_n, gd_n, z_dd, jf + 6.0);
                let d47 = dd::mul_norm(d45, d67);
                let n47 = dd::mul_norm(n45, n67);
                let s47 = dd::add(dd::mul_norm(s45, d67), dd::mul_norm(n45, s67));

                let d07 = dd::mul_norm(d03, d47);
                let n07 = dd::mul_norm(n03, n47);
                let s07 = dd::add(dd::mul_norm(s03, d47), dd::mul_norm(n03, s47));

                let inv_d07 = dd::div_fast(dd::ONE, d07);
                sum = dd::add(sum, dd::mul_norm(term, dd::mul_norm(s07, inv_d07)));
                term = dd::mul_norm(term, dd::mul_norm(n07, inv_d07));
                j += 8;
                continue;
            }
        }
        let num = dd::add_f64(d_n, jf);
        if fast_dert {
            let den = dd::add_f64(gd_n, jf);
            term = dd::mul_norm(term, dd::mul_norm(dd::div_fast(num, den), z_dd));
        } else {
            term = dd::mul(term, dd::mul(dd::prob_frac(num, g), z_dd));
        }
        sum = dd::add(sum, term);
        if term.hi <= stop_thresh * sum.hi {
            let remaining = dd::div_norm(term, rate_dd);
            if remaining.hi <= DERT_SERIES_REL_TOL * sum.hi {
                let (value, bound) = if factor_dd.hi >= 1e-250
                    && factor_dd.hi * sum.hi >= f64::MIN_POSITIVE
                    && (remaining.hi == 0.0 || factor_dd.hi * remaining.hi >= f64::MIN_POSITIVE)
                {
                    (dd::mul(factor_dd, sum).hi, dd::mul(factor_dd, remaining).hi)
                } else {
                    let v = exp_to_f64(dd::add(log_factor, dd::ln(sum)));
                    let b_val = if remaining.hi > 0.0 {
                        exp_to_f64(dd::add(log_factor, dd::ln(remaining)))
                    } else {
                        0.0
                    };
                    (v, b_val)
                };
                if !value.is_finite() || !bound.is_finite() {
                    return Err(crate::Error::out_of_range(
                        "Non-finite discounted BG/BB forecast.",
                    ));
                }
                return Ok(DiscountedTransactions {
                    value,
                    series_terms: j + 1,
                    remaining_upper_bound: bound,
                });
            }
        }
        if (j == 64 || j == 512) && term.hi > f64::MIN_POSITIVE {
            let rem_steps = f64::from(discounted::SERIES_SWITCH_CAP - j);
            let max_sum = sum.hi + rem_steps * term.hi;
            let b_curr = (d_n.hi + jf).max(jf);
            let min_log_rem = term.hi.ln()
                - rem_steps * rate_per_period.ln_1p()
                - p.gamma * (rem_steps / b_curr).ln_1p()
                - rate_per_period.ln();
            let req = (10.0 * 1e-17 * max_sum).ln();
            if min_log_rem > req {
                break;
            }
        }
        j += 1;
    }

    let (ln_integral, ln_err) =
        discounted::beta_integral_dd(g, dd::add_f64(d_n, 1.0), rate_per_period)?;
    let value = exp_to_f64(dd::add(log_lead, ln_integral));
    let bound = if ln_err == f64::NEG_INFINITY {
        0.0
    } else {
        exp_to_f64(dd::add_f64(log_lead, ln_err))
    };
    if !value.is_finite() || !bound.is_finite() {
        return Err(crate::Error::out_of_range(
            "Non-finite discounted BG/BB forecast.",
        ));
    }
    Ok(DiscountedTransactions {
        value,
        series_terms: 0,
        remaining_upper_bound: bound,
    })
}
fn check_discount(discount: f64) -> Result<(), crate::Error> {
    if !discount.is_finite() || discount <= 0. {
        return Err(invalid(
            "BG/BB discounted remaining transactions require a positive finite per-period discount.",
        ));
    }
    if 1. / (1. + discount) >= 1. {
        return Err(crate::Error::precision(
            "The per-period discount is below floating-point precision.",
        ));
    }
    Ok(())
}

/// Probability of this history for fixed purchase p and dropout q, each in [0, 1].
///
/// This is the probability of one order of purchases, not of the summary. `C(tx - 1, x - 1)` orders have the same `x`
/// and `tx` when `x > 0`: multiply by it to expect a number of customers.
///
/// At most 1,000,000 historical dropout paths are admitted; a longer history
/// returns an error before the recurrence starts.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `h` fails
/// [`History::validate`] or `p` or `q` lies outside `[0, 1]`, and
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if
/// `h.opportunities - h.last_repeat_opportunity > 1_000_000`.
pub fn history_probability_no_heterogeneity(
    h: History,
    p: f64,
    q: f64,
) -> Result<f64, crate::Error> {
    h.validate()?;
    if !(0. ..=1.).contains(&p) || !(0. ..=1.).contains(&q) {
        return Err(invalid("p and q must be between 0 and 1."));
    }
    check_historical_work(h)?;
    let stay = p.powf(f64::from(h.repeat_purchases))
        * (1. - p).powf(f64::from(h.opportunities - h.repeat_purchases))
        * (1. - q).powf(f64::from(h.opportunities));
    let mut total = stay;
    for j in 0..h.opportunities - h.last_repeat_opportunity {
        total += p.powf(f64::from(h.repeat_purchases))
            * (1. - p)
                .powf(f64::from(h.last_repeat_opportunity - h.repeat_purchases) + f64::from(j))
            * q
            * (1. - q).powf(f64::from(h.last_repeat_opportunity) + f64::from(j));
    }
    Ok(total)
}
/// Next-opportunity alive probability for fixed purchase p and dropout q: the probability of the path that
/// stays alive through opportunity `n + 1`, `p^x (1-p)^(n-x) (1-q)^(n+1)`, over the probability of the history,
/// under the same historical work limit as [`history_probability_no_heterogeneity`].
///
/// Both probabilities can be far below the binary64 range while their ratio is not: `n = 1963`, `tx = 1960`,
/// `x = 1301`, `p = 0.72` and `q = 0.07` give a history probability near `2.2e-613` and an alive probability of
/// 0.14843142151820405. When the history probability is below `2^-970`, or the alive path below the smallest
/// normal number `2^-1022`, the ratio is formed from logarithms, after the factor `p^x (1-p)^(tx-x) (1-q)^tx`
/// that every path shares is cancelled, so it does not underflow. A ratio below the smallest positive number
/// can round to zero.
///
/// Refuses an invalid history, a history over the 1,000,000-step historical work limit, a `p` or `q` outside
/// `[0, 1]`, and a history of probability zero in exact arithmetic, such as a purchase with `p = 0`, where the
/// ratio is undefined. A history whose probability only rounds to zero is answered.
pub fn probability_active_next_opportunity_no_heterogeneity(
    h: History,
    p: f64,
    q: f64,
) -> Result<f64, crate::Error> {
    let likelihood = history_probability_no_heterogeneity(h, p, q)?;
    let alive_path = p.powf(f64::from(h.repeat_purchases))
        * (1. - p).powf(f64::from(h.opportunities - h.repeat_purchases))
        * (1. - q).powf(f64::from(h.opportunities) + 1.);
    if likelihood >= DIRECT_LIKELIHOOD_FLOOR && alive_path >= f64::MIN_POSITIVE {
        return Ok(alive_path / likelihood);
    }
    alive_from_logs(h, p, q)
        .ok_or_else(|| invalid("Conditional activity is undefined for a zero-probability history."))
}
/// `2^-970`, 52 binary orders above the smallest normal number. The alive path is a product of factors at most
/// one, so when it is normal every step of it is. A history probability at or above this floor is a sum whose
/// paths below `2^-1022` are rounded in the subnormal range, by about `2^-1072` each, which moves the sum by
/// about `(n - tx + 1) 2^-1072`, below `2^-70` of it for every `n` a `u32` holds.
const DIRECT_LIKELIHOOD_FLOOR: f64 = f64::MIN_POSITIVE * 4_503_599_627_370_496.;

/// `k ln b` for `b^k`, with `0^0 = 1` as `powf` has it.
fn ln_power(ln_base: f64, k: f64) -> f64 {
    if k == 0. { 0. } else { k * ln_base }
}
/// `ln(e^a + e^b)`, where either may be minus infinity.
fn ln_sum(a: f64, b: f64) -> f64 {
    let (high, low) = if a >= b { (a, b) } else { (b, a) };
    if low == f64::NEG_INFINITY {
        high
    } else {
        high + (low - high).exp().ln_1p()
    }
}
/// The alive probability of [`probability_active_next_opportunity_no_heterogeneity`] from logarithms; `None`
/// when the history has probability zero. Derived here. With `s = (1-p)(1-q)` and `k = n - tx`, every path
/// carries `p^x (1-p)^(tx-x) (1-q)^tx`; without it the path that stays alive through `n` is `s^k`, it is
/// `s^k (1-q)` through `n + 1`, and the paths that drop out at `tx + j + 1`, `j < k`, sum to the geometric
/// series `q (1 - s^k) / (1 - s)`. The shared factor is zero exactly when `p = 0` and `x > 0`, `p = 1` and
/// `tx > x`, or `q = 1` and `tx > 0`; the rest is zero exactly when `k > 0`, `p = 1` and `q = 0`.
fn alive_from_logs(h: History, p: f64, q: f64) -> Option<f64> {
    if (p == 0. && h.repeat_purchases > 0)
        || (p == 1. && h.last_repeat_opportunity > h.repeat_purchases)
        || (q == 1. && h.last_repeat_opportunity > 0)
    {
        return None;
    }
    let k = f64::from(h.opportunities - h.last_repeat_opportunity);
    let ln_stay = (-q).ln_1p();
    let ln_s = (-p).ln_1p() + ln_stay;
    let ln_silent = ln_power(ln_s, k);
    // With q > 0 and k > 0, ln s < 0, so both differences from one below are positive.
    let ln_dropped = if q == 0. || k == 0. {
        f64::NEG_INFINITY
    } else {
        q.ln() + (-ln_silent.exp_m1()).ln() - (-ln_s.exp_m1()).ln()
    };
    let rest = ln_sum(ln_silent, ln_dropped);
    (rest > f64::NEG_INFINITY).then(|| (ln_silent + ln_stay - rest).exp())
}

/// Run the checks that [`fit`] runs before its search: at least one history, every history valid by
/// [`History::validate`], and a positive largest weight. Each refusal is
/// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput).
///
/// [`fit`] and [`fit_with_options`] enforce a runtime historical recurrence step budget across every
/// phase of fitting (Nelder–Mead search, limit models, Newton searches, winner re-evaluation,
/// refinement, kept-limit check, and derivative screen; default `4,000,000,000` steps via
/// [`FitOptions::default`]), refusing with [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit)
/// whenever a step or evaluation would exceed that budget.
pub fn validate_histories(histories: &[History]) -> Result<(), crate::Error> {
    if histories.is_empty() {
        return Err(invalid("BG/BB needs at least one history."));
    }
    for &h in histories {
        h.validate()?;
    }
    if histories.iter().map(|h| h.weight).fold(0., f64::max) <= 0. {
        return Err(invalid("BG/BB needs positive finite total history weight."));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct TxBlock8 {
    dj: [dd::Dd; 8],
    d1: [dd::Dd; 4],
    d23: dd::Dd,
    d67: dd::Dd,
    d47: dd::Dd,
    d07: dd::Dd,
}

#[derive(Clone, Copy)]
struct TxStep {
    dj: dd::Dd,
    den_prod: dd::Dd,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_ln_sum_t_cached(
    b_tx_x: dd::Dd,
    ab_tx: dd::Dd,
    d_tx: dd::Dd,
    gd_tx1: dd::Dd,
    d0_ratio: dd::Dd,
    m: u32,
    tx_blocks: &mut Vec<TxBlock8>,
    tx_tail: &mut Vec<TxStep>,
) -> dd::Dd {
    if m <= 1 {
        return dd::ZERO;
    }
    let mut sum_t = dd::ONE;
    let mut t = dd::mul(dd::div_norm(b_tx_x, ab_tx), d0_ratio);
    sum_t = dd::add(sum_t, t);
    let fast_m = b_tx_x.hi <= 1e95
        && ab_tx.hi <= 1e95
        && d_tx.hi <= 1e95
        && gd_tx1.hi <= 1e95
        && f64::from(m) <= 1e95;
    const TAIL_TOL: f64 = 1e-26;
    if m > 2 && f64::from(m - 2) * t.hi > TAIL_TOL * sum_t.hi {
        if fast_m {
            let mut j = 1u32;
            let end = m - 1;
            let use_blocks = ab_tx.hi <= 1e10 && gd_tx1.hi <= 1e10 && end <= 100_000_000;
            let tail_start = if use_blocks {
                1 + 8 * ((end - 1) / 8)
            } else {
                1
            };
            if use_blocks {
                #[inline(always)]
                fn pair_cached(
                    b_tx_x: dd::Dd,
                    jf: f64,
                    dj0: dd::Dd,
                    dj1: dd::Dd,
                    d1: dd::Dd,
                ) -> (dd::Dd, dd::Dd) {
                    let n0 = dd::mul_norm(dd::add_f64(b_tx_x, jf), dj0);
                    let n1 = dd::mul_norm(dd::add_f64(b_tx_x, jf + 1.0), dj1);
                    (dd::mul_norm(n0, n1), dd::mul_norm(n0, dd::add(d1, n1)))
                }
                let mut blk_idx = 0usize;
                while j + 8 <= end {
                    let jf = f64::from(j);
                    if blk_idx == tx_blocks.len() {
                        let mut dj = [dd::ZERO; 8];
                        let mut d1 = [dd::ZERO; 4];
                        let mut d_pair = [dd::ZERO; 4];
                        for k in 0..4 {
                            let j0 = jf + (2 * k) as f64;
                            let j1 = j0 + 1.0;
                            dj[2 * k] = dd::add_f64(d_tx, j0);
                            dj[2 * k + 1] = dd::add_f64(d_tx, j1);
                            let d0_k =
                                dd::mul_norm(dd::add_f64(ab_tx, j0), dd::add_f64(gd_tx1, j0));
                            let d1_k =
                                dd::mul_norm(dd::add_f64(ab_tx, j1), dd::add_f64(gd_tx1, j1));
                            d1[k] = d1_k;
                            d_pair[k] = dd::mul_norm(d0_k, d1_k);
                        }
                        let d03 = dd::mul_norm(d_pair[0], d_pair[1]);
                        let d47 = dd::mul_norm(d_pair[2], d_pair[3]);
                        let d07 = dd::mul_norm(d03, d47);
                        tx_blocks.push(TxBlock8 {
                            dj,
                            d1,
                            d23: d_pair[1],
                            d67: d_pair[3],
                            d47,
                            d07,
                        });
                    }
                    let blk = tx_blocks[blk_idx];
                    let (n01, s01) = pair_cached(b_tx_x, jf, blk.dj[0], blk.dj[1], blk.d1[0]);
                    let (n23, s23) = pair_cached(b_tx_x, jf + 2.0, blk.dj[2], blk.dj[3], blk.d1[1]);
                    let n03 = dd::mul_norm(n01, n23);
                    let s03 = dd::add(dd::mul_norm(s01, blk.d23), dd::mul_norm(n01, s23));

                    let (n45, s45) = pair_cached(b_tx_x, jf + 4.0, blk.dj[4], blk.dj[5], blk.d1[2]);
                    let (n67, s67) = pair_cached(b_tx_x, jf + 6.0, blk.dj[6], blk.dj[7], blk.d1[3]);
                    let n47 = dd::mul_norm(n45, n67);
                    let s47 = dd::add(dd::mul_norm(s45, blk.d67), dd::mul_norm(n45, s67));

                    let n07 = dd::mul_norm(n03, n47);
                    let s07 = dd::add(dd::mul_norm(s03, blk.d47), dd::mul_norm(n03, s47));
                    let q = dd::div_fast(t, blk.d07);
                    sum_t = dd::add(sum_t, dd::mul_norm(q, s07));
                    t = dd::mul_norm(q, n07);
                    j += 8;
                    blk_idx += 1;
                    if j >= end || f64::from((m - 1) - j) * t.hi <= TAIL_TOL * sum_t.hi {
                        j = end;
                        break;
                    }
                }
            }
            while j < end {
                let jf = f64::from(j);
                let idx = (j - tail_start) as usize;
                if idx == tx_tail.len() {
                    let dj = dd::add_f64(d_tx, jf);
                    let den_prod = dd::mul_norm(dd::add_f64(ab_tx, jf), dd::add_f64(gd_tx1, jf));
                    tx_tail.push(TxStep { dj, den_prod });
                }
                let st = tx_tail[idx];
                let num1 = dd::add_f64(b_tx_x, jf);
                let step = dd::div_fast(dd::mul_norm(num1, st.dj), st.den_prod);
                t = dd::mul_norm(t, step);
                sum_t = dd::add(sum_t, t);
                if f64::from((m - 2) - j) * t.hi <= TAIL_TOL * sum_t.hi {
                    break;
                }
                j += 1;
            }
        } else {
            for j in 1..(m - 1) {
                let jf = f64::from(j);
                let num1 = dd::add_f64(b_tx_x, jf);
                let den1 = dd::add_f64(ab_tx, jf);
                let num2 = dd::add_f64(d_tx, jf);
                let den2 = dd::add_f64(gd_tx1, jf);
                t = dd::mul(
                    t,
                    dd::mul(dd::div_norm(num1, den1), dd::div_norm(num2, den2)),
                );
                sum_t = dd::add(sum_t, t);
                if f64::from((m - 2) - j) * t.hi <= TAIL_TOL * sum_t.hi {
                    break;
                }
            }
        }
    }
    dd::ln(sum_t)
}

/// Reusable buffers for [`Pooled::mean_cost`].
struct PooledScratch {
    lg_a: Vec<dd::Dd>,
    lg_b: Vec<dd::Dd>,
    lg_ab: Vec<dd::Dd>,
    g_ratio: Vec<dd::Dd>,
    ln_g_frac_tbl: Vec<dd::Dd>,
    run: RunTerms,
}

/// What neighbouring histories of one evaluation share. Each part is kept with the counts it belongs to, so a value
/// does not depend on which histories came before it.
struct RunTerms {
    /// The last `n` with `n == tx`, with its term.
    n_eq: Option<(u32, dd::Dd)>,
    /// The `(n, tx)` of the terms below.
    ntx: Option<(u32, u32)>,
    lg_ab_tx: dd::Dd,
    lg_ab_diff: dd::Dd,
    p_g2: dd::Dd,
    ln_g_frac: dd::Dd,
    pg1_plus_pg2: dd::Dd,
    pg1_plus_lng: dd::Dd,
    ab_tx: dd::Dd,
    d_tx: dd::Dd,
    gd_tx1: dd::Dd,
    d0_ratio: dd::Dd,
    tx_blocks: Vec<TxBlock8>,
    tx_tail: Vec<TxStep>,
    /// The term of each repeat count `x`, valid where `p_a_gen` holds `p_a_gen_cur`.
    p_a_val: Vec<dd::Dd>,
    p_a_gen: Vec<u32>,
    p_a_gen_cur: u32,
}
impl RunTerms {
    fn new(max_x: u32) -> Self {
        let p_a_cap = (max_x as usize).min(4096) + 1;
        Self {
            n_eq: None,
            ntx: None,
            lg_ab_tx: dd::ZERO,
            lg_ab_diff: dd::ZERO,
            p_g2: dd::ZERO,
            ln_g_frac: dd::ZERO,
            pg1_plus_pg2: dd::ZERO,
            pg1_plus_lng: dd::ZERO,
            ab_tx: dd::ZERO,
            d_tx: dd::ZERO,
            gd_tx1: dd::ZERO,
            d0_ratio: dd::ZERO,
            tx_blocks: Vec::new(),
            tx_tail: Vec::new(),
            p_a_val: vec![dd::ZERO; p_a_cap],
            p_a_gen: vec![0; p_a_cap],
            p_a_gen_cur: 1,
        }
    }
    /// Forgets the terms of the evaluation before.
    fn clear(&mut self) {
        self.n_eq = None;
        self.ntx = None;
        if self.p_a_gen_cur == u32::MAX {
            self.p_a_gen.fill(0);
            self.p_a_gen_cur = 1;
        } else {
            self.p_a_gen_cur += 1;
        }
    }
}

/// The pooled relative weights of distinct histories that the fit sums over, their total and the largest
/// weight, for histories that passed [`validate_histories`].
struct Pooled {
    grouped: BTreeMap<(u32, u32, u32), f64>,
    counted: Vec<(u32, u32, u32, f64)>,
    total: f64,
    largest: f64,
    max_n: u32,
    max_tx: u32,
    max_x: u32,
    /// A rough mean time of one history in nanoseconds. It only decides how many threads a sum starts.
    row_cost: u64,
}
impl Pooled {
    fn new(histories: &[History]) -> Self {
        // Every weight is finite and nonnegative after the checks. Each is
        // divided by the largest before any sum, so every pooled relative weight
        // lies in [0, n] and their total in [1, n]: no weighted sum below can
        // overflow because of the weights' scale.
        let largest = histories.iter().map(|h| h.weight).fold(0., f64::max);
        // A history of weight zero is left out, as if it were not given: it adds no term and no distinct history.
        // The ratios of identical histories are added in increasing order, so that the pooled ratio, and with it
        // the fit, does not depend on the order of the rows.
        let mut ratios: BTreeMap<(u32, u32, u32), Vec<f64>> = BTreeMap::new();
        for h in histories.iter().filter(|h| h.weight > 0.) {
            ratios
                .entry((
                    h.opportunities,
                    h.last_repeat_opportunity,
                    h.repeat_purchases,
                ))
                .or_default()
                .push(h.weight / largest);
        }
        let grouped: BTreeMap<(u32, u32, u32), f64> = ratios
            .into_iter()
            .map(|(key, mut v)| {
                v.sort_unstable_by(f64::total_cmp);
                (key, v.into_iter().sum())
            })
            .collect();
        let total: f64 = grouped.values().sum();
        let mut max_n = 0u32;
        let mut max_tx = 0u32;
        let mut max_x = 0u32;
        let counted: Vec<(u32, u32, u32, f64)> = grouped
            .iter()
            .filter(|(_, w)| **w > 0.)
            .map(|(&(n, tx, x), &w)| {
                max_n = max_n.max(n);
                max_tx = max_tx.max(tx);
                max_x = max_x.max(x);
                (n, tx, x, w)
            })
            .collect();
        let steps: u64 = counted.iter().map(|&(n, tx, _, _)| u64::from(n - tx)).sum();
        let row_cost = ROW_COST + STEP_COST * steps / counted.len().max(1) as u64;
        Self {
            row_cost,
            grouped,
            counted,
            total,
            largest,
            max_n,
            max_tx,
            max_x,
        }
    }
    /// The scratch buffers of [`Pooled::mean_cost`] for these histories. Each thread has its own.
    fn scratch(&self) -> PooledScratch {
        PooledScratch {
            lg_a: Vec::new(),
            lg_b: Vec::new(),
            lg_ab: Vec::new(),
            g_ratio: Vec::new(),
            ln_g_frac_tbl: Vec::new(),
            run: RunTerms::new(self.max_x),
        }
    }
    fn mean_cost(&self, scratch: &mut PooledScratch, p: Parameters) -> f64 {
        let p_min = p.alpha.min(p.beta).min(p.gamma).min(p.delta);
        let p_max = p.alpha.max(p.beta).max(p.gamma).max(p.delta);
        let in_box = (1e-2..=1e3).contains(&p_min) && p_max <= 1e3;
        let a = dd::Dd::from_f64(p.alpha);
        let b = dd::Dd::from_f64(p.beta);
        let g = dd::Dd::from_f64(p.gamma);
        let d = dd::Dd::from_f64(p.delta);
        scratch.run.clear();
        if self.counted.len() >= 128 && self.max_n > 16 && self.max_n <= 4096 && in_box {
            let ab = dd::add(a, b);
            let gd1 = dd::add_f64(dd::add(g, d), 1.0);
            let max_n = self.max_n as usize;
            let max_tx = self.max_tx as usize;
            let max_x = self.max_x as usize;

            scratch.lg_a.clear();
            scratch.lg_a.reserve(max_x + 1);
            scratch.lg_a.push(dd::ZERO);
            let mut acc = dd::ZERO;
            for k in 0..max_x {
                acc = dd::add(acc, dd::ln(dd::add_f64(a, k as f64)));
                scratch.lg_a.push(acc);
            }

            scratch.lg_b.clear();
            scratch.lg_b.reserve(max_n + 1);
            scratch.lg_b.push(dd::ZERO);
            acc = dd::ZERO;
            for k in 0..max_n {
                acc = dd::add(acc, dd::ln(dd::add_f64(b, k as f64)));
                scratch.lg_b.push(acc);
            }

            scratch.lg_ab.clear();
            scratch.lg_ab.reserve(max_n + 1);
            scratch.lg_ab.push(dd::ZERO);
            acc = dd::ZERO;
            for k in 0..max_n {
                acc = dd::add(acc, dd::ln(dd::add_f64(ab, k as f64)));
                scratch.lg_ab.push(acc);
            }

            scratch.g_ratio.clear();
            scratch.g_ratio.reserve(max_n + 1);
            scratch.g_ratio.push(dd::ZERO);
            acc = dd::ZERO;
            for k in 0..max_n {
                let dt = dd::add_f64(d, k as f64);
                acc = dd::sub(acc, dd::ln_1p_ratio(g, dt));
                scratch.g_ratio.push(acc);
            }

            scratch.ln_g_frac_tbl.clear();
            scratch.ln_g_frac_tbl.reserve(max_tx + 1);
            for k in 0..=max_tx {
                let dt = dd::add_f64(d, k as f64);
                scratch.ln_g_frac_tbl.push(dd::neg(dd::ln_1p_ratio(dt, g)));
            }

            let lg_a = &scratch.lg_a;
            let lg_b = &scratch.lg_b;
            let lg_ab = &scratch.lg_ab;
            let g_ratio = &scratch.g_ratio;
            let ln_g_frac_tbl = &scratch.ln_g_frac_tbl;

            // `self.counted` is sorted in `(n, tx, x)` order, so per-`(n, tx)` quantities
            // and 8-term recurrence denominator blocks stay valid across contiguous runs.
            return self.mean_of(&mut scratch.run, |run, (n, tx, x, w)| {
                if x == 0 || n <= 16 {
                    likelihood(
                        p,
                        History {
                            opportunities: n,
                            last_repeat_opportunity: tx,
                            repeat_purchases: x,
                            weight: w,
                        },
                    )
                } else if n == tx {
                    dd::add(
                        dd::add(
                            dd::sub(lg_a[x as usize], lg_ab[n as usize]),
                            lg_b[(n - x) as usize],
                        ),
                        g_ratio[n as usize],
                    )
                    .hi
                } else {
                    let m = n - tx;
                    if run.ntx != Some((n, tx)) {
                        run.ntx = Some((n, tx));
                        run.lg_ab_tx = lg_ab[tx as usize];
                        run.lg_ab_diff = dd::sub(lg_ab[n as usize], run.lg_ab_tx);
                        let p_g1 = g_ratio[tx as usize];
                        run.p_g2 = dd::sub(g_ratio[n as usize], p_g1);
                        run.ln_g_frac = ln_g_frac_tbl[tx as usize];
                        run.pg1_plus_pg2 = dd::add(p_g1, run.p_g2);
                        run.pg1_plus_lng = dd::add(p_g1, run.ln_g_frac);
                        run.ab_tx = dd::add_f64(ab, f64::from(tx));
                        run.d_tx = dd::add_f64(d, f64::from(tx));
                        run.gd_tx1 = dd::add_f64(gd1, f64::from(tx));
                        run.d0_ratio = dd::div_norm(run.d_tx, run.gd_tx1);
                        run.tx_blocks.clear();
                        run.tx_tail.clear();
                    }
                    let lg_b_tx_x = lg_b[(tx - x) as usize];
                    let p_a_b1 = dd::add(dd::sub(lg_a[x as usize], run.lg_ab_tx), lg_b_tx_x);
                    let p_b2 = dd::sub(dd::sub(lg_b[(n - x) as usize], lg_b_tx_x), run.lg_ab_diff);
                    let log_stay = dd::add(dd::add(p_a_b1, p_b2), run.pg1_plus_pg2);
                    let log_t0 = dd::add(p_a_b1, run.pg1_plus_lng);
                    let d0 = dd::sub(dd::sub(run.ln_g_frac, p_b2), run.p_g2);
                    let b_tx_x = dd::add_f64(b, f64::from(tx - x));
                    let ln_sum_t = eval_ln_sum_t_cached(
                        b_tx_x,
                        run.ab_tx,
                        run.d_tx,
                        run.gd_tx1,
                        run.d0_ratio,
                        m,
                        &mut run.tx_blocks,
                        &mut run.tx_tail,
                    );
                    finish_likelihood::<false>(p, n, x, log_stay, log_t0, d0, ln_sum_t)
                        .ll
                        .hi
                }
            });
        }
        // General path: hoist per-`x`, per-`n`, and per-`(n, tx)` double-double terms and
        // recurrence denominators across contiguous `(n, tx, x)` runs bit-identically.
        self.mean_of(&mut scratch.run, |run, (n, tx, x, w)| {
            if x == 0 || (n <= 16 && in_box) {
                likelihood(
                    p,
                    History {
                        opportunities: n,
                        last_repeat_opportunity: tx,
                        repeat_purchases: x,
                        weight: w,
                    },
                )
            } else if n == tx {
                let p_g_n = match run.n_eq {
                    Some((prev_n, val)) if prev_n == n => val,
                    _ => {
                        let val = dd::l1_beta_ratio(d, g, n);
                        run.n_eq = Some((n, val));
                        val
                    }
                };
                dd::add(dd::log_beta_ratio(a, b, x, n - x), p_g_n).hi
            } else {
                let m = n - tx;
                if run.ntx != Some((n, tx)) {
                    run.ntx = Some((n, tx));
                    run.ab_tx = dd::add(a, dd::add_f64(b, f64::from(tx)));
                    run.d_tx = dd::add_f64(d, f64::from(tx));
                    run.gd_tx1 = dd::add_f64(dd::add(g, run.d_tx), 1.0);
                    let p_g1 = dd::l1_beta_ratio(d, g, tx);
                    run.p_g2 = dd::l1_beta_ratio(run.d_tx, g, m);
                    run.ln_g_frac = dd::neg(dd::ln_1p_ratio(run.d_tx, g));
                    run.pg1_plus_pg2 = dd::add(p_g1, run.p_g2);
                    run.pg1_plus_lng = dd::add(p_g1, run.ln_g_frac);
                    run.d0_ratio = dd::div_norm(run.d_tx, run.gd_tx1);
                    run.tx_blocks.clear();
                    run.tx_tail.clear();
                }
                let xu = x as usize;
                let p_a = if xu < run.p_a_val.len() {
                    if run.p_a_gen[xu] != run.p_a_gen_cur {
                        run.p_a_val[xu] = dd::l1_beta_ratio(a, b, x);
                        run.p_a_gen[xu] = run.p_a_gen_cur;
                    }
                    run.p_a_val[xu]
                } else {
                    dd::l1_beta_ratio(a, b, x)
                };
                let a_x = dd::add_f64(a, f64::from(x));
                let b_tx_x = dd::add_f64(b, f64::from(tx - x));
                let p_b1 = dd::l1_beta_ratio(b, a_x, tx - x);
                let p_b2 = dd::l1_beta_ratio(b_tx_x, a_x, m);
                let log_stay = dd::add(dd::add(p_a, dd::add(p_b1, p_b2)), run.pg1_plus_pg2);
                let log_t0 = dd::add(dd::add(p_a, p_b1), run.pg1_plus_lng);
                let d0 = dd::sub(dd::sub(run.ln_g_frac, p_b2), run.p_g2);
                let ln_sum_t = eval_ln_sum_t_cached(
                    b_tx_x,
                    run.ab_tx,
                    run.d_tx,
                    run.gd_tx1,
                    run.d0_ratio,
                    m,
                    &mut run.tx_blocks,
                    &mut run.tx_tail,
                );
                finish_likelihood::<false>(p, n, x, log_stay, log_t0, d0, ln_sum_t)
                    .ll
                    .hi
            }
        })
    }
    /// The mean cost over the histories with the log likelihoods `value`, which can keep terms in the [`RunTerms`].
    #[inline]
    fn mean_of(
        &self,
        run: &mut RunTerms,
        value: impl Fn(&mut RunTerms, (u32, u32, u32, f64)) -> f64 + Sync,
    ) -> f64 {
        let mut sum = 0.0;
        parallel::fold_with(
            self.counted.len(),
            self.row_cost,
            run,
            || RunTerms::new(self.max_x),
            |run, i| value(run, self.counted[i]),
            |i, ll| sum += self.counted[i].3 * ll,
        );
        -sum / self.total
    }
    /// Back on the caller's scale: the weighted mean times the total of the
    /// relative weights times the largest weight.
    fn total_log_likelihood(&self, mean_cost: f64) -> Result<f64, crate::Error> {
        let value = -(mean_cost * self.total) * self.largest;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(likelihood_failed())
        }
    }
}

/// The refusal of a fit whose total log likelihood is not finite.
fn likelihood_failed() -> crate::Error {
    crate::Error::likelihood(
        "The model likelihood could not be calculated. Check for weights or values too large to calculate with.",
    )
}

/// The total frequency-weighted log likelihood of `histories` at `p`, summed as [`fit`] sums it, over the
/// distinct histories with their pooled weights. At [`Fit::parameters`] it matches
/// [`Fit::search_log_likelihood`] up to rounding, and [`Fit::log_likelihood`] when
/// [`Fit::limit_model`] is `None`. It runs [`validate_histories`] first, enforces the 1,000,000-step
/// historical recurrence work budget on the sum of `opportunities - last_repeat_opportunity` over distinct
/// histories whose pooled relative weight is nonzero (refusing with
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) before evaluating any recurrence), and returns
/// [`ErrorKind::LikelihoodNotComputable`](crate::ErrorKind::LikelihoodNotComputable) when the total is not
/// finite.
pub fn total_log_likelihood(p: Parameters, histories: &[History]) -> Result<f64, crate::Error> {
    p.validate()?;
    validate_histories(histories)?;
    let pooled = Pooled::new(histories);
    let work = pooled.counted.iter().fold(0u64, |work, &(n, tx, _, _)| {
        work.saturating_add(u64::from(n - tx))
    });
    check_work(
        work,
        MAX_HISTORICAL_WORK,
        "BG/BB total log likelihood exceeds the 1000000-step work budget.",
    )?;
    pooled.total_log_likelihood(pooled.mean_cost(&mut pooled.scratch(), p))
}

/// The identification rule of "The status of a fit" in the module documentation: whether some counted history has
/// `n >= 3` and some counted history has `x >= 1`. Without `n >= 3`, every history's likelihood depends on at most
/// three combinations of the four parameters (one when `n = 1`), leaving a curve of equal likelihoods with different
/// forecasts. Without `x >= 1`, both `p = 0` (any dropout law) and `q = 1` (any purchase law) achieve log likelihood
/// zero while leaving `P(alive)` completely free.
fn identified(counted: &[(u32, u32, u32, f64)]) -> bool {
    counted.iter().any(|&(n, _, _, _)| n >= 3) && counted.iter().any(|&(_, _, x, _)| x >= 1)
}

/// The status of a fit from the identification rule, the limit of the kept limit model if one is kept, whether the
/// kept search met its stopping rule, the Newton screen at its point and the wall test there.
fn decide_status(
    identified: bool,
    limit: Option<ModelLimit>,
    stopped: bool,
    newton: screen::Screen,
    wall: bool,
) -> FitStatus {
    use screen::Screen;
    if !identified {
        FitStatus::NotIdentified
    } else if let Some(limit) = limit {
        FitStatus::AtModelLimit(limit)
    } else if stopped && newton == Screen::Pass {
        FitStatus::InteriorMaximum
    } else if wall {
        FitStatus::BoxLimited
    } else if !stopped {
        FitStatus::Stalled(StallReason::SolverExhausted)
    } else if matches!(newton, Screen::NotFinite | Screen::Unreliable) {
        FitStatus::Stalled(StallReason::UnstableScore)
    } else {
        FitStatus::Stalled(StallReason::Nonstationary)
    }
}

/// Fit with bounded multistart likelihood optimization, limit-model screening and exact-derivative status checks,
/// using the default work budget ([`FitOptions::default`]: `4,000,000,000` historical recurrence steps).
/// Read [`Fit::status`] before using the parameters; use [`Fit::predict`] and
/// [`Fit::discounted_expected_purchases`].
///
/// The search uses each weight divided by the largest, as the module documentation describes.
/// The number of evaluations depends on the data. See the [module documentation](self)
/// for measured step counts on two daily bases. To raise the ceiling, call
/// [`fit_with_options`] with a larger budget.
/// Histories of weight zero or with
/// an underflowing pooled relative weight remain excluded from the fit and its work count.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for empty or invalid
/// histories or a non-positive total weight;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) when historical recurrence steps across
/// any phase would exceed `4,000,000,000`; and
/// [`ErrorKind::LikelihoodNotComputable`](crate::ErrorKind::LikelihoodNotComputable) when the
/// search finds no finite objective or the weighted total log likelihood is not finite.
pub fn fit(histories: &[History]) -> Result<Fit, crate::Error> {
    fit_with_options(histories, FitOptions::default())
}

/// Fit with bounded multistart likelihood optimization, limit-model screening and exact-derivative status checks,
/// enforcing `options.max_work_steps` historical recurrence steps across every phase of the fit.
///
/// Read [`Fit::status`] before using the parameters; use [`Fit::predict`] and
/// [`Fit::discounted_expected_purchases`]. Historical recurrence steps (`n - tx` over visited
/// distinct counted histories with nonzero pooled relative weight) are counted across the
/// Nelder–Mead search, limit-model searches, multi-start trust-region Newton search, winner
/// re-evaluation, limit refinement, kept-limit check, and derivative screen.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for empty or invalid
/// histories or a non-positive total weight;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) when the next evaluation or history step
/// would exceed `options.max_work_steps` (pool observation periods or pass a larger
/// [`FitOptions::max_work_steps`], such as `FitOptions::new(16_000_000_000)`); and
/// [`ErrorKind::LikelihoodNotComputable`](crate::ErrorKind::LikelihoodNotComputable) when the
/// search finds no finite objective or the weighted total log likelihood is not finite.
pub fn fit_with_options(histories: &[History], options: FitOptions) -> Result<Fit, crate::Error> {
    validate_histories(histories)?;
    let pooled = Pooled::new(histories);
    // The first start was chosen near the BG/BB estimates of Fader, Hardie and Shang (2010), Marketing Science
    // 29(6), 1086-1108, Table 4, p. 1093 (1.204, 0.750, 0.657, 2.783).
    let starts = [
        [1.2, 0.8, 0.7, 2.8],
        [1., 1., 1., 3.],
        [2., 2., 0.5, 2.],
        [0.5, 2., 2., 5.],
    ]
    .map(|p| p.map(f64::ln));
    let recurrence_per_evaluation = pooled
        .counted
        .iter()
        .try_fold(0u64, |work, &(n, tx, _, _)| {
            work.checked_add(u64::from(n - tx))
        })
        .ok_or_else(fit_work_limit_error)?;
    // The searches share the budget. Their steps together exceed it exactly when they would one search after the
    // other, so the refusal does not depend on the threads.
    let budget = std::sync::Mutex::new(WorkBudget::new(options.max_work_steps));
    let charge = || {
        let mut budget = budget.lock().unwrap_or_else(|e| e.into_inner());
        budget.charge_steps(recurrence_per_evaluation)?;
        budget.record_evaluation();
        Ok(())
    };
    let mut solution = parallel::try_minimize(
        &starts,
        SEARCH_BOX,
        STEP_COST.saturating_mul(200 * (recurrence_per_evaluation + pooled.counted.len() as u64)),
        || pooled.scratch(),
        |scratch, z| {
            charge()?;
            Ok(pooled.mean_cost(scratch, Parameters::from_log(z)))
        },
    )?
    .solution;
    let mut budget = budget.into_inner().unwrap_or_else(|e| e.into_inner());
    let mut search_log_likelihood = pooled.total_log_likelihood(solution.cost)?;
    let mut stopped = solution.converged;
    let is_identified = identified(&pooled.counted);
    let (kept_limit, screen_outcome, wall) = if is_identified {
        let mut kernel = limits::Kernel::with_budget(&pooled.counted, pooled.total, budget);
        let mut fitted = limits::fit_limits(&mut kernel, &pooled.counted, solution.x)?;
        // Primary multi-start trust-region Newton search: replaces the Nelder-Mead end only when it
        // improves the weighted mean log likelihood by more than `KEEP_MARGIN * (1 + |f0|)` and
        // strictly lowers the verified pooled mean cost (guaranteeing `ll_new >= ll_old`).
        let f0 = kernel.mean(limits::Family::FULL, solution.x)?;
        if let Some(best) = limits::primary_search(&mut kernel, solution.x, &fitted)?
            && (!f0.is_finite() || best.value > f0 + KEEP_MARGIN * (1. + f0.abs()))
        {
            kernel
                .budget_mut()
                .charge_steps(recurrence_per_evaluation)?;
            kernel.budget_mut().record_evaluation();
            let eval_cost = pooled.mean_cost(&mut pooled.scratch(), Parameters::from_log(best.x));
            let candidate_cost = if eval_cost.is_finite() {
                eval_cost
            } else {
                -best.value
            };
            if !solution.cost.is_finite() || candidate_cost < solution.cost {
                solution.x = best.x;
                solution.cost = candidate_cost;
                stopped = best.settled;
                search_log_likelihood = pooled.total_log_likelihood(solution.cost)?;
                limits::refine_limits(&mut fitted, &mut kernel, solution.x)?;
            }
        }
        let kept = limits::kept_limit(&fitted, &mut kernel, solution.x)?;
        let (screen_outcome, wall) = if kept.is_none() {
            let d = screen::derivatives(&mut kernel, solution.x)?;
            let tau = KEEP_MARGIN * (1. + solution.cost.abs());
            (
                screen::newton(solution.x, &d, &[0, 1, 2, 3], tau),
                screen::on_a_wall(solution.x, &d, tau),
            )
        } else {
            (screen::Screen::Pass, false)
        };
        budget = kernel.into_budget();
        (kept, screen_outcome, wall)
    } else {
        (None, screen::Screen::Pass, false)
    };
    let status = decide_status(
        is_identified,
        kept_limit.map(|l| l.family.limit()),
        stopped,
        screen_outcome,
        wall,
    );
    let log_likelihood = match kept_limit {
        Some(l) => {
            let ll = (l.mean_ll * pooled.total) * pooled.largest;
            if !ll.is_finite() {
                return Err(likelihood_failed());
            }
            ll
        }
        None => search_log_likelihood,
    };
    let bounds = crate::Bound::of(solution.x, SEARCH_BOX, WALL_MARGIN, true);
    Ok(Fit {
        parameters: Parameters::from_log(solution.x),
        log_likelihood,
        status,
        limit_model: kept_limit.map(|l| l.family.to_public(l.coords)),
        search_log_likelihood,
        diagnostics: Diagnostics {
            bounds,
            evaluations: budget.evaluations(),
            work_steps: budget.used(),
        },
        distinct_histories: pooled.grouped.len(),
    })
}

/// The refusal of checked forecasts when the fit is [`FitStatus::NotIdentified`].
const NOT_IDENTIFIED: &str = "The BG/BB fit is not identified: the counted histories either have no purchases or \
     at most two observed opportunities, so the four parameters are not identified; no forecast is available.";

/// The refusal of checked forecasts when [`Fit::status`] names a model limit without a matching [`Fit::limit_model`].
const NO_LIMIT_MODEL: &str = "The BG/BB fit names a model limit but does not hold a limit model of that limit; no \
     forecast is available.";

/// The refusal of checked forecasts for an unqualified status or nonfinite likelihood, unchanged since version 0.2.2.
const FAILED: &str = "The model fit failed or reached a parameter bound; no forecast is available.";

/// The binary64 number nearest `e^11`. It lies below `e^11`, so `shape > E11_BELOW` is `shape >= e^11` exactly:
/// the shape lies in the last unit of the log search box.
const E11_BELOW: f64 = 59_874.141_715_197_82;

/// Where the checked forecasts of a [`Fit`] come from.
enum Source {
    Interior(Parameters),
    Limit(LimitModel, ModelLimit),
}

impl Fit {
    /// Parameters where the kept search stopped. See the module notes for the tests
    /// used to choose between Nelder–Mead and Newton. They are estimates under
    /// [`FitStatus::InteriorMaximum`] only; under [`FitStatus::AtModelLimit`] the estimates are those of
    /// [`Fit::limit_model`].
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }
    /// Total frequency-weighted log likelihood of what the fit keeps, over the weights as given: that of
    /// [`Fit::limit_model`] when the fit keeps one, and otherwise that of [`Fit::parameters`], equal to
    /// [`Fit::search_log_likelihood`].
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }
    /// Total frequency-weighted log likelihood at [`Fit::parameters`], the point where the kept search stopped,
    /// over the weights as given. It equals [`Fit::log_likelihood`] when [`Fit::limit_model`] is `None`.
    pub fn search_log_likelihood(&self) -> f64 {
        self.search_log_likelihood
    }
    /// How the fit's search ended, and what the fit returns.
    ///
    /// A BG/BB fit reports [`FitStatus::NotIdentified`],
    /// [`FitStatus::AtModelLimit`] (with [`ModelLimit::NoDropout`],
    /// [`ModelLimit::CommonDropout`], [`ModelLimit::PolarizedDropout`],
    /// [`ModelLimit::CommonPurchaseRate`], [`ModelLimit::PolarizedPurchase`] or
    /// [`ModelLimit::CertainPurchase`]), [`FitStatus::InteriorMaximum`],
    /// [`FitStatus::BoxLimited`] or [`FitStatus::Stalled`] with
    /// [`StallReason::SolverExhausted`], [`StallReason::UnstableScore`] or
    /// [`StallReason::Nonstationary`]. "The status of a fit" in the module
    /// documentation states the four rules in their evaluation order.
    pub fn status(&self) -> FitStatus {
        self.status
    }
    /// Whether [`Fit::status`] is [`FitStatus::InteriorMaximum`].
    ///
    /// The flag is stricter than in version 0.2.2, which had neither the
    /// identification screen nor the limit models nor the Newton screen: a fit
    /// whose likelihood is higher at a limit model, or whose point fails the
    /// Newton screen, is `false` now. It is `false` under
    /// [`FitStatus::AtModelLimit`], although that status is qualified and its
    /// checked forecasts answer from [`Fit::limit_model`].
    pub fn converged(&self) -> bool {
        self.status == FitStatus::InteriorMaximum
    }
    /// Whether the checked forecast methods can answer: [`Fit::status`] is
    /// [`FitStatus::InteriorMaximum`] or [`FitStatus::AtModelLimit`] with its
    /// matching [`Fit::limit_model`], and [`Fit::log_likelihood`] is finite.
    pub fn is_qualified(&self) -> bool {
        self.source().is_ok()
    }
    /// The limit model that the fit keeps, with its own fitted parameters, under
    /// [`FitStatus::AtModelLimit`]; `None` under every other status. When it is
    /// present, [`Fit::log_likelihood`] is its total.
    pub fn limit_model(&self) -> Option<LimitModel> {
        self.limit_model
    }
    /// The bound side of each log parameter, evaluation count, and recurrence work steps.
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
    /// Number of distinct `(n, tx, x)` histories with a positive weight after pooling.
    pub fn distinct_histories(&self) -> usize {
        self.distinct_histories
    }
    /// Whether a fit's purchase shapes leave the spread of purchase probabilities undetermined: true when
    /// `alpha` or `beta` is at least `e^11`, in the last unit of the log search box, whatever the status.
    ///
    /// The fit is then consistent with no heterogeneity in the purchase probability: the beta distribution
    /// of the purchase probability has variance `alpha beta / ((alpha + beta)^2 (alpha + beta + 1))`, below
    /// `1 / (alpha + beta + 1)`, so a shape this large makes it small (derived here from the beta
    /// distribution). The data do not say how much the probabilities differ; a large shape is not evidence
    /// that every customer has the same one. A shape at `e^12` itself, the bound, can give the status
    /// [`FitStatus::BoxLimited`]. The cut at `e^11` is this crate's choice.
    pub fn purchase_heterogeneity_not_identified(&self) -> bool {
        self.parameters.alpha > E11_BELOW || self.parameters.beta > E11_BELOW
    }
    /// The same for the dropout shapes `gamma` and `delta`: true when either is at least `e^11`. The fit is
    /// then consistent with no heterogeneity in the dropout probability.
    pub fn dropout_heterogeneity_not_identified(&self) -> bool {
        self.parameters.gamma > E11_BELOW || self.parameters.delta > E11_BELOW
    }

    fn source(&self) -> Result<Source, crate::Error> {
        if self.status == FitStatus::NotIdentified {
            return Err(crate::Error::not_qualified_with(
                NOT_IDENTIFIED,
                self.status,
            ));
        }
        if !self.log_likelihood.is_finite() {
            return Err(crate::Error::not_qualified_with(FAILED, self.status));
        }
        match self.status {
            FitStatus::InteriorMaximum => Ok(Source::Interior(self.parameters)),
            FitStatus::AtModelLimit(limit) => self
                .limit_model
                .filter(|m| m.limit() == limit)
                .map(|m| Source::Limit(m, limit))
                .ok_or(crate::Error::not_qualified_with(
                    NO_LIMIT_MODEL,
                    self.status,
                )),
            _ => Err(crate::Error::not_qualified_with(FAILED, self.status)),
        }
    }

    /// Checked forecast over `horizon` future opportunities. Answers at [`FitStatus::InteriorMaximum`] from
    /// [`Fit::parameters`] with `warning: None`, and at [`FitStatus::AtModelLimit`] from [`Fit::limit_model`] with
    /// `warning: Some(limit)`. Refuses under [`FitStatus::BoxLimited`], [`FitStatus::NotIdentified`],
    /// [`FitStatus::Stalled`], or a nonfinite likelihood with
    /// [`ErrorKind::FitNotQualified`](crate::ErrorKind::FitNotQualified).
    ///
    /// Qualified fits propagate the errors of [`predict`].
    /// At a limit, a history with zero probability under the model also gives
    /// `InvalidInput`. A limit calculation outside finite range gives `OutOfRange`.
    pub fn predict(
        &self,
        history: History,
        horizon: u32,
    ) -> Result<FitForecast<Prediction>, crate::Error> {
        match self.source()? {
            Source::Interior(p) => Ok(FitForecast {
                value: predict(p, history, horizon)?,
                warning: None,
            }),
            Source::Limit(model, limit) => Ok(FitForecast {
                value: limit_forecast::predict(&model, history, horizon)?,
                warning: Some(limit),
            }),
        }
    }

    /// Checked [`discounted_expected_purchases`] at per-period `rate_per_period`. Answers at
    /// [`FitStatus::InteriorMaximum`] from [`Fit::parameters`] with `warning: None`, and at
    /// [`FitStatus::AtModelLimit`] from [`Fit::limit_model`] with `warning: Some(limit)`. Refuses under
    /// [`FitStatus::BoxLimited`], [`FitStatus::NotIdentified`], [`FitStatus::Stalled`], or a nonfinite
    /// likelihood with [`ErrorKind::FitNotQualified`](crate::ErrorKind::FitNotQualified).
    ///
    /// Qualified fits propagate the errors of [`discounted_expected_purchases`].
    /// At a limit, a history with zero probability under the model also gives
    /// `InvalidInput`. A limit calculation outside finite range gives `OutOfRange`.
    pub fn discounted_expected_purchases(
        &self,
        history: History,
        rate_per_period: f64,
    ) -> Result<FitForecast<DiscountedTransactions>, crate::Error> {
        match self.source()? {
            Source::Interior(p) => Ok(FitForecast {
                value: discounted_expected_purchases(p, history, rate_per_period)?,
                warning: None,
            }),
            Source::Limit(model, limit) => Ok(FitForecast {
                value: limit_forecast::discounted_expected_purchases(
                    &model,
                    history,
                    rate_per_period,
                )?,
                warning: Some(limit),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history(n: u32, tx: u32, x: u32) -> History {
        History {
            opportunities: n,
            last_repeat_opportunity: tx,
            repeat_purchases: x,
            weight: 1.,
        }
    }

    // Exact bits, with no logarithm or exponential in between: each shape must be the single rounded sum of beta and
    // an integer. The comments give what the forms summed from left to right return instead.
    #[test]
    fn each_beta_shape_is_beta_plus_an_exact_integer() {
        // n = tx = x = 3 and j = 0: every shape is beta itself. Summed from left to right, (beta + 3) - 3 gives 0 at
        // beta = 1e-300 and 0.10000000000000009 at beta = 0.1, in all three shapes.
        for beta in [1e-300, 0.1] {
            assert_eq!(
                beta_shapes(beta, history(3, 3, 3), 0.).map(f64::to_bits),
                [beta.to_bits(); 3],
                "{beta}"
            );
        }
        // The staying shape with n above x: 0.1 + 2. (0.1 + 5) - 3 gives 2.0999999999999996.
        assert_eq!(
            beta_shapes(0.1, history(5, 3, 3), 0.)[0].to_bits(),
            (0.1f64 + 2.).to_bits()
        );
        // tx above x and j = 2: the shapes are 0.1 + 6, 0.1 + 3 and 0.1 + 5. (0.1 + 6) - 3 gives 3.0999999999999996.
        assert_eq!(
            beta_shapes(0.1, history(9, 6, 3), 2.).map(f64::to_bits),
            [0.1f64 + 6., 0.1 + 3., 0.1 + 5.].map(f64::to_bits)
        );
        // tx - x = 8 and j = 8: 1e-12 + 16 is 16.000000000001. Adding the integers one at a time,
        // (1e-12 + 8) + 8, rounds twice and gives 16.000000000001002; ((1e-12 + 11) - 3) + 8 gives the same.
        assert_eq!(
            beta_shapes(1e-12, history(20, 11, 3), 8.)[2].to_bits(),
            (1e-12f64 + 16.).to_bits()
        );
        assert_eq!(1e-12f64 + 16., 16.000000000001);
    }

    #[test]
    fn historical_and_fit_work_limits_are_inclusive() {
        assert!(check_historical_work(history(1_000_000, 0, 0)).is_ok());
        assert!(check_historical_work(history(1_000_001, 0, 0)).is_err());

        let mut at_default = WorkBudget::new(DEFAULT_FIT_WORK_STEPS);
        assert!(
            at_default
                .start_evaluation(DEFAULT_FIT_WORK_STEPS + 1, u64::MAX)
                .is_err()
        );
        assert_eq!(at_default.evaluations(), 0);
        assert!(
            at_default
                .start_evaluation(DEFAULT_FIT_WORK_STEPS, u64::MAX)
                .is_ok()
        );
        assert!(at_default.charge_steps(DEFAULT_FIT_WORK_STEPS).is_ok());
        assert_eq!(at_default.used(), DEFAULT_FIT_WORK_STEPS);
        assert!(at_default.charge_steps(1).is_err());
        assert_eq!(at_default.used(), DEFAULT_FIT_WORK_STEPS);

        let mut zero_budget = WorkBudget::new(0);
        assert!(zero_budget.charge_steps(0).is_ok());
        assert!(zero_budget.charge_steps(1).is_err());

        // Overflow prevents wrapping back below the budget limit.
        let mut near_max = WorkBudget::new(u64::MAX);
        assert!(near_max.charge_steps(u64::MAX - 5).is_ok());
        assert!(near_max.charge_steps(6).is_err());
    }

    #[test]
    fn phase_two_subphases_are_all_charged_to_work_budget() {
        let rows = [
            History::new(8, 0, 0).with_weight(145.),
            History::new(8, 1, 1).with_weight(38.),
            History::new(8, 2, 1).with_weight(18.),
            History::new(8, 2, 2).with_weight(16.),
            History::new(8, 3, 1).with_weight(12.),
            History::new(8, 3, 2).with_weight(11.),
            History::new(8, 3, 3).with_weight(10.),
            History::new(8, 4, 1).with_weight(9.),
            History::new(8, 4, 2).with_weight(8.),
            History::new(8, 4, 4).with_weight(8.),
            History::new(8, 5, 2).with_weight(7.),
            History::new(8, 5, 4).with_weight(6.),
            History::new(8, 6, 2).with_weight(7.),
            History::new(8, 6, 5).with_weight(6.),
            History::new(8, 7, 3).with_weight(8.),
            History::new(8, 7, 6).with_weight(9.),
            History::new(8, 8, 1).with_weight(18.),
            History::new(8, 8, 2).with_weight(20.),
            History::new(8, 8, 3).with_weight(22.),
            History::new(8, 8, 5).with_weight(24.),
            History::new(8, 8, 7).with_weight(26.),
            History::new(8, 8, 8).with_weight(30.),
        ];
        let pooled = Pooled::new(&rows);
        let per_eval: u64 = pooled
            .counted
            .iter()
            .map(|&(n, tx, _, _)| u64::from(n - tx))
            .sum();
        assert_eq!(per_eval, 66);
        let starts = [
            [1.2, 0.8, 0.7, 2.8],
            [1., 1., 1., 3.],
            [2., 2., 0.5, 2.],
            [0.5, 2., 2., 5.],
        ]
        .map(|p| p.map(f64::ln));
        let mut nm_budget = WorkBudget::unlimited();
        let (solution, _) = crate::optimizer::try_minimize_counted(&starts, SEARCH_BOX, |z| {
            nm_budget.charge_steps(per_eval)?;
            nm_budget.record_evaluation();
            Ok::<f64, crate::Error>(
                pooled.mean_cost(&mut pooled.scratch(), Parameters::from_log(z)),
            )
        })
        .unwrap();
        let phase1_steps = nm_budget.used();
        let full = fit(&rows).unwrap();
        assert_eq!(full.status(), crate::FitStatus::InteriorMaximum);
        assert!(full.diagnostics().work_steps > phase1_steps);
        assert!(full.diagnostics().evaluations > nm_budget.evaluations());
        // Enough for Phase 1 alone, but Phase 2 pushes the total over budget -> WorkLimit.
        let p2_refused = fit_with_options(&rows, FitOptions::new(phase1_steps)).unwrap_err();
        assert_eq!(p2_refused.kind(), crate::ErrorKind::WorkLimit);
        // Exact budget -> Ok; one step below -> WorkLimit (catches screen::derivatives).
        let exact =
            fit_with_options(&rows, FitOptions::new(full.diagnostics().work_steps)).unwrap();
        assert_eq!(
            exact.diagnostics().work_steps,
            full.diagnostics().work_steps
        );
        let one_short = fit_with_options(&rows, FitOptions::new(full.diagnostics().work_steps - 1))
            .unwrap_err();
        assert_eq!(one_short.kind(), crate::ErrorKind::WorkLimit);

        // Verify each Phase 2 entry point individually stops when budget hits zero remaining steps.
        let mut k_fl =
            limits::Kernel::with_budget(&pooled.counted, pooled.total, WorkBudget::unlimited());
        let mut fitted = limits::fit_limits(&mut k_fl, &pooled.counted, solution.x).unwrap();
        let fl_used = k_fl.into_budget().used();
        assert!(fl_used > 0);
        let mut k_fl_short = limits::Kernel::with_budget(
            &pooled.counted,
            pooled.total,
            WorkBudget::new(fl_used - 1),
        );
        assert_eq!(
            limits::fit_limits(&mut k_fl_short, &pooled.counted, solution.x)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::WorkLimit
        );

        // Side by side, the searches together stop at the same limit.
        #[cfg(repository_tests)]
        for threads in [1, 2, 3, 8] {
            for limit in [
                0,
                7,
                per_eval,
                fl_used / 7,
                fl_used / 2,
                fl_used - 1,
                fl_used,
            ] {
                let budget = WorkBudget::new(limit);
                let mut kernel = limits::Kernel::with_budget(&pooled.counted, pooled.total, budget);
                let result = crate::parallel::with_threads(threads, || {
                    limits::fit_limits(&mut kernel, &pooled.counted, solution.x)
                });
                assert_eq!(result.is_ok(), limit == fl_used, "{threads} {limit}");
                let budget = kernel.into_budget();
                assert!(
                    budget.taken() <= limit,
                    "{threads} {limit} {}",
                    budget.taken()
                );
                assert_eq!(budget.taken(), budget.used());
            }
        }

        let mut k_ps =
            limits::Kernel::with_budget(&pooled.counted, pooled.total, WorkBudget::unlimited());
        let _ = limits::primary_search(&mut k_ps, solution.x, &fitted).unwrap();
        let ps_used = k_ps.into_budget().used();
        assert!(ps_used > 0);
        let mut k_ps_short = limits::Kernel::with_budget(
            &pooled.counted,
            pooled.total,
            WorkBudget::new(ps_used - 1),
        );
        assert_eq!(
            limits::primary_search(&mut k_ps_short, solution.x, &fitted)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::WorkLimit
        );
        let mut k_ps_zero = limits::Kernel::with_budget(
            &pooled.counted,
            pooled.total,
            WorkBudget::new(per_eval - 1),
        );
        assert_eq!(
            limits::primary_search(&mut k_ps_zero, solution.x, &fitted)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::WorkLimit
        );

        let mut k_ref =
            limits::Kernel::with_budget(&pooled.counted, pooled.total, WorkBudget::unlimited());
        let mut fitted_copy = fitted.clone();
        limits::refine_limits(&mut fitted_copy, &mut k_ref, solution.x).unwrap();
        let ref_used = k_ref.into_budget().used();
        assert!(ref_used > 0);
        let mut k_ref_short = limits::Kernel::with_budget(
            &pooled.counted,
            pooled.total,
            WorkBudget::new(ref_used - 1),
        );
        assert_eq!(
            limits::refine_limits(&mut fitted, &mut k_ref_short, solution.x)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::WorkLimit
        );

        let mut k_kept = limits::Kernel::with_budget(
            &pooled.counted,
            pooled.total,
            WorkBudget::new(per_eval - 1),
        );
        assert_eq!(
            limits::kept_limit(&fitted_copy, &mut k_kept, solution.x)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::WorkLimit
        );

        let mut k_scr = limits::Kernel::with_budget(
            &pooled.counted,
            pooled.total,
            WorkBudget::new(per_eval - 1),
        );
        assert_eq!(
            screen::derivatives(&mut k_scr, solution.x)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::WorkLimit
        );

        let mut k_row0 =
            limits::Kernel::with_budget(&pooled.counted, pooled.total, WorkBudget::new(7));
        assert_eq!(
            k_row0
                .eval(limits::Family::FULL, solution.x)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::WorkLimit
        );
        assert_eq!(k_row0.into_budget().evaluations(), 0);
    }

    #[test]
    fn total_log_likelihood_enforces_historical_work_budget() {
        let p = Parameters {
            alpha: 1.8,
            beta: 2.4,
            gamma: 1.2,
            delta: 4.1,
        };
        let huge = total_log_likelihood(p, &[History::new(u32::MAX, 0, 0)]).unwrap_err();
        assert_eq!(huge.kind(), crate::ErrorKind::WorkLimit);
        let over = total_log_likelihood(p, &[History::new(1_000_001, 0, 0)]).unwrap_err();
        assert_eq!(over.kind(), crate::ErrorKind::WorkLimit);
        let at_limit = total_log_likelihood(p, &[History::new(1_000_000, 0, 0)]).unwrap();
        assert!(at_limit.is_finite());

        // The limit applies to the sum across distinct counted histories; zero-weight rows are excluded.
        let sum_over = total_log_likelihood(
            p,
            &[History::new(600_000, 0, 0), History::new(400_001, 0, 0)],
        )
        .unwrap_err();
        assert_eq!(sum_over.kind(), crate::ErrorKind::WorkLimit);
        let sum_at = total_log_likelihood(
            p,
            &[History::new(600_000, 0, 0), History::new(400_000, 0, 0)],
        )
        .unwrap();
        assert!(sum_at.is_finite());
        let with_zero_weight = total_log_likelihood(
            p,
            &[
                History::new(10, 5, 3),
                History::new(u32::MAX, 0, 0).with_weight(0.),
            ],
        )
        .unwrap();
        assert!(with_zero_weight.is_finite());
    }
}

#[cfg(test)]
mod checked_tests {
    use super::*;
    use crate::{Bound, ErrorKind, FitStatus, StallReason};
    const P: Parameters = Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    fn fit_with(status: FitStatus, log_likelihood: f64) -> Fit {
        Fit {
            parameters: P,
            log_likelihood,
            status,
            limit_model: None,
            search_log_likelihood: log_likelihood,
            diagnostics: Diagnostics {
                bounds: [Bound::Interior; 4],
                evaluations: 0,
                work_steps: 0,
            },
            distinct_histories: 1,
        }
    }
    #[test]
    fn every_unqualified_status_refuses_the_checked_methods() {
        let h = History::new(6, 4, 2);
        for status in [
            FitStatus::BoxLimited,
            FitStatus::Stalled(StallReason::SolverExhausted),
            FitStatus::Stalled(StallReason::NonfiniteObjective),
            FitStatus::Stalled(StallReason::UnstableScore),
            FitStatus::Stalled(StallReason::Nonstationary),
        ] {
            let fit = fit_with(status, -1.);
            for e in [
                fit.predict(h, 1).unwrap_err(),
                fit.discounted_expected_purchases(h, 0.1).unwrap_err(),
            ] {
                assert_eq!(e.kind(), ErrorKind::FitNotQualified);
                assert_eq!(e.fit_status(), Some(status));
                assert_eq!(e.to_string(), FAILED);
            }
        }
        let fit = fit_with(FitStatus::NotIdentified, -1.);
        for e in [
            fit.predict(h, 1).unwrap_err(),
            fit.discounted_expected_purchases(h, 0.1).unwrap_err(),
        ] {
            assert_eq!(e.kind(), ErrorKind::FitNotQualified);
            assert_eq!(e.fit_status(), Some(FitStatus::NotIdentified));
            assert_eq!(e.to_string(), NOT_IDENTIFIED);
        }
        let fit = fit_with(FitStatus::InteriorMaximum, -1.);
        let pred = fit.predict(h, 3).unwrap();
        assert_eq!(pred.warning, None);
        assert_eq!(
            pred.value.expected_purchases.to_bits(),
            predict(P, h, 3).unwrap().expected_purchases.to_bits()
        );
        let a = fit.discounted_expected_purchases(h, 0.1).unwrap();
        assert_eq!(a.warning, None);
        assert_eq!(
            a.value.value.to_bits(),
            discounted_expected_purchases(P, h, 0.1)
                .unwrap()
                .value
                .to_bits()
        );
        // A qualified fit still meets the forecast's work budget.
        assert!(
            fit.predict(h, u32::MAX)
                .unwrap_err()
                .to_string()
                .contains("work budget")
        );
    }
    #[test]
    fn the_heterogeneity_flags_start_at_e_to_the_eleven() {
        let at = |alpha, beta, gamma, delta| Fit {
            parameters: Parameters {
                alpha,
                beta,
                gamma,
                delta,
            },
            ..fit_with(FitStatus::InteriorMaximum, -1.)
        };
        let above = f64::from_bits(E11_BELOW.to_bits() + 1);
        assert_eq!(above, E11_BELOW.next_up());

        // Purchase shapes alpha and beta, on both sides of E11_BELOW.
        assert!(!at(E11_BELOW, 1., 1., 1.).purchase_heterogeneity_not_identified());
        assert!(at(above, 1., 1., 1.).purchase_heterogeneity_not_identified());
        assert!(!at(1., E11_BELOW, 1., 1.).purchase_heterogeneity_not_identified());
        assert!(at(1., above, 1., 1.).purchase_heterogeneity_not_identified());
        assert!(!at(E11_BELOW, E11_BELOW, 1., 1.).purchase_heterogeneity_not_identified());

        // Dropout shapes gamma and delta, on both sides of E11_BELOW.
        assert!(!at(1., 1., E11_BELOW, 1.).dropout_heterogeneity_not_identified());
        assert!(at(1., 1., above, 1.).dropout_heterogeneity_not_identified());
        assert!(!at(1., 1., 1., E11_BELOW).dropout_heterogeneity_not_identified());
        assert!(at(1., 1., 1., above).dropout_heterogeneity_not_identified());
        assert!(!at(1., 1., E11_BELOW, E11_BELOW).dropout_heterogeneity_not_identified());

        // Cross-independence: purchase shapes do not trigger dropout flag and vice versa.
        assert!(!at(above, above, E11_BELOW, E11_BELOW).dropout_heterogeneity_not_identified());
        assert!(!at(E11_BELOW, E11_BELOW, above, above).purchase_heterogeneity_not_identified());

        // The nearest binary64 number to e^11 is below e^11.
        assert_eq!(E11_BELOW.to_bits(), 0x40ed_3c44_88ee_4f7f);
    }

    #[test]
    fn dd_primitives_and_identities_hold_across_scales() {
        let e_ln2 = dd::exp(dd::LN2);
        assert!((e_ln2.hi - 2.0).abs() + e_ln2.lo.abs() < 1e-30);
        let ln_e = dd::ln(dd::exp(dd::ONE));
        assert!((ln_e.hi - 1.0).abs() + ln_e.lo.abs() < 1e-30);
        for &r in &[1e-25_f64, -1e-20, 1e-6, -0.03, 0.2] {
            let y = dd::ln_1p(dd::Dd::from_f64(r));
            let roundtrip = dd::sub_f64(dd::exp(y), 1.0);
            assert!(
                (roundtrip.hi - r).abs() + roundtrip.lo.abs() <= 1e-29 * (1.0 + r.abs()),
                "r={r}: roundtrip={roundtrip:?}"
            );
            if r.abs() < 1e-10 {
                let approx = r - 0.5 * r * r;
                assert!((y.hi - approx).abs() <= 1e-14 * r.abs(), "r={r}: y={y:?}");
            }
        }
        // Check log_beta_ratio at tiny shape 1e-305 and large n = 1e6 against direct scaling.
        let lbr_tiny = dd::log_beta_ratio(dd::Dd::from_f64(1e-305), dd::Dd::from_f64(1.0), 0, 10);
        assert!(lbr_tiny.hi < 0.0 && lbr_tiny.hi.abs() < 1e-303);
        let lbr_big = dd::log_beta_ratio(
            dd::Dd::from_f64(1e6),
            dd::Dd::from_f64(2.0),
            500_000,
            500_000,
        );
        assert!(lbr_big.hi.is_finite() && lbr_big.hi < -1_000_000.0);
    }

    #[test]
    fn extreme_bgbb_cases_stay_accurate_and_bounded() {
        let assert_ulps = |name: &str, got: f64, want: f64, max_ulps: u64| {
            let ulps = (got.to_bits() as i128 - want.to_bits() as i128).unsigned_abs() as u64;
            assert!(
                got.signum() == want.signum() && ulps <= max_ulps,
                "{name}: got={got:.17e} want={want:.17e} ulps={ulps}"
            );
        };
        type Case = (&'static str, [f64; 4], (u32, u32, u32), u32, f64, [f64; 4]);
        let cases: &[Case] = &[
            (
                "extreme_tiny_g_tx_n",
                [1e5, 1e-100, 1e-188, 1e-188],
                (10, 10, 10),
                5,
                0.1,
                [-std::f64::consts::LN_2, 1.0, 5.0, 10.0],
            ),
            (
                "extreme_subnormal_gamma",
                [1.8, 2.4, 1e-305, 4.1],
                (8, 5, 3),
                5,
                0.1,
                [
                    -5.868059803214533,
                    1.0,
                    1.9672131147540983,
                    3.9344262295081966,
                ],
            ),
            (
                "huge_n_large_a",
                [1e6, 2.0, 1e-3, 1.0],
                (1_000_000, 1_000_000, 500_000),
                10,
                0.05,
                [
                    -1_124_650.9435965663,
                    0.999999999000001,
                    7.499992458757706,
                    14.999984685021936,
                ],
            ),
            (
                "zero_purchase_tiny_f",
                [1e-10, 1.0, 1e-10, 1.0],
                (1000, 0, 0),
                10,
                0.1,
                [
                    -7.485470857584338e-10,
                    0.999999999251353,
                    9.990009982525527e-13,
                    9.99000998252013e-13,
                ],
            ),
            (
                "alive_near_one",
                [1e5, 1e-5, 1e-6, 1e6],
                (50, 50, 50),
                10,
                0.01,
                [
                    -5.048774178890518e-9,
                    0.999999999999,
                    9.999999998945503,
                    99.9999999799065,
                ],
            ),
        ];
        for &(name, [alpha, beta, gamma, delta], (n, tx, x), horizon, disc, want) in cases {
            let p = Parameters {
                alpha,
                beta,
                gamma,
                delta,
            };
            let h = History::new(n, tx, x);
            let ll = log_likelihood(p, h).unwrap();
            let pr = predict(p, h, horizon).unwrap();
            let dert = discounted_expected_purchases(p, h, disc).unwrap();
            assert!((0.0..=1.0).contains(&pr.probability_active_next_opportunity));
            assert_ulps(&format!("{name}.ll"), ll, want[0], 4);
            assert_ulps(
                &format!("{name}.alive"),
                pr.probability_active_next_opportunity,
                want[1],
                4,
            );
            assert_ulps(&format!("{name}.exp"), pr.expected_purchases, want[2], 4);
            assert_ulps(&format!("{name}.dert"), dert.value, want[3], 4);
        }
    }

    #[test]
    fn dd_huge_scale_and_nonfinite_guards() {
        let pos_inf = dd::Dd::from_f64(f64::INFINITY);
        let neg_inf = dd::Dd::from_f64(f64::NEG_INFINITY);
        let nan = dd::Dd::from_f64(f64::NAN);

        // Division of finite by infinite returns zero without producing inf * 0 = NaN.
        for q in [
            dd::div(dd::ONE, pos_inf),
            dd::div_fast(dd::ONE, pos_inf),
            dd::div_norm(dd::ONE, pos_inf),
            dd::div(dd::ONE, neg_inf),
            dd::div_norm(dd::ONE, neg_inf),
        ] {
            assert_eq!(q.hi, 0.0);
            assert_eq!(q.lo, 0.0);
        }

        // Stirling correction at +inf vanishes; non-positive-infinite nonfinite inputs stay NaN.
        let s_inf = dd::stirling_sum(pos_inf);
        assert_eq!(s_inf.hi, 0.0);
        assert_eq!(s_inf.lo, 0.0);
        assert!(dd::stirling_sum(neg_inf).hi.is_nan());
        assert!(dd::stirling_sum(nan).hi.is_nan());

        // delta_s handles +inf, nonpositive h, and z >= 1.34e154 without z * u overflow.
        let ds_inf = dd::delta_s(pos_inf, dd::ONE);
        assert_eq!(ds_inf.hi, 0.0);
        assert_eq!(ds_inf.lo, 0.0);
        assert_eq!(dd::delta_s(dd::Dd::from_f64(100.0), dd::ZERO).hi, 0.0);
        assert_eq!(
            dd::delta_s(dd::Dd::from_f64(100.0), dd::Dd::from_f64(-1.0)).hi,
            0.0
        );
        for &(z, h) in &[
            (1.34e154_f64, 1.0_f64),
            (1e155, 100.0),
            (1e200, 1e150),
            (1e305, 1e-305),
            (1.5e308, 1e307),
        ] {
            let ds = dd::delta_s(dd::Dd::from_f64(z), dd::Dd::from_f64(h));
            assert!(
                ds.hi.is_finite() && ds.hi >= 0.0,
                "z={z:e} h={h:e}: ds={ds:?}"
            );
        }
        // At z = 1e200, h = 1e150: S(z) - S(z+h) = h / (12 z (z+h)) ~ (1/12) * 1e-250.
        let ds_200 = dd::delta_s(dd::Dd::from_f64(1e200), dd::Dd::from_f64(1e150));
        let want_200 = (1.0 / 12.0) * 1e-250;
        assert!((ds_200.hi - want_200).abs() <= 1e-14 * want_200);

        // finish_likelihood never drops log_stay on NaN and handles +/-inf cleanly.
        let log_stay = dd::Dd::from_f64(-0.5);
        let log_t0 = dd::Dd::from_f64(-600.0);
        let st_nan = finish_likelihood::<true>(P, 17, 0, log_stay, log_t0, nan, dd::ZERO);
        assert!(st_nan.ll.hi.is_nan());
        assert!(st_nan.stay_over_l.hi.is_nan());
        assert!(st_nan.log_stay_over_l.hi.is_nan());

        let st_ninf = finish_likelihood::<true>(P, 17, 0, log_stay, log_t0, neg_inf, dd::ZERO);
        assert_eq!(st_ninf.ll.hi, -0.5);
        assert_eq!(st_ninf.stay_over_l.hi, 1.0);
        assert_eq!(st_ninf.log_stay_over_l.hi, 0.0);

        let st_pinf = finish_likelihood::<true>(P, 17, 0, log_stay, log_t0, pos_inf, dd::ZERO);
        assert_eq!(st_pinf.ll.hi, -600.0);
        assert_eq!(st_pinf.stay_over_l.hi, 0.0);
        assert_eq!(st_pinf.log_stay_over_l.hi, f64::NEG_INFINITY);

        let st_pinf_bad = finish_likelihood::<true>(P, 17, 0, log_stay, neg_inf, pos_inf, dd::ZERO);
        assert!(st_pinf_bad.ll.hi.is_nan());

        // Extreme zero-purchase history: alpha = gamma = 1e-305, beta = delta = 1e305, n = 17.
        let p_ext = Parameters {
            alpha: 1e-305,
            beta: 1e305,
            gamma: 1e-305,
            delta: 1e305,
        };
        let h17 = History::new(17, 0, 0);
        let ll_ext = log_likelihood(p_ext, h17).unwrap();
        assert!(ll_ext.is_finite() && ll_ext <= 0.0 && ll_ext.abs() <= 1e-300);
        let pr_ext = predict(p_ext, h17, 10).unwrap();
        assert_eq!(pr_ext.probability_active_next_opportunity, 1.0);
        assert_eq!(pr_ext.expected_purchases, 0.0);
        let dt_ext = discounted_expected_purchases(p_ext, h17, 0.1).unwrap();
        assert_eq!(dt_ext.value, 0.0);

        // Huge symmetric shapes near 1.34e154 and 1.5e308 stay finite and accurate.
        let p_154 = Parameters {
            alpha: 1.34e154,
            beta: 1.34e154,
            gamma: 1.34e154,
            delta: 1.34e154,
        };
        let ll_154 = log_likelihood(p_154, History::new(25, 10, 5)).unwrap();
        assert!(ll_154.is_finite() && ll_154 < 0.0);
        let pr_154 = predict(p_154, History::new(25, 10, 5), 10).unwrap();
        assert!((0.0..=1.0).contains(&pr_154.probability_active_next_opportunity));
        assert!(pr_154.expected_purchases.is_finite() && pr_154.expected_purchases >= 0.0);

        // Concentrated Beta(gamma, b) with tiny discount answers cleanly instead of collapsing quadrature.
        let p_conc = Parameters {
            alpha: 2.72e-99,
            beta: 5.55e145,
            gamma: 3.17e151,
            delta: 7.18e155,
        };
        let dt_conc = discounted_expected_purchases(p_conc, History::new(2, 1, 1), 1e-5).unwrap();
        assert!(dt_conc.value.is_finite() && dt_conc.value > 0.0);
        assert!(dt_conc.remaining_upper_bound <= 1e-11 * dt_conc.value);
    }

    #[test]
    fn dd_veltkamp_split_and_two_prod_thresholds_match_exact_fma() {
        // Full-53-bit-mantissa pairs verify two_prod_norm Veltkamp splitting bit-for-bit against FMA.
        let normal_pairs: &[(f64, f64)] = &[
            (
                f64::from_bits(0x3fff_ffff_ffff_ffff),
                f64::from_bits(0x3fff_ffff_ffff_ffff),
            ),
            (
                f64::from_bits(0x3ff0_0000_0200_0001),
                f64::from_bits(0x3ff0_0000_0200_0001),
            ),
            (
                f64::from_bits(0x3ff0_0000_03ff_ffff),
                f64::from_bits(0x3ff0_0000_03ff_ffff),
            ),
            (
                f64::from_bits(0x3ff6_142e_17be_3111),
                f64::from_bits(0x3ff5_be61_18c2_6797),
            ),
            (
                f64::from_bits(0x3ff5_5555_5555_5555),
                f64::from_bits(0x3ffb_bbbb_bbbb_bbbb),
            ),
            (std::f64::consts::PI, std::f64::consts::E),
            (
                1.0 + f64::from_bits(0x3e50_0000_0000_0000) + f64::from_bits(0x3cb0_0000_0000_0000),
                1.0 + f64::from_bits(0x3e50_0000_0000_0000) + f64::from_bits(0x3cb0_0000_0000_0000),
            ),
        ];
        for &(a, b) in normal_pairs {
            let p = a * b;
            let err = a.mul_add(b, -p);
            let got = dd::mul_norm(dd::Dd::from_f64(a), dd::Dd::from_f64(b));
            assert_eq!(got.hi.to_bits(), p.to_bits(), "hi mismatch for ({a}, {b})");
            assert_eq!(
                got.lo.to_bits(),
                err.to_bits(),
                "lo mismatch for ({a}, {b})"
            );
        }

        // Boundary pairs outside [1e-290, 1e298] must take the FMA fallback instead of splitting.
        let fallback_pairs: &[(f64, f64)] = &[
            (1.333_333_333_333_333_3e305, 1.777_777_777_777_777_7e-305),
            (1.777_777_777_777_777_7e-305, 1.333_333_333_333_333_3e305),
            (1.340_780_792_994_259_5e154, 1.340_780_792_994_259_5e154),
            (1.333_333_333_333_333_3e-148, 1.777_777_777_777_777_7e-148),
            (1.333_333_333_333_333_3e-150, 1.777_777_777_777_777_7e-150),
            (1.333_333_333_333_333_3e-155, 1.777_777_777_777_777_7e-155),
        ];
        for &(a, b) in fallback_pairs {
            let p = a * b;
            let err = a.mul_add(b, -p);
            let got = dd::mul(dd::Dd::from_f64(a), dd::Dd::from_f64(b));
            assert!(got.hi.is_finite() && got.lo.is_finite(), "({a:e}, {b:e})");
            assert_eq!(
                got.hi.to_bits(),
                p.to_bits(),
                "hi mismatch for ({a:e}, {b:e})"
            );
            if err == 0.0 {
                assert_eq!(got.lo, 0.0, "lo mismatch for ({a:e}, {b:e})");
            } else {
                assert_eq!(
                    got.lo.to_bits(),
                    err.to_bits(),
                    "lo mismatch for ({a:e}, {b:e})"
                );
            }
        }
    }

    #[test]
    fn dd_ln1p_ratio_second_order_sign_and_delta_s_cancellation_threshold() {
        // For r = 2^-65 (sh = -65 in [-180, -60)), ln(1 + r) - r = -2^-131 + O(2^-195) < 0.
        let r = dd::Dd::from_f64(dd::mul_pow2(1.0, -65));
        let want_quad = -dd::mul_pow2(1.0, -131);
        let diff_ratio = dd::sub(dd::ln_1p_ratio(r, dd::ONE), r);
        assert!(
            diff_ratio.hi < 0.0 && (diff_ratio.hi - want_quad).abs() <= 1e-14 * want_quad.abs(),
            "ln_1p_ratio quad term: got={diff_ratio:?} want={want_quad:e}"
        );
        let diff_ln1p = dd::sub(dd::ln_1p(r), r);
        assert!(
            diff_ln1p.hi < 0.0 && (diff_ln1p.hi - want_quad).abs() <= 1e-14 * want_quad.abs(),
            "ln_1p quad term: got={diff_ln1p:?} want={want_quad:e}"
        );

        // delta_s(100, h) for h <= 0.25 * z must retain ~30 digits without S(z) - S(z + h) cancellation.
        let delta_s_keys: &[(f64, f64, f64)] = &[
            (1e-30, 8.333_250_003_967_838e-36, 3.659_431_270_955_742e-52),
            (1e-2, 8.332_416_770_622_204e-8, 2.856_718_289_961_885_7e-24),
            (1.0, 8.250_743_392_326_245e-6, 4.099_677_319_600_684_4e-22),
        ];
        let z100 = dd::Dd::from_f64(100.0);
        for &(h, want_hi, want_lo) in delta_s_keys {
            let got = dd::delta_s(z100, dd::Dd::from_f64(h));
            let want = dd::Dd {
                hi: want_hi,
                lo: want_lo,
            };
            let err = dd::sub(got, want);
            let rel = (err.hi.abs() + err.lo.abs()) / want_hi;
            assert!(
                rel <= 1e-29,
                "delta_s(100, {h:e}): got={got:?} want={want:?} rel={rel:e}"
            );
        }
    }

    #[test]
    fn zero_purchase_complement_alive_guard_and_dert_series_tolerance() {
        // Zero-purchase complement preserves sub-1e-32 log likelihood that would cancel to 0.0,
        // both when r > 0 (gamma = 1) and when r <= 0 (gamma = 1e-5, bypassing finish_likelihood's fallback).
        for &(gamma, want_ll) in &[
            (1.0_f64, -9.090_909_090_909_091e-36_f64),
            (1e-5, -2.928_917_611_540_091_3e-35_f64),
        ] {
            let p_tiny_buy = Parameters {
                alpha: 1e-35,
                beta: 1.0,
                gamma,
                delta: 1.0,
            };
            let ll_zero = log_likelihood(p_tiny_buy, History::new(10, 0, 0)).unwrap();
            let ulps = (ll_zero.to_bits() as i128 - want_ll.to_bits() as i128).unsigned_abs();
            assert!(
                ll_zero < 0.0 && ulps <= 2,
                "zero-purchase complement (gamma={gamma:e}): got={ll_zero:.17e} want={want_ll:.17e} ulps={ulps}"
            );
        }

        // Activity probability validation rejects outside [0, 1 + 1e-10] and clamps (1, 1 + 1e-10] to 1.0.
        assert_eq!(validate_and_clamp_alive(0.0).unwrap(), 0.0);
        assert_eq!(validate_and_clamp_alive(0.5).unwrap(), 0.5);
        assert_eq!(validate_and_clamp_alive(1.0).unwrap(), 1.0);
        assert_eq!(validate_and_clamp_alive(1.0 + 1e-12).unwrap(), 1.0);
        assert_eq!(validate_and_clamp_alive(1.0 + 1e-10).unwrap(), 1.0);
        for bad in [-1e-15, 1.0 + 2e-10, 1.0 + 1e-6, f64::NAN, f64::INFINITY] {
            assert_eq!(
                validate_and_clamp_alive(bad).unwrap_err().kind(),
                ErrorKind::OutOfRange,
                "expected OutOfRange for alive_raw={bad:?}"
            );
        }

        // DERT series boundary case where step j = 1954 has remaining / sum = 1.0053e-17
        // (inside the prefilter band, just above 1e-17) and step j = 1955 drops <= 1e-17.
        let p_bound = Parameters {
            alpha: 1.0,
            beta: 1.0,
            gamma: 1.0,
            delta: 4.0,
        };
        let d_bound = discounted_expected_purchases(p_bound, History::new(1, 1, 1), 0.018).unwrap();
        assert_eq!(d_bound.series_terms, 1956);
        assert!(
            d_bound.remaining_upper_bound <= (1.0 + 1e-13) * 1e-17 * d_bound.value,
            "DERT bound exceeded 1e-17: bound={:e} value={:e} ratio={:e}",
            d_bound.remaining_upper_bound,
            d_bound.value,
            d_bound.remaining_upper_bound / d_bound.value
        );
    }

    #[test]
    fn discounted_narrow_beta_peaks_match_exact_moment_bounds() {
        // Each expected value is exact: a lower and an upper bound on the discounted
        // purchases, formed from raw moments in exact rational arithmetic, round to the
        // same binary64 value. The cases include both a recent sale and no sales.
        for (gamma, delta, n, tx, x, rate, expected) in [
            (
                2.476_122_848_204_959e17,
                6.680_239_086_002_619e24,
                79,
                0,
                0,
                4.121_707_756_078_279_5e-10,
                394_839.110_251_080_07_f64,
            ),
            (
                1.762_233_798_204_41e17,
                8.430_566_814_706_025e21,
                39,
                39,
                11,
                3.199_982_501_797_691_4e-6,
                12_318.372_121_605_957,
            ),
            // Here the variance correction changes the answer by over 30 ULP.
            (1.5e14, 1.5e19, 11, 9, 5, 1e-6, 43_055.618_491_294_4),
            // Tiny positive discount and a peak too narrow for reliable panel placement.
            (
                2.953_867_671_343_424e18,
                1.460_243_272_372_781_6e25,
                7,
                7,
                4,
                3.887_145_107_225_605e-16,
                2_827_962.445_862_446,
            ),
        ] {
            let p = Parameters {
                alpha: 1.2,
                beta: 0.89,
                gamma,
                delta,
            };
            let outcome = discounted_expected_purchases(p, History::new(n, tx, x), rate).unwrap();
            assert_eq!(outcome.series_terms, 0);
            assert!(outcome.value.to_bits().abs_diff(expected.to_bits()) <= 1);
            assert!(outcome.remaining_upper_bound > 0.0);
            assert!(outcome.remaining_upper_bound <= 2e-17 * outcome.value);
        }
    }

    #[test]
    fn dd_huge_and_nonfinite_guards_match_exact_limits() {
        // div / div_norm / stirling_sum / delta_s / add overflow must not emit NaN.
        let inf = dd::Dd {
            hi: f64::INFINITY,
            lo: 0.0,
        };
        let q_div = dd::div(dd::ONE, inf);
        assert_eq!(q_div.hi, 0.0);
        assert_eq!(q_div.lo, 0.0);
        let q_div_norm = dd::div_norm(dd::ONE, inf);
        assert_eq!(q_div_norm.hi, 0.0);
        assert_eq!(q_div_norm.lo, 0.0);

        let sum_ovf = dd::add(dd::Dd::from_f64(1e308), dd::Dd::from_f64(1e308));
        assert!(sum_ovf.hi.is_infinite() && sum_ovf.hi > 0.0);
        assert_eq!(sum_ovf.lo, 0.0);

        let s_inf = dd::stirling_sum(inf);
        assert_eq!(s_inf.hi, 0.0);
        assert_eq!(s_inf.lo, 0.0);

        // z * (z + h) overflows f64::MAX for z >= ~1.34e154.
        let ds_huge = dd::delta_s(dd::Dd::from_f64(1e155), dd::Dd::from_f64(1e154));
        let want_huge = 7.575_757_575_757_576e-158_f64;
        assert!(
            ds_huge.hi.is_finite() && ((ds_huge.hi - want_huge) / want_huge).abs() < 1e-15,
            "delta_s(1e155, 1e154) = {ds_huge:?}"
        );
        let ds_tiny_h = dd::delta_s(dd::Dd::from_f64(1e305), dd::Dd::from_f64(1e-305));
        assert!(
            ds_tiny_h.hi.is_finite() && ds_tiny_h.hi >= 0.0 && ds_tiny_h.hi <= 1e-300,
            "delta_s(1e305, 1e-305) = {ds_tiny_h:?}"
        );
        let ds_inf_z = dd::delta_s(inf, dd::Dd::from_f64(10.0));
        assert_eq!(ds_inf_z.hi, 0.0);

        // Small h/z must avoid cancellation and huge h must stay exact.
        let ds_small_h = dd::delta_s(dd::Dd::from_f64(24.0), dd::Dd::from_f64(1e-14));
        let want_small_h = dd::Dd {
            hi: 1.446_508_293_049_443_8e-18,
            lo: 9.257_848_483_609_697e-35,
        };
        let diff_small = dd::sub(ds_small_h, want_small_h);
        let err_small = (diff_small.hi + diff_small.lo) / want_small_h.hi;
        assert!(
            err_small.abs() < 1e-28,
            "delta_s(24, 1e-14) lost precision: {ds_small_h:?} err={err_small:e}"
        );
        let ds_big_h = dd::delta_s(dd::Dd::from_f64(24.0), dd::Dd::from_f64(1e305));
        let s24 = dd::stirling_sum(dd::Dd::from_f64(24.0));
        assert!((ds_big_h.hi - s24.hi).abs() <= 1e-16 * s24.hi);
    }

    #[test]
    fn delta_s_keeps_the_finite_stirling_term_when_the_shift_overflows() {
        // S(z) - S(z + h) tends to S(z) for finite z as h tends to infinity.
        // Only the second correction disappears when the shift overflows.
        let z = dd::Dd::from_f64(24.0);
        let large = dd::Dd::from_f64(1e308);
        let shift = dd::add(large, large);
        assert_eq!(shift.hi, f64::INFINITY);
        let expected = dd::stirling_sum(z);
        let actual = dd::delta_s(z, shift);
        assert!(expected.hi.is_finite() && expected.hi > 0.0);
        assert_eq!(actual.hi, expected.hi);
        assert_eq!(actual.lo, expected.lo);
    }

    #[test]
    fn huge_shape_and_zero_purchase_edge_cases_do_not_corrupt_or_refuse() {
        let assert_ulps = |name: &str, got: f64, want: f64, max_ulps: u64| {
            if want == 0.0 {
                assert!(got == 0.0, "{name}: got={got:.17e} want=0.0");
                return;
            }
            let ulps = (got.to_bits() as i128 - want.to_bits() as i128).unsigned_abs() as u64;
            assert!(
                got.signum() == want.signum() && ulps <= max_ulps,
                "{name}: got={got:.17e} want={want:.17e} ulps={ulps}"
            );
        };
        assert!(
            Parameters {
                alpha: 1e308,
                beta: 1e308,
                gamma: 1e308,
                delta: 1e308,
            }
            .validate()
            .is_err()
        );
        type Case = (&'static str, [f64; 4], (u32, u32, u32), u32, f64, [f64; 4]);
        let cases: &[Case] = &[
            (
                "edge_p4_h12",
                [1e-305, 1e305, 1e-305, 1e305],
                (17, 0, 0),
                5,
                0.1,
                [-0.0, 1.0, 0.0, 0.0],
            ),
            (
                "huge_z_eq",
                [1e160, 1e160, 1e160, 1e160],
                (50, 20, 10),
                5,
                0.1,
                [
                    -28.131_352_330_505_976,
                    6.505_213_034_913_027e-19,
                    6.301_925_127_571_995e-19,
                    5.421_010_862_427_522e-19,
                ],
            ),
            (
                "huge_z_307",
                [8.9e307, 8.9e307, 8.9e307, 8.9e307],
                (50, 20, 10),
                5,
                0.1,
                [
                    -28.131_352_330_505_976,
                    6.505_213_034_913_027e-19,
                    6.301_925_127_571_995e-19,
                    5.421_010_862_427_522e-19,
                ],
            ),
            (
                "huge_z_zero",
                [1e160, 1e155, 1e156, 1e157],
                (30, 0, 0),
                5,
                0.05,
                [
                    -2.397_886_181_938_866,
                    5.729_084_257_437_313e-151,
                    2.388_927_159_159_563_3e-150,
                    4.065_761_073_473_81e-150,
                ],
            ),
            (
                "huge_z_mix",
                [1e200, 1e199, 1e-10, 1e200],
                (25, 5, 2),
                5,
                0.05,
                [
                    -55.342_211_633_971_175,
                    1.0,
                    4.545_454_545_454_546,
                    18.181_818_181_818_183,
                ],
            ),
            // Without the zero-purchase complement sum, ll rounds to 0.0.
            (
                "zero_comp_tiny",
                [1e-40, 1.0, 1.0, 1.0],
                (5, 0, 0),
                3,
                0.1,
                [
                    -8.333_333_333_333_334e-41,
                    0.142_857_142_857_142_85,
                    6.316_137_566_137_566e-42,
                    1.287_707_356_734_368e-41,
                ],
            ),
        ];
        for &(name, [alpha, beta, gamma, delta], (n, tx, x), horizon, disc, want) in cases {
            let p = Parameters {
                alpha,
                beta,
                gamma,
                delta,
            };
            let h = History::new(n, tx, x);
            let ll = log_likelihood(p, h).unwrap_or_else(|e| panic!("{name}.ll refused: {e}"));
            let pr =
                predict(p, h, horizon).unwrap_or_else(|e| panic!("{name}.predict refused: {e}"));
            let dert = discounted_expected_purchases(p, h, disc)
                .unwrap_or_else(|e| panic!("{name}.dert refused: {e}"));
            assert!((0.0..=1.0).contains(&pr.probability_active_next_opportunity));
            assert_ulps(&format!("{name}.ll"), ll, want[0], 4);
            assert_ulps(
                &format!("{name}.alive"),
                pr.probability_active_next_opportunity,
                want[1],
                4,
            );
            assert_ulps(&format!("{name}.exp"), pr.expected_purchases, want[2], 4);
            assert_ulps(&format!("{name}.dert"), dert.value, want[3], 4);
        }
    }

    #[test]
    fn dd_primitives_and_dert_series_catch_precision_regressions() {
        // Veltkamp-Dekker two_prod_norm must be bit-exact against IEEE FMA.
        let samples = [
            1.0 + 2.0_f64.powi(-52),
            1.0 + 2.0_f64.powi(-26) + 2.0_f64.powi(-52),
            1.0 + 2.0_f64.powi(-27) + 2.0_f64.powi(-52),
            std::f64::consts::PI,
            std::f64::consts::SQRT_2,
            1.732_050_807_568_877_2,
        ];
        for &a in &samples {
            for &b in &samples {
                let got = dd::mul_norm(dd::Dd::from_f64(a), dd::Dd::from_f64(b));
                let p = a * b;
                let exact_lo = a.mul_add(b, -p);
                assert_eq!(got.hi.to_bits(), p.to_bits(), "hi mismatch for {a} * {b}");
                assert_eq!(
                    got.lo.to_bits(),
                    exact_lo.to_bits(),
                    "lo mismatch for {a} * {b}: got={} want={exact_lo}",
                    got.lo
                );
            }
        }

        // Operands above 1e298 or products below 1e-290 use the FMA fallback without splitting overflow.
        let big_a = 1e301 * (1.0 + 2.0_f64.powi(-26) + 2.0_f64.powi(-52));
        let small_b = 1e-100 * (1.0 + 2.0_f64.powi(-27) + 2.0_f64.powi(-52));
        let prod_big = dd::mul(dd::Dd::from_f64(big_a), dd::Dd::from_f64(small_b));
        assert_eq!(prod_big.hi, big_a * small_b);
        assert_eq!(prod_big.lo, big_a.mul_add(small_b, -(big_a * small_b)));
        let tiny_a = 1e-150 * (1.0 + 2.0_f64.powi(-26) + 2.0_f64.powi(-52));
        let tiny_b = 1e-150 * (1.0 + 2.0_f64.powi(-27) + 2.0_f64.powi(-52));
        let prod_tiny = dd::mul(dd::Dd::from_f64(tiny_a), dd::Dd::from_f64(tiny_b));
        assert_eq!(prod_tiny.hi, tiny_a * tiny_b);
        assert_eq!(prod_tiny.lo, tiny_a.mul_add(tiny_b, -(tiny_a * tiny_b)));

        // ln(1 + r) = r - r^2/2 + ... keeps the negative quadratic tail in lo.
        let r = dd::Dd::from_f64(2.0_f64.powi(-62));
        let l1p = dd::ln_1p_ratio(r, dd::ONE);
        assert_eq!(l1p.hi, r.hi);
        let want_lo = -0.5 * r.hi * r.hi;
        assert!(
            l1p.lo < 0.0 && ((l1p.lo - want_lo) / want_lo).abs() < 1e-12,
            "ln_1p_ratio(2^-62, 1) tail wrong: {l1p:?} want_lo={want_lo:e}"
        );

        // Series-path DERT achieves full binary64 accuracy and a tight truncation bound.
        let p = Parameters {
            alpha: 1.204,
            beta: 0.750,
            gamma: 0.657,
            delta: 2.783,
        };
        let h = History::new(6, 4, 2);
        let dert = discounted_expected_purchases(p, h, 0.05).unwrap();
        assert!(dert.series_terms > 0, "expected direct series path");
        assert!(
            dert.remaining_upper_bound <= 1.01e-17 * dert.value,
            "series bound too loose: bound={:e} value={:e}",
            dert.remaining_upper_bound,
            dert.value
        );
        let want_dert = 2.766_385_966_081_825_f64;
        let ulps = (dert.value.to_bits() as i128 - want_dert.to_bits() as i128).unsigned_abs();
        assert!(
            ulps <= 2,
            "series DERT value drifted: got={:.17e} want={want_dert:.17e} ulps={ulps}",
            dert.value
        );

        // finish_likelihood must never drop log_stay on NaN r.
        let nan_dd = dd::Dd {
            hi: f64::NAN,
            lo: 0.0,
        };
        let st = finish_likelihood::<true>(
            p,
            6,
            2,
            dd::Dd::from_f64(-5.0),
            dd::Dd::from_f64(-5.0),
            nan_dd,
            dd::ZERO,
        );
        assert!(
            st.ll.hi.is_nan(),
            "finish_likelihood turned NaN r into finite ll={}",
            st.ll.hi
        );

        // validate_and_clamp_alive clamps tiny rounding overshoots within 1e-10 and rejects larger overshoots or negatives.
        assert_eq!(validate_and_clamp_alive(1.0 + 1e-12).unwrap(), 1.0);
        assert!(validate_and_clamp_alive(1.0 + 1e-9).is_err());
        assert!(validate_and_clamp_alive(-1e-12).is_err());
        assert!(validate_and_clamp_alive(f64::NAN).is_err());
        assert!(validate_and_clamp_alive(f64::INFINITY).is_err());
    }
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgbb_limit_forecast_checks.rs"]
mod limit_forecast_checks;
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgbb_status_checks.rs"]
mod status_checks;

#[cfg(kani)]
mod work_proofs {
    use super::*;

    #[kani::proof]
    fn forecast_budget_includes_equality() {
        let n: u32 = kani::any();
        let last: u32 = kani::any();
        let future: u32 = kani::any();
        kani::assume(last <= n);
        let h = History::new(n, last, kani::any()).with_weight(kani::any());
        // Count two historical tails, moving the subtracted term to the other side.
        let total = u64::from(n) * 2 + u64::from(future);
        let skipped = u64::from(last) * 2;
        assert_eq!(forecast_work(h, future) + skipped, total);
        assert_eq!(
            check_forecast_work(h, future).is_ok(),
            total <= 1_000_000 + skipped
        );
    }
}
