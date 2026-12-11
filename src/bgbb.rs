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
//! search therefore sees the weighted mean log likelihood, and the scale of the
//! weights cannot make a sum overflow. The ratios of each history are added in
//! increasing order, so the order of the rows does not change the fit. [`Fit::log_likelihood`] is on the
//! caller's scale, and the fit returns an error when it is not finite.
//!
//! As in [`crate::bgnbd`] (under "Weighted fits"), tests in
//! `tests/weighted_fits.rs` of the crate's repository pin three exact
//! properties: a history of weight zero changes nothing and is not counted in
//! [`Fit::distinct_histories`]; multiplying every weight by a power of two gives
//! the same fit while no weight overflows or is rounded in the subnormal range;
//! equal weights of any size give the fit of unit weights. Other changes of the
//! weights hold within the tolerance and with the limits stated there.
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
//!    model's path (clamped to `[-12, 12]^4`), four fixed interior starts, and 12 low-discrepancy
//!    Halton starts (`limits+newton16`). The Newton search replaces the Nelder–Mead end only when
//!    it improves the weighted mean log likelihood by more than `1e-10 * (1 + |f0|)`, preserving
//!    the earlier bits whenever the Nelder–Mead end already reached the maximum while escaping
//!    lower local maxima (such as `bgbb-A-many_tiny` in `tests/fixtures/weighted_fits` of the
//!    crate's repository, which previously stopped at a local maximum with up to 92% forecast
//!    error and now reaches the global maximum).
//! 3. **Model limit comparison.** If the best fitted limit model has a strictly higher weighted
//!    mean log likelihood than the search's point (and if a strictly simpler limit model nested
//!    in it lies within `1e-10 * (1 + |best|)` of it and still strictly above the search's point,
//!    keeping the simpler nested model), `fit` reports [`FitStatus::AtModelLimit`] with
//!    [`LimitModel::limit`], stores the kept [`LimitModel`] in [`Fit::limit_model`], sets
//!    [`Fit::log_likelihood`] to the limit model's total, and sets [`Fit::converged`] to `false`.
//! 4. **Newton screen and wall test.** Otherwise `fit` evaluates the exact score and Hessian of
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
//! [`FitStatus::InteriorMaximum`] they return the free function's result bit for bit with
//! `warning: None`. Under [`FitStatus::AtModelLimit`] they evaluate the kept [`Fit::limit_model`]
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
//!   dropout), and the `2F1` series up to 1,000,000 terms (`Beta` dropout, returning the same
//!   term-cap refusal as [`discounted_expected_purchases`] if `2e-14` relative truncation is not
//!   reached).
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
//! exact-derivative screen. [`fit`] enforces the default ceiling of
//! 4,000,000,000 steps (`FitOptions::default()`), and [`fit_with_options`] lets
//! the caller set [`FitOptions::max_work_steps`]. When an evaluation or history
//! step would exceed that budget, the fit stops immediately and returns
//! [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit). Under the default
//! 4,000,000,000-step budget, realistic synthetic multi-year bases stay
//! admitted while `sum(n - tx)` over distinct histories stays below about 2.7
//! million. On separate synthetic bases generated for this measurement, not
//! the fixture bases, `100,000` customers × `365` periods with
//! `sum(n - tx) = 1,863,518` used `2.63e9` steps and `10,000` × `1,095` with
//! `1,760,183` used `2.52e9` steps, whereas `100,000` × `730`
//! (`sum(n - tx) = 5,065,752`) refused after spending all 4,000,000,000 steps
//! in about 2 minutes for that base. Compact hostile
//! histories whose gap exceeds the remaining budget refuse before entering
//! their loop. If a large base hits the ceiling, pool observation periods (for
//! example daily into weekly) or pass a larger [`FitOptions::max_work_steps`]
//! to [`fit_with_options`] (such as `FitOptions::new(16_000_000_000)`, which
//! fits the `100,000` × `730` base in `7.58e9` steps).
//!
//! A forecast takes `future_periods + 2 * (n - tx)` recurrence steps. A request
//! over 1,000,000 steps returns an error before any step, with no partial
//! forecast; admitted forecasts keep their arithmetic. The discounted expected
//! residual transactions apply the same rule with no future periods, and sum
//! the first term of their series and at most 1,000,000 more. The limit does
//! not change the arithmetic or summation order of an admitted calculation.
//!
//! Each second beta shape of the likelihood is formed as `beta` plus an exact
//! integer, `beta + (n - x)`, `beta + (tx - x)` and `beta + ((tx - x) + j)`, so a
//! small `beta` keeps its digits against a long history. For extreme histories
//! with `opportunities` near `u32::MAX` (`~4.29e9`) and a recent last purchase
//! (`n - tx <= 1,000,000`), `ln_beta` evaluates log-gamma terms near `n ln n`
//! (about `9e10`), whose subtraction leaves roughly seven significant digits in
//! `log_likelihood` (measured `2.1e-5` absolute difference against 40-digit
//! arithmetic at `n = 4,294,967,295, tx = 4,293,967,295, x = 1` with the
//! parameters `1.204, 0.750, 0.657, 2.783` of Fader, Hardie and Shang 2010,
//! Table 4, p. 1093).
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

use crate::optimizer;
use crate::{FitStatus, ModelLimit, StallReason};
use statrs::function::beta::checked_ln_beta;
use std::collections::BTreeMap;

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
    /// Finite nonnegative frequency weight; used only when fitting pooled histories.
    #[cfg_attr(feature = "serde", serde(default = "crate::unit_weight"))]
    pub weight: f64,
}
impl History {
    /// A history of weight 1: `opportunities` opportunities observed after acquisition,
    /// `repeat_purchases` of them with a purchase, the last at opportunity `last_repeat_opportunity`
    /// (zero when there is none).
    ///
    /// `last_repeat_opportunity` is not the number of opportunities since the last purchase. A
    /// history built with that number in its place is still valid input and returns a different,
    /// wrong answer without an error.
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
    /// [`Fit::parameters`], bit for bit; under [`FitStatus::AtModelLimit`] it is that of [`Fit::limit_model`], from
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
    /// Terms of the hypergeometric series summed, the first included.
    pub series_terms: u32,
    /// Bound on the omitted terms of the series, times the value's leading factor, in exact arithmetic; at most
    /// about `2e-14` times the value. The rounding of the sum is not included.
    pub remaining_upper_bound: f64,
}
fn logadd(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}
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

#[derive(Debug, Clone, Copy)]
pub(crate) struct WorkBudget {
    limit: u64,
    used: u64,
    evaluations: usize,
}

impl WorkBudget {
    fn new(limit: u64) -> Self {
        Self {
            limit,
            used: 0,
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

    pub(crate) fn check_steps(&self, steps: u64) -> Result<(), crate::Error> {
        if self
            .used
            .checked_add(steps)
            .is_some_and(|next| next <= self.limit)
        {
            Ok(())
        } else {
            Err(fit_work_limit_error())
        }
    }

    pub(crate) fn charge_steps(&mut self, steps: u64) -> Result<(), crate::Error> {
        match self.used.checked_add(steps) {
            Some(next) if next <= self.limit => {
                self.used = next;
                Ok(())
            }
            _ => Err(fit_work_limit_error()),
        }
    }

    fn used(&self) -> u64 {
        self.used
    }

    fn evaluations(&self) -> usize {
        self.evaluations
    }
}

// Consecutive dropout paths use beta recurrences. No allocation or gamma calls per path.
fn likelihood(p: Parameters, h: History) -> f64 {
    let (n, tx, x) = (
        f64::from(h.opportunities),
        f64::from(h.last_repeat_opportunity),
        f64::from(h.repeat_purchases),
    );
    let [staying, first_dropout, _] = beta_shapes(p.beta, h, 0.);
    let base = ln_beta(p.alpha, p.beta) + ln_beta(p.gamma, p.delta);
    let mut total = ln_beta(p.alpha + x, staying) + ln_beta(p.gamma, p.delta + n) - base;
    if h.opportunities > h.last_repeat_opportunity {
        let mut term =
            ln_beta(p.alpha + x, first_dropout) + ln_beta(p.gamma + 1., p.delta + tx) - base;
        for j in 0..h.opportunities - h.last_repeat_opportunity {
            total = logadd(total, term);
            let j = f64::from(j);
            let [_, _, along] = beta_shapes(p.beta, h, j);
            term += (along / (p.alpha + p.beta + tx + j)).ln()
                + ((p.delta + tx + j) / (p.gamma + p.delta + tx + j + 1.)).ln();
        }
    }
    total
}
/// Log likelihood for one history, ignoring its frequency weight.
///
/// At most 1,000,000 historical dropout paths are admitted. A longer history
/// returns an error before the recurrence starts; the limit does not change the
/// arithmetic of an admitted history. When `opportunities` is near `u32::MAX` (`~4.29e9`),
/// `ln_beta` subtracts log-gamma terms near `9e10`, leaving roughly seven
/// significant digits.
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
fn log_purchase(p: Parameters, h: History) -> f64 {
    ln_beta(
        p.alpha + f64::from(h.repeat_purchases) + 1.,
        p.beta + f64::from(h.opportunities - h.repeat_purchases),
    ) - ln_beta(p.alpha, p.beta)
        - likelihood(p, h)
}
/// The steps one [`predict`] call takes. Two likelihood evaluations each visit every possible
/// dropout path once, and the future recurrence visits one term per requested opportunity. The
/// sum stays far below `u64::MAX`. `h` must be valid, so that `last_repeat_opportunity <= opportunities`.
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
/// A history and horizon over the work budget refuse with
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit).
pub fn predict(p: Parameters, h: History, future_periods: u32) -> Result<Prediction, crate::Error> {
    p.validate()?;
    h.validate()?;
    check_forecast_work(h, future_periods)?;
    let n = f64::from(h.opportunities);
    let alive = (ln_beta(
        p.alpha + f64::from(h.repeat_purchases),
        p.beta + f64::from(h.opportunities - h.repeat_purchases),
    ) - ln_beta(p.alpha, p.beta)
        + ln_beta(p.gamma, p.delta + n + 1.)
        - ln_beta(p.gamma, p.delta)
        - likelihood(p, h))
    .exp();
    let mut term =
        (log_purchase(p, h) + ln_beta(p.gamma, p.delta + n + 1.) - ln_beta(p.gamma, p.delta)).exp();
    let mut expected = 0.;
    for k in 0..future_periods {
        expected += term;
        term *= (p.delta + n + 1. + f64::from(k)) / (p.gamma + p.delta + n + 1. + f64::from(k));
    }
    if !alive.is_finite() || !expected.is_finite() || !(0. ..=1. + 1e-10).contains(&alive) {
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
/// where `L` is the likelihood of the history, as in [`log_likelihood`]. The Gauss hypergeometric function is
/// summed from its defining series. Every term is positive and each is the previous one times
/// `z (delta + n + j) / (gamma + delta + n + j)`, which is below `z = 1 / (1 + rate_per_period)`, so the terms after a term `t`
/// sum to less than `t z / (1 - z)`. The sum stops at the first term where that bound is at most `2e-14` times the
/// sum, after at most 1,000,000 terms beyond the first. That rule bounds the truncation of the series. It does not
/// bound the rounding of the leading factor, which is formed from log-beta terms: at extreme shapes those terms are
/// large and their rounding can exceed the truncation bound, so
/// [`remaining_upper_bound`](DiscountedTransactions::remaining_upper_bound) then understates the error.
/// As `rate_per_period` falls toward zero the value grows and the
/// series needs more terms, so a small discount can meet that cap and return an error. One measured case: with
/// `alpha = 1.8, beta = 2.4, gamma = 1.2, delta = 4.1` and the history `n = 8, tx = 5, x = 3`, a discount of
/// `2.7e-5` answers after 916,902 terms, the daily discount at exactly 1% a year, `1.01^(1/365) - 1`, which is
/// `2.7261552008994167e-5`, after 908,193, `2.5e-5` after 989,487, and
/// `2.4e-5` returns the error. Hourly opportunities at 10% a year, `1.1e-5`, return it too. The error names
/// the small discount as the cause and gives the way out: coarser opportunities, such as weeks in place of days,
/// so that the discount per opportunity is larger, or a larger discount. This function has no finite-horizon
/// form; [`predict`] gives the undiscounted expected purchases over a finite number of opportunities.
///
/// Returns an error for invalid parameters or an invalid history; a discount that is not finite or not positive; a
/// discount so small that `1 / (1 + rate_per_period)` rounds to one; a history over the work budget of [`predict`] with no
/// future periods, that is, more than 500,000 periods after the last purchase; a value that is not finite; and a
/// series that does not reach its tolerance within 1,000,000 terms. No partial value is returned.
pub fn discounted_expected_purchases(
    p: Parameters,
    h: History,
    rate_per_period: f64,
) -> Result<DiscountedTransactions, crate::Error> {
    p.validate()?;
    h.validate()?;
    check_discount(rate_per_period)?;
    check_forecast_work(h, 0)?;
    let z = 1. / (1. + rate_per_period);
    let n = f64::from(h.opportunities);
    let factor =
        (log_purchase(p, h) + ln_beta(p.gamma, p.delta + n + 1.) - ln_beta(p.gamma, p.delta)).exp()
            * z;
    let (mut term, mut sum) = (1., 1.);
    for j in 1..=1_000_000 {
        let j = j as f64;
        term *= (p.delta + n + j) / (p.gamma + p.delta + n + j) * z;
        sum += term;
        let remaining = term * z / (1. - z);
        if remaining <= 2e-14 * sum {
            let value = factor * sum;
            if !value.is_finite() {
                return Err(crate::Error::out_of_range(
                    "Non-finite discounted BG/BB forecast.",
                ));
            }
            return Ok(DiscountedTransactions {
                value,
                series_terms: j as u32 + 1,
                remaining_upper_bound: factor * remaining,
            });
        }
    }
    Err(crate::Error::work_limit(
        "BG/BB discounted-series precision was not reached within 1000000 terms because the \
         per-period discount is small; no estimate is shown. Use coarser opportunities (for \
         example weeks in place of days), whose discount per opportunity is larger, or a \
         larger discount.",
    ))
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
/// that every path shares is cancelled, so it does not underflow. A ratio below the smallest positive number is
/// returned as zero.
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

/// The pooled relative weights of distinct histories that the fit sums over, their total and the largest
/// weight, for histories that passed [`validate_histories`].
struct Pooled {
    grouped: BTreeMap<(u32, u32, u32), f64>,
    counted: Vec<(u32, u32, u32, f64)>,
    total: f64,
    largest: f64,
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
        let counted: Vec<(u32, u32, u32, f64)> = grouped
            .iter()
            .filter(|(_, w)| **w > 0.)
            .map(|(&(n, tx, x), &w)| (n, tx, x, w))
            .collect();
        Self {
            grouped,
            counted,
            total,
            largest,
        }
    }
    fn mean_cost(&self, p: Parameters) -> f64 {
        // A pooled ratio that underflows to zero adds nothing and is skipped.
        -self
            .counted
            .iter()
            .map(|&(n, tx, x, w)| {
                w * likelihood(
                    p,
                    History {
                        opportunities: n,
                        last_repeat_opportunity: tx,
                        repeat_purchases: x,
                        weight: w,
                    },
                )
            })
            .sum::<f64>()
            / self.total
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
/// distinct histories with their pooled weights: at [`Fit::parameters`] it equals
/// [`Fit::search_log_likelihood`] bit for bit, and equals [`Fit::log_likelihood`] when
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
    pooled.total_log_likelihood(pooled.mean_cost(p))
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
/// Under the default `4,000,000,000`-step ceiling, realistic synthetic multi-year bases succeed
/// while `sum(n - tx)` over distinct histories stays below about 2.7 million; larger bases
/// spend the budget and refuse. A synthetic `100,000 × 730` base (`sum(n - tx) = 5,065,752`),
/// generated for this measurement and not a fixture base, refused after about 2 minutes; pool
/// observation periods (for example daily into weekly) or call [`fit_with_options`] with a
/// larger budget (such as `FitOptions::new(16_000_000_000)`). Histories of weight zero or with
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
    let mut budget = WorkBudget::new(options.max_work_steps);
    let (mut solution, _) = optimizer::try_minimize_counted(&starts, SEARCH_BOX, |z| {
        budget.charge_steps(recurrence_per_evaluation)?;
        budget.record_evaluation();
        Ok(pooled.mean_cost(Parameters::from_log(z)))
    })?;
    let mut search_log_likelihood = pooled.total_log_likelihood(solution.cost)?;
    let mut stopped = solution.converged;
    let is_identified = identified(&pooled.counted);
    let (kept_limit, screen_outcome, wall) = if is_identified {
        let mut kernel = limits::Kernel::with_budget(&pooled.counted, pooled.total, budget);
        let mut fitted = limits::fit_limits(&mut kernel, &pooled.counted, solution.x)?;
        // Primary multi-start trust-region Newton search (`limits+newton16`): replaces the Nelder-Mead end only
        // when it improves the weighted mean log likelihood by more than `KEEP_MARGIN * (1 + |f0|)`.
        let f0 = kernel.mean(limits::Family::FULL, solution.x)?;
        if let Some(best) = limits::primary_search(&mut kernel, solution.x, &fitted)?
            && (!f0.is_finite() || best.value > f0 + KEEP_MARGIN * (1. + f0.abs()))
        {
            solution.x = best.x;
            kernel
                .budget_mut()
                .charge_steps(recurrence_per_evaluation)?;
            kernel.budget_mut().record_evaluation();
            let eval_cost = pooled.mean_cost(Parameters::from_log(best.x));
            solution.cost = if eval_cost.is_finite() {
                eval_cost
            } else {
                -best.value
            };
            stopped = best.settled;
            search_log_likelihood = pooled.total_log_likelihood(solution.cost)?;
            limits::refine_limits(&mut fitted, &mut kernel, solution.x)?;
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
    /// Parameters where the kept search stopped (either the initial Nelder–Mead search or, when it improves the
    /// weighted mean log likelihood by more than `1e-10 (1 + |l|)`, the multi-start trust-region Newton search),
    /// under every status; read [`Fit::status`] before using them. They are estimates under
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
    /// that every customer has the same one. A shape at `e^12` itself, the bound, gives the status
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
        assert!(at_default.check_steps(DEFAULT_FIT_WORK_STEPS).is_ok());
        assert!(at_default.check_steps(DEFAULT_FIT_WORK_STEPS + 1).is_err());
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
        let (solution, _) = optimizer::try_minimize_counted(&starts, SEARCH_BOX, |z| {
            nm_budget.charge_steps(per_eval)?;
            nm_budget.record_evaluation();
            Ok::<f64, crate::Error>(pooled.mean_cost(Parameters::from_log(z)))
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
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgbb_limit_forecast_checks.rs"]
mod limit_forecast_checks;
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgbb_status_checks.rs"]
mod status_checks;
