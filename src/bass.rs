//! Bass new-product diffusion model, nonlinear least-squares estimation, and purchase-intent
//! adjustment.
//!
//! This module implements:
//!
//! - The continuous and discrete forward Bass diffusion curves and peak analytics
//!   ([`BassParams`], [`cumulative`], [`rate`], [`incremental`], [`forecast`], [`peak_time`],
//!   [`peak_rate`], [`cumulative_at_peak`]).
//! - Unit-independent nonlinear least-squares estimation on discrete period-by-period incremental
//!   adoptions ([`fit`], [`BassFit`], [`BassStdErrors`]).
//! - Linear adjustment of stated top-box and second-box purchase intentions to estimate trial
//!   market potential ([`IntentAdjustment`], [`adjust_purchase_intent`],
//!   [`estimate_trial_potential`]).
//!
//! # Sources and conventions
//!
//! - F. M. Bass (1969), "A New Product Growth for Model Consumer Durables", *Management Science*
//!   15(5), 215-227. <https://doi.org/10.1287/mnsc.15.5.215>.
//!   Gives the hazard model `f(T) / (1 - F(T)) = p + q F(T)` and instantaneous adoption rate
//!   `S(T) = m f(T)` (p. 217), the closed-form `F(T)`, `f(T)`, `S(T)`, peak time
//!   `T* = ln(q / p) / (p + q)` for `q > p`, peak rate `S(T*)`, and cumulative adoptions at peak
//!   `Y(T*)` (p. 218), and the discrete quadratic analog used for initial parameter estimates
//!   (p. 219). Bass writes `S(T)` and `T`, while this crate uses `s(t)` and `t`.
//! - V. Srinivasan and C. H. Mason (1986), "Nonlinear Least Squares Estimation of New Product
//!   Diffusion Models", *Marketing Science* 5(2), 169-178.
//!   <https://doi.org/10.1287/mksc.5.2.169>.
//!   This crate fits period increments by nonlinear least squares, their equation (1) on p. 170:
//!   `x_i = m [F(t_i) - F(t_{i-1})] + u_i` with an additive error and `t_i = i` (p. 174), and estimates
//!   the standard errors from the
//!   Gauss-Newton / NLS asymptotic covariance `sqrt(diag(s^2 (J^T J)^{-1}))` with
//!   `s^2 = SSE / (T - 3)`. The paper reports asymptotic standard errors (p. 171; Table 1, p. 172)
//!   without printing a formula. This formula, with the mean squared errors of its Table 2
//!   (p. 173), gives its Table 1 values for the three unconstrained fits to the rounding of the
//!   printed estimates. The bound `m <= M` that the paper allows (p. 171, note 5) is not offered
//!   here.
//! - L. F. Jamieson and F. M. Bass (1989), "Adjusting Stated Intention Measures to Predict Trial
//!   Purchase of New Products: A Comparison of Models and Methods", *Journal of Marketing
//!   Research* 26(3), 336-345. <https://doi.org/10.1177/002224378902600307>.
//!   Their equation (1) (pp. 337-338) estimates the share of buyers as the sum over the answers of a
//!   five-point scale of a weight times the share that gave the answer. [`IntentAdjustment`] is this
//!   sum with weights on the two most positive answers only, as in two of the schemes that they
//!   compare (p. 340): `p_adjusted = a * p_definitely + b * p_probably`. Multiplying `p_adjusted` by a
//!   target `market_size` to estimate trial potential `m` is a convention of this crate.
//!
//! # Numerical formulation
//!
//! - **Cancellation-free evaluation:** Cumulative adoption uses `-expm1(-(p + q) t)` and the
//!   `q / p`-free form `p * (1 - exp(-(p + q) t)) / (p + q * exp(-(p + q) t))`, which stays smooth
//!   at `q = 0` and avoids overflow when `q / p` or `(p + q) t` is large. Discrete incremental
//!   adoption evaluates `F(t) - F(t - 1)` through the algebraically identical product
//!   `p (p + q) exp(-(p + q)(t - 1)) (1 - exp(-(p + q))) / ((p + q exp(-(p + q)(t - 1))) (p + q exp(-(p + q) t)))`,
//!   which avoids cancellation in the upper tail where `F(t)` approaches `1`.
//! - **Units in [`fit`].** The solver divides observations by their total and works on
//!   that series. In the model, changing units scales market potential, its standard
//!   error, fitted sales and RMSE with sales, and SSE with the square of that factor.
//!   Rounded inputs, totals or outputs can break this relationship. Small changes to
//!   normalized observations can move a weakly identified fit.
//! - **Estimation algorithm (this crate's choice):** Initial estimates combine the Bass (1969)
//!   ordinary least-squares quadratic with a deterministic multi-start grid over `(p, q)` using
//!   closed-form variable-projection `m*(p, q)`. Selected starts are refined by active-set
//!   Levenberg-Marquardt with analytical Jacobians, backed by a bounded Nelder-Mead fallback
//!   and a final Levenberg-Marquardt polish.
//!
//! ```
//! use marketing::bass::{BassParams, fit, forecast};
//!
//! // Fit a noiseless series that spans the rise and fall of new adoptions.
//! let true_params = BassParams::new(0.0467, 0.4931, 13_879.0)?;
//! let series = forecast(&true_params, 1, 12)?;
//! let fitted = fit(&series)?;
//! assert!(fitted.converged);
//! assert!((fitted.params.p - true_params.p).abs() < 1e-8);
//! assert!((fitted.params.q - true_params.q).abs() < 1e-8);
//! assert!((fitted.params.m - true_params.m).abs() < 1e-4);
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

use crate::Error;
use crate::exact_sum::{ExactSum, centered_squares};
use crate::products::RowSum;

/// Largest admitted number of observed periods in [`fit`].
pub const MAX_OBSERVATIONS: usize = 1_000_000;
/// Largest admitted forecast horizon in [`forecast`].
pub const MAX_HORIZON: usize = 1_000_000;

const INVALID_P: Error =
    Error::invalid("bass: coefficient of innovation p must be finite and positive");
const INVALID_Q: Error =
    Error::invalid("bass: coefficient of imitation q must be finite and nonnegative");
const INVALID_M: Error = Error::invalid("bass: market potential m must be finite and positive");
const INVALID_PQ_SUM: Error = Error::out_of_range("bass: p + q exceeds the largest finite number");
const INVALID_TIME: Error = Error::invalid("bass: time t must be finite and nonnegative");
const INVALID_PERIOD: Error = Error::invalid("bass: discrete period must be at least 1");
const PERIOD_OVERFLOW: Error =
    Error::out_of_range("bass: start_period + horizon overflows period index");
const HORIZON_LIMIT: Error = Error::work_limit("bass: forecast horizon exceeds MAX_HORIZON");
const ALLOCATION: Error = Error::work_limit("bass: could not reserve memory for output");
const RATE_OVERFLOW: Error =
    Error::out_of_range("bass: computed adoption rate exceeds the largest finite number");
const PEAK_TIME_OVERFLOW: Error =
    Error::out_of_range("bass: computed peak time exceeds the largest finite number");
const FIT_TOO_SHORT: Error = Error::invalid("bass: fit requires at least 4 observed periods");
const FIT_TOO_LONG: Error = Error::work_limit("bass: observed series exceeds MAX_OBSERVATIONS");
const FIT_INVALID_VALUE: Error =
    Error::invalid("bass: observed adoptions must be finite and nonnegative");
const FIT_NONPOSITIVE_TOTAL: Error =
    Error::invalid("bass: observed adoptions must have a strictly positive total");
const FIT_OVERFLOW: Error =
    Error::out_of_range("bass: fitted quantities exceed the largest finite number");
const INVALID_INTENT_WEIGHT: Error =
    Error::invalid("bass: purchase-intent weights must be finite and in [0, 1]");
const INVALID_INTENT_PROB: Error =
    Error::invalid("bass: stated purchase-intent proportions must be finite and in [0, 1]");
const INVALID_INTENT_SUM: Error =
    Error::invalid("bass: p_definitely + p_probably must not exceed 1");
const INVALID_MARKET_SIZE: Error =
    Error::invalid("bass: target market size must be finite and positive");
const POTENTIAL_OVERFLOW: Error =
    Error::out_of_range("bass: estimated trial potential exceeds the largest finite number");

/// Parameters of the Bass (1969) new-product diffusion model.
///
/// The model describes adoption in a population of eventual size `m > 0` governed by a
/// coefficient of innovation `p > 0` (external influence) and a coefficient of imitation
/// `q >= 0` (internal influence).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BassParams {
    /// Coefficient of innovation (external influence), `p > 0`.
    pub p: f64,
    /// Coefficient of imitation (internal influence), `q >= 0`.
    pub q: f64,
    /// Market potential (eventual number of adopters), `m > 0`.
    pub m: f64,
}

impl BassParams {
    /// Construct and validate Bass diffusion parameters.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `p <= 0`, `q < 0`,
    /// `m <= 0`, or any parameter is non-finite, and
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `p + q` overflows.
    pub fn new(p: f64, q: f64, m: f64) -> Result<Self, Error> {
        let params = Self { p, q, m };
        params.validate()?;
        Ok(params)
    }

    /// Validate that `p > 0`, `q >= 0`, `m > 0`, all values are finite, and `p + q` is finite.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) on domain violations
    /// and [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `p + q` overflows.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.p.is_finite() || self.p <= 0.0 {
            return Err(INVALID_P);
        }
        if !self.q.is_finite() || self.q < 0.0 {
            return Err(INVALID_Q);
        }
        if !self.m.is_finite() || self.m <= 0.0 {
            return Err(INVALID_M);
        }
        if !(self.p + self.q).is_finite() {
            return Err(INVALID_PQ_SUM);
        }
        Ok(())
    }

    /// Continuous cumulative adoptions `Y(t) = m * F(t)` at time `t >= 0`.
    ///
    /// Uses `F(t) = p * (1 - exp(-(p + q) t)) / (p + q * exp(-(p + q) t))` with `-exp_m1` for
    /// stability at small `(p + q) t`, `q = 0`, and large `(p + q) t`.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid parameters or a negative or nonfinite time.
    /// Returns `OutOfRange` if `p + q` overflows.
    pub fn cumulative(&self, t: f64) -> Result<f64, Error> {
        self.validate()?;
        if !t.is_finite() || t < 0.0 {
            return Err(INVALID_TIME);
        }
        Ok(self.m * bass_f(self.p, self.q, t))
    }

    /// Continuous instantaneous adoption rate `s(t) = m * dF/dt` at time `t >= 0`.
    ///
    /// Evaluates `m * p * ((p + q) / (p + q * exp(-(p + q) t)))^2 * exp(-(p + q) t)`, which
    /// remains accurate for `q = 0` and in the upper tail where `F(t)` rounds to `1`.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid parameters or a negative or nonfinite time.
    /// Returns `OutOfRange` if `p + q` or the result overflows.
    pub fn rate(&self, t: f64) -> Result<f64, Error> {
        self.validate()?;
        if !t.is_finite() || t < 0.0 {
            return Err(INVALID_TIME);
        }
        let s = self.m * bass_pdf(self.p, self.q, t);
        if !s.is_finite() {
            return Err(RATE_OVERFLOW);
        }
        Ok(s)
    }

    /// Discrete incremental adoptions `S(period) = m * [F(period) - F(period - 1)]` for
    /// 1-indexed `period >= 1`.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid parameters or period zero.
    /// Returns `OutOfRange` if `p + q` overflows.
    pub fn incremental(&self, period: usize) -> Result<f64, Error> {
        self.validate()?;
        if period == 0 {
            return Err(INVALID_PERIOD);
        }
        Ok(self.m * bass_delta_f(self.p, self.q, period))
    }

    /// Time of peak instantaneous adoption rate `t*`.
    ///
    /// Equals `ln(q / p) / (p + q)` when `q > p`, and `0.0` when `q <= p`.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid parameters.
    /// Returns `OutOfRange` if `p + q` or the result overflows.
    pub fn peak_time(&self) -> Result<f64, Error> {
        self.validate()?;
        if self.q <= self.p {
            return Ok(0.0);
        }
        let num = if self.q < 2.0 * self.p {
            ((self.q - self.p) / self.p).ln_1p()
        } else {
            self.q.ln() - self.p.ln()
        };
        let t_star = num / (self.p + self.q);
        if !t_star.is_finite() {
            return Err(PEAK_TIME_OVERFLOW);
        }
        Ok(t_star)
    }

    /// Peak instantaneous adoption rate `s(t*)`.
    ///
    /// Equals `m * (p + q)^2 / (4 q)` when `q > p`, and `m * p` when `q <= p`.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid parameters.
    /// Returns `OutOfRange` if `p + q` or the result overflows.
    pub fn peak_rate(&self) -> Result<f64, Error> {
        self.validate()?;
        let rate = if self.q <= self.p {
            self.m * self.p
        } else {
            let ratio = 0.5 + 0.5 * (self.p / self.q);
            let half_pq = 0.5 * self.p + 0.5 * self.q;
            self.m * (ratio * half_pq)
        };
        if !rate.is_finite() {
            return Err(RATE_OVERFLOW);
        }
        Ok(rate)
    }

    /// Cumulative adoptions at the peak time `Y(t*)`.
    ///
    /// Equals `m * (q - p) / (2 q)` when `q > p`, and `0.0` when `q <= p`.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid parameters.
    /// Returns `OutOfRange` if `p + q` overflows.
    pub fn cumulative_at_peak(&self) -> Result<f64, Error> {
        self.validate()?;
        if self.q <= self.p {
            return Ok(0.0);
        }
        let frac = 0.5 * ((self.q - self.p) / self.q);
        Ok(self.m * frac)
    }
}

/// Asymptotic Jacobian-based standard errors for fitted Bass parameters `(p, q, m)`.
///
/// Computed via the standard Gauss-Newton / NLS asymptotic covariance `s^2 (J^T J)^{-1}` with
/// `s^2 = SSE / (T - 3)` to obtain the NLS standard errors advocated by Srinivasan and Mason
/// (1986, p. 171 and Table 1, p. 172).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BassStdErrors {
    /// Asymptotic standard error of the innovation coefficient `p`.
    pub p: f64,
    /// Asymptotic standard error of the imitation coefficient `q`.
    pub q: f64,
    /// Asymptotic standard error of the market potential `m`.
    pub m: f64,
}

/// Result of fitting the Bass diffusion model by nonlinear least squares
/// (Srinivasan and Mason, 1986, equation (1), p. 170).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BassFit {
    /// Fitted Bass parameters `(p, q, m)`.
    pub params: BassParams,
    /// Coefficient of determination, `1 - sse / sst`. When every period has the same adoptions, 1 if `sse` is
    /// zero and 0 otherwise.
    pub r_squared: f64,
    /// Root mean squared error across the observed periods, `sqrt(sse / n)`.
    pub rmse: f64,
    /// Sum of squared residuals across the observed periods.
    pub sse: f64,
    /// Asymptotic Jacobian-based standard errors for `(p, q, m)`, or `None` when `J^T J` is
    /// singular, ill-conditioned, or yields a non-finite standard error.
    pub std_errors: Option<BassStdErrors>,
    /// Fitted incremental adoptions for periods `1..=n`.
    pub fitted: Vec<f64>,
    /// Whether the solver met the stopping and resolution checks in [`fit`].
    /// This does not certify a global minimum.
    pub converged: bool,
}

impl BassFit {
    /// Forecast discrete incremental adoptions starting at 1-indexed `start_period` for
    /// `horizon` periods using the fitted parameters.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`forecast`].
    pub fn forecast(&self, start_period: usize, horizon: usize) -> Result<Vec<f64>, Error> {
        forecast(&self.params, start_period, horizon)
    }

    /// Forecast the next `horizon` discrete periods immediately following the fitted series,
    /// starting at period `self.fitted.len() + 1`.
    ///
    /// A campaign in the last fitted periods can distort the forecast.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`forecast`], or
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `self.fitted.len() + 1`
    /// overflows `usize`.
    pub fn forecast_next(&self, horizon: usize) -> Result<Vec<f64>, Error> {
        let start = self.fitted.len().checked_add(1).ok_or(PERIOD_OVERFLOW)?;
        forecast(&self.params, start, horizon)
    }
}

/// Linear purchase-intention adjustment weights.
///
/// The weighted sum of Jamieson and Bass (1989), equation (1), with a weight of zero on every answer
/// but the two most positive. Over their ten products no set of weights was the best for all
/// (p. 340). Prefer weights that fit your own earlier launches.
///
/// The two weights combine
/// mutually exclusive top-box (`p_definitely`, "definitely will buy") and second-box
/// (`p_probably`, "probably will buy") purchase-intention proportions into an adjusted trial
/// probability:
///
/// `p_adjusted = weight_definitely * p_definitely + weight_probably * p_probably`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IntentAdjustment {
    /// Weight on the top-box ("definitely will buy") proportion, in `[0, 1]`.
    pub weight_definitely: f64,
    /// Weight on the second-box ("probably will buy") proportion, in `[0, 1]`.
    pub weight_probably: f64,
}

impl IntentAdjustment {
    /// Construct and validate linear purchase-intention adjustment weights.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if either weight is
    /// non-finite or outside `[0, 1]`.
    pub fn new(weight_definitely: f64, weight_probably: f64) -> Result<Self, Error> {
        let adj = Self {
            weight_definitely,
            weight_probably,
        };
        adj.validate()?;
        Ok(adj)
    }

    /// Validate that both weights are finite and lie in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if either weight is
    /// non-finite or outside `[0, 1]`.
    pub fn validate(&self) -> Result<(), Error> {
        if !(0.0..=1.0).contains(&self.weight_definitely)
            || !(0.0..=1.0).contains(&self.weight_probably)
        {
            return Err(INVALID_INTENT_WEIGHT);
        }
        Ok(())
    }

    /// Compute the adjusted trial purchase probability
    /// `weight_definitely * p_definitely + weight_probably * p_probably`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the weights or
    /// proportions are outside `[0, 1]`, non-finite, or if `p_definitely + p_probably > 1`.
    pub fn adjusted_probability(&self, p_definitely: f64, p_probably: f64) -> Result<f64, Error> {
        self.validate()?;
        check_intent_proportions(p_definitely, p_probably)?;
        let adjusted = self.weight_definitely * p_definitely + self.weight_probably * p_probably;
        Ok(adjusted.min(1.0))
    }

    /// Estimate trial market potential `m = market_size * p_adjusted` from a target market size
    /// and stated purchase-intention proportions.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the weights,
    /// proportions, or `market_size` (`> 0` and finite) are invalid, or
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the product overflows `f64`.
    pub fn trial_potential(
        &self,
        market_size: f64,
        p_definitely: f64,
        p_probably: f64,
    ) -> Result<f64, Error> {
        if !market_size.is_finite() || market_size <= 0.0 {
            return Err(INVALID_MARKET_SIZE);
        }
        let p_adj = self.adjusted_probability(p_definitely, p_probably)?;
        let potential = market_size * p_adj;
        if !potential.is_finite() {
            return Err(POTENTIAL_OVERFLOW);
        }
        Ok(potential)
    }
}

/// Continuous cumulative adoptions `Y(t) = m * F(t)` at time `t >= 0`.
///
/// Convenience wrapper around [`BassParams::cumulative`].
///
/// # Errors
///
/// Returns the same errors as [`BassParams::cumulative`].
pub fn cumulative(params: &BassParams, t: f64) -> Result<f64, Error> {
    params.cumulative(t)
}

/// Continuous instantaneous adoption rate `s(t) = m * dF/dt` at time `t >= 0`.
///
/// Convenience wrapper around [`BassParams::rate`].
///
/// # Errors
///
/// Returns the same errors as [`BassParams::rate`].
pub fn rate(params: &BassParams, t: f64) -> Result<f64, Error> {
    params.rate(t)
}

/// Discrete incremental adoptions `S(period) = m * [F(period) - F(period - 1)]` for 1-indexed
/// `period >= 1`.
///
/// Convenience wrapper around [`BassParams::incremental`].
///
/// # Errors
///
/// Returns the same errors as [`BassParams::incremental`].
pub fn incremental(params: &BassParams, period: usize) -> Result<f64, Error> {
    params.incremental(period)
}

/// Forecast discrete period-by-period incremental adoptions for `horizon` periods starting at
/// 1-indexed `start_period`.
///
/// Returns `[incremental(start_period), ..., incremental(start_period + horizon - 1)]`. A
/// `horizon` of `0` returns an empty vector once parameters and `start_period >= 1` are validated.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` are invalid or
///   `start_period == 0`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `horizon > MAX_HORIZON` or output
///   memory cannot be reserved.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `p + q` overflows or
///   `start_period + horizon - 1` overflows `usize`.
pub fn forecast(
    params: &BassParams,
    start_period: usize,
    horizon: usize,
) -> Result<Vec<f64>, Error> {
    params.validate()?;
    if start_period == 0 {
        return Err(INVALID_PERIOD);
    }
    if horizon > MAX_HORIZON {
        return Err(HORIZON_LIMIT);
    }
    if horizon == 0 {
        return Ok(Vec::new());
    }
    start_period
        .checked_add(horizon - 1)
        .ok_or(PERIOD_OVERFLOW)?;

    let mut out = Vec::new();
    out.try_reserve_exact(horizon).map_err(|_| ALLOCATION)?;
    for offset in 0..horizon {
        let period = start_period + offset;
        out.push(params.m * bass_delta_f(params.p, params.q, period));
    }
    Ok(out)
}

/// Time of peak instantaneous adoption rate `t*`.
///
/// Convenience wrapper around [`BassParams::peak_time`].
///
/// # Errors
///
/// Returns the same errors as [`BassParams::peak_time`].
pub fn peak_time(params: &BassParams) -> Result<f64, Error> {
    params.peak_time()
}

/// Peak instantaneous adoption rate `s(t*)`.
///
/// Convenience wrapper around [`BassParams::peak_rate`].
///
/// # Errors
///
/// Returns the same errors as [`BassParams::peak_rate`].
pub fn peak_rate(params: &BassParams) -> Result<f64, Error> {
    params.peak_rate()
}

/// Cumulative adoptions at the peak time `Y(t*)`.
///
/// Convenience wrapper around [`BassParams::cumulative_at_peak`].
///
/// # Errors
///
/// Returns the same errors as [`BassParams::cumulative_at_peak`].
pub fn cumulative_at_peak(params: &BassParams) -> Result<f64, Error> {
    params.cumulative_at_peak()
}

/// Adjust stated top-box (`p_definitely`) and second-box (`p_probably`) purchase-intention
/// proportions with the weighted sum
/// `weight_definitely * p_definitely + weight_probably * p_probably` (Jamieson and Bass 1989,
/// equation (1), with weights on two answers).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any weight or
/// proportion is non-finite or outside `[0, 1]`, or if `p_definitely + p_probably > 1`.
pub fn adjust_purchase_intent(
    p_definitely: f64,
    p_probably: f64,
    weight_definitely: f64,
    weight_probably: f64,
) -> Result<f64, Error> {
    IntentAdjustment::new(weight_definitely, weight_probably)?
        .adjusted_probability(p_definitely, p_probably)
}

/// Estimate trial market potential `m = market_size * p_adjusted` from a target market size and
/// stated purchase-intention proportions.
///
/// Computes `p_adjusted` with [`adjust_purchase_intent`] and multiplies by `market_size`, which is
/// a convention of this crate.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `market_size` is
/// non-finite or `<= 0`, if any weight or proportion is non-finite or outside `[0, 1]`, or if
/// `p_definitely + p_probably > 1`; and [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange)
/// if the product overflows `f64`.
pub fn estimate_trial_potential(
    market_size: f64,
    p_definitely: f64,
    p_probably: f64,
    weight_definitely: f64,
    weight_probably: f64,
) -> Result<f64, Error> {
    IntentAdjustment::new(weight_definitely, weight_probably)?.trial_potential(
        market_size,
        p_definitely,
        p_probably,
    )
}

fn check_intent_proportions(p_definitely: f64, p_probably: f64) -> Result<(), Error> {
    if !(0.0..=1.0).contains(&p_definitely) || !(0.0..=1.0).contains(&p_probably) {
        return Err(INVALID_INTENT_PROB);
    }
    if p_definitely + p_probably > 1.0 {
        return Err(INVALID_INTENT_SUM);
    }
    Ok(())
}

/// Cumulative Bass adoption fraction `F(t)` for valid `p > 0`, `q >= 0`, `t >= 0`.
fn bass_f(p: f64, q: f64, t: f64) -> f64 {
    if t == 0.0 {
        return 0.0;
    }
    let u = (p + q) * t;
    if !u.is_finite() {
        return 1.0;
    }
    let em = (-u).exp();
    let one_minus_em = -(-u).exp_m1();
    if q == 0.0 {
        return one_minus_em;
    }
    let q_em = q * em;
    if em < f64::MIN_POSITIVE || (p < f64::MIN_POSITIVE && q_em < f64::MIN_POSITIVE) {
        return one_minus_em / (1.0 + (q.ln() - p.ln() - u).exp());
    }
    let denom = p + q_em;
    if denom.is_finite() {
        (p / denom) * one_minus_em
    } else {
        let half_denom = 0.5 * p + 0.5 * q_em;
        ((0.5 * p) / half_denom) * one_minus_em
    }
}

/// Instantaneous Bass adoption density `f(t) = dF/dt` for valid `p > 0`, `q >= 0`, `t >= 0`.
fn bass_pdf(p: f64, q: f64, t: f64) -> f64 {
    let r = p + q;
    let u = r * t;
    if !u.is_finite() {
        return 0.0;
    }
    let em = (-u).exp();
    let q_em = q * em;
    if em < f64::MIN_POSITIVE || (p < f64::MIN_POSITIVE && q_em < f64::MIN_POSITIVE) {
        // q exp(-u) / p can still be near one even when exp(-u) rounds to zero.
        let log_den = (q.ln() - p.ln() - u).exp().ln_1p();
        return (2.0 * r.ln() - p.ln() - u - 2.0 * log_den).exp();
    }
    if q == 0.0 {
        return p * em;
    }
    let denom = p + q_em;
    if denom.is_finite() {
        let ratio = r / denom;
        let direct = p * ratio * (ratio * em);
        if direct.is_finite() {
            return direct;
        }
        (p.ln() + 2.0 * r.ln() - u - 2.0 * denom.ln()).exp()
    } else {
        let half_denom = 0.5 * p + 0.5 * q_em;
        let half_r = 0.5 * r;
        let ratio = half_r / half_denom;
        let direct = p * ratio * (ratio * em);
        if direct.is_finite() {
            direct
        } else {
            (p.ln() + 2.0 * half_r.ln() - u - 2.0 * half_denom.ln()).exp()
        }
    }
}

/// Cancellation-free incremental adoption fraction `F(period) - F(period - 1)` for `period >= 1`.
fn bass_delta_f(p: f64, q: f64, period: usize) -> f64 {
    let t = period as f64;
    let r = p + q;
    let u_prev = r * (t - 1.0);
    if !u_prev.is_finite() {
        return 0.0;
    }
    let e_prev = (-u_prev).exp();
    let one_minus_er = -(-r).exp_m1();
    if q == 0.0 {
        return e_prev * one_minus_er;
    }
    let e_curr = (-r * t).exp();
    if e_curr < f64::MIN_POSITIVE && (e_prev < f64::MIN_POSITIVE || p < 1e-12) {
        let log_ratio = q.ln() - p.ln();
        let log_d = |u: f64| {
            let v = log_ratio - u;
            v.max(0.0) + (-v.abs()).exp().ln_1p()
        };
        return (r.ln() - p.ln() - u_prev + one_minus_er.ln() - log_d(u_prev) - log_d(r * t)).exp();
    }
    let d_prev = p + q * e_prev;
    let d_curr = p + q * e_curr;
    if d_prev.is_finite() && d_curr.is_finite() {
        let factor1 = p / d_curr;
        let factor2 = (r * e_prev) / d_prev;
        if factor2.is_finite() {
            factor1 * factor2 * one_minus_er
        } else {
            (p.ln() + r.ln() - u_prev + one_minus_er.ln() - d_prev.ln() - d_curr.ln()).exp()
        }
    } else {
        let hp = 0.5 * p;
        let hq = 0.5 * q;
        let hd_prev = hp + hq * e_prev;
        let hd_curr = hp + hq * e_curr;
        let hr = hp + hq;
        (hp / hd_curr) * ((hr * e_prev) / hd_prev) * one_minus_er
    }
}

/// Evaluates `u - (1 - exp(-u))` accurately for all `u >= 0`.
fn u_minus_one_minus_exp_neg(u: f64) -> f64 {
    if u < 1e-3 {
        let u2 = u * u;
        u2 * (0.5 - u * (1.0 / 6.0 - u * (1.0 / 24.0 - u * (1.0 / 120.0 - u / 720.0))))
    } else {
        u + (-u).exp_m1()
    }
}

/// Evaluates `(dF(t)/dp, dF(t)/dq)` for `t >= 0`, `p > 0`, `q >= 0`.
fn bass_f_partials(p: f64, q: f64, t: f64) -> (f64, f64) {
    if t == 0.0 {
        return (0.0, 0.0);
    }
    let r = p + q;
    let u = r * t;
    if !u.is_finite() {
        return (0.0, 0.0);
    }
    let em = (-u).exp();
    if em == 0.0 {
        return (0.0, 0.0);
    }
    let one_minus_em = -(-u).exp_m1();
    let u_diff = u_minus_one_minus_exp_neg(u);
    if q == 0.0 {
        // dF/dp = t * exp(-p t), dF/dq = exp(-p t) * (p t - (1 - exp(-p t))) / p
        return (t * em, (em * u_diff) / p);
    }
    let denom = p + q * em;
    let inv_d = 1.0 / denom;
    let inv_d2 = inv_d * inv_d;
    let df_dp = em * (q * one_minus_em + p * u) * inv_d2;
    let df_dq = (p * em * u_diff) * inv_d2;
    (df_dp, df_dq)
}

// ============================================================================
// Estimation (Srinivasan & Mason, 1986, equation (1), p. 170)
// ============================================================================

const P_MIN: f64 = 1e-12;
const P_MAX: f64 = 1e3;
const Q_MAX: f64 = 1e3;
const M_SCALED_MIN: f64 = 1e-6;
const M_SCALED_MAX: f64 = 1e8;

/// Fit the Bass (1969) diffusion model to period-by-period incremental adoption counts using
/// nonlinear least squares (Srinivasan and Mason, 1986, equation (1), p. 170).
///
/// The sums for fitted sales, squared errors and the equations for the search
/// keep rounding remainders over the periods.
///
/// The input `adoptions` holds discrete incremental adoptions `S(1), S(2), ..., S(T)` for
/// consecutive equal-length periods. Internally the series is normalized by its total before
/// initialization, optimization and covariance estimation. Rescaling sales can change
/// the rounded normalized series and hence the parameter estimates and convergence.
///
/// A constant series cannot establish convergence, also when
/// [only rounding](crate::panel#predictor-precision) makes its values differ. When residual error
/// covers all the variation in the normalized observations, the solver
/// also checks a feasible, nearly constant Bass curve. If that curve fits
/// better, `converged` is false. The returned parameters and diagnostics
/// still describe the solver's estimate.
///
/// When the best innovation rate is within a relative `1e-8` of its lower bound
/// `1e-12`, the solver also fixes it at that bound and takes 64 ternary search steps
/// around the current imitation rate. Each trial uses the bounded least-squares market
/// size for that pair of rates. Only a smaller residual sum of squares replaces the
/// estimate. The projected gradient decides convergence after this local search.
///
/// A campaign in the last periods can distort the market size and the forecast. Leave out its extra sales, or wait
/// until it is over.
///
/// The standard errors treat the periods as independent and rely on many of them. With 5% noise, an interval for the
/// market potential from Student's t with `T - 3` degrees of freedom left out the true value in 11% of simulated
/// markets with 6 periods and in 9% with 8, at a level of 95%. These markets had `p = 0.02` and `q = 0.4`; the shares
/// change with the curve. Adoptions that lie on a Bass curve, such as calculated
/// ones, have standard errors of zero or close to it. These come from the formula and do not show how sure the curve
/// is.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `adoptions.len() < 4`, any
///   observation is negative or non-finite, or the total adoption count is zero.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `adoptions.len() > MAX_OBSERVATIONS`
///   or required memory cannot be reserved.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the total or a rescaled fitted
///   quantity overflows `f64`.
pub fn fit(adoptions: &[f64]) -> Result<BassFit, Error> {
    let n = adoptions.len();
    if n < 4 {
        return Err(FIT_TOO_SHORT);
    }
    if n > MAX_OBSERVATIONS {
        return Err(FIT_TOO_LONG);
    }

    let mut max_val = 0.0_f64;
    for &y in adoptions {
        if !y.is_finite() || y < 0.0 {
            return Err(FIT_INVALID_VALUE);
        }
        if y > max_val {
            max_val = y;
        }
    }
    if max_val <= 0.0 {
        return Err(FIT_NONPOSITIVE_TOTAL);
    }

    // Sales that rounding alone moves are fitted as the one value they stand for.
    let level = crate::close_fit::level(adoptions);
    let is_constant = level.is_some();
    max_val = level.unwrap_or(max_val);

    // Scale by the total, which removes a common factor up to rounding.
    let mut y_scaled = Vec::new();
    y_scaled.try_reserve_exact(n).map_err(|_| ALLOCATION)?;
    let mut ratios = ExactSum::new();
    for &y in adoptions {
        let ratio = level.unwrap_or(y) / max_val;
        ratios.add(ratio);
        y_scaled.push(ratio);
    }
    let norm_sum = ratios.sum("Bass adoption total exceeds finite range")?;
    let total = norm_sum * max_val;
    if !total.is_finite() || total <= 0.0 {
        return Err(FIT_OVERFLOW);
    }
    for v in &mut y_scaled {
        *v /= norm_sum;
    }

    let (best_p, best_q, best_m_scaled, _, mut converged) =
        solve_scaled_nls(&y_scaled, is_constant)?;

    let m = best_m_scaled * total;
    if !m.is_finite() || m <= 0.0 {
        return Err(FIT_OVERFLOW);
    }
    let params = BassParams::new(best_p, best_q, m)?;

    let mut fitted = Vec::new();
    fitted.try_reserve_exact(n).map_err(|_| ALLOCATION)?;
    let mut sse_scaled = RowSum::default();
    let mean_scaled = 1.0 / (n as f64);
    // Subtract the level before scaling. A small error in the normalization,
    // repeated in every row, can dwarf the variation of a nearly flat series.
    let sst_scaled = if is_constant {
        0.0
    } else {
        let mean = total / n as f64;
        centered_squares(
            adoptions.iter().map(|&y| (y - mean) / total),
            "Bass variation exceeds finite range",
        )?
    };
    for (idx, &ys) in y_scaled.iter().enumerate() {
        let df = bass_delta_f(best_p, best_q, idx + 1);
        let y_hat_scaled = best_m_scaled * df;
        let diff = ys - y_hat_scaled;
        sse_scaled.add(diff * diff);
        let y_hat = y_hat_scaled * total;
        if !y_hat.is_finite() {
            return Err(FIT_OVERFLOW);
        }
        fitted.push(y_hat);
    }
    let sse_scaled = sse_scaled.total();
    // A small absolute gradient can hide a residual larger than the
    // entire signal. For p = q, F(t) = tanh(pt), so the first increments
    // approach m*p. Start at the rate giving the mean 1/n at the market
    // cap, then minimize over m within its bounds.
    if converged && sse_scaled >= sst_scaled {
        let p = (mean_scaled / M_SCALED_MAX).max(P_MIN);
        if sst_scaled == 0.0
            || optimal_m_scaled(&y_scaled, p, p).is_some_and(|(_, loss)| loss < sse_scaled)
        {
            converged = false;
        }
    }

    let r_squared = if sst_scaled > 0.0 {
        1.0 - sse_scaled / sst_scaled
    } else if sse_scaled == 0.0 {
        1.0
    } else {
        0.0
    };
    let rmse = (sse_scaled / (n as f64)).sqrt() * total;
    let sse = sse_scaled * total * total;
    if !rmse.is_finite() || !sse.is_finite() {
        return Err(FIT_OVERFLOW);
    }

    let std_errors = compute_std_errors(n, best_p, best_q, best_m_scaled, sse_scaled, total);

    Ok(BassFit {
        params,
        r_squared,
        rmse,
        sse,
        std_errors,
        fitted,
        converged,
    })
}

/// Compute asymptotic Jacobian-based standard errors on the scaled problem and map `se_m` back.
fn compute_std_errors(
    n: usize,
    p: f64,
    q: f64,
    m_scaled: f64,
    sse_scaled: f64,
    total: f64,
) -> Option<BassStdErrors> {
    let dof = (n - 3) as f64;
    let s2_scaled = sse_scaled / dof;
    if !s2_scaled.is_finite() || s2_scaled < 0.0 {
        return None;
    }

    let mut jtj = [RowSum::default(); 9];
    let mut prev_fp = 0.0_f64;
    let mut prev_fq = 0.0_f64;
    for t in 1..=n {
        let (curr_fp, curr_fq) = bass_f_partials(p, q, t as f64);
        let df = bass_delta_f(p, q, t);
        let jp = m_scaled * (curr_fp - prev_fp);
        let jq = m_scaled * (curr_fq - prev_fq);
        let jm = df;
        prev_fp = curr_fp;
        prev_fq = curr_fq;

        let row = [jp, jq, jm];
        for i in 0..3 {
            for j in 0..=i {
                jtj[i * 3 + j].add(row[i] * row[j]);
            }
        }
    }
    let mut jtj = jtj.map(RowSum::total);
    jtj[1] = jtj[3];
    jtj[2] = jtj[6];
    jtj[5] = jtj[7];

    let solver = crate::cholesky::solver(3, &jtj).ok()?;
    let inv = solver.inverse();
    let var_p = s2_scaled * inv[0];
    let var_q = s2_scaled * inv[4];
    let var_m_scaled = s2_scaled * inv[8];
    if var_p < 0.0 || var_q < 0.0 || var_m_scaled < 0.0 {
        return None;
    }
    let se_p = var_p.sqrt();
    let se_q = var_q.sqrt();
    let se_m = var_m_scaled.sqrt() * total;
    if se_p.is_finite() && se_q.is_finite() && se_m.is_finite() {
        Some(BassStdErrors {
            p: se_p,
            q: se_q,
            m: se_m,
        })
    } else {
        None
    }
}

/// Optimal linear market potential `m*(p, q)` minimizing `sum (y_t - m * Delta F_t)^2`.
fn optimal_m_scaled(y_scaled: &[f64], p: f64, q: f64) -> Option<(f64, f64)> {
    let mut changes = Vec::with_capacity(y_scaled.len());
    let mut num = RowSum::default();
    let mut den = RowSum::default();
    for (idx, &y) in y_scaled.iter().enumerate() {
        let df = bass_delta_f(p, q, idx + 1);
        changes.push(df);
        num.add(y * df);
        den.add(df * df);
    }
    let num = num.total();
    let den = den.total();
    if den <= 0.0 || !num.is_finite() || !den.is_finite() {
        return None;
    }
    let m = (num / den).clamp(M_SCALED_MIN, M_SCALED_MAX);
    let mut sse = RowSum::default();
    for (&df, &y) in changes.iter().zip(y_scaled) {
        let r = m * df - y;
        sse.add(r * r);
    }
    let sse = sse.total();
    if sse.is_finite() {
        Some((m, sse))
    } else {
        None
    }
}

/// Evaluate scaled SSE at `(p, q, m)`.
fn eval_sse(y_scaled: &[f64], p: f64, q: f64, m: f64) -> f64 {
    let mut sse = RowSum::default();
    for (idx, &y) in y_scaled.iter().enumerate() {
        let r = m * bass_delta_f(p, q, idx + 1) - y;
        sse.add(r * r);
    }
    sse.total()
}

/// Bass (1969) discrete OLS initial estimate from `S(t) = a + b Y(t-1) + c Y(t-1)^2`, the same
/// regression as Srinivasan and Mason (1986, equation (2), p. 171), who suggest it for starting values.
fn ols_initial_estimate(y_scaled: &[f64]) -> Option<[f64; 3]> {
    let mut xtx = [[RowSum::default(); 3]; 3];
    let mut xty = [RowSum::default(); 3];
    let mut cumulative = RowSum::default();
    for &s in y_scaled {
        let cum = cumulative.total();
        let row = [1.0, cum, cum * cum];
        for i in 0..3 {
            xty[i].add(row[i] * s);
            for j in 0..3 {
                xtx[i][j].add(row[i] * row[j]);
            }
        }
        cumulative.add(s);
    }
    let beta = solve_3x3(
        xtx.map(|row| row.map(RowSum::total)),
        xty.map(RowSum::total),
    )?;
    let (a, b, c) = (beta[0], beta[1], beta[2]);
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || a <= 0.0 {
        return None;
    }
    if c < -1e-12 {
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 || !disc.is_finite() {
            return None;
        }
        let m = (-b - disc.sqrt()) / (2.0 * c);
        let p = a / m;
        let q = -c * m;
        if p.is_finite()
            && q.is_finite()
            && m.is_finite()
            && (P_MIN..=P_MAX).contains(&p)
            && (0.0..=Q_MAX).contains(&q)
            && (M_SCALED_MIN..=M_SCALED_MAX).contains(&m)
        {
            return Some([p, q, m]);
        }
    } else if b < -1e-12 {
        // Nearly linear decay (q ≈ 0): S(t) ≈ p*m - p*Y(t-1)
        let p = -b;
        let m = a / p;
        if (P_MIN..=P_MAX).contains(&p) && (M_SCALED_MIN..=M_SCALED_MAX).contains(&m) {
            return Some([p, 0.0, m]);
        }
    }
    None
}

/// Build OLS + multi-start candidates, run active-set LM from top candidates, and apply
/// Nelder-Mead fallback + final LM polish.
fn solve_scaled_nls(
    y_scaled: &[f64],
    is_constant: bool,
) -> Result<(f64, f64, f64, f64, bool), Error> {
    let n = y_scaled.len() as f64;
    let mut starts: Vec<[f64; 3]> = Vec::new();

    if let Some(ols) = ols_initial_estimate(y_scaled) {
        starts.push(ols);
        if let Some((m_opt, _)) = optimal_m_scaled(y_scaled, ols[0], ols[1]) {
            starts.push([ols[0], ols[1], m_opt]);
        }
    }

    // Standard multi-start grid over (p, q) with closed-form variable-projection m*(p, q).
    // Include small innovation rates down to 1e-6 so delayed-takeoff series do not stall in a
    // higher-p local minimum.
    let p_grid = [1e-6, 1e-5, 1e-4, 0.0005, 0.003, 0.01, 0.03, 0.1, 0.3, 0.8];
    let q_grid = [0.0, 0.05, 0.2, 0.4, 0.8, 1.5];
    let mut grid_candidates: Vec<(f64, [f64; 3])> = Vec::new();

    for &p in &p_grid {
        for &q in &q_grid {
            if let Some((m, sse)) = optimal_m_scaled(y_scaled, p, q) {
                grid_candidates.push((sse, [p, q, m]));
            }
        }
    }

    // Time-scaled grid points so long monthly/weekly series (large n) also start near the valley.
    if n > 20.0 {
        let scaled_pairs = [
            (0.05 / n, 4.0 / n),
            (0.2 / n, 6.0 / n),
            (0.5 / n, 3.0 / n),
            (1.0 / n, 1.5 / n),
            (2.0 / n, 0.0),
            (0.1 / n, 10.0 / n),
        ];
        for &(p, q) in &scaled_pairs {
            let p_clamped = p.clamp(P_MIN, P_MAX);
            let q_clamped = q.clamp(0.0, Q_MAX);
            if let Some((m, sse)) = optimal_m_scaled(y_scaled, p_clamped, q_clamped) {
                grid_candidates.push((sse, [p_clamped, q_clamped, m]));
            }
        }
    }

    grid_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Keep OLS starts plus the top 8 grid starts and the best q = 0 grid start.
    for &(_, pt) in grid_candidates.iter().take(8) {
        starts.push(pt);
    }
    if let Some(&(_, q0_pt)) = grid_candidates.iter().find(|(_, pt)| pt[1] == 0.0) {
        starts.push(q0_pt);
    }

    let mut best_pt = [0.03, 0.3, 1.0];
    let mut best_sse = f64::INFINITY;
    let mut best_grad = f64::INFINITY;
    let mut best_conv = false;

    for start in starts {
        let (pt, sse, conv) = levenberg_marquardt(y_scaled, start);
        let grad = projected_grad_norm(y_scaled, pt[0], pt[1], pt[2]);
        let sse_tie = best_sse.is_finite()
            && (sse - best_sse).abs() <= 4.0 * f64::EPSILON * best_sse.max(1e-30);
        let better = if sse_tie {
            (conv && !best_conv) || (conv == best_conv && grad < best_grad)
        } else {
            sse < best_sse
        };
        if better {
            best_pt = pt;
            best_sse = sse;
            best_grad = grad;
            best_conv = conv;
        }
    }

    // Nelder-Mead fallback when LM did not converge (or to escape flat ridges), followed by LM polish.
    if !best_conv {
        let (nm_pt, nm_sse, nm_conv) = nelder_mead_fallback(y_scaled, best_pt);
        if nm_sse < best_sse {
            best_pt = nm_pt;
            best_sse = nm_sse;
            best_conv = nm_conv;
        }
        let (pol_pt, pol_sse, pol_conv) = levenberg_marquardt(y_scaled, best_pt);
        if pol_sse <= best_sse {
            best_pt = pol_pt;
            best_sse = pol_sse;
            best_conv = pol_conv || best_conv;
        }
    }

    // A step clipped at p_min can shrink the simplex while q and m
    // are still moving. Profile out m and minimize along that face.
    if best_pt[0] <= P_MIN * (1.0 + 1e-8) {
        let mut lo = best_pt[1] * 0.9;
        let mut hi = (best_pt[1] * 1.1 + 1e-6).min(Q_MAX);
        let profile = |q| optimal_m_scaled(y_scaled, P_MIN, q).unwrap_or((1.0, f64::INFINITY));
        for _ in 0..64 {
            let q1 = lo + (hi - lo) / 3.0;
            let q2 = hi - (hi - lo) / 3.0;
            let (m1, s1) = profile(q1);
            let (m2, s2) = profile(q2);
            if s1 <= s2 {
                hi = q2;
            } else {
                lo = q1;
            }
            for (q, m, s) in [(q1, m1, s1), (q2, m2, s2)] {
                if s < best_sse {
                    best_sse = s;
                    best_pt = [P_MIN, q, m];
                }
            }
        }
        best_conv = projected_grad_norm(y_scaled, best_pt[0], best_pt[1], best_pt[2])
            <= 1e-9 * (1.0 + best_sse) * (y_scaled.len() as f64).sqrt();
    }

    // A constant positive incremental series has no finite Bass least-squares minimizer
    // (SSE approaches zero only in the degenerate limit p, q -> 0, m -> infinity with p * m = S).
    // Exact equality is checked on the raw input adoptions before scaling.

    // Detect non-identified boundary blow-ups (m -> infinity or p/q at hard caps).
    let at_upper_cap = best_pt[2] >= M_SCALED_MAX * 0.99
        || best_pt[0] >= P_MAX * 0.99
        || best_pt[1] >= Q_MAX * 0.99;
    let converged = best_conv && !at_upper_cap && !is_constant && best_sse.is_finite();

    Ok((best_pt[0], best_pt[1], best_pt[2], best_sse, converged))
}

/// Projected scaled gradient infinity-norm at `(p, q, m)`.
fn projected_grad_norm(y_scaled: &[f64], p: f64, q: f64, m: f64) -> f64 {
    let mut g = [RowSum::default(); 3];
    let mut prev_fp = 0.0_f64;
    let mut prev_fq = 0.0_f64;
    for (idx, &y) in y_scaled.iter().enumerate() {
        let t = idx + 1;
        let (curr_fp, curr_fq) = bass_f_partials(p, q, t as f64);
        let df = bass_delta_f(p, q, t);
        let res = m * df - y;
        g[0].add(m * (curr_fp - prev_fp) * res);
        g[1].add(m * (curr_fq - prev_fq) * res);
        g[2].add(df * res);
        prev_fp = curr_fp;
        prev_fq = curr_fq;
    }
    let g = g.map(RowSum::total);
    let q_active = q == 0.0 && g[1] >= 0.0;
    let g0 = if p == P_MIN && g[0] >= 0.0 {
        0.0
    } else {
        (g[0] * p.max(1e-6)).abs()
    };
    let g1 = if q_active {
        0.0
    } else {
        (g[1] * q.max(1e-6)).abs()
    };
    let g2 = (g[2] * m.max(1e-6)).abs();
    g0.max(g1).max(g2)
}

/// Active-set Levenberg-Marquardt optimizer on `(p, q, m_scaled)` with `p > 0`, `q >= 0`, `m > 0`.
fn levenberg_marquardt(y_scaled: &[f64], start: [f64; 3]) -> ([f64; 3], f64, bool) {
    let n = y_scaled.len();
    let mut x = [
        start[0].clamp(P_MIN, P_MAX),
        start[1].clamp(0.0, Q_MAX),
        start[2].clamp(M_SCALED_MIN, M_SCALED_MAX),
    ];
    let mut sse = eval_sse(y_scaled, x[0], x[1], x[2]);
    let mut lambda = 1e-3_f64;
    let mut converged = false;

    for _iter in 0..400 {
        if sse <= 1e-30 {
            converged = true;
            break;
        }

        // Accumulate J^T J and g = J^T r.
        let mut a = [[RowSum::default(); 3]; 3];
        let mut g = [RowSum::default(); 3];
        let mut prev_fp = 0.0_f64;
        let mut prev_fq = 0.0_f64;
        for (idx, &y) in y_scaled.iter().enumerate() {
            let t = idx + 1;
            let (curr_fp, curr_fq) = bass_f_partials(x[0], x[1], t as f64);
            let df = bass_delta_f(x[0], x[1], t);
            let res = x[2] * df - y;
            let jrow = [x[2] * (curr_fp - prev_fp), x[2] * (curr_fq - prev_fq), df];
            prev_fp = curr_fp;
            prev_fq = curr_fq;

            for i in 0..3 {
                g[i].add(jrow[i] * res);
                for j in i..3 {
                    a[i][j].add(jrow[i] * jrow[j]);
                }
            }
        }

        let g = g.map(RowSum::total);
        let mut a = a.map(|row| row.map(RowSum::total));
        a[1][0] = a[0][1];
        a[2][0] = a[0][2];
        a[2][1] = a[1][2];
        // Projected gradient norm check (active bound at q == 0 when g[1] >= 0).
        let q_active = x[1] == 0.0 && g[1] >= 0.0;
        let g_proj = [
            g[0] * x[0].max(1e-6),
            if q_active { 0.0 } else { g[1] * x[1].max(1e-6) },
            g[2] * x[2].max(1e-6),
        ];
        let grad_norm = g_proj[0].abs().max(g_proj[1].abs()).max(g_proj[2].abs());
        if grad_norm <= 1e-14 * (1.0 + sse) {
            converged = true;
            break;
        }

        let mut accepted = false;
        let mut step_small = false;

        for _attempt in 0..25 {
            let delta = if q_active {
                // Solve 2x2 damped normal equations on (p, m) holding q = 0.
                let d0 = a[0][0].max(1e-12);
                let d2 = a[2][2].max(1e-12);
                let m00 = a[0][0] + lambda * d0;
                let m02 = a[0][2];
                let m22 = a[2][2] + lambda * d2;
                let det = m00 * m22 - m02 * m02;
                if !det.is_finite() || det.abs() <= 1e-30 {
                    lambda *= 10.0;
                    continue;
                }
                let dp = (-g[0] * m22 + g[2] * m02) / det;
                let dm = (-g[2] * m00 + g[0] * m02) / det;
                [dp, 0.0, dm]
            } else {
                let mut damped = a;
                for i in 0..3 {
                    damped[i][i] += lambda * a[i][i].max(1e-12);
                }
                let rhs = [-g[0], -g[1], -g[2]];
                let Some(d) = solve_3x3(damped, rhs) else {
                    lambda *= 10.0;
                    continue;
                };
                d
            };

            let cand_p = x[0] + delta[0];
            let cand_q = (x[1] + delta[1]).max(0.0);
            let cand_m = x[2] + delta[2];

            if !cand_p.is_finite()
                || !cand_q.is_finite()
                || !cand_m.is_finite()
                || !(P_MIN..=P_MAX).contains(&cand_p)
                || cand_q > Q_MAX
                || !(M_SCALED_MIN..=M_SCALED_MAX).contains(&cand_m)
            {
                lambda *= 5.0;
                if lambda > 1e16 {
                    break;
                }
                continue;
            }

            let cand_sse = eval_sse(y_scaled, cand_p, cand_q, cand_m);
            let improves = if cand_sse.is_finite() && cand_sse < sse {
                true
            } else if cand_sse.is_finite() && cand_sse <= sse * (1.0 + 4.0 * f64::EPSILON) {
                let cand_grad = projected_grad_norm(y_scaled, cand_p, cand_q, cand_m);
                cand_grad < 0.5 * grad_norm
            } else {
                false
            };
            if improves {
                let rel_step = (cand_p - x[0]).abs() / x[0].max(1e-12);
                let rel_step = rel_step.max((cand_q - x[1]).abs() / x[1].max(1e-6));
                let rel_step = rel_step.max((cand_m - x[2]).abs() / x[2].max(1e-12));
                let rel_sse = (sse - cand_sse) / sse.max(1e-30);

                x = [cand_p, cand_q, cand_m];
                sse = cand_sse;
                lambda = (lambda / 3.0).max(1e-15);
                accepted = true;
                if rel_step < 1e-13 && rel_sse < 1e-15 {
                    step_small = true;
                }
                break;
            }
            lambda *= 5.0;
            if lambda > 1e16 {
                break;
            }
        }

        if step_small {
            converged = true;
            break;
        }
        if !accepted {
            // Check whether we are already stationary (step rejected due to numerical floor).
            if grad_norm <= 1e-9 * (1.0 + sse) * (n as f64).sqrt() {
                converged = true;
            }
            break;
        }
    }

    (x, sse, converged)
}

/// Bounded Nelder-Mead fallback in `(ln p, q, ln m_scaled)` with `q >= 0`.
fn nelder_mead_fallback(y_scaled: &[f64], start: [f64; 3]) -> ([f64; 3], f64, bool) {
    let to_u = |x: [f64; 3]| -> [f64; 3] { [x[0].ln(), x[1], x[2].ln()] };
    let from_u = |u: [f64; 3]| -> Option<[f64; 3]> {
        let p = u[0].exp();
        let q = u[1];
        let m = u[2].exp();
        if p.is_finite()
            && q.is_finite()
            && m.is_finite()
            && (P_MIN..=P_MAX).contains(&p)
            && (0.0..=Q_MAX).contains(&q)
            && (M_SCALED_MIN..=M_SCALED_MAX).contains(&m)
        {
            Some([p, q, m])
        } else {
            None
        }
    };
    let cost_u = |u: [f64; 3]| -> f64 {
        match from_u(u) {
            Some(x) => eval_sse(y_scaled, x[0], x[1], x[2]),
            None => f64::INFINITY,
        }
    };

    let u0 = to_u([
        start[0].clamp(P_MIN, P_MAX),
        start[1].clamp(0.0, Q_MAX),
        start[2].clamp(M_SCALED_MIN, M_SCALED_MAX),
    ]);
    let steps = [0.25, 0.05_f64.max(0.2 * u0[1]), 0.25];
    let mut simplex = [(u0, cost_u(u0)); 4];
    for i in 0..3 {
        let mut ui = u0;
        ui[i] += steps[i];
        simplex[i + 1] = (ui, cost_u(ui));
    }

    let mut converged = false;
    for _ in 0..2_000 {
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let f_best = simplex[0].1;
        let f_worst = simplex[3].1;
        let mut max_span = 0.0_f64;
        for v in simplex.iter().skip(1) {
            for j in 0..3 {
                let d = (v.0[j] - simplex[0].0[j]).abs();
                if d > max_span {
                    max_span = d;
                }
            }
        }
        if max_span < 1e-10 && (f_worst - f_best) <= 1e-14 * f_best.max(1e-20) {
            converged = true;
            break;
        }

        let mut centroid = [0.0_f64; 3];
        for v in simplex.iter().take(3) {
            for (c, &val) in centroid.iter_mut().zip(&v.0) {
                *c += val / 3.0;
            }
        }
        let worst = simplex[3].0;

        // Reflection
        let mut xr = [0.0_f64; 3];
        for j in 0..3 {
            xr[j] = centroid[j] + (centroid[j] - worst[j]);
        }
        let fr = cost_u(xr);
        if fr < simplex[2].1 && fr >= f_best {
            simplex[3] = (xr, fr);
            continue;
        }
        if fr < f_best {
            // Expansion
            let mut xe = [0.0_f64; 3];
            for j in 0..3 {
                xe[j] = centroid[j] + 2.0 * (xr[j] - centroid[j]);
            }
            let fe = cost_u(xe);
            if fe < fr {
                simplex[3] = (xe, fe);
            } else {
                simplex[3] = (xr, fr);
            }
            continue;
        }
        // Contraction
        let mut xc = [0.0_f64; 3];
        if fr < f_worst {
            for j in 0..3 {
                xc[j] = centroid[j] + 0.5 * (xr[j] - centroid[j]);
            }
        } else {
            for j in 0..3 {
                xc[j] = centroid[j] + 0.5 * (worst[j] - centroid[j]);
            }
        }
        let fc = cost_u(xc);
        if fc < f_worst.min(fr) {
            simplex[3] = (xc, fc);
            continue;
        }
        // Shrink
        let best_u = simplex[0].0;
        for v in simplex.iter_mut().skip(1) {
            for (vj, &bu) in v.0.iter_mut().zip(&best_u) {
                *vj = bu + 0.5 * (*vj - bu);
            }
            v.1 = cost_u(v.0);
        }
    }

    simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
    let best_x = from_u(simplex[0].0).unwrap_or(start);
    (best_x, simplex[0].1, converged)
}

/// Pure-Rust 3x3 linear solver using Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs <= 1e-30 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let pivot = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / pivot;
            if !factor.is_finite() {
                return None;
            }
            a[row][col] = 0.0;
            for k in (col + 1)..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0_f64; 3];
    for row in (0..3).rev() {
        let mut sum = b[row];
        for (&ak, &xk) in a[row][(row + 1)..3].iter().zip(&x[(row + 1)..3]) {
            sum -= ak * xk;
        }
        let diag = a[row][row];
        if !diag.is_finite() || diag.abs() <= 1e-30 {
            return None;
        }
        x[row] = sum / diag;
        if !x[row].is_finite() {
            return None;
        }
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_partials_match_central_differences() {
        let cases = [
            (0.0467, 0.4931),
            (0.05, 0.0),
            (0.2, 0.2),
            (0.001, 0.8),
            (1e-5, 1e-5),
        ];
        for (p, q) in cases {
            for &t in &[0.0, 0.5, 1.0, 5.0, 15.0, 40.0] {
                let (dp, dq) = bass_f_partials(p, q, t);
                let hp = (p * 1e-6).max(1e-10);
                let dp_fd = (bass_f(p + hp, q, t) - bass_f(p - hp, q, t)) / (2.0 * hp);
                assert!(
                    (dp - dp_fd).abs() <= 1e-7 * (1.0 + dp.abs()),
                    "dF/dp mismatch at p={p}, q={q}, t={t}: analytic={dp}, fd={dp_fd}"
                );
                let hq = (q * 1e-6).max(1e-9);
                let dq_fd = if q > hq {
                    (bass_f(p, q + hq, t) - bass_f(p, q - hq, t)) / (2.0 * hq)
                } else {
                    // Forward 2nd-order difference at q = 0
                    (-3.0 * bass_f(p, q, t) + 4.0 * bass_f(p, q + hq, t)
                        - bass_f(p, q + 2.0 * hq, t))
                        / (2.0 * hq)
                };
                assert!(
                    (dq - dq_fd).abs() <= 1e-6 * (1.0 + dq.abs()),
                    "dF/dq mismatch at p={p}, q={q}, t={t}: analytic={dq}, fd={dq_fd}"
                );
            }
        }
    }

    #[test]
    fn delta_f_sums_to_cumulative_fraction() {
        for &(p, q) in &[(0.0467, 0.4931), (0.1, 0.0), (0.5, 0.2), (0.002, 0.9)] {
            let mut sum = 0.0;
            for period in 1..=30 {
                sum += bass_delta_f(p, q, period);
                let f = bass_f(p, q, period as f64);
                assert!(
                    (sum - f).abs() <= 1e-14,
                    "p={p}, q={q}, period={period}: sum={sum}, f={f}"
                );
            }
        }
    }
}
