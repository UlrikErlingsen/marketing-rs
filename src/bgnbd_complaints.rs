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

//! BG/NBD with customer complaints (Van Oest and Knox 2011) and the Modified BG/NBD
//! (Batislam, Denizel, and Filiztekin 2007, not opened; Wagner and Hoppe 2008, not opened).
//!
//! This module implements two continuous-time noncontractual buy-till-you-die models that allow
//! permanent customer dropout immediately after the initial purchase:
//!
//! - **BG/NBD with Complaints** (Van Oest and Knox 2011): extends the Modified BG/NBD with
//!   same-day complaints (occurring with customer-specific probability `mu ~ Beta(a, b)` on each
//!   purchase) and lagged complaints (following a Poisson process with rate
//!   `lambda_c ~ Gamma(s, beta)` while active), with distinct dropout probabilities after
//!   complaint-free purchases (`q_p ~ Beta(u_p, v_p)`) and after complaints
//!   (`q_c ~ Beta(u_c, v_c)`).
//!   - Closed-form individual and cohort log-likelihood ([`log_likelihood`],
//!     [`total_log_likelihood`]).
//!   - Closed-form activity probability at the end of calibration `T` and deterministic
//!     analytical-Laplace + Gauss-Jacobi quadrature for future activity at `T + t`
//!     ([`probability_active`]).
//!   - Expected future purchases ([`expected_purchases`]) and continuously discounted expected
//!     residual purchases over finite or infinite horizons ([`discounted_expected_purchases`]).
//!   - Bounded multi-start maximum-likelihood estimation ([`fit`]).
//! - **Modified BG/NBD (MBG/NBD)** (Batislam, Denizel, and Filiztekin 2007, not opened; Wagner and Hoppe
//!   2008, not opened): the four-parameter complaint-free special case (`r, alpha, u_p, v_p`) allowing
//!   dropout immediately after the initial purchase at `t = 0`:
//!   [`mbgnbd_log_likelihood`], [`mbgnbd_total_log_likelihood`], [`mbgnbd_probability_active`],
//!   [`mbgnbd_expected_purchases`], [`mbgnbd_discounted_expected_purchases`], [`mbgnbd_predict`],
//!   and [`fit_mbgnbd`].
//!
//! # Sources and conventions
//!
//! - R. van Oest and G. Knox (2011), "Extending the BG/NBD: A simple model of purchases and
//!   complaints," *International Journal of Research in Marketing* 28(1), 30–37.
//!   <https://doi.org/10.1016/j.ijresmar.2010.11.001> (Erratum: *IJRM* 28(3), 280,
//!   <https://doi.org/10.1016/j.ijresmar.2011.08.001>; it names the guest editor and changes no
//!   equation). Assumptions 1–13 and the six summary statistics, p. 31; likelihood Eq. (1), p. 31
//!   (Eqs. (A.1)–(A.2), p. 36); MBG/NBD special case Eq. (2), p. 31; `P(active at T + t)` Eq. (3),
//!   p. 31 (Appendix B and Eqs. (A.4)–(A.5), pp. 36–37); active posterior Eq. (4), p. 32 (Eq. (A.6),
//!   p. 37); discounted expected purchases Eq. (5), p. 32 (Eqs. (A.7)–(A.8), p. 37).
//! - E. P. Batislam, M. Denizel, and A. Filiztekin (2007, not opened), "Empirical validation and comparison
//!   of models for customer base analysis," *International Journal of Research in Marketing*
//!   24(3), 201–209. <https://doi.org/10.1016/j.ijresmar.2006.12.005>.
//! - U. Wagner and D. Hoppe (2008, not opened), "Erratum on the MBG/NBD model," *International Journal of
//!   Research in Marketing* 25(3), 225–226. <https://doi.org/10.1016/j.ijresmar.2008.06.003>.
//! - G. H. Golub and J. H. Welsch (1969, not opened), "Calculation of Gauss Quadrature Rules," *Mathematics
//!   of Computation* 23(106), 221–230. <https://doi.org/10.1090/S0025-5718-69-99647-1>.
//! - H. Takahasi and M. Mori (1973/1974, not opened), "Double Exponential Formulas for Numerical Integration,"
//!   *Publications of the Research Institute for Mathematical Sciences* 9(3), 721–741 (volume
//!   dated 1973, issued 1974). <https://doi.org/10.2977/prims/1195192451>.
//!
//! Conventions of this crate:
//!
//! - Rather than Monte Carlo sampling from the posterior densities of Van Oest and Knox (2011,
//!   Eq. (4), p. 32, used in their Eqs. (3) and (5)), this module integrates the independent Gamma
//!   rates `lambda_p` and `lambda_c` analytically via their Laplace transforms and evaluates the
//!   remaining bounded integrals over `(q_p, q_c, mu)` using Golub–Welsch Gauss–Jacobi quadrature
//!   with log-mapped boundary resolution for large horizons, combined with Gauss–Legendre
//!   quadrature (finite horizons) or Takahasi–Mori exp-sinh quadrature (infinite discounted
//!   horizons). Forecasts are deterministic and bit-reproducible.
//! - Sufficient statistics for a customer observed over `(0, T]` since acquisition are
//!   `repeat_purchases` (`x_p`), `same_day_complaints` (`x_{c|p} <= x_p + 1`),
//!   `lagged_complaints` (`x_c`), `last_event_had_complaint` (`z_c`), `last_event_age` (`t_x`),
//!   and `observed_age` (`T > 0`). When `x_p == 0 && x_c == 0`, the only event is the initial
//!   purchase at `t = 0`, so `t_x == 0.0` and `z_c == (x_{c|p} == 1)` are enforced.
//!
//! ```
//! use marketing::bgnbd_complaints::{
//!     ComplaintHistory, ComplaintParams, MbgNbdHistory, MbgNbdParams,
//!     discounted_expected_purchases, mbgnbd_predict, predict,
//! };
//!
//! let params = ComplaintParams::new(1.5, 40.0, 0.8, 3.2, 0.25, 12.0, 0.12, 25.0, 4.0, 6.0)?;
//! let hist = ComplaintHistory::new(2, 1, 1, true, 20.0, 35.0)?;
//! let pred = predict(&params, &hist, 26.0)?;
//! assert!(pred.probability_active_at_t > 0.0 && pred.probability_active_at_t < 1.0);
//! assert!(pred.probability_active_at_horizon <= pred.probability_active_at_t + 1e-12);
//! assert!(pred.expected_purchases > 0.0);
//!
//! let dert = discounted_expected_purchases(&params, &hist, None, 0.005)?;
//! assert!(dert > 0.0);
//!
//! let mbg_p = MbgNbdParams::new(1.2, 30.0, 0.9, 3.5)?;
//! let mbg_h = MbgNbdHistory::new(2, 18.0, 30.0)?;
//! let mbg_pred = mbgnbd_predict(&mbg_p, &mbg_h, 26.0)?;
//! assert!(mbg_pred.expected_purchases > 0.0);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::Error;
use crate::optimizer::minimize_counted;
use statrs::function::gamma::ln_gamma;
use std::f64::consts::FRAC_PI_2;

/// Maximum number of customer histories admitted by [`fit`] and [`fit_mbgnbd`].
pub const MAX_FIT_ROWS: usize = 200_000;

const LOG_PARAM_MIN: f64 = -12.0;
const LOG_PARAM_MAX: f64 = 12.0;

// ===========================================================================
// Public data structures
// ===========================================================================

/// Ten-parameter specification for the Van Oest and Knox (2011) BG/NBD model with complaints.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct ComplaintParams {
    /// Gamma shape parameter `r > 0` for the purchase rate `lambda_p`.
    pub r: f64,
    /// Gamma rate parameter `alpha > 0` for the purchase rate `lambda_p`.
    pub alpha: f64,
    /// Beta first shape `u_p > 0` for dropout probability `q_p` after a complaint-free purchase.
    pub u_p: f64,
    /// Beta second shape `v_p > 0` for dropout probability `q_p` after a complaint-free purchase.
    pub v_p: f64,
    /// Beta first shape `a > 0` for same-day complaint probability `mu`.
    pub a: f64,
    /// Beta second shape `b > 0` for same-day complaint probability `mu`.
    pub b: f64,
    /// Gamma shape parameter `s > 0` for the lagged complaint rate `lambda_c`.
    pub s: f64,
    /// Gamma rate parameter `beta > 0` for the lagged complaint rate `lambda_c`.
    pub beta: f64,
    /// Beta first shape `u_c > 0` for dropout probability `q_c` after any complaint.
    pub u_c: f64,
    /// Beta second shape `v_c > 0` for dropout probability `q_c` after any complaint.
    pub v_c: f64,
}

impl ComplaintParams {
    /// Construct and validate a [`ComplaintParams`] instance.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any of the ten
    /// parameters is nonfinite or not strictly positive.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        r: f64,
        alpha: f64,
        u_p: f64,
        v_p: f64,
        a: f64,
        b: f64,
        s: f64,
        beta: f64,
        u_c: f64,
        v_c: f64,
    ) -> Result<Self, Error> {
        let params = Self {
            r,
            alpha,
            u_p,
            v_p,
            a,
            b,
            s,
            beta,
            u_c,
            v_c,
        };
        params.validate()?;
        Ok(params)
    }

    /// Validate that all ten parameters are finite and strictly positive.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any parameter is
    /// nonfinite or not strictly positive.
    pub fn validate(&self) -> Result<(), Error> {
        let vals = [
            self.r, self.alpha, self.u_p, self.v_p, self.a, self.b, self.s, self.beta, self.u_c,
            self.v_c,
        ];
        if vals.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(Error::invalid(
                "All ten BG/NBD-with-complaints parameters must be finite and strictly positive.",
            ));
        }
        Ok(())
    }
}

/// Customer purchase and complaint sufficient statistics over `(0, observed_age]`
/// (Van Oest and Knox 2011).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct ComplaintHistory {
    /// Number of repeat purchases `x_p` after the initial purchase at `t = 0`.
    pub repeat_purchases: u32,
    /// Number of same-day complaints `x_{c|p}` occurring on purchase days (`0 <= x_{c|p} <= x_p + 1`).
    pub same_day_complaints: u32,
    /// Number of lagged complaints `x_c` occurring on non-purchase days.
    pub lagged_complaints: u32,
    /// Whether the most recent event (purchase or lagged complaint) involved a complaint (`z_c`).
    pub last_event_had_complaint: bool,
    /// Age `t_x` at the most recent event (repeat purchase or lagged complaint), in `[0, observed_age]`.
    pub last_event_age: f64,
    /// Total observation age `T > 0` since the initial purchase.
    pub observed_age: f64,
    /// Nonnegative observation weight (default `1.0`).
    #[cfg_attr(feature = "serde", serde(default = "default_weight"))]
    pub weight: f64,
}

#[cfg(feature = "serde")]
fn default_weight() -> f64 {
    1.0
}

impl ComplaintHistory {
    /// Construct and validate a unit-weight [`ComplaintHistory`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if ages or counts
    /// violate any structural history invariant (the same rules checked by
    /// [`ComplaintHistory::validate`]).
    pub fn new(
        repeat_purchases: u32,
        same_day_complaints: u32,
        lagged_complaints: u32,
        last_event_had_complaint: bool,
        last_event_age: f64,
        observed_age: f64,
    ) -> Result<Self, Error> {
        let h = Self {
            repeat_purchases,
            same_day_complaints,
            lagged_complaints,
            last_event_had_complaint,
            last_event_age,
            observed_age,
            weight: 1.0,
        };
        h.validate()?;
        Ok(h)
    }

    /// Attach a nonnegative weight to a validated [`ComplaintHistory`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `weight` is
    /// negative or nonfinite or if the history invariants fail [`ComplaintHistory::validate`].
    pub fn with_weight(mut self, weight: f64) -> Result<Self, Error> {
        self.weight = weight;
        self.validate()?;
        Ok(self)
    }

    /// Validate all structural and numerical invariants of a purchase-and-complaint history.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if ages or weights are
    /// invalid, `same_day_complaints > repeat_purchases + 1`, `last_event_had_complaint` disagrees
    /// with complaint counts, or `repeat_purchases == 0` with `lagged_complaints > 0` fails to
    /// satisfy `last_event_had_complaint && last_event_age > 0.0`.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.observed_age.is_finite() || self.observed_age <= 0.0 {
            return Err(Error::invalid(
                "observed_age must be finite and strictly positive.",
            ));
        }
        if !self.last_event_age.is_finite()
            || self.last_event_age < 0.0
            || self.last_event_age > self.observed_age
        {
            return Err(Error::invalid(
                "last_event_age must be finite and within [0, observed_age].",
            ));
        }
        if !self.weight.is_finite() || self.weight < 0.0 {
            return Err(Error::invalid("weight must be finite and nonnegative."));
        }
        let total_purchases = u64::from(self.repeat_purchases) + 1;
        if u64::from(self.same_day_complaints) > total_purchases {
            return Err(Error::invalid(
                "same_day_complaints cannot exceed repeat_purchases + 1.",
            ));
        }
        let total_complaints =
            u64::from(self.same_day_complaints) + u64::from(self.lagged_complaints);
        if self.last_event_had_complaint && total_complaints == 0 {
            return Err(Error::invalid(
                "last_event_had_complaint cannot be true when total complaints are zero.",
            ));
        }
        if !self.last_event_had_complaint && u64::from(self.same_day_complaints) == total_purchases
        {
            return Err(Error::invalid(
                "last_event_had_complaint must be true when every purchase had a same-day complaint.",
            ));
        }
        if self.repeat_purchases == 0 && self.lagged_complaints == 0 {
            if self.last_event_age != 0.0 {
                return Err(Error::invalid(
                    "last_event_age must be 0.0 when there are no repeat purchases or lagged complaints.",
                ));
            }
            if self.last_event_had_complaint != (self.same_day_complaints == 1) {
                return Err(Error::invalid(
                    "With no repeat events, last_event_had_complaint must match whether the initial purchase had a same-day complaint.",
                ));
            }
        }
        if self.repeat_purchases == 0 && self.lagged_complaints > 0 {
            if !self.last_event_had_complaint {
                return Err(Error::invalid(
                    "last_event_had_complaint must be true when repeat_purchases == 0 and lagged_complaints > 0.",
                ));
            }
            if self.last_event_age <= 0.0 {
                return Err(Error::invalid(
                    "last_event_age must be strictly positive when repeat_purchases == 0 and lagged_complaints > 0.",
                ));
            }
        }
        Ok(())
    }
}

/// Forecast returned by [`predict`] for a customer with purchase and complaint history.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ComplaintPrediction {
    /// Closed-form probability that the customer is still active at `observed_age` (`T`).
    pub probability_active_at_t: f64,
    /// Probability that the customer remains active at `T + horizon` (Van Oest and Knox 2011).
    pub probability_active_at_horizon: f64,
    /// Undiscounted expected number of purchases in `(T, T + horizon]`.
    pub expected_purchases: f64,
}

/// Maximum-likelihood fit result for the Van Oest and Knox (2011) model ([`fit`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ComplaintFit {
    /// Estimated ten parameters.
    pub params: ComplaintParams,
    /// Weighted total log-likelihood at `params`.
    pub log_likelihood: f64,
    /// Akaike Information Criterion `2 * 10 - 2 * log_likelihood`.
    pub aic: f64,
    /// Bayesian Information Criterion `10 * ln(n_customers) - 2 * log_likelihood`.
    pub bic: f64,
    /// Total positive customer weight `sum_i weight_i`.
    pub n_customers: f64,
    /// Total optimizer objective evaluations performed.
    pub evaluations: usize,
    /// Whether the best multi-start Nelder-Mead run satisfied its convergence criterion.
    pub converged: bool,
}

/// Four-parameter specification for the Modified BG/NBD (MBG/NBD) model
/// (Batislam, Denizel, and Filiztekin 2007, not opened; Wagner and Hoppe 2008, not opened; Van Oest and Knox 2011).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct MbgNbdParams {
    /// Gamma shape parameter `r > 0` for the purchase rate `lambda_p`.
    pub r: f64,
    /// Gamma rate parameter `alpha > 0` for the purchase rate `lambda_p`.
    pub alpha: f64,
    /// Beta first shape `u_p > 0` for dropout probability `q_p`.
    pub u_p: f64,
    /// Beta second shape `v_p > 0` for dropout probability `q_p`.
    pub v_p: f64,
}

impl MbgNbdParams {
    /// Construct and validate an [`MbgNbdParams`] instance.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any parameter is
    /// nonfinite or not strictly positive.
    pub fn new(r: f64, alpha: f64, u_p: f64, v_p: f64) -> Result<Self, Error> {
        let p = Self { r, alpha, u_p, v_p };
        p.validate()?;
        Ok(p)
    }

    /// Validate that all four MBG/NBD parameters are finite and strictly positive.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any parameter is
    /// nonfinite or not strictly positive.
    pub fn validate(&self) -> Result<(), Error> {
        if ![self.r, self.alpha, self.u_p, self.v_p]
            .iter()
            .all(|&v| v.is_finite() && v > 0.0)
        {
            return Err(Error::invalid(
                "All four MBG/NBD parameters must be finite and strictly positive.",
            ));
        }
        Ok(())
    }
}

/// Customer purchase-only history for the MBG/NBD model.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct MbgNbdHistory {
    /// Number of repeat purchases `x_p` after the initial purchase at `t = 0`.
    pub repeat_purchases: u32,
    /// Age `t_x` at the most recent repeat purchase (`0.0` when `repeat_purchases == 0`).
    pub last_repeat_age: f64,
    /// Total observation age `T > 0` since acquisition.
    pub observed_age: f64,
    /// Nonnegative observation weight (default `1.0`).
    #[cfg_attr(feature = "serde", serde(default = "default_weight"))]
    pub weight: f64,
}

impl MbgNbdHistory {
    /// Construct and validate a unit-weight [`MbgNbdHistory`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if ages are invalid
    /// or `repeat_purchases == 0` with `last_repeat_age != 0.0`.
    pub fn new(
        repeat_purchases: u32,
        last_repeat_age: f64,
        observed_age: f64,
    ) -> Result<Self, Error> {
        let h = Self {
            repeat_purchases,
            last_repeat_age,
            observed_age,
            weight: 1.0,
        };
        h.validate()?;
        Ok(h)
    }

    /// Attach a nonnegative weight to a validated [`MbgNbdHistory`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `weight` is
    /// negative or nonfinite or if the history invariants fail validation.
    pub fn with_weight(mut self, weight: f64) -> Result<Self, Error> {
        self.weight = weight;
        self.validate()?;
        Ok(self)
    }

    /// Validate an [`MbgNbdHistory`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if ages or `weight` are
    /// invalid or if `repeat_purchases == 0` with `last_repeat_age != 0.0`.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.observed_age.is_finite() || self.observed_age <= 0.0 {
            return Err(Error::invalid(
                "observed_age must be finite and strictly positive.",
            ));
        }
        if !self.last_repeat_age.is_finite()
            || self.last_repeat_age < 0.0
            || self.last_repeat_age > self.observed_age
        {
            return Err(Error::invalid(
                "last_repeat_age must be finite and within [0, observed_age].",
            ));
        }
        if self.repeat_purchases == 0 && self.last_repeat_age != 0.0 {
            return Err(Error::invalid(
                "last_repeat_age must be 0.0 when repeat_purchases == 0.",
            ));
        }
        if !self.weight.is_finite() || self.weight < 0.0 {
            return Err(Error::invalid("weight must be finite and nonnegative."));
        }
        Ok(())
    }
}

/// Forecast returned by [`mbgnbd_predict`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MbgNbdPrediction {
    /// Closed-form probability that the customer is still active at `observed_age` (`T`).
    pub probability_active_at_t: f64,
    /// Probability that the customer remains active at `T + horizon`.
    pub probability_active_at_horizon: f64,
    /// Undiscounted expected number of purchases in `(T, T + horizon]`.
    pub expected_purchases: f64,
}

/// Maximum-likelihood fit result for the MBG/NBD model ([`fit_mbgnbd`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MbgNbdFit {
    /// Estimated four parameters.
    pub params: MbgNbdParams,
    /// Weighted total log-likelihood at `params`.
    pub log_likelihood: f64,
    /// Akaike Information Criterion `2 * 4 - 2 * log_likelihood`.
    pub aic: f64,
    /// Bayesian Information Criterion `4 * ln(n_customers) - 2 * log_likelihood`.
    pub bic: f64,
    /// Total positive customer weight `sum_i weight_i`.
    pub n_customers: f64,
    /// Total optimizer objective evaluations performed.
    pub evaluations: usize,
    /// Whether the best multi-start Nelder-Mead run satisfied its convergence criterion.
    pub converged: bool,
}

// ===========================================================================
// Internal log-space helpers and Golub-Welsch Gauss-Jacobi quadrature
// ===========================================================================

#[inline]
fn ln_beta(a: f64, b: f64) -> f64 {
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

#[inline]
fn log_sum_exp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Computes `(ln_inactive, ln_active)` for the Van Oest and Knox (2011) model: the two terms of
/// their Eq. (1), p. 31 (Eq. (A.2), p. 36).
fn complaint_log_components(
    p: &ComplaintParams,
    h: &ComplaintHistory,
) -> Result<(f64, f64), Error> {
    let xp = f64::from(h.repeat_purchases);
    let xcp = f64::from(h.same_day_complaints);
    let xc = f64::from(h.lagged_complaints);
    let zc = if h.last_event_had_complaint { 1.0 } else { 0.0 };
    let tx = h.last_event_age;
    let t = h.observed_age;

    let ln_b_ab = ln_beta(p.a, p.b);
    let ln_b_upvp = ln_beta(p.u_p, p.v_p);
    let ln_b_ucvc = ln_beta(p.u_c, p.v_c);

    let common = ln_gamma(p.r + xp) - ln_gamma(p.r) + p.r * p.alpha.ln() + ln_gamma(p.s + xc)
        - ln_gamma(p.s)
        + p.s * p.beta.ln()
        + ln_beta(p.a + xcp, p.b + (xp - xcp + 1.0))
        - ln_b_ab;

    let ln_inactive = common - (p.r + xp) * (p.alpha + tx).ln() - (p.s + xc) * (p.beta + tx).ln()
        + ln_beta(p.u_p + (1.0 - zc), p.v_p + (xp - xcp + zc))
        - ln_b_upvp
        + ln_beta(p.u_c + zc, p.v_c + (xcp + xc - zc))
        - ln_b_ucvc;

    let ln_active = common - (p.r + xp) * (p.alpha + t).ln() - (p.s + xc) * (p.beta + t).ln()
        + ln_beta(p.u_p, p.v_p + (xp - xcp + 1.0))
        - ln_b_upvp
        + ln_beta(p.u_c, p.v_c + xcp + xc)
        - ln_b_ucvc;

    if !ln_inactive.is_finite() || !ln_active.is_finite() {
        return Err(Error::out_of_range(
            "BG/NBD-with-complaints log-likelihood overflowed binary64.",
        ));
    }
    Ok((ln_inactive, ln_active))
}

/// Computes `(ln_inactive, ln_active)` for MBG/NBD (Batislam et al. 2007, not opened; Van Oest & Knox 2011).
/// The two terms of Van Oest and Knox's Eq. (2), p. 31, whose printed `a + t_x` stands for `alpha + t_x`.
fn mbgnbd_log_components(p: &MbgNbdParams, h: &MbgNbdHistory) -> Result<(f64, f64), Error> {
    let xp = f64::from(h.repeat_purchases);
    let tx = h.last_repeat_age;
    let t = h.observed_age;

    let ln_b_upvp = ln_beta(p.u_p, p.v_p);
    let common = ln_gamma(p.r + xp) - ln_gamma(p.r) + p.r * p.alpha.ln() - ln_b_upvp;

    let ln_inactive = common - (p.r + xp) * (p.alpha + tx).ln() + ln_beta(p.u_p + 1.0, p.v_p + xp);
    let ln_active = common - (p.r + xp) * (p.alpha + t).ln() + ln_beta(p.u_p, p.v_p + xp + 1.0);

    if !ln_inactive.is_finite() || !ln_active.is_finite() {
        return Err(Error::out_of_range(
            "MBG/NBD log-likelihood overflowed binary64.",
        ));
    }
    Ok((ln_inactive, ln_active))
}

/// Computes `1 / (1 + exp(ln_inactive - ln_active))` without overflow.
#[inline]
fn logistic_active(ln_inactive: f64, ln_active: f64) -> f64 {
    let diff = ln_inactive - ln_active;
    if diff > 745.0 {
        0.0
    } else if diff < -745.0 {
        1.0
    } else {
        1.0 / (1.0 + diff.exp())
    }
}

/// Golub-Welsch (1969, not opened) Gauss-Jacobi quadrature nodes in `(0, 1)` and normalized probability
/// weights summing to `1.0` for `Beta(p, q)` density `u^(p-1) (1-u)^(q-1) / B(p, q)`.
fn gauss_beta_rule(p: f64, q: f64, n: usize) -> Result<(Vec<f64>, Vec<f64>), Error> {
    debug_assert!(n >= 1 && p > 0.0 && q > 0.0);
    if n == 1 {
        return Ok((vec![p / (p + q)], vec![1.0]));
    }
    let a_j = q - 1.0;
    let b_j = p - 1.0;
    let s = a_j + b_j;

    let mut d = Vec::with_capacity(n);
    let mut e = Vec::with_capacity(n);
    d.push((p - q) / (p + q));
    for k in 1..n {
        let kf = k as f64;
        d.push(((p - q) * s) / ((2.0 * kf + s) * (2.0 * kf + s + 2.0)));
        let bk2 = if k == 1 {
            (4.0 * p * q) / ((p + q) * (p + q) * (p + q + 1.0))
        } else {
            (4.0 * kf * (kf + a_j) * (kf + b_j) * (kf + s))
                / ((2.0 * kf + s - 1.0) * (2.0 * kf + s) * (2.0 * kf + s) * (2.0 * kf + s + 1.0))
        };
        if !bk2.is_finite() || bk2 < 0.0 {
            return Err(Error::precision(
                "Gauss-Jacobi tridiagonal recurrence lost numerical stability.",
            ));
        }
        e.push(bk2.sqrt());
    }
    e.push(0.0);

    // Implicit QL with Wilkinson shift; tracks only the first row of orthonormal eigenvectors.
    let mut z0 = vec![0.0_f64; n];
    z0[0] = 1.0;

    for l in 0..n {
        let mut iter = 0_u32;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= 1e-15 * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 200 {
                return Err(Error::not_convergent(
                    "Gauss-Jacobi tridiagonal eigensolver did not converge.",
                ));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let mut sin_v = 1.0;
            let mut cos_v = 1.0;
            let mut p_shift = 0.0;
            let mut broke = false;
            for i in (l..m).rev() {
                let f = sin_v * e[i];
                let b_val = cos_v * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p_shift;
                    e[m] = 0.0;
                    broke = true;
                    break;
                }
                sin_v = f / r;
                cos_v = g / r;
                g = d[i + 1] - p_shift;
                r = (d[i] - g) * sin_v + 2.0 * cos_v * b_val;
                p_shift = sin_v * r;
                d[i + 1] = g + p_shift;
                g = cos_v * r - b_val;
                let t_val = z0[i + 1];
                z0[i + 1] = sin_v * z0[i] + cos_v * t_val;
                z0[i] = cos_v * z0[i] - sin_v * t_val;
            }
            if !broke {
                d[l] -= p_shift;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    let mut pairs: Vec<(f64, f64)> = d.into_iter().zip(z0.into_iter().map(|v| v * v)).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut wsum = 0.0;
    for (y, w) in pairs {
        let u = (0.5 * (1.0 + y)).clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
        nodes.push(u);
        weights.push(w);
        wsum += w;
    }
    if !wsum.is_finite() || wsum <= 0.0 {
        return Err(Error::precision(
            "Gauss-Jacobi quadrature weights did not normalize.",
        ));
    }
    for w in &mut weights {
        *w /= wsum;
    }
    Ok((nodes, weights))
}

/// 16-point Gauss-Legendre nodes on `[-1, 1]`.
const GL16_NODES: [f64; 16] = [
    -0.989_400_934_991_649_9,
    -0.944_575_023_073_232_6,
    -0.865_631_202_387_831_7,
    -0.755_404_408_355_003,
    -0.617_876_244_402_643_8,
    -0.458_016_777_657_227_4,
    -0.281_603_550_779_258_9,
    -0.095_012_509_837_637_44,
    0.095_012_509_837_637_44,
    0.281_603_550_779_258_9,
    0.458_016_777_657_227_4,
    0.617_876_244_402_643_8,
    0.755_404_408_355_003,
    0.865_631_202_387_831_7,
    0.944_575_023_073_232_6,
    0.989_400_934_991_649_9,
];

/// 16-point Gauss-Legendre weights on `[-1, 1]`.
const GL16_WEIGHTS: [f64; 16] = [
    0.027_152_459_411_754_095,
    0.062_253_523_938_647_89,
    0.095_158_511_682_492_78,
    0.124_628_971_255_533_87,
    0.149_595_988_816_576_73,
    0.169_156_519_395_002_54,
    0.182_603_415_044_923_59,
    0.189_450_610_455_068_5,
    0.189_450_610_455_068_5,
    0.182_603_415_044_923_59,
    0.169_156_519_395_002_54,
    0.149_595_988_816_576_73,
    0.124_628_971_255_533_87,
    0.095_158_511_682_492_78,
    0.062_253_523_938_647_89,
    0.027_152_459_411_754_095,
];

#[inline]
fn logit_beta_log_integrand(p_beta: f64, q_beta: f64, m: f64, z: f64, y: f64) -> f64 {
    let (x, log_x, log_omx) = if y >= 0.0 {
        let e = (-y).exp();
        let lp = e.ln_1p();
        (1.0 / (1.0 + e), -lp, -y - lp)
    } else {
        let e = y.exp();
        let lp = e.ln_1p();
        (e / (1.0 + e), y - lp, -lp)
    };
    p_beta * log_x + q_beta * log_omx - m * (z * x).ln_1p()
}

/// Evaluates `E_{X ~ Beta(p_beta, q_beta)}[(1 + z * X)^(-m)]` for `z >= 0` by quadrature.
///
/// For `z <= 4.0` and `m * z <= 8.0`, the precomputed 32-point Gauss-Jacobi rule is used directly.
/// Otherwise, the exact unique mode of the logit-transformed log-integrand is solved in closed form
/// from the quadratic stationarity condition and integrated outward in both directions with
/// drop-controlled dyadic-panel 16-point Gauss-Legendre quadrature. Its relative error grows
/// with `z` when `p_beta` is small.
fn eval_beta_power_expectation(
    p_beta: f64,
    q_beta: f64,
    m: f64,
    z: f64,
    u_nodes: &[f64],
    u_weights: &[f64],
) -> f64 {
    beta_power_at_nodes(p_beta, q_beta, m, z, u_nodes, u_weights, &mut None)
}

fn beta_power_at_nodes(
    p_beta: f64,
    q_beta: f64,
    m: f64,
    z: f64,
    u_nodes: &[f64],
    u_weights: &[f64],
    normalizer: &mut Option<f64>,
) -> f64 {
    if z <= 0.0 {
        return 1.0;
    }
    if z <= 4.0 && m * z <= 8.0 {
        let mut acc = 0.0;
        for (&x, &w) in u_nodes.iter().zip(u_weights.iter()) {
            acc += w * (-m * (z * x).ln_1p()).exp();
        }
        return acc;
    }
    // Exact unique mode in x = sigmoid(y) from:
    //   phi'(y) = 0  <=>  z*(m - p - q)*x^2 + (p*z - p - q - m*z)*x + p = 0.
    // Solve separately for x_mode and u_mode = 1 - x_mode so y_mode = ln(x_mode) - ln(u_mode)
    // avoids catastrophic cancellation near either endpoint.
    let a = z * (m - p_beta - q_beta);
    let b = p_beta * z - p_beta - q_beta - m * z;
    let c = p_beta;
    let x_mode = if a.abs() <= 1e-18 * (b.abs() + c) {
        -c / b
    } else {
        let sd = (b * b - 4.0 * a * c).max(0.0).sqrt();
        if b <= 0.0 {
            (2.0 * c) / (-b + sd)
        } else {
            (-b - sd) / (2.0 * a)
        }
    };
    let aq = -a;
    let bq = 2.0 * a + b;
    let cq = q_beta * (1.0 + z);
    let u_mode = if aq.abs() <= 1e-18 * (bq.abs() + cq) {
        -cq / bq
    } else {
        let sd = (bq * bq - 4.0 * aq * cq).max(0.0).sqrt();
        if bq <= 0.0 {
            (2.0 * cq) / (-bq + sd)
        } else {
            (-bq - sd) / (2.0 * aq)
        }
    };
    let y_mode = x_mode.ln() - u_mode.ln();
    let phi_max = logit_beta_log_integrand(p_beta, q_beta, m, z, y_mode);
    let denom = 1.0 + z * x_mode;
    let x_omx = x_mode * u_mode;
    let curv = (p_beta + q_beta) * x_omx
        + m * z * x_omx * (u_mode - x_mode - z * x_mode * x_mode) / (denom * denom);
    let sigma = (1.0 / curv.max(1e-12).sqrt()).clamp(1e-4, 8.0);

    let log_b = *normalizer.get_or_insert_with(|| ln_beta(p_beta, q_beta));
    let mut acc = 0.0;
    for sign in [-1.0_f64, 1.0_f64] {
        let mut dist = 0.0_f64;
        let mut step = 1.5 * sigma;
        let mut phi_a = phi_max;
        for _ in 0..120 {
            let mut b_pt = y_mode + sign * (dist + step);
            let mut phi_b = logit_beta_log_integrand(p_beta, q_beta, m, z, b_pt);
            for _ in 0..30 {
                if phi_a - phi_b <= 5.0 || step <= 1e-10 {
                    break;
                }
                step *= 0.5;
                b_pt = y_mode + sign * (dist + step);
                phi_b = logit_beta_log_integrand(p_beta, q_beta, m, z, b_pt);
            }
            let a_pt = y_mode + sign * dist;
            let (lo, hi) = if a_pt < b_pt {
                (a_pt, b_pt)
            } else {
                (b_pt, a_pt)
            };
            let mid = 0.5 * (lo + hi);
            let half = 0.5 * (hi - lo);
            let mut panel = 0.0;
            for (&xi, &wi) in GL16_NODES.iter().zip(GL16_WEIGHTS.iter()) {
                let lt = logit_beta_log_integrand(p_beta, q_beta, m, z, mid + half * xi) - log_b;
                if lt > -745.0 {
                    panel += wi * lt.exp();
                }
            }
            acc += half * panel;
            if phi_b < phi_max - 42.0 {
                break;
            }
            dist += step;
            phi_a = phi_b;
            step *= 1.5;
        }
    }
    acc
}

/// Geometric-panel 16-point Gauss-Legendre quadrature in logit space `y = ln(u / (1 - u))` for
/// `u ~ Beta(p, q)`, expanding geometrically outward from the mode `ln(p / q)` in both tails.
/// Resolves steep kernels concentrated near `u = 0` or `u = 1` (such as `(1 + z * u)^(-m)` for
/// large `z`) as well as small Beta shapes `p < 1` or `q < 1` without polynomial endpoint loss.
fn beta_logit_quadrature(p: f64, q: f64) -> (Vec<f64>, Vec<f64>) {
    let center = (p / q).ln();
    let sigma = (1.0 / p + 1.0 / q).sqrt();
    let left_span = (34.0 / p).max(8.0);
    let right_span = (34.0 / q).max(8.0);

    let mut panels = Vec::with_capacity(16);
    let mut cur = center;
    let mut d = (2.5 * sigma).clamp(1.5, 4.0);
    let d_max_l = (left_span / 4.0).max(16.0);
    let left_bound = center - left_span;
    while cur > left_bound {
        let next = (cur - d).max(left_bound);
        panels.push((next, cur));
        cur = next;
        d = (d * 2.0).min(d_max_l);
    }
    panels.reverse();

    let mut cur = center;
    let mut d = (2.5 * sigma).clamp(1.5, 4.0);
    let d_max_r = (right_span / 4.0).max(16.0);
    let right_bound = center + right_span;
    while cur < right_bound {
        let next = (cur + d).min(right_bound);
        panels.push((cur, next));
        cur = next;
        d = (d * 2.0).min(d_max_r);
    }

    let log_b = ln_beta(p, q);
    let mut nodes = Vec::with_capacity(panels.len() * 16);
    let mut weights = Vec::with_capacity(panels.len() * 16);
    for (pa, pb) in panels {
        let mid = 0.5 * (pa + pb);
        let half = 0.5 * (pb - pa);
        for (&gx, &gw) in GL16_NODES.iter().zip(GL16_WEIGHTS.iter()) {
            let y = mid + half * gx;
            let (u, log_u, log_om) = if y >= 0.0 {
                let ey = (-y).exp();
                let l1p = ey.ln_1p();
                (1.0 / (1.0 + ey), -l1p, -y - l1p)
            } else {
                let ey = y.exp();
                let l1p = ey.ln_1p();
                (ey / (1.0 + ey), y - l1p, -l1p)
            };
            let wt = half * gw * (p * log_u + q * log_om - log_b).exp();
            if wt > 1e-14 {
                nodes.push(u);
                weights.push(wt);
            }
        }
    }
    (nodes, weights)
}

/// Evaluates the conditional expectation
/// `E_{q_p, mu, q_c}[(1 + ((1 - mu) q_p + mu q_c) * tau / ap)^(-m) * (1 + q_c * tau / bc)^(-sc)]`
/// given precomputed quadrature rules for `(q_p, mu, q_c)`.
#[allow(clippy::too_many_arguments)]
fn eval_complaint_inner_integral(
    p_qp: f64,
    q_qp: f64,
    m: f64,
    ap: f64,
    sc: f64,
    bc: f64,
    tau: f64,
    qp_nodes: &[f64],
    qp_weights: &[f64],
    mu_nodes: &[f64],
    mu_weights: &[f64],
    qc_nodes: &[f64],
    qc_weights: &[f64],
) -> f64 {
    // A tiny product can leave 1 + mu * qc * tau / ap exactly equal to 1 at
    // many nodes. Reuse a result only for the identical floating-point argument.
    // The beta shapes, exponent and quadrature nodes are constant in this call.
    let mut normalizer = None;
    let mut previous = vec![(f64::NAN, 0.0); mu_nodes.len()];
    let mut inner = 0.0;
    for (&qc, &wc) in qc_nodes.iter().zip(qc_weights.iter()) {
        let term_c = (-sc * (qc * tau / bc).ln_1p()).exp();
        if term_c == 0.0 {
            continue;
        }
        let mut sub = 0.0;
        let mut last = (f64::NAN, 0.0);
        for ((&mu, &wmu), saved) in mu_nodes.iter().zip(mu_weights).zip(&mut previous) {
            let c0_minus_1 = (mu * qc * tau) / ap;
            let c0 = 1.0 + c0_minus_1;
            let c0_pow = (-m * c0_minus_1.ln_1p()).exp();
            if c0_pow == 0.0 {
                continue;
            }
            let z_qp = ((1.0 - mu) * tau / ap) / c0;
            let e_qp = if z_qp == saved.0 {
                saved.1
            } else if z_qp == last.0 {
                last.1
            } else {
                beta_power_at_nodes(p_qp, q_qp, m, z_qp, qp_nodes, qp_weights, &mut normalizer)
            };
            last = (z_qp, e_qp);
            *saved = last;
            sub += wmu * c0_pow * e_qp;
        }
        inner += wc * term_c * sub;
    }
    inner
}

// ===========================================================================
// Public API: Van Oest & Knox (2011) BG/NBD with Complaints
// ===========================================================================

/// Individual log-likelihood `ln L(params | history)` for the Van Oest and Knox (2011)
/// BG/NBD-with-complaints model (their Eq. (1), p. 31).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if log-likelihood terms
/// overflow.
pub fn log_likelihood(params: &ComplaintParams, history: &ComplaintHistory) -> Result<f64, Error> {
    params.validate()?;
    history.validate()?;
    let (ln_inactive, ln_active) = complaint_log_components(params, history)?;
    let ll = log_sum_exp(ln_inactive, ln_active);
    if !ll.is_finite() {
        return Err(Error::out_of_range(
            "BG/NBD-with-complaints log-likelihood is not finite.",
        ));
    }
    Ok(ll)
}

/// Weighted total log-likelihood across a slice of customer histories.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` is invalid,
/// `histories` is empty, or any history is invalid; or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the total overflows.
pub fn total_log_likelihood(
    params: &ComplaintParams,
    histories: &[ComplaintHistory],
) -> Result<f64, Error> {
    params.validate()?;
    if histories.is_empty() {
        return Err(Error::invalid("histories must not be empty."));
    }
    let mut total = 0.0_f64;
    for h in histories {
        h.validate()?;
        if h.weight == 0.0 {
            continue;
        }
        let (ln_inact, ln_act) = complaint_log_components(params, h)?;
        total += h.weight * log_sum_exp(ln_inact, ln_act);
        if !total.is_finite() {
            return Err(Error::out_of_range(
                "Total BG/NBD-with-complaints log-likelihood overflowed binary64.",
            ));
        }
    }
    Ok(total)
}

/// Probability that a customer with purchase and complaint history is active at time
/// `observed_age + horizon` (Van Oest and Knox 2011, Eq. (3), p. 31; Appendix B, pp. 36–37).
///
/// At `horizon == 0.0`, returns the closed-form probability `P(active at T | history)`, the
/// inverse of the denominator of Eq. (3).
/// For `horizon > 0.0`, integrates the three Beta posteriors with 32-point Gauss-Jacobi and
/// geometric logit panels. The quadrature carries no stated error bound.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid or `horizon` is negative or nonfinite;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn probability_active(
    params: &ComplaintParams,
    history: &ComplaintHistory,
    horizon: f64,
) -> Result<f64, Error> {
    params.validate()?;
    history.validate()?;
    if !horizon.is_finite() || horizon < 0.0 {
        return Err(Error::invalid("horizon must be finite and nonnegative."));
    }
    let (ln_inactive, ln_active) = complaint_log_components(params, history)?;
    let p_t = logistic_active(ln_inactive, ln_active);
    if horizon == 0.0 || p_t == 0.0 {
        return Ok(p_t);
    }

    let xp = f64::from(history.repeat_purchases);
    let xcp = f64::from(history.same_day_complaints);
    let xc = f64::from(history.lagged_complaints);

    let p_qp = params.u_p;
    let q_qp = params.v_p + (xp - xcp + 1.0);
    let a_mu = params.a + xcp;
    let b_mu = params.b + (xp - xcp + 1.0);
    let u_qc = params.u_c;
    let v_qc = params.v_c + xcp + xc;

    let rp = params.r + xp;
    let ap = params.alpha + history.observed_age;
    let sc = params.s + xc;
    let bc = params.beta + history.observed_age;

    let steep = horizon / ap > 2.0
        || horizon / bc > 2.0
        || rp * (horizon / ap) > 8.0
        || sc * (horizon / bc) > 8.0;
    let (qp_n, qp_w) = gauss_beta_rule(p_qp, q_qp, 32)?;
    let (mu_n, mu_w) = if steep && a_mu >= 0.01 && b_mu >= 0.01 {
        beta_logit_quadrature(a_mu, b_mu)
    } else {
        gauss_beta_rule(a_mu, b_mu, 32)?
    };
    let (qc_n, qc_w) = if steep && u_qc >= 0.01 && v_qc >= 0.01 {
        beta_logit_quadrature(u_qc, v_qc)
    } else {
        gauss_beta_rule(u_qc, v_qc, 32)?
    };

    let surv = eval_complaint_inner_integral(
        p_qp, q_qp, rp, ap, sc, bc, horizon, &qp_n, &qp_w, &mu_n, &mu_w, &qc_n, &qc_w,
    );
    Ok((p_t * surv).clamp(0.0, 1.0))
}

/// Continuously discounted expected number of future purchases over `(T, T + horizon]`
/// (or `(T, infinity)` when `horizon` is `None`), following Van Oest and Knox (2011, Eq. (5), p. 32;
/// Eqs. (A.7)–(A.8), p. 37).
///
/// - When `horizon` is `Some(t)`: requires `t >= 0.0` and `continuous_discount_rate >= 0.0`.
/// - When `horizon` is `None`: requires `continuous_discount_rate > 0.0`.
///
/// Evaluates the finite-horizon integral with dyadic 20-point Gauss-Legendre panels and the
/// infinite-horizon integral with `h = 1/32` Takahasi-Mori exp-sinh quadrature combined with
/// 32-point Gauss-Jacobi and geometric logit Beta quadrature. The quadrature carries no stated
/// error bound.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid, `continuous_discount_rate` is negative or nonfinite, `horizon` is `Some` with a
/// negative or nonfinite value, or `horizon` is `None` with zero discount rate;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn discounted_expected_purchases(
    params: &ComplaintParams,
    history: &ComplaintHistory,
    horizon: Option<f64>,
    continuous_discount_rate: f64,
) -> Result<f64, Error> {
    params.validate()?;
    history.validate()?;
    if !continuous_discount_rate.is_finite() || continuous_discount_rate < 0.0 {
        return Err(Error::invalid(
            "continuous_discount_rate must be finite and nonnegative.",
        ));
    }
    if let Some(t) = horizon {
        if !t.is_finite() || t < 0.0 {
            return Err(Error::invalid("horizon must be finite and nonnegative."));
        }
        if t == 0.0 {
            return Ok(0.0);
        }
    } else if continuous_discount_rate <= 0.0 {
        return Err(Error::invalid(
            "Infinite-horizon discounted expected purchases require continuous_discount_rate > 0.",
        ));
    }

    let (ln_inactive, ln_active) = complaint_log_components(params, history)?;
    let p_t = logistic_active(ln_inactive, ln_active);
    if p_t == 0.0 {
        return Ok(0.0);
    }

    let xp = f64::from(history.repeat_purchases);
    let xcp = f64::from(history.same_day_complaints);
    let xc = f64::from(history.lagged_complaints);

    let p_qp = params.u_p;
    let q_qp = params.v_p + (xp - xcp + 1.0);
    let a_mu = params.a + xcp;
    let b_mu = params.b + (xp - xcp + 1.0);
    let u_qc = params.u_c;
    let v_qc = params.v_c + xcp + xc;

    let rp = params.r + xp;
    let ap = params.alpha + history.observed_age;
    let sc = params.s + xc;
    let bc = params.beta + history.observed_age;

    let (qp_n, qp_w) = gauss_beta_rule(p_qp, q_qp, 32)?;
    let (mu_gj_n, mu_gj_w) = gauss_beta_rule(a_mu, b_mu, 32)?;
    let (qc_gj_n, qc_gj_w) = gauss_beta_rule(u_qc, v_qc, 32)?;
    let needs_logit = horizon.is_none_or(|t_end| {
        t_end / ap > 2.0
            || t_end / bc > 2.0
            || (rp + 1.0) * (t_end / ap) > 8.0
            || sc * (t_end / bc) > 8.0
    });
    let mu_logit =
        (needs_logit && a_mu >= 0.01 && b_mu >= 0.01).then(|| beta_logit_quadrature(a_mu, b_mu));
    let qc_logit =
        (needs_logit && u_qc >= 0.01 && v_qc >= 0.01).then(|| beta_logit_quadrature(u_qc, v_qc));

    let eval_at_tau = |tau: f64| -> f64 {
        let steep = tau / ap > 2.0
            || tau / bc > 2.0
            || (rp + 1.0) * (tau / ap) > 8.0
            || sc * (tau / bc) > 8.0;
        let (mu_n, mu_w) = match (steep, mu_logit.as_ref()) {
            (true, Some((n, w))) => (n.as_slice(), w.as_slice()),
            _ => (mu_gj_n.as_slice(), mu_gj_w.as_slice()),
        };
        let (qc_n, qc_w) = match (steep, qc_logit.as_ref()) {
            (true, Some((n, w))) => (n.as_slice(), w.as_slice()),
            _ => (qc_gj_n.as_slice(), qc_gj_w.as_slice()),
        };
        eval_complaint_inner_integral(
            p_qp,
            q_qp,
            rp + 1.0,
            ap,
            sc,
            bc,
            tau,
            &qp_n,
            &qp_w,
            mu_n,
            mu_w,
            qc_n,
            qc_w,
        )
    };

    let integral = match horizon {
        Some(t_end) => {
            let t_cap = if continuous_discount_rate > 0.0 {
                t_end.min(45.0 / continuous_discount_rate)
            } else {
                t_end
            };
            let (u_n, u_w) = gauss_beta_rule(1.0, 1.0, 20)?;
            let char_scale = if continuous_discount_rate > 0.0 {
                (1.0 / continuous_discount_rate).min(ap / rp)
            } else {
                ap / rp
            }
            .max(1e-12);
            let mut sum = 0.0;
            let mut lo = 0.0;
            let mut step = char_scale.min(t_cap);
            while lo < t_cap {
                let hi = if lo + 1.5 * step >= t_cap {
                    t_cap
                } else {
                    lo + step
                };
                let len = hi - lo;
                for (&u, &wu) in u_n.iter().zip(u_w.iter()) {
                    let tau = lo + len * u;
                    let disc = if continuous_discount_rate > 0.0 {
                        let dt = continuous_discount_rate * tau;
                        if dt > 745.0 {
                            continue;
                        }
                        (-dt).exp()
                    } else {
                        1.0
                    };
                    sum += len * wu * disc * eval_at_tau(tau);
                }
                if hi >= t_cap {
                    break;
                }
                lo = hi;
                step = (step * 2.0).max(1e-12);
            }
            sum
        }
        None => {
            // Takahasi-Mori exp-sinh quadrature on [0, infinity) scaled by characteristic horizon.
            let scale = (1.0 / continuous_discount_rate).min(ap / rp);
            let h_step = 0.03125_f64;
            let mut sum = 0.0;
            for k in -192..=192 {
                let u = (k as f64) * h_step;
                let arg = FRAC_PI_2 * u.sinh();
                if arg.abs() > 600.0 {
                    continue;
                }
                let tau = scale * arg.exp();
                let dt = continuous_discount_rate * tau;
                if dt > 45.0 {
                    if k > 0 {
                        break;
                    }
                    continue;
                }
                let wt = h_step * FRAC_PI_2 * u.cosh() * tau * (-dt).exp();
                if wt < 1e-18 * scale {
                    continue;
                }
                sum += wt * eval_at_tau(tau);
            }
            sum
        }
    };

    let res = p_t * (rp / ap) * integral;
    if !res.is_finite() || res < 0.0 {
        return Err(Error::out_of_range(
            "Discounted expected purchases overflowed binary64.",
        ));
    }
    Ok(res)
}

/// Undiscounted expected number of future purchases over `(T, T + horizon]`
/// (Van Oest and Knox 2011).
///
/// Evaluated via the numerical quadrature described in [`discounted_expected_purchases`],
/// which carries no stated error bound.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid or `horizon` is negative or nonfinite;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn expected_purchases(
    params: &ComplaintParams,
    history: &ComplaintHistory,
    horizon: f64,
) -> Result<f64, Error> {
    discounted_expected_purchases(params, history, Some(horizon), 0.0)
}

/// Computes `P(active at T)`, `P(active at T + horizon)`, and undiscounted `E[Y(horizon)]`
/// for a customer with purchase and complaint history. The quadrature carries no stated error
/// bound.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid or `horizon` is negative or nonfinite;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn predict(
    params: &ComplaintParams,
    history: &ComplaintHistory,
    horizon: f64,
) -> Result<ComplaintPrediction, Error> {
    params.validate()?;
    history.validate()?;
    if !horizon.is_finite() || horizon < 0.0 {
        return Err(Error::invalid("horizon must be finite and nonnegative."));
    }
    let (ln_inactive, ln_active) = complaint_log_components(params, history)?;
    let p_t = logistic_active(ln_inactive, ln_active);
    let p_h = probability_active(params, history, horizon)?;
    let ey = expected_purchases(params, history, horizon)?;
    Ok(ComplaintPrediction {
        probability_active_at_t: p_t,
        probability_active_at_horizon: p_h,
        expected_purchases: ey,
    })
}

/// Fits the ten-parameter Van Oest and Knox (2011) BG/NBD-with-complaints model by bounded
/// multi-start maximum likelihood estimation.
///
/// Time coordinates are rescaled internally by the weighted mean observation age and converted
/// back on return. Rounding can change the fit across time units, and the fit can move in its
/// last digits with the order of the rows.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `histories` is empty,
/// any history fails validation, or total observation weight is zero or nonfinite;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `histories.len()` exceeds
/// [`MAX_FIT_ROWS`]; [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if no
/// weighted history has repeat purchases or lagged complaints;
/// [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed) if optimization fails to find a
/// finite log-likelihood; or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if total
/// log-likelihood overflows.
pub fn fit(histories: &[ComplaintHistory]) -> Result<ComplaintFit, Error> {
    if histories.is_empty() {
        return Err(Error::invalid("histories must not be empty."));
    }
    if histories.len() > MAX_FIT_ROWS {
        return Err(Error::work_limit(
            "histories exceeds MAX_FIT_ROWS for BG/NBD-with-complaints fitting.",
        ));
    }

    let mut total_weight = 0.0;
    let mut sum_t = 0.0;
    let mut sum_xp = 0.0;
    let mut sum_xcp = 0.0;
    let mut sum_xc = 0.0;
    let mut has_repeat_event = false;

    for h in histories {
        h.validate()?;
        if h.weight == 0.0 {
            continue;
        }
        total_weight += h.weight;
        sum_t += h.weight * h.observed_age;
        sum_xp += h.weight * f64::from(h.repeat_purchases);
        sum_xcp += h.weight * f64::from(h.same_day_complaints);
        sum_xc += h.weight * f64::from(h.lagged_complaints);
        if h.repeat_purchases > 0 || h.lagged_complaints > 0 {
            has_repeat_event = true;
        }
    }
    if total_weight <= 0.0 || !total_weight.is_finite() {
        return Err(Error::invalid(
            "histories must have positive finite total weight.",
        ));
    }
    if !has_repeat_event {
        return Err(Error::not_identified(
            "At least one positive-weight customer must have a repeat purchase or lagged complaint.",
        ));
    }

    let scale = (sum_t / total_weight).max(1e-12);
    let scaled: Vec<ComplaintHistory> = histories
        .iter()
        .filter(|h| h.weight > 0.0)
        .map(|h| ComplaintHistory {
            repeat_purchases: h.repeat_purchases,
            same_day_complaints: h.same_day_complaints,
            lagged_complaints: h.lagged_complaints,
            last_event_had_complaint: h.last_event_had_complaint,
            last_event_age: h.last_event_age / scale,
            observed_age: h.observed_age / scale,
            weight: h.weight / total_weight,
        })
        .collect();

    // Warm-start purchase parameters via fast 4-parameter MBG/NBD fit.
    let mbg_hist: Vec<MbgNbdHistory> = scaled
        .iter()
        .map(|h| MbgNbdHistory {
            repeat_purchases: h.repeat_purchases,
            last_repeat_age: if h.repeat_purchases == 0 {
                0.0
            } else {
                h.last_event_age
            },
            observed_age: h.observed_age,
            weight: h.weight,
        })
        .collect();
    let (r0, alpha0, up0, vp0) = match fit_mbgnbd(&mbg_hist) {
        Ok(m) => (m.params.r, m.params.alpha, m.params.u_p, m.params.v_p),
        Err(_) => (1.0, 1.0, 0.8, 2.5),
    };

    let emp_mu = (sum_xcp / (sum_xp + total_weight)).clamp(0.01, 0.99);
    let b0 = 4.0_f64;
    let a0 = (b0 * emp_mu / (1.0 - emp_mu)).clamp(0.02, 50.0);
    let emp_lc = (sum_xc / (sum_t / scale)).clamp(0.01, 10.0);
    let s0 = 0.5_f64;
    let beta0 = (s0 / emp_lc).clamp(0.05, 200.0);

    let starts: [[f64; 10]; 2] = [
        [
            r0.ln(),
            alpha0.ln(),
            up0.ln(),
            vp0.ln(),
            a0.ln(),
            b0.ln(),
            s0.ln(),
            beta0.ln(),
            1.0_f64.ln(),
            2.0_f64.ln(),
        ],
        [
            0.0,
            0.0,
            (-0.5_f64),
            0.7,
            (-2.0_f64),
            1.5,
            (-1.0_f64),
            1.0,
            0.5,
            0.5,
        ],
    ];

    let mut total_evals = 0usize;
    let mut eval_nll = |theta: [f64; 10]| -> f64 {
        total_evals += 1;
        if theta
            .iter()
            .any(|&v| !v.is_finite() || !(LOG_PARAM_MIN..=LOG_PARAM_MAX).contains(&v))
        {
            return f64::INFINITY;
        }
        let p = ComplaintParams {
            r: theta[0].exp(),
            alpha: theta[1].exp(),
            u_p: theta[2].exp(),
            v_p: theta[3].exp(),
            a: theta[4].exp(),
            b: theta[5].exp(),
            s: theta[6].exp(),
            beta: theta[7].exp(),
            u_c: theta[8].exp(),
            v_c: theta[9].exp(),
        };
        let mut nll = 0.0;
        for h in &scaled {
            match complaint_log_components(&p, h) {
                Ok((li, la)) => {
                    let ll = log_sum_exp(li, la);
                    if !ll.is_finite() {
                        return f64::INFINITY;
                    }
                    nll -= h.weight * ll;
                }
                Err(_) => return f64::INFINITY,
            }
        }
        if nll.is_finite() { nll } else { f64::INFINITY }
    };

    let clamped_starts: [[f64; 10]; 2] =
        starts.map(|s| s.map(|v| v.clamp(LOG_PARAM_MIN + 0.1, LOG_PARAM_MAX - 0.1)));
    let (sol1, _) = minimize_counted(
        &clamped_starts,
        (LOG_PARAM_MIN, LOG_PARAM_MAX),
        &mut eval_nll,
    );
    let (sol2, _) = minimize_counted(&[sol1.x], (LOG_PARAM_MIN, LOG_PARAM_MAX), &mut eval_nll);
    let sol = if sol2.cost <= sol1.cost { sol2 } else { sol1 };

    if !sol.cost.is_finite() {
        return Err(Error::search_failed(
            "BG/NBD-with-complaints MLE failed to find a finite log-likelihood.",
        ));
    }
    let best_theta = sol.x;
    let best_conv = sol.converged;

    let params = ComplaintParams::new(
        best_theta[0].exp(),
        best_theta[1].exp() * scale,
        best_theta[2].exp(),
        best_theta[3].exp(),
        best_theta[4].exp(),
        best_theta[5].exp(),
        best_theta[6].exp(),
        best_theta[7].exp() * scale,
        best_theta[8].exp(),
        best_theta[9].exp(),
    )?;
    let log_likelihood = total_log_likelihood(&params, histories)?;
    let aic = 20.0 - 2.0 * log_likelihood;
    let bic = 10.0 * total_weight.ln() - 2.0 * log_likelihood;

    Ok(ComplaintFit {
        params,
        log_likelihood,
        aic,
        bic,
        n_customers: total_weight,
        evaluations: total_evals,
        converged: best_conv,
    })
}

// ===========================================================================
// Public API: Modified BG/NBD (Batislam et al. 2007, not opened; Wagner & Hoppe 2008, not opened)
// ===========================================================================

/// Individual log-likelihood for the Modified BG/NBD (MBG/NBD) model
/// (Batislam, Denizel, and Filiztekin 2007, not opened; Van Oest and Knox 2011).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if log-likelihood terms
/// overflow.
pub fn mbgnbd_log_likelihood(params: &MbgNbdParams, history: &MbgNbdHistory) -> Result<f64, Error> {
    params.validate()?;
    history.validate()?;
    let (ln_inact, ln_act) = mbgnbd_log_components(params, history)?;
    let ll = log_sum_exp(ln_inact, ln_act);
    if !ll.is_finite() {
        return Err(Error::out_of_range("MBG/NBD log-likelihood is not finite."));
    }
    Ok(ll)
}

/// Weighted total log-likelihood for the MBG/NBD model.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` is invalid,
/// `histories` is empty, or any history is invalid; or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the total overflows.
pub fn mbgnbd_total_log_likelihood(
    params: &MbgNbdParams,
    histories: &[MbgNbdHistory],
) -> Result<f64, Error> {
    params.validate()?;
    if histories.is_empty() {
        return Err(Error::invalid("histories must not be empty."));
    }
    let mut total = 0.0;
    for h in histories {
        h.validate()?;
        if h.weight == 0.0 {
            continue;
        }
        let (li, la) = mbgnbd_log_components(params, h)?;
        total += h.weight * log_sum_exp(li, la);
        if !total.is_finite() {
            return Err(Error::out_of_range(
                "Total MBG/NBD log-likelihood overflowed binary64.",
            ));
        }
    }
    Ok(total)
}

/// Probability that a customer is active at `observed_age + horizon` under MBG/NBD.
///
/// At `horizon == 0.0`, returns the closed-form `P(active at T | x_p, t_x, T)`. For
/// `horizon > 0.0`, evaluates the Laplace Beta expectation with 32-point Gauss-Jacobi and
/// adaptive dyadic logit quadrature. The quadrature carries no stated error bound. Its relative
/// error grows when the horizon is thousands of times `alpha + T` and a Beta shape is small.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid or `horizon` is negative or nonfinite;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn mbgnbd_probability_active(
    params: &MbgNbdParams,
    history: &MbgNbdHistory,
    horizon: f64,
) -> Result<f64, Error> {
    params.validate()?;
    history.validate()?;
    if !horizon.is_finite() || horizon < 0.0 {
        return Err(Error::invalid("horizon must be finite and nonnegative."));
    }
    let (li, la) = mbgnbd_log_components(params, history)?;
    let p_t = logistic_active(li, la);
    if horizon == 0.0 || p_t == 0.0 {
        return Ok(p_t);
    }
    let xp = f64::from(history.repeat_purchases);
    let rp = params.r + xp;
    let ap = params.alpha + history.observed_age;
    let p_qp = params.u_p;
    let q_qp = params.v_p + xp + 1.0;
    let (qp_n, qp_w) = gauss_beta_rule(p_qp, q_qp, 32)?;
    let surv = eval_beta_power_expectation(p_qp, q_qp, rp, horizon / ap, &qp_n, &qp_w);
    Ok((p_t * surv).clamp(0.0, 1.0))
}

/// Continuously discounted expected future purchases under MBG/NBD over `(T, T + horizon]`
/// (or `(T, infinity)` when `horizon` is `None`).
///
/// Evaluates the finite-horizon integral with dyadic 24-point Gauss-Legendre panels and the
/// infinite-horizon integral with `h = 1/32` Takahasi-Mori exp-sinh quadrature combined with
/// 32-point Gauss-Jacobi / mode-centered logit Beta expectation. The quadrature carries no
/// stated error bound. Its relative error grows when the horizon or `1 / delta` is thousands of
/// times `alpha + T` and a Beta shape is small.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid, `continuous_discount_rate` is negative or nonfinite, `horizon` is `Some` with a
/// negative or nonfinite value, or `horizon` is `None` with zero discount rate;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn mbgnbd_discounted_expected_purchases(
    params: &MbgNbdParams,
    history: &MbgNbdHistory,
    horizon: Option<f64>,
    continuous_discount_rate: f64,
) -> Result<f64, Error> {
    params.validate()?;
    history.validate()?;
    if !continuous_discount_rate.is_finite() || continuous_discount_rate < 0.0 {
        return Err(Error::invalid(
            "continuous_discount_rate must be finite and nonnegative.",
        ));
    }
    if let Some(t) = horizon {
        if !t.is_finite() || t < 0.0 {
            return Err(Error::invalid("horizon must be finite and nonnegative."));
        }
        if t == 0.0 {
            return Ok(0.0);
        }
    } else if continuous_discount_rate <= 0.0 {
        return Err(Error::invalid(
            "Infinite-horizon discounted expected purchases require continuous_discount_rate > 0.",
        ));
    }

    let (li, la) = mbgnbd_log_components(params, history)?;
    let p_t = logistic_active(li, la);
    if p_t == 0.0 {
        return Ok(0.0);
    }

    let xp = f64::from(history.repeat_purchases);
    let rp = params.r + xp;
    let ap = params.alpha + history.observed_age;
    let p_qp = params.u_p;
    let q_qp = params.v_p + xp + 1.0;
    let integral = match horizon {
        Some(t_end) => {
            let (qp_n, qp_w) = gauss_beta_rule(p_qp, q_qp, 32)?;

            let t_cap = if continuous_discount_rate > 0.0 {
                t_end.min(45.0 / continuous_discount_rate)
            } else {
                t_end
            };
            let (u_n, u_w) = gauss_beta_rule(1.0, 1.0, 24)?;
            let char_scale = if continuous_discount_rate > 0.0 {
                (1.0 / continuous_discount_rate).min(ap / rp)
            } else {
                ap / rp
            }
            .max(1e-12);
            let mut sum = 0.0;
            let mut lo = 0.0;
            let mut step = char_scale.min(t_cap);
            while lo < t_cap {
                let hi = if lo + 1.5 * step >= t_cap {
                    t_cap
                } else {
                    lo + step
                };
                let len = hi - lo;
                for (&u, &wu) in u_n.iter().zip(u_w.iter()) {
                    let tau = lo + len * u;
                    let disc = if continuous_discount_rate > 0.0 {
                        let dt = continuous_discount_rate * tau;
                        if dt > 745.0 {
                            continue;
                        }
                        (-dt).exp()
                    } else {
                        1.0
                    };
                    let inner =
                        eval_beta_power_expectation(p_qp, q_qp, rp + 1.0, tau / ap, &qp_n, &qp_w);
                    sum += len * wu * disc * inner;
                }
                if hi >= t_cap {
                    break;
                }
                lo = hi;
                step = (step * 2.0).max(1e-12);
            }
            sum
        }
        None => discounted_survival_integral(rp, ap, p_qp, q_qp, continuous_discount_rate, 32)?,
    };

    let res = p_t * (rp / ap) * integral;
    if !res.is_finite() || res < 0.0 {
        return Err(Error::out_of_range(
            "MBG/NBD discounted expected purchases overflowed binary64.",
        ));
    }
    Ok(res)
}

// BG/NBD and MBG/NBD have different posterior shapes but the same future
// purchase intensity given those shapes. Multiply by P(active) * rp/ap.
pub(crate) fn discounted_survival_integral(
    rp: f64,
    ap: f64,
    p_qp: f64,
    q_qp: f64,
    continuous_discount_rate: f64,
    subdivisions: i32,
) -> Result<f64, Error> {
    let (qp_n, qp_w) = gauss_beta_rule(p_qp, q_qp, 32)?;

    let scale = (1.0 / continuous_discount_rate).min(ap / rp);
    let h_step = 1.0 / subdivisions as f64;
    let mut sum = 0.0;
    for k in -6 * subdivisions..=6 * subdivisions {
        let u = (k as f64) * h_step;
        let arg = FRAC_PI_2 * u.sinh();
        if arg.abs() > 600.0 {
            continue;
        }
        let tau = scale * arg.exp();
        let dt = continuous_discount_rate * tau;
        if dt > 45.0 {
            if k > 0 {
                break;
            }
            continue;
        }
        let wt = h_step * FRAC_PI_2 * u.cosh() * tau * (-dt).exp();
        if wt < 1e-18 * scale {
            continue;
        }
        let inner = eval_beta_power_expectation(p_qp, q_qp, rp + 1.0, tau / ap, &qp_n, &qp_w);
        sum += wt * inner;
    }
    Ok(sum)
}

/// Undiscounted expected number of future purchases under MBG/NBD over `(T, T + horizon]`
/// (Batislam, Denizel, and Filiztekin 2007, not opened; Wagner and Hoppe 2008, not opened).
///
/// Evaluated via the numerical quadrature described in [`mbgnbd_discounted_expected_purchases`],
/// which carries no stated error bound. Its relative error grows when the horizon is thousands
/// of times `alpha + T` and a Beta shape is small.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid or `horizon` is negative or nonfinite;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn mbgnbd_expected_purchases(
    params: &MbgNbdParams,
    history: &MbgNbdHistory,
    horizon: f64,
) -> Result<f64, Error> {
    mbgnbd_discounted_expected_purchases(params, history, Some(horizon), 0.0)
}

/// Computes `P(active at T)`, `P(active at T + horizon)`, and undiscounted `E[Y(horizon)]`
/// under the MBG/NBD model. The quadrature carries no stated error bound, and its relative
/// error grows when the horizon is thousands of times `alpha + T` and a Beta shape is small.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid or `horizon` is negative or nonfinite;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn mbgnbd_predict(
    params: &MbgNbdParams,
    history: &MbgNbdHistory,
    horizon: f64,
) -> Result<MbgNbdPrediction, Error> {
    params.validate()?;
    history.validate()?;
    if !horizon.is_finite() || horizon < 0.0 {
        return Err(Error::invalid("horizon must be finite and nonnegative."));
    }
    let (li, la) = mbgnbd_log_components(params, history)?;
    let p_t = logistic_active(li, la);
    let p_h = mbgnbd_probability_active(params, history, horizon)?;
    let ey = mbgnbd_expected_purchases(params, history, horizon)?;
    Ok(MbgNbdPrediction {
        probability_active_at_t: p_t,
        probability_active_at_horizon: p_h,
        expected_purchases: ey,
    })
}

/// Fits the four-parameter MBG/NBD model by bounded multi-start maximum likelihood estimation.
/// The fit can move in its last digits with the order of the rows.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `histories` is empty,
/// any history fails validation, or total observation weight is zero or nonfinite;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `histories.len()` exceeds
/// [`MAX_FIT_ROWS`]; [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if no
/// weighted history has repeat purchases; [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed)
/// if optimization fails to find a finite log-likelihood; or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if total log-likelihood overflows.
pub fn fit_mbgnbd(histories: &[MbgNbdHistory]) -> Result<MbgNbdFit, Error> {
    if histories.is_empty() {
        return Err(Error::invalid("histories must not be empty."));
    }
    if histories.len() > MAX_FIT_ROWS {
        return Err(Error::work_limit(
            "histories exceeds MAX_FIT_ROWS for MBG/NBD fitting.",
        ));
    }

    let mut total_weight = 0.0;
    let mut sum_t = 0.0;
    let mut has_repeat = false;
    for h in histories {
        h.validate()?;
        if h.weight == 0.0 {
            continue;
        }
        total_weight += h.weight;
        sum_t += h.weight * h.observed_age;
        if h.repeat_purchases > 0 {
            has_repeat = true;
        }
    }
    if total_weight <= 0.0 || !total_weight.is_finite() {
        return Err(Error::invalid(
            "histories must have positive finite total weight.",
        ));
    }
    if !has_repeat {
        return Err(Error::not_identified(
            "MBG/NBD fit requires at least one positive-weight customer with repeat_purchases > 0.",
        ));
    }

    let scale = (sum_t / total_weight).max(1e-12);
    let scaled: Vec<MbgNbdHistory> = histories
        .iter()
        .filter(|h| h.weight > 0.0)
        .map(|h| MbgNbdHistory {
            repeat_purchases: h.repeat_purchases,
            last_repeat_age: h.last_repeat_age / scale,
            observed_age: h.observed_age / scale,
            weight: h.weight / total_weight,
        })
        .collect();

    let mut total_evals = 0usize;
    let mut eval_nll = |theta: [f64; 4]| -> f64 {
        total_evals += 1;
        if theta
            .iter()
            .any(|&v| !v.is_finite() || !(LOG_PARAM_MIN..=LOG_PARAM_MAX).contains(&v))
        {
            return f64::INFINITY;
        }
        let p = MbgNbdParams {
            r: theta[0].exp(),
            alpha: theta[1].exp(),
            u_p: theta[2].exp(),
            v_p: theta[3].exp(),
        };
        let mut nll = 0.0;
        for h in &scaled {
            match mbgnbd_log_components(&p, h) {
                Ok((li, la)) => {
                    let ll = log_sum_exp(li, la);
                    if !ll.is_finite() {
                        return f64::INFINITY;
                    }
                    nll -= h.weight * ll;
                }
                Err(_) => return f64::INFINITY,
            }
        }
        if nll.is_finite() { nll } else { f64::INFINITY }
    };

    let starts: [[f64; 4]; 3] = [
        [0.0, 0.0, -0.5, 1.0],
        [-0.7, -0.5, 0.2, 1.5],
        [0.7, 0.7, -1.2, 0.3],
    ];
    let (sol1, _) = minimize_counted(&starts, (LOG_PARAM_MIN, LOG_PARAM_MAX), &mut eval_nll);
    let (sol2, _) = minimize_counted(&[sol1.x], (LOG_PARAM_MIN, LOG_PARAM_MAX), &mut eval_nll);
    let sol = if sol2.cost <= sol1.cost { sol2 } else { sol1 };

    if !sol.cost.is_finite() {
        return Err(Error::search_failed(
            "MBG/NBD MLE failed to find a finite log-likelihood.",
        ));
    }
    let best_pt = sol.x;
    let best_conv = sol.converged;

    let params = MbgNbdParams::new(
        best_pt[0].exp(),
        best_pt[1].exp() * scale,
        best_pt[2].exp(),
        best_pt[3].exp(),
    )?;
    let log_likelihood = mbgnbd_total_log_likelihood(&params, histories)?;
    let aic = 8.0 - 2.0 * log_likelihood;
    let bic = 4.0 * total_weight.ln() - 2.0 * log_likelihood;

    Ok(MbgNbdFit {
        params,
        log_likelihood,
        aic,
        bic,
        n_customers: total_weight,
        evaluations: total_evals,
        converged: best_conv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn gauss_beta_moments_are_exact() {
        for &(p, q) in &[(0.15, 0.35), (0.5, 0.5), (1.0, 1.0), (2.5, 7.5)] {
            let (nodes, weights) = gauss_beta_rule(p, q, 10).unwrap();
            let m1: f64 = nodes.iter().zip(&weights).map(|(&u, &w)| u * w).sum();
            let m2: f64 = nodes.iter().zip(&weights).map(|(&u, &w)| u * u * w).sum();
            let e1 = p / (p + q);
            let e2 = (p * (p + 1.0)) / ((p + q) * (p + q + 1.0));
            assert!((m1 - e1).abs() < 1e-13, "p={p}, q={q}: m1={m1}, e1={e1}");
            assert!((m2 - e2).abs() < 1e-13, "p={p}, q={q}: m2={m2}, e2={e2}");
        }
    }

    #[test]
    fn complaint_history_validation_refusals() {
        assert_eq!(
            ComplaintHistory::new(0, 2, 0, true, 0.0, 10.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ComplaintHistory::new(1, 0, 0, true, 5.0, 10.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ComplaintHistory::new(0, 1, 0, false, 0.0, 10.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            ComplaintHistory::new(0, 0, 0, false, 2.0, 10.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
}
