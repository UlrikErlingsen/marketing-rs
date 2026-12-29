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
//! (Batislam, Denizel, and Filiztekin 2007; Wagner and Hoppe 2008).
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
//! - **Modified BG/NBD (MBG/NBD)** (Batislam, Denizel, and Filiztekin 2007; Wagner and Hoppe
//!   2008): the four-parameter complaint-free special case (`r, alpha, u_p, v_p`) allowing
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
//! - E. P. Batislam, M. Denizel, and A. Filiztekin (2007), "Empirical validation and comparison
//!   of models for customer base analysis," *International Journal of Research in Marketing*
//!   24(3), 201–209. <https://doi.org/10.1016/j.ijresmar.2006.12.005>. Dropout at time zero and
//!   the individual likelihood Eq. (1), p. 204; likelihood of a random customer, Appendix A, p. 208;
//!   activity probability Eq. (5), p. 209. Its `a` and `b` are `u_p` and `v_p` here. The conditional
//!   expected purchases printed last on p. 209 are wrong and are not used.
//! - U. Wagner and D. Hoppe (2008), "Erratum on the MBG/NBD model," *International Journal of
//!   Research in Marketing* 25(3), 225–226. <https://doi.org/10.1016/j.ijresmar.2008.06.003>. The
//!   corrected conditional expected purchases are Eq. (2), p. 225. [`mbgnbd_expected_purchases`]
//!   computes the same quantity by quadrature.
//! - E. P. Batislam, M. Denizel, and A. Filiztekin (2008), "Formal response to 'Erratum on the MBG/NBD
//!   Model'," *International Journal of Research in Marketing* 25(3), 227.
//!   <https://doi.org/10.1016/j.ijresmar.2008.06.004>. The authors confirm the correction.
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
//!   for short horizons and the trapezoidal rule over the log odds for long ones, combined with
//!   Gauss–Legendre quadrature (finite horizons) or Takahasi–Mori exp-sinh quadrature (infinite
//!   discounted horizons). The step of the trapezoidal rule follows the spread of each law, and the
//!   rule checks itself: its two interleaved halves must agree within `2^-44`. The expectation over
//!   `q_p`, which a long horizon needs at hundreds of thousands of places, comes from polynomials
//!   whose interpolation error is bounded by `2^-55` relative to the value. Where that bound does
//!   not hold it is integrated for each place. The same call gives the same bits on the same
//!   platform.
//! - The answer key of the complaints forecasts holds 67 cases, in which two calculations agree
//!   to 18 digits: shapes from 0.05
//!   to 100,000 for `q_p` and to 1,000 for `mu` and `q_c`, second shapes of `1e-25`, 0 to 250 repeat
//!   purchases, and horizons from `1e-15` time units to infinity. The forecasts and both
//!   activity probabilities are within `1e-14` of it, relative to the value. That is a measured error
//!   and not a bound for every input.
//! - A complaints forecast is refused when its shapes, purchases or horizon are so extreme that the
//!   arithmetic would overflow, or that it would need more than about a billion points, or more than about
//!   a million for one of its beta laws. Close to the first limit it takes a long time.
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
use crate::optimizer::Solution;
use crate::parallel;
use statrs::function::gamma::ln_gamma;
use std::f64::consts::FRAC_PI_2;

mod log_odds_rule;
mod power_table;
use log_odds_rule::{Rule, Steepness, log_odds_rule};
use power_table::PowerTable;

/// Maximum number of customer histories admitted by [`fit`] and [`fit_mbgnbd`].
pub const MAX_FIT_ROWS: usize = 200_000;

const KEEP_MARGIN: f64 = 1e-10;
/// The same margin where only one of the two ends meets the stopping rule.
const EDGE_ROUNDING: f64 = 1e-8;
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
    ///
    /// It does not say that the data identify every parameter. The search ends at `exp(-12)`, about 0.000006, and `exp(12)`, about 163,000
    /// (`alpha` and `beta` in units of the mean observed age), and a parameter there is no estimate. That is common
    /// with a few hundred customers, and three customers with three repeat purchases and two complaints each can also give `true`.
    /// The likelihood hardly changes there, and this field can change with the order of the rows, the unit of time or the operating system.
    ///
    /// Fit [`bgnbd::fit`](crate::bgnbd::fit) first and read its [`status`](crate::bgnbd::Fit::status). Without an
    /// interior maximum there, this larger model has less to go on.
    pub converged: bool,
}

/// Four-parameter specification for the Modified BG/NBD (MBG/NBD) model
/// (Batislam, Denizel, and Filiztekin 2007; Wagner and Hoppe 2008; Van Oest and Knox 2011).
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
    ///
    /// It does not say that the data identify every parameter. The search ends at `exp(-12)`, about 0.000006, and `exp(12)`, about 163,000
    /// (`alpha` in units of the mean observed age), and a parameter there is no estimate. That is common
    /// with a few hundred customers, and three customers with one repeat purchase each can also give `true`. The likelihood
    /// hardly changes there, and this field can change with the order of the rows, the unit of time or the operating system.
    ///
    /// Fit [`bgnbd::fit`](crate::bgnbd::fit) first and read its [`status`](crate::bgnbd::Fit::status). Without an
    /// interior maximum there, this larger model has less to go on.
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

/// The parts of the Van Oest and Knox (2011) likelihood that depend on the parameters alone.
struct ComplaintConstants {
    ln_b_ab: f64,
    ln_b_upvp: f64,
    ln_b_ucvc: f64,
    ln_gamma_r: f64,
    r_ln_alpha: f64,
    ln_gamma_s: f64,
    s_ln_beta: f64,
}

impl ComplaintConstants {
    fn new(p: &ComplaintParams) -> Self {
        Self {
            ln_b_ab: ln_beta(p.a, p.b),
            ln_b_upvp: ln_beta(p.u_p, p.v_p),
            ln_b_ucvc: ln_beta(p.u_c, p.v_c),
            ln_gamma_r: ln_gamma(p.r),
            r_ln_alpha: p.r * p.alpha.ln(),
            ln_gamma_s: ln_gamma(p.s),
            s_ln_beta: p.s * p.beta.ln(),
        }
    }
}

/// The parts of the likelihood of one history that depend on its counts and not on its times. Histories with the
/// same counts share them.
struct ComplaintCountTerms {
    common: f64,
    inactive_p: f64,
    inactive_c: f64,
    active_p: f64,
    active_c: f64,
}

impl ComplaintCountTerms {
    fn new(p: &ComplaintParams, k: &ComplaintConstants, h: &ComplaintHistory) -> Self {
        let xp = f64::from(h.repeat_purchases);
        let xcp = f64::from(h.same_day_complaints);
        let xc = f64::from(h.lagged_complaints);
        let zc = if h.last_event_had_complaint { 1.0 } else { 0.0 };
        Self {
            common: ln_gamma(p.r + xp) - k.ln_gamma_r + k.r_ln_alpha + ln_gamma(p.s + xc)
                - k.ln_gamma_s
                + k.s_ln_beta
                + ln_beta(p.a + xcp, p.b + (xp - xcp + 1.0))
                - k.ln_b_ab,
            inactive_p: ln_beta(p.u_p + (1.0 - zc), p.v_p + (xp - xcp + zc)),
            inactive_c: ln_beta(p.u_c + zc, p.v_c + (xcp + xc - zc)),
            active_p: ln_beta(p.u_p, p.v_p + (xp - xcp + 1.0)),
            active_c: ln_beta(p.u_c, p.v_c + xcp + xc),
        }
    }
}

/// ln of the odds of having left at the observed age: of the ratio of the two terms of Van Oest and Knox (2011),
/// Eq. (1), p. 31. The gamma functions of the two terms cancel but for one ratio of a shape of the last
/// event's dropout probability to the count that goes with it, so the ratio is formed without them.
fn log_odds_left(p: &ComplaintParams, h: &ComplaintHistory) -> Result<f64, Error> {
    // The likelihood itself must be a number.
    complaint_log_components(p, h)?;
    let xp = f64::from(h.repeat_purchases);
    let xcp = f64::from(h.same_day_complaints);
    let xc = f64::from(h.lagged_complaints);
    let (tx, gap) = (h.last_event_age, h.observed_age - h.last_event_age);
    let dropout = if h.last_event_had_complaint {
        p.u_c.ln() - (p.v_c + (xcp + xc - 1.0)).ln()
    } else {
        p.u_p.ln() - (p.v_p + (xp - xcp)).ln()
    };
    // ln of `(start + gap) / start`.
    let grown = |start: f64| {
        let ratio = gap / start;
        if ratio.is_finite() {
            ratio.ln_1p()
        } else {
            (start + gap).ln() - start.ln()
        }
    };
    Ok(dropout + (p.r + xp) * grown(p.alpha + tx) + (p.s + xc) * grown(p.beta + tx))
}

/// Computes `(ln_inactive, ln_active)` for the Van Oest and Knox (2011) model: the two terms of
/// their Eq. (1), p. 31 (Eq. (A.2), p. 36).
fn complaint_log_components(
    p: &ComplaintParams,
    h: &ComplaintHistory,
) -> Result<(f64, f64), Error> {
    let k = ComplaintConstants::new(p);
    complaint_log_components_at(p, &k, &ComplaintCountTerms::new(p, &k, h), h)
}

/// [`complaint_log_components`] from the terms of the history's counts.
fn complaint_log_components_at(
    p: &ComplaintParams,
    k: &ComplaintConstants,
    c: &ComplaintCountTerms,
    h: &ComplaintHistory,
) -> Result<(f64, f64), Error> {
    let xp = f64::from(h.repeat_purchases);
    let xc = f64::from(h.lagged_complaints);
    let tx = h.last_event_age;
    let t = h.observed_age;

    let ln_inactive = c.common - (p.r + xp) * (p.alpha + tx).ln() - (p.s + xc) * (p.beta + tx).ln()
        + c.inactive_p
        - k.ln_b_upvp
        + c.inactive_c
        - k.ln_b_ucvc;

    let ln_active = c.common - (p.r + xp) * (p.alpha + t).ln() - (p.s + xc) * (p.beta + t).ln()
        + c.active_p
        - k.ln_b_upvp
        + c.active_c
        - k.ln_b_ucvc;

    if !ln_inactive.is_finite() || !ln_active.is_finite() {
        return Err(Error::out_of_range(
            "BG/NBD-with-complaints log-likelihood overflowed binary64.",
        ));
    }
    Ok((ln_inactive, ln_active))
}

/// The parts of the MBG/NBD likelihood that depend on the parameters alone.
struct MbgNbdConstants {
    ln_gamma_r: f64,
    r_ln_alpha: f64,
    ln_b_upvp: f64,
}

impl MbgNbdConstants {
    fn new(p: &MbgNbdParams) -> Self {
        Self {
            ln_gamma_r: ln_gamma(p.r),
            r_ln_alpha: p.r * p.alpha.ln(),
            ln_b_upvp: ln_beta(p.u_p, p.v_p),
        }
    }
}

/// The parts of the MBG/NBD likelihood of one history that depend on its repeat count and not on its times.
struct MbgNbdCountTerms {
    common: f64,
    inactive: f64,
    active: f64,
}

impl MbgNbdCountTerms {
    fn new(p: &MbgNbdParams, k: &MbgNbdConstants, repeat_purchases: u32) -> Self {
        let xp = f64::from(repeat_purchases);
        Self {
            common: ln_gamma(p.r + xp) - k.ln_gamma_r + k.r_ln_alpha - k.ln_b_upvp,
            inactive: ln_beta(p.u_p + 1.0, p.v_p + xp),
            active: ln_beta(p.u_p, p.v_p + xp + 1.0),
        }
    }
}

/// Computes `(ln_inactive, ln_active)` for MBG/NBD (Batislam et al. 2007, Appendix A, p. 208; Van Oest & Knox 2011).
/// The two terms of Van Oest and Knox's Eq. (2), p. 31, whose printed `a + t_x` stands for `alpha + t_x`.
fn mbgnbd_log_components(p: &MbgNbdParams, h: &MbgNbdHistory) -> Result<(f64, f64), Error> {
    let k = MbgNbdConstants::new(p);
    mbgnbd_log_components_at(p, &MbgNbdCountTerms::new(p, &k, h.repeat_purchases), h)
}

/// [`mbgnbd_log_components`] from the terms of the history's repeat count.
fn mbgnbd_log_components_at(
    p: &MbgNbdParams,
    c: &MbgNbdCountTerms,
    h: &MbgNbdHistory,
) -> Result<(f64, f64), Error> {
    let xp = f64::from(h.repeat_purchases);
    let tx = h.last_repeat_age;
    let t = h.observed_age;

    let ln_inactive = c.common - (p.r + xp) * (p.alpha + tx).ln() + c.inactive;
    let ln_active = c.common - (p.r + xp) * (p.alpha + t).ln() + c.active;

    if !ln_inactive.is_finite() || !ln_active.is_finite() {
        return Err(Error::out_of_range(
            "MBG/NBD log-likelihood overflowed binary64.",
        ));
    }
    Ok((ln_inactive, ln_active))
}

/// Rough times in nanoseconds of the terms of one set of counts and of the rest of one history's likelihood. They
/// only decide how many threads a sum starts.
const COUNT_COST: u64 = 600;
const ROW_COST: u64 = 60;

/// The distinct keys of `rows` in the order of their first row, and the place of each row's key among them.
fn distinct<T, K: std::hash::Hash + Eq>(
    rows: &[T],
    key: impl Fn(&T) -> K,
) -> (Vec<&T>, Vec<usize>) {
    let mut places = std::collections::HashMap::new();
    let mut first = Vec::new();
    let place = rows
        .iter()
        .map(|row| {
            *places.entry(key(row)).or_insert_with(|| {
                first.push(row);
                first.len() - 1
            })
        })
        .collect();
    (first, place)
}

/// Minus the weighted sum of the log likelihoods of the histories, from the two terms `components(i)` of each, or
/// infinity when one of them is not finite.
fn mean_nll(
    rows: usize,
    components: impl Fn(usize) -> Result<(f64, f64), Error> + Sync,
    weight: impl Fn(usize) -> f64,
) -> f64 {
    let mut nll = 0.0;
    let finite = parallel::try_fold(
        rows,
        ROW_COST,
        |i| {
            let (li, la) = components(i).map_err(|_| ())?;
            let ll = log_sum_exp(li, la);
            if ll.is_finite() { Ok(ll) } else { Err(()) }
        },
        |i, ll| nll -= weight(i) * ll,
    );
    if finite.is_ok() && nll.is_finite() {
        nll
    } else {
        f64::INFINITY
    }
}

/// The search of both fits: from the starts, and once more from the point that search ends at, which wins a tie. Also
/// returns the number of evaluations.
fn search_twice<const N: usize>(
    starts: &[[f64; N]],
    rows: usize,
    objective: impl Fn([f64; N]) -> f64 + Sync,
) -> (Solution<N>, usize) {
    let search = |starts: &[[f64; N]]| {
        parallel::minimize(
            starts,
            (LOG_PARAM_MIN, LOG_PARAM_MAX),
            ROW_COST.saturating_mul(500 * rows as u64),
            || (),
            |(), theta| objective(theta),
        )
    };
    let first = search(starts);
    let second = search(&[first.solution.x]);
    let solution = if second.solution.cost <= first.solution.cost {
        second.solution
    } else {
        first.solution
    };
    (solution, first.evaluations + second.evaluations)
}

/// The better end of two of these searches: from `starts` and from `limits`. The second counts only when its mean log
/// likelihood is higher by more than [`KEEP_MARGIN`], relative to one plus its size, so an equal end changes no answer.
/// Where only one end meets the stopping rule, the margin is [`EDGE_ROUNDING`] in favour of that end.
fn search_limits<const N: usize>(
    starts: &[[f64; N]],
    limits: &[[f64; N]],
    rows: usize,
    objective: impl Fn([f64; N]) -> f64 + Sync,
) -> (Solution<N>, usize) {
    let (first, first_evaluations) = search_twice(starts, rows, &objective);
    if limits.is_empty() {
        return (first, first_evaluations);
    }
    let (second, second_evaluations) = search_twice(limits, rows, &objective);
    // With shapes near the edge of the box the likelihood rounds by more than the stopping rule allows, so a search
    // can miss the rule by chance. Where two ends are equal within that rounding, one that meets the rule is kept.
    let margin = match (first.converged, second.converged) {
        (true, false) => EDGE_ROUNDING,
        (false, true) => -EDGE_ROUNDING,
        _ => KEEP_MARGIN,
    };
    let solution = if second.cost < first.cost - margin * (1.0 + first.cost.abs()) {
        second
    } else {
        first
    };
    (solution, first_evaluations + second_evaluations)
}

/// The probability of being active, `1 / (1 + e^left)`, from ln of the odds of having left.
#[inline]
fn active(left: f64) -> f64 {
    if left > 700.0 {
        // `e^left` overflows from 710, where the probability is still a subnormal number.
        (-left).exp()
    } else if left < -745.0 {
        1.0
    } else {
        1.0 / (1.0 + left.exp())
    }
}

/// `active(left) (shape / scale) length` for a positive shape and scale, also where the probability, the rate or a product on
/// the way is no normal number.
fn active_purchases(left: f64, (shape, scale): (f64, f64), length: f64) -> f64 {
    let rate = shape / scale;
    if left <= 700.0 {
        let first = active(left) * rate;
        if rate.is_normal() && first.is_normal() {
            return first * length;
        }
    } else {
        let part = (-0.25 * left).exp();
        let first = rate * length;
        let before = first * part * part * part;
        if rate.is_normal() && first.is_normal() && before.is_normal() {
            return before * part;
        }
    }
    if length == 0.0 || !length.is_finite() {
        return length;
    }
    // Significands and exponents apart. The other three factors are below `e^2200`, so nothing is left beyond 5600.
    if left > 5600.0 {
        return 0.0;
    }
    let ((shape, a), (scale, b), (length, c)) = (parts(shape), parts(scale), parts(length));
    let mut value = shape / scale * length;
    let mut exponent = a - b + c;
    let (part, count) = if left <= 700.0 {
        (active(left), 1)
    } else {
        ((-0.125 * left).exp(), 8)
    };
    for _ in 0..count {
        let (factor, d) = parts(part);
        value *= factor;
        exponent += d;
    }
    let (value, d) = parts(value);
    exponent += d;
    let power = |exponent: i32| f64::from_bits(((1023 + exponent) as u64) << 52);
    if exponent > 1023 {
        f64::INFINITY
    } else if exponent >= -1022 {
        value * power(exponent)
    } else {
        // Exact but for the last product, which rounds to a subnormal number.
        value * power(-1022) * power((exponent + 1022).max(-1022))
    }
}

/// A positive number as a significand in `[1, 2)` and the exponent of a power of two.
fn parts(x: f64) -> (f64, i32) {
    let (x, lift) = if x.is_normal() {
        (x, 0)
    } else {
        (x * (1_u64 << 60) as f64, 60)
    };
    let bits = x.to_bits();
    let significand = f64::from_bits((bits % (1 << 52)) | 1.0_f64.to_bits());
    (significand, (bits >> 52) as i32 - 1023 - lift)
}

/// Whether the probability of being active rounds to zero, and still does times the purchases at `rate = shape / scale` over
/// the time `length`. The smallest binary64 number is `e^(-744.4)`.
fn nothing_left(left: f64, (shape, scale): (f64, f64), length: f64) -> bool {
    active(left) == 0.0 && shape.ln() - scale.ln() + length.ln() - left < -746.0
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

/// Whether `(1 + z x)^(-m)` changes so little over `[0, 1]` that a 32-point Gauss-Jacobi rule integrates it.
fn near(m: f64, z: f64) -> bool {
    z <= 4.0 && m * z <= 8.0
}

/// The integral of `(1 + z x)^(-m)` by a rule for a beta law.
fn power_at_rule(m: f64, z: f64, (nodes, weights): (&[f64], &[f64])) -> f64 {
    let mut acc = 0.0;
    for (&x, &w) in nodes.iter().zip(weights) {
        acc += w * (-m * (z * x).ln_1p()).exp();
    }
    acc
}

/// Evaluates `E_{X ~ Beta(p_beta, q_beta)}[(1 + z * X)^(-m)]` for `z >= 0` by quadrature.
///
/// For `z <= 4.0` and `m * z <= 8.0`, the precomputed 32-point Gauss-Jacobi rule is used directly.
/// Otherwise, the exact unique mode of the logit-transformed log-integrand is solved in closed form
/// from the quadratic stationarity condition and integrated outward in both directions with
/// drop-controlled panels of 16-point Gauss-Legendre quadrature. Its relative error grows
/// with `z` when `p_beta` is small.
fn eval_beta_power_expectation(
    p_beta: f64,
    q_beta: f64,
    m: f64,
    z: f64,
    u_nodes: &[f64],
    u_weights: &[f64],
) -> f64 {
    // For `q_beta >= 1`, which every caller has, the expectation lies below 1 by at most
    // `p (1 + ln(1 + m z))`: the density is at most `p / x`, and `1 - (1 + z x)^(-m)` at most
    // `min(1, m z x)`. Under half a last digit the answer is 1, and the walk outward from the mode
    // could not reach the weight, which lies as far as `1 / p` away.
    if z <= 0.0 || (q_beta >= 1.0 && p_beta * (1.0 + (m * z).ln_1p()) <= 0.25 * f64::EPSILON) {
        return 1.0;
    }
    if near(m, z) {
        return power_at_rule(m, z, (u_nodes, u_weights));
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

    let log_b = ln_beta(p_beta, q_beta);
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

/// The 32-point Gauss-Jacobi rule for `X ~ Beta(p, q)` as a [`Rule`].
fn polynomial_rule(p: f64, q: f64) -> Result<Rule, Error> {
    let (x, weights) = gauss_beta_rule(p, q, 32)?;
    let rest = x.iter().map(|x| 1.0 - x).collect();
    Ok(Rule { x, rest, weights })
}

/// The rule for `X ~ Beta(p, q)` that a long horizon needs. A law with a shape below `1e-290` or shapes that differ by more
/// than a factor of `1e290` is held by the Gauss-Jacobi rule: it is a point mass at 0 or 1, or one at both, to rounding.
///
/// # Errors
///
/// Those of the rules, and [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) when `f` can be so
/// much larger away from a point mass that what is left there counts.
fn steep_rule(p: f64, q: f64, f: Steepness, least: f64) -> Result<Rule, Error> {
    let (small, large) = (p.min(q), p.max(q));
    if small >= 1e-290 && small / large >= 1e-290 {
        return log_odds_rule(p, q, f, least);
    }
    if small.ln() - large.max(1.0).ln() + f.fall > -40.0 {
        return Err(Error::precision(
            "The shapes and the horizon are too extreme for this forecast.",
        ));
    }
    polynomial_rule(p, q)
}

/// How `(1 + ((1 - mu) q_p + mu q_c) t)^(-m)` depends on `mu`.
fn mu_steepness(m: f64, t: f64) -> Steepness {
    Steepness {
        left: m,
        right: m,
        z: t,
        fall: m * t.ln_1p(),
    }
}

/// How `(1 + ((1 - mu) q_p + mu q_c) t_p)^(-m) (1 + q_c t_c)^(-sc)` depends on `q_c`.
fn qc_steepness(m: f64, t_p: f64, sc: f64, t_c: f64) -> Steepness {
    Steepness {
        left: m + sc,
        right: 0.0,
        z: t_p.max(t_c),
        fall: m * t_p.ln_1p() + sc * t_c.ln_1p(),
    }
}

/// The table of the expectation over `q_p` for the exponent `m`, from which about `calls` values are needed, at
/// `z = (1 - mu) t / (1 + mu q_c t)` with the `mu` of the given rules and `first <= t <= last`.
fn power_table<'a>(
    law: (f64, f64, f64),
    qp_rule: &'a Rule,
    mu_rules: &[&Rule],
    (first, last): (f64, f64),
    calls: usize,
) -> Result<PowerTable<'a>, Error> {
    let rests = mu_rules.iter().flat_map(|rule| &rule.rest);
    let least = rests.fold(1.0, |least: f64, &rest| least.min(rest));
    PowerTable::new(
        law,
        (&qp_rule.x, &qp_rule.weights),
        (least * first / (1.0 + first), last),
        calls,
    )
}

/// The most pairs of nodes over `mu` and `q_c`, counted for every age, of one forecast.
const MOST_PAIRS: u64 = 1 << 30;

/// The number of pairs of nodes over `mu` and `q_c` that `rules` need together.
///
/// # Errors
///
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) above [`MOST_PAIRS`].
fn count_pairs<'a>(rules: impl Iterator<Item = (&'a Rule, &'a Rule)>) -> Result<usize, Error> {
    let mut pairs = 0_u64;
    for (mu, qc) in rules {
        pairs = pairs.saturating_add((mu.x.len() as u64).saturating_mul(qc.x.len() as u64));
        if pairs > MOST_PAIRS {
            return Err(Error::work_limit(
                "The forecast needs too many points for laws this narrow.",
            ));
        }
    }
    Ok(usize::try_from(pairs).unwrap_or(usize::MAX))
}

/// A rough time of the integrand at one pair of nodes in nanoseconds. It only decides how many threads are started.
const NODE_COST: u64 = 60;

/// A term that is at most this part of the sum so far is left out where it would take long. It is `2^-90`, and there are at
/// most `2^30` of them.
const NEGLIGIBLE: f64 = 1.0 / (1_u128 << 90) as f64;

/// Evaluates the conditional expectation
/// `E_{q_p, mu, q_c}[(1 + ((1 - mu) q_p + mu q_c) * tau / ap)^(-m) * (1 + q_c * tau / bc)^(-sc)]`
/// with quadrature rules for `mu` and `q_c`. The expectation over `q_p` for the exponent `m` comes from `table`.
fn eval_complaint_inner_integral(
    m: f64,
    ap: f64,
    (sc, bc): (f64, f64),
    tau: f64,
    mu_rule: &Rule,
    qc_rule: &Rule,
    table: &PowerTable,
) -> f64 {
    let mut inner = 0.0;
    for (&qc, &wc) in qc_rule.x.iter().zip(&qc_rule.weights) {
        let term_c = (-sc * (qc * tau / bc).ln_1p()).exp();
        if term_c == 0.0 {
            continue;
        }
        // The sum so far, on the scale of the inner sum.
        let before = inner / (wc * term_c);
        let mut sub = 0.0;
        let shares = mu_rule.x.iter().zip(&mu_rule.rest);
        for ((&mu, &rest), &wmu) in shares.zip(&mu_rule.weights) {
            let c0_minus_1 = (mu * qc * tau) / ap;
            let c0 = 1.0 + c0_minus_1;
            let c0_pow = (-m * c0_minus_1.ln_1p()).exp();
            if c0_pow == 0.0 {
                continue;
            }
            let weight = wmu * c0_pow;
            let negligible = || (before + sub) * NEGLIGIBLE / weight;
            sub += weight * table.at((rest * tau / ap) / c0, negligible);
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
/// The last event is [compared as stored](crate#numbers-as-stored) with the end of the
/// observation.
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
/// For `horizon > 0.0`, integrates the three Beta posteriors with 32-point Gauss-Jacobi rules or, for
/// a long horizon, with trapezoidal rules over the log odds. The quadrature as a whole carries no
/// stated error bound; its measured error is in the module documentation.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid or `horizon` is negative or nonfinite;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) when shapes and a horizon are so large
/// that the quadrature would need more than about a billion points, or more than about a million
/// for one of its beta laws; or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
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
    let p_t = active(log_odds_left(params, history)?);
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
    let qp_rule = polynomial_rule(p_qp, q_qp)?;
    let (t_p, t_c) = (horizon / ap, horizon / bc);
    let (mu_rule, qc_rule) = if steep {
        // A survival below `e^(-745)` is zero in binary64.
        let least = 745.0 + 38.0;
        (
            steep_rule(a_mu, b_mu, mu_steepness(rp, t_p), least)?,
            steep_rule(u_qc, v_qc, qc_steepness(rp, t_p, sc, t_c), least)?,
        )
    } else {
        (polynomial_rule(a_mu, b_mu)?, polynomial_rule(u_qc, v_qc)?)
    };
    let pairs = count_pairs([(&mu_rule, &qc_rule)].into_iter())?;
    let table = power_table((p_qp, q_qp, rp), &qp_rule, &[&mu_rule], (t_p, t_p), pairs)?;
    let surv = eval_complaint_inner_integral(rp, ap, (sc, bc), horizon, &mu_rule, &qc_rule, &table);
    Ok((p_t * surv).clamp(0.0, 1.0))
}

/// The ages of a finite horizon, each with its weight times the discount, in the order of the sum: Gauss-Legendre panels
/// of `points` points that double from the age `turn`, at which the first factor of the integrand turns. A last panel
/// shorter than half of the one before joins it.
///
/// # Errors
///
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) when `turn` is a subnormal number or zero.
fn finite_ages(
    end: f64,
    turn: f64,
    discount: f64,
    points: usize,
) -> Result<Vec<(f64, f64)>, Error> {
    let mut ages = Vec::new();
    let t_cap = if discount > 0.0 {
        end.min(45.0 / discount)
    } else {
        end
    };
    let (u_n, u_w) = gauss_beta_rule(1.0, 1.0, points)?;
    let mut lo = 0.0;
    if turn < f64::MIN_POSITIVE {
        return Err(Error::out_of_range(
            "The purchase or complaint process is too fast for binary64.",
        ));
    }
    let mut step = turn.min(t_cap);
    while lo < t_cap {
        let hi = if lo + 1.5 * step >= t_cap {
            t_cap
        } else {
            lo + step
        };
        let len = hi - lo;
        for (&u, &wu) in u_n.iter().zip(u_w.iter()) {
            let tau = lo + len * u;
            let disc = if discount > 0.0 {
                let dt = discount * tau;
                if dt > 745.0 {
                    continue;
                }
                (-dt).exp()
            } else {
                1.0
            };
            ages.push((tau, len * wu * disc));
        }
        if hi >= t_cap {
            break;
        }
        lo = hi;
        step *= 2.0;
    }
    Ok(ages)
}

/// Takahasi-Mori exp-sinh quadrature on `[0, infinity)`, `tau = scale exp(pi / 2 sinh u)`, for `e^(-discount tau)` times
/// powers `(1 + g tau)^(-m)` whose exponents add to `power` and the first of which turns at the age `turn`.
struct EndlessAges {
    turn: f64,
    discount: f64,
    /// ln of `1 / discount` over `turn`.
    span: f64,
    ln_scale: f64,
    step: f64,
}

impl EndlessAges {
    /// The rule with the step that its error bound asks for. This is derived here.
    ///
    /// The error of equal steps in `u` is about `e^(-2 pi width / step)` times the size of the integrand along the edges
    /// of the strip `|Im u| < width`. There `ln tau` has an imaginary part of up to an angle that follows from the
    /// distance between `ln tau` and `ln scale`. The discount factor stays below one up to the angle `pi / 2`. For a
    /// power, `|1 + g tau|` is at least the sine of a larger angle, so that the powers together stay below `e^8`
    /// up to the angle at which `sin(angle)^(-power) = e^8`: nearly `pi` for ordinary
    /// exponents and `pi / 2` for large ones. The scale divides the way from the first turn to `1 / discount` in the
    /// ratio of the two angles, which gives both the same width. The error is then about `e^(8 - 50)`.
    fn new(turn: f64, discount: f64, power: f64) -> Self {
        let span = -discount.ln() - turn.ln();
        let angle = std::f64::consts::PI - (-8.0 / power).exp().asin();
        let share = FRAC_PI_2 / (FRAC_PI_2 + angle);
        let width = 1.0 / (span * share / FRAC_PI_2).hypot(1.0);
        Self {
            turn,
            discount,
            span,
            ln_scale: turn.ln() + span * (1.0 - share),
            step: (4.0 * FRAC_PI_2 * width / 50.0).clamp(1.0 / 256.0, 1.0 / 32.0),
        }
    }

    /// The ages, each with its weight times the discount, in the order of the sum.
    fn ages(&self) -> Vec<(f64, f64)> {
        let mut ages = Vec::new();
        let count = (7.5 / self.step).ceil() as i32;
        for k in -count..=count {
            let u = (k as f64) * self.step;
            let tau = (self.ln_scale + FRAC_PI_2 * u.sinh()).exp();
            let dt = self.discount * tau;
            if dt > 45.0 + self.span {
                if k > 0 {
                    break;
                }
                continue;
            }
            let wt = self.step * FRAC_PI_2 * u.cosh() * tau * (-dt).exp();
            if wt < 1e-18 * self.turn {
                continue;
            }
            ages.push((tau, wt));
        }
        ages
    }
}

/// The largest relative difference between the sums over every other age of an endless rule, a check of the step that
/// costs nothing. Each half has twice the step, and the exponent of the error grows at least in proportion to `1 / step`,
/// so the error of the whole rule is about the square of this. It is no bound: the difference has a sign that changes
/// with the step, so it can be small by chance. The step of [`EndlessAges::new`] is what holds the error.
const HALVES: f64 = 1.0 / (1u64 << 25) as f64;
/// The most times the step of an endless rule is halved.
const AGE_HALVINGS: u32 = 3;

/// Continuously discounted expected number of future purchases over `(T, T + horizon]`
/// (or `(T, infinity)` when `horizon` is `None`), following Van Oest and Knox (2011, Eq. (5), p. 32;
/// Eqs. (A.7)–(A.8), p. 37).
///
/// - When `horizon` is `Some(t)`: requires `t >= 0.0` and `continuous_discount_rate >= 0.0`.
/// - When `horizon` is `None`: requires `continuous_discount_rate > 0.0`.
///
/// Evaluates the finite-horizon integral with dyadic 20-point Gauss-Legendre panels. The first panel is as
/// long as the age at which the first factor of the integrand turns, the smallest of
/// `(alpha + T) / (r + x + 1)`, `(beta + T) / (s + x_c + 1)` and `1 / delta`, or up to 1.5 times that
/// where the horizon ends it. The infinite-horizon integral uses Takahasi-Mori exp-sinh
/// quadrature, whose step of at most `1/32` follows the distance between the first of these ages and
/// `1 / delta` and the exponents. As a check, the sums over every other age must agree within `2^-25`;
/// otherwise the step is halved. The three Beta posteriors are integrated with 32-point Gauss-Jacobi rules or, at higher
/// ages, with trapezoidal rules over the log odds. The quadrature as a whole carries no stated error
/// bound; its measured error is in the module documentation.
///
/// Each customer must keep buying at the same rate as before, without a season, a price change or a campaign ahead.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid, `continuous_discount_rate` is negative or nonfinite, `horizon` is `Some` with a
/// negative or nonfinite value, or `horizon` is `None` with zero discount rate;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) when shapes and a horizon are so large
/// that the quadrature would need more than about a billion points, or more than about a million
/// for one of its beta laws; or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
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

    let left = log_odds_left(params, history)?;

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
    let length = horizon.unwrap_or(f64::INFINITY);
    let length = length.min(1.0 / continuous_discount_rate);
    if nothing_left(left, (rp, ap), length) {
        return Ok(0.0);
    }

    // The age at which the first of the three factors of the integrand turns. A rate of zero gives infinity.
    let char_scale = (1.0 / continuous_discount_rate)
        .min(ap / (rp + 1.0))
        .min(bc / (sc + 1.0));
    let qp_rule = polynomial_rule(p_qp, q_qp)?;
    let near_rules = (polynomial_rule(a_mu, b_mu)?, polynomial_rule(u_qc, v_qc)?);
    let is_steep = |tau: f64| {
        tau / ap > 2.0 || tau / bc > 2.0 || (rp + 1.0) * (tau / ap) > 8.0 || sc * (tau / bc) > 8.0
    };
    // The integral from the given ages and weights, and the sum over the even ages less the one over the odd ages.
    let sum = |nodes: &[(f64, f64)]| -> Result<(f64, f64), Error> {
        let (first, last) = nodes
            .iter()
            .fold((f64::INFINITY, 0.0_f64), |(first, last), &(tau, _)| {
                (first.min(tau), last.max(tau))
            });
        let steep_rules = if is_steep(last) {
            let (t_p, t_c) = (last / ap, last / bc);
            // Until the first age at which a factor turns, each of the three factors is at least `1 / e`, so the integral is
            // at least that age over `e^3`. A tail of the law adds at most its share times the last age. So a tail of `e^(-41)`
            // times the first age over the last one is lost in rounding, whichever factor turns first.
            let least = 41.0 + (last / char_scale).ln_1p();
            Some((
                steep_rule(a_mu, b_mu, mu_steepness(rp + 1.0, t_p), least)?,
                steep_rule(u_qc, v_qc, qc_steepness(rp + 1.0, t_p, sc, t_c), least)?,
            ))
        } else {
            None
        };
        // The rules over `mu` and `q_c` at the age `tau`.
        let rules_at = |tau: f64| match &steep_rules {
            Some(rules) if is_steep(tau) => rules,
            _ => &near_rules,
        };
        let pairs = count_pairs(nodes.iter().map(|&(tau, _)| {
            let (mu, qc) = rules_at(tau);
            (mu, qc)
        }))?;
        let mut mu_rules = vec![&near_rules.0];
        mu_rules.extend(steep_rules.iter().map(|(mu, _)| mu));
        let table = power_table(
            (p_qp, q_qp, rp + 1.0),
            &qp_rule,
            &mu_rules,
            (first / ap, last / ap),
            pairs,
        )?;
        let (mut integral, mut swing) = (0.0, 0.0);
        parallel::fold(
            nodes.len(),
            NODE_COST.saturating_mul((pairs / nodes.len().max(1)) as u64),
            |i| {
                let tau = nodes[i].0;
                let (mu_rule, qc_rule) = rules_at(tau);
                eval_complaint_inner_integral(rp + 1.0, ap, (sc, bc), tau, mu_rule, qc_rule, &table)
            },
            |i, value| {
                let term = nodes[i].1 * value;
                integral += term;
                swing += if i % 2 == 0 { term } else { -term };
            },
        );
        Ok((integral, swing))
    };
    let integral = match horizon {
        Some(end) => sum(&finite_ages(end, char_scale, continuous_discount_rate, 20)?)?.0,
        None => {
            let mut rule = EndlessAges::new(char_scale, continuous_discount_rate, rp + 1.0 + sc);
            let mut halvings = 0;
            loop {
                let (integral, swing) = sum(&rule.ages())?;
                if swing.abs() <= HALVES * integral || !integral.is_finite() {
                    break integral;
                }
                if halvings == AGE_HALVINGS {
                    return Err(Error::precision(
                        "The quadrature rule over the ages did not converge.",
                    ));
                }
                halvings += 1;
                rule.step *= 0.5;
            }
        }
    };

    let res = active_purchases(left, (rp, ap), integral);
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
/// whose measured error is in the module documentation.
///
/// Each customer must keep buying at the same rate as before, without a season, a price change or a campaign ahead.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid or `horizon` is negative or nonfinite;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) when shapes and a horizon are so large
/// that the quadrature would need more than about a billion points, or more than about a million
/// for one of its beta laws; or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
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
/// Each customer must keep buying at the same rate as before, without a season, a price change or a campaign ahead.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params` or `history`
/// is invalid or `horizon` is negative or nonfinite;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) or
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if Beta quadrature construction
/// fails; [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) when shapes and a horizon are so large
/// that the quadrature would need more than about a billion points, or more than about a million
/// for one of its beta laws; or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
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
    let p_t = active(log_odds_left(params, history)?);
    let p_h = probability_active(params, history, horizon)?;
    let ey = expected_purchases(params, history, horizon)?;
    Ok(ComplaintPrediction {
        probability_active_at_t: p_t,
        probability_active_at_horizon: p_h,
        expected_purchases: ey,
    })
}

/// Whether this customer shows more of a pair of beta shapes than their ratio: for `(u_p, v_p)`, `(u_c, v_c)` and
/// `(a, b)`.
///
/// Derived here from the likelihood. `(u_p, v_p)` enter through the mean of `(1 - q_p)^n` over the `n` purchases
/// without a complaint, and `(u_c, v_c)` through the mean of `(1 - q_c)^m` over the `m` complaints. In the term where
/// the customer left at the last event, that event has `q` instead of `1 - q`. Means of a first power depend on the
/// ratio alone, those of a second power do not. When the last event lies at the end of the observation, both terms have
/// the same time factor and add up to the means without that event, so it counts for nothing. `(a, b)` enter through
/// the mean of `mu^j (1 - mu)^(x + 1 - j)` for `j` complaints at `x + 1` purchases.
fn identified_shapes(h: &ComplaintHistory) -> [bool; 3] {
    let purchases = u64::from(h.repeat_purchases) + 1;
    let same_day = u64::from(h.same_day_complaints);
    let is_at_end = h.last_event_age == h.observed_age;
    let lost = |had_complaint| u64::from(is_at_end && h.last_event_had_complaint == had_complaint);
    [
        purchases - same_day >= 2 + lost(false),
        same_day + u64::from(h.lagged_complaints) >= 2 + lost(true),
        purchases >= 2,
    ]
}

/// Fits the ten-parameter Van Oest and Knox (2011) BG/NBD-with-complaints model by bounded
/// multi-start maximum likelihood estimation. A second search starts near the limits of the model, such as customers who
/// all buy alike and dropout that never comes or takes some customers at once. The higher end wins. A still higher point
/// can remain, mostly near such a limit.
///
/// The data must show more than one occasion of each kind for some customer, or the fit refuses: two purchases without a
/// complaint, two complaints, and one repeat purchase. A shop with few complaints often has no customer with two. Fit
/// [`fit_mbgnbd`] there.
///
/// Time coordinates are rescaled internally by the weighted mean observation age and converted
/// back on return. Rounding can change the fit across time units, and the fit can move in its
/// last digits with the order of the rows.
///
/// The last event is [compared as stored](crate#numbers-as-stored) with the end of the
/// observation.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `histories` is empty,
/// any history fails validation, or total observation weight is zero or nonfinite;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `histories.len()` exceeds
/// [`MAX_FIT_ROWS`]; [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if no
/// weighted history has repeat purchases or lagged complaints, or if the likelihood depends on one of the pairs
/// `(u_p, v_p)`, `(u_c, v_c)` and `(a, b)` at most through its ratio while the forecast depends on both numbers: no
/// customer has two purchases without a complaint, or two complaints (a last event at the end of the observation does
/// not count), or a repeat purchase;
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

    let mut identified = [false; 3];
    for h in histories.iter().filter(|h| h.weight / total_weight > 0.0) {
        for (all, one) in identified.iter_mut().zip(identified_shapes(h)) {
            *all |= one;
        }
    }
    let [dropout, complaint_dropout, complaints] = identified;
    if !dropout {
        return Err(Error::not_identified(
            "BG/NBD with complaints: no customer has two purchases without a complaint, other than one at the end of the \
             observation, so the likelihood depends on u_p and v_p at most through u_p / v_p; other values of u_p + v_p \
             fit equally well and forecast something else.",
        ));
    }
    if !complaint_dropout {
        return Err(Error::not_identified(
            "BG/NBD with complaints: no customer has two complaints, other than one at the end of the observation, so the \
             likelihood depends on u_c and v_c at most through u_c / v_c; other values of u_c + v_c fit equally well and \
             forecast something else.",
        ));
    }
    if !complaints {
        return Err(Error::not_identified(
            "BG/NBD with complaints: no customer has a repeat purchase, so the likelihood depends on a and b at most \
             through a / b; other values of a + b fit equally well and forecast something else.",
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
    let (r0, alpha0, up0, vp0) = match search_mbgnbd(&mbg_hist, true) {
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

    let (counts, count_of) = distinct(&scaled, |h| {
        (
            h.repeat_purchases,
            h.same_day_complaints,
            h.lagged_complaints,
            h.last_event_had_complaint,
        )
    });
    let eval_nll = |theta: [f64; 10]| -> f64 {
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
        let k = ComplaintConstants::new(&p);
        let mut terms = Vec::with_capacity(counts.len());
        parallel::fold(
            counts.len(),
            COUNT_COST,
            |i| ComplaintCountTerms::new(&p, &k, counts[i]),
            |_, c| terms.push(c),
        );
        mean_nll(
            scaled.len(),
            |i| complaint_log_components_at(&p, &k, &terms[count_of[i]], &scaled[i]),
            |i| scaled[i].weight,
        )
    };

    let clamped_starts: [[f64; 10]; 2] =
        starts.map(|s| s.map(|v| v.clamp(LOG_PARAM_MIN + 0.1, LOG_PARAM_MAX - 0.1)));
    let limits = complaint_limit_starts(&clamped_starts[0]);
    let (sol, total_evals) = search_limits(&clamped_starts, &limits, scaled.len(), eval_nll);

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
// Public API: Modified BG/NBD (Batislam et al. 2007; Wagner & Hoppe 2008)
// ===========================================================================

/// Individual log-likelihood for the Modified BG/NBD (MBG/NBD) model
/// (Batislam, Denizel, and Filiztekin 2007, Appendix A, p. 208; Van Oest and Knox 2011).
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
/// The last purchase is [compared as stored](crate#numbers-as-stored) with the end of the
/// observation.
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
    let p_t = active(li - la);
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
    let probability = (p_t * surv).clamp(0.0, 1.0);
    if probability.is_nan() {
        return Err(Error::precision(
            "The probability of being active lost all digits at these shapes.",
        ));
    }
    Ok(probability)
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
/// Each customer must keep buying at the same rate as before, without a season, a price change or a campaign ahead.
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
    let left = li - la;

    let xp = f64::from(history.repeat_purchases);
    let rp = params.r + xp;
    let ap = params.alpha + history.observed_age;
    let length = horizon.unwrap_or(f64::INFINITY);
    let length = length.min(1.0 / continuous_discount_rate);
    if nothing_left(left, (rp, ap), length) {
        return Ok(0.0);
    }
    let p_qp = params.u_p;
    let q_qp = params.v_p + xp + 1.0;
    let integral = match horizon {
        Some(t_end) => {
            let (qp_n, qp_w) = gauss_beta_rule(p_qp, q_qp, 32)?;

            // The age at which the first of the two factors of the integrand turns.
            let char_scale = (1.0 / continuous_discount_rate).min(ap / (rp + 1.0));
            let mut sum = 0.0;
            for (tau, weight) in finite_ages(t_end, char_scale, continuous_discount_rate, 24)? {
                sum += weight
                    * eval_beta_power_expectation(p_qp, q_qp, rp + 1.0, tau / ap, &qp_n, &qp_w);
            }
            sum
        }
        None => discounted_survival_integral(rp, ap, p_qp, q_qp, continuous_discount_rate, 32)?,
    };

    let res = active_purchases(left, (rp, ap), integral);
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
/// (Wagner and Hoppe 2008, Eq. (2), p. 225, which corrects Batislam, Denizel, and Filiztekin 2007,
/// p. 209).
///
/// Evaluated via the numerical quadrature described in [`mbgnbd_discounted_expected_purchases`],
/// which carries no stated error bound. Its relative error grows when the horizon is thousands
/// of times `alpha + T` and a Beta shape is small.
///
/// Each customer must keep buying at the same rate as before, without a season, a price change or a campaign ahead.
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
/// Each customer must keep buying at the same rate as before, without a season, a price change or a campaign ahead.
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
    let p_t = active(li - la);
    let p_h = mbgnbd_probability_active(params, history, horizon)?;
    let ey = mbgnbd_expected_purchases(params, history, horizon)?;
    Ok(MbgNbdPrediction {
        probability_active_at_t: p_t,
        probability_active_at_horizon: p_h,
        expected_purchases: ey,
    })
}

/// Fits the four-parameter MBG/NBD model by bounded multi-start maximum likelihood estimation.
/// The fit can move in its last digits with the order of the rows. A second search starts near the limits of the model:
/// customers who all buy alike or hardly at all, and dropout that never comes, is alike for all, or takes some customers
/// at once. The higher end wins. A still higher point can remain, mostly near such a limit.
///
/// The last purchase is [compared as stored](crate#numbers-as-stored) with the end of the
/// observation.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `histories` is empty,
/// any history fails validation, or total observation weight is zero or nonfinite;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `histories.len()` exceeds
/// [`MAX_FIT_ROWS`]; [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if no
/// weighted history has two or more repeat purchases, or one before the end of the observation (the likelihood then
/// depends on `u_p` and `v_p` at most through `u_p / v_p`, and the forecast on both); [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed)
/// if optimization fails to find a finite log-likelihood; or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if total log-likelihood overflows.
pub fn fit_mbgnbd(histories: &[MbgNbdHistory]) -> Result<MbgNbdFit, Error> {
    search_mbgnbd(histories, false)
}

/// [`fit_mbgnbd`], or only its first search when the point is a start of [`fit`]. That start needs no second search and
/// need not be the only one that fits.
///
/// The identification rule (derived here): every purchase is an occasion to drop out, the first one included. `u_p` and
/// `v_p` enter the likelihood of `x` repeat purchases through the mean over `q ~ Beta(u_p, v_p)` of `(1 - q)^(x + 1)`,
/// active, and of `q (1 - q)^x`, lost at the last purchase. For `x = 0` they are `v_p / (u_p + v_p)` and
/// `u_p / (u_p + v_p)`. For `x = 1` and a last purchase at the end of the observation the time factors of the two are
/// the same, and they add up to the mean of `1 - q`. Any other customer brings in a mean of a second power of `q`,
/// which changes with `u_p + v_p` at the same `u_p / v_p`.
fn search_mbgnbd(histories: &[MbgNbdHistory], is_warm_start: bool) -> Result<MbgNbdFit, Error> {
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
    // A weight that disappears beside the total does not count.
    let is_identified = (histories.iter())
        .filter(|h| h.weight / total_weight > 0.0)
        .any(|h| {
            h.repeat_purchases >= 2
                || (h.repeat_purchases == 1 && h.last_repeat_age < h.observed_age)
        });
    if !is_warm_start && !is_identified {
        return Err(Error::not_identified(
            "MBG/NBD: no customer has two or more repeat purchases, or one before the end of the observation, so the \
             likelihood depends on u_p and v_p at most through u_p / v_p; other values of u_p + v_p fit equally well and \
             forecast something else.",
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

    let (counts, count_of) = distinct(&scaled, |h| h.repeat_purchases);
    let eval_nll = |theta: [f64; 4]| -> f64 {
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
        let k = MbgNbdConstants::new(&p);
        let mut terms = Vec::with_capacity(counts.len());
        parallel::fold(
            counts.len(),
            COUNT_COST,
            |i| MbgNbdCountTerms::new(&p, &k, counts[i].repeat_purchases),
            |_, c| terms.push(c),
        );
        mean_nll(
            scaled.len(),
            |i| mbgnbd_log_components_at(&p, &terms[count_of[i]], &scaled[i]),
            |i| scaled[i].weight,
        )
    };

    let starts: [[f64; 4]; 3] = [
        [0.0, 0.0, -0.5, 1.0],
        [-0.7, -0.5, 0.2, 1.5],
        [0.7, 0.7, -1.2, 0.3],
    ];
    // The mean observed age is 1 here, so this is ln of the purchases per unit of time.
    let ln_rate = (scaled.iter())
        .map(|h| h.weight * f64::from(h.repeat_purchases))
        .sum::<f64>()
        .ln();
    let limits = mbgnbd_limit_starts(ln_rate);
    let limits = if is_warm_start { &[][..] } else { &limits[..] };
    let (sol, total_evals) = search_limits(&starts, limits, scaled.len(), eval_nll);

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

/// Starts near the limits of the model with complaints. Each takes `start`, which comes from the data, and moves one or
/// two of its laws to a limit at the same mean: the purchase rates alike, dropout alike, never or for a share at once,
/// after a purchase and after a complaint, and the complaint probabilities and rates alike.
fn complaint_limit_starts(start: &[f64; 10]) -> [[f64; 10]; 10] {
    let alike = |t: &mut [f64; 10], i: usize| {
        let lift = 5.0 - t[i].min(t[i + 1]);
        t[i] += lift;
        t[i + 1] += lift;
    };
    let set = |t: &mut [f64; 10], i: usize, shapes: [f64; 2]| t[i..i + 2].copy_from_slice(&shapes);
    let (never, share, few, most) = ([-4.0, 1.0], [-3.0, -2.5], [-6.0, -4.0], [2.0, -1.0]);
    std::array::from_fn(|i| {
        let mut t = *start;
        match i {
            0 => alike(&mut t, 0),
            1 => {
                set(&mut t, 2, never);
                set(&mut t, 8, share);
            }
            2 => {
                set(&mut t, 2, share);
                set(&mut t, 8, never);
            }
            3 => {
                alike(&mut t, 0);
                set(&mut t, 8, most);
            }
            4 => {
                alike(&mut t, 2);
                alike(&mut t, 8);
            }
            5 => {
                alike(&mut t, 4);
                alike(&mut t, 6);
            }
            6 => {
                set(&mut t, 2, never);
                set(&mut t, 8, never);
            }
            7 => {
                set(&mut t, 2, most);
                set(&mut t, 8, share);
            }
            8 => set(&mut t, 2, few),
            _ => set(&mut t, 8, few),
        }
        t.map(|v| v.clamp(LOG_PARAM_MIN + 0.1, LOG_PARAM_MAX - 0.1))
    })
}

/// Starts near the limits of the MBG/NBD model, for a mean purchase rate `e^ln_rate`: each limit of the purchase rates
/// (most customers hardly buying, or all alike) with each limit of the dropout (nobody quits, everybody alike, a large or small share
/// that quits at once, nearly all quit).
fn mbgnbd_limit_starts(ln_rate: f64) -> [[f64; 4]; 15] {
    const SPREADS: [f64; 3] = [-1.5, 1.0, 5.0];
    const DROPOUTS: [[f64; 2]; 5] = [
        [-4.0, 1.0],
        [3.0, 4.0],
        [-3.0, -2.5],
        [-6.0, -4.0],
        [2.0, -1.0],
    ];
    std::array::from_fn(|i| {
        let (ln_r, [ln_u, ln_v]) = (SPREADS[i / 5], DROPOUTS[i % 5]);
        [ln_r, ln_r - ln_rate, ln_u, ln_v]
            .map(|v| v.clamp(LOG_PARAM_MIN + 0.1, LOG_PARAM_MAX - 0.1))
    })
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/bgnbd_complaints_age_checks.rs"]
mod age_checks;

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
