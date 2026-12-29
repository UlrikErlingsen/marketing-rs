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

//! Customer equity optimization, acquisition-versus-retention budget allocation, and Return on
//! Marketing Investment (ROMI).
//!
//! This module implements decision-calculus customer equity models linking acquisition and
//! retention spending to expected customer lifetime value:
//!
//! - **Exponential-ceiling response curves and one-point calibration** ([`CeilingCurve`]): maps
//!   marketing spend per prospect `A` or per customer `R` to acquisition probability `a(A)` or
//!   retention probability `r(R)` with diminishing returns and an asymptotic ceiling.
//! - **Unconstrained acquisition and retention optimization** ([`optimal_acquisition_spend`],
//!   [`optimal_retention_spend`], [`optimize_unconstrained`]): closed-form optimal acquisition
//!   spend, optimal retention spend (finite or infinite horizon, explicit retention cost timing;
//!   a finite horizon without a closed form is searched on a dense grid), and joint
//!   customer-equity maximization with Pfeifer (2005) average and marginal cost ratio diagnostics
//!   alongside this crate's short-term benchmark, which sizes acquisition against the
//!   first-period margin alone (background reference: Blattberg & Deighton 1996, not opened).
//! - **Budget-constrained acquisition/retention allocation** ([`optimize_constrained_budget`]):
//!   searches for high portfolio customer equity across `N_p` prospects and `N_e` existing customers
//!   subject to a total current-period budget `N_p * A + N_e * R <= B`, returning the chosen
//!   allocation and the budget shadow price.
//! - **Return on Marketing Investment** ([`return_on_marketing`]): evaluates
//!   `ROMI = (delta_CE - E) / E` and net value created `delta_CE - E` for a marketing initiative,
//!   as this crate defines them (background reference: Rust, Lemon, and Zeithaml 2004, not opened).
//! - **Allocation imbalance diagnostics** ([`diagnose_allocation_imbalance`]): decomposes the
//!   customer-equity shortfall of a current `(A, R)` spend pair into pure same-budget reallocation
//!   gain and unconstrained sizing gap, with marginal equity returns per unit spent on acquisition
//!   versus retention.
//!
//! All monetary values are dimensionless floating-point scalars in a single caller-chosen currency
//! and time unit. Currency conversion, accounting rounding, and tax rules belong outside this
//! crate.
//!
//! # Sources and conventions
//!
//! - R. C. Blattberg and J. Deighton (1996, not opened), "Manage Marketing by the Customer Equity Test",
//!   *Harvard Business Review* 74(4), 136-144.
//! - P. D. Berger and N. Nasr (1998, not opened), "Customer Lifetime Value: Marketing Models and
//!   Applications", *Journal of Interactive Marketing* 12(1), 17-30.
//!   DOI `10.1002/(SICI)1520-6653(199824)12:1<17::AID-DIR3>3.0.CO;2-K`.
//! - P. D. Berger and N. Nasr-Bechwati (2001, not opened), "The Allocation of Promotion Budget to Maximize
//!   Customer Equity", *Omega* 29(1), 49-61. <https://doi.org/10.1016/S0305-0483(00)00023-2>.
//! - S. Gupta and D. R. Lehmann (2003), "Customers as Assets", *Journal of Interactive Marketing*
//!   17(1), 9-24. <https://doi.org/10.1002/dir.10045>.
//! - R. T. Rust, K. N. Lemon, and V. A. Zeithaml (2004, not opened), "Return on Marketing: Using Customer
//!   Equity to Focus Marketing Strategy", *Journal of Marketing* 68(1), 109-127.
//!   <https://doi.org/10.1509/jmkg.68.1.109.24030>.
//! - P. E. Pfeifer (2005), "The optimal ratio of acquisition and retention costs", *Journal of
//!   Targeting, Measurement and Analysis for Marketing* 13(2), 179-188.
//!   <https://doi.org/10.1057/palgrave.jt.5740142>.
//! - W. Reinartz, J. S. Thomas, and V. Kumar (2005, not opened), "Balancing Acquisition and Retention
//!   Resources to Maximize Customer Profitability", *Journal of Marketing* 69(1), 63-79.
//!   <https://doi.org/10.1509/jmkg.69.1.63.55511>.
//!
//! Extensions and conventions derived in this crate:
//!
//! - [`CeilingCurve::with_floor`] allows an organic baseline `floor` in `[0, ceiling)`.
//!   At zero spend the response equals the floor. Background reference for ceiling curves:
//!   Blattberg & Deighton (1996, not opened).
//! - [`RetentionCostTiming`] distinguishes pre-renewal outlays ([`RetentionCostTiming::IncurredBeforeRenewal`])
//!   and costs per retained customer ([`RetentionCostTiming::IncurredOnRetained`]).
//!   Citation: Pfeifer (2005); background reference: Blattberg & Deighton (1996, not opened).
//! - Finite-horizon retention optimization, the constrained grid search in
//!   [`optimize_constrained_budget`], and the gap and marginal-return decomposition in
//!   [`diagnose_allocation_imbalance`] are derived here for the exponential-ceiling model.
//! - **Money unit.** Some stopping and comparison rules have an absolute part. The root search
//!   for infinite-horizon retention can stop on a computed zero, a narrow bracket, a small
//!   step or the 120-iteration limit. See [`optimal_retention_spend`] for the thresholds.
//!   The solver can reach the limit with a wide bracket at very small discount rates.
//!   In some branches
//!   [`optimize_constrained_budget`] compares with `1e-9 * max(R_max, 1)` (`R_max` is the budget
//!   per existing customer) and `1e-14 * (1 + |equity|)`. The results can therefore depend
//!   on the money unit: spends far below one unit are resolved less finely. State amounts in a
//!   unit in which spends and margins are not tiny.
//!
//! ```
//! use marketing::customer_equity::{
//!     CeilingCurve, CustomerEquitySpec, Horizon, RetentionCostTiming,
//!     optimize_constrained_budget, optimize_unconstrained, return_on_marketing,
//! };
//!
//! let acq = CeilingCurve::calibrate(0.40, 20.0, 0.20)?;
//! let ret = CeilingCurve::calibrate(0.85, 15.0, 0.60)?;
//! let spec = CustomerEquitySpec {
//!     acquisition: acq,
//!     retention: ret,
//!     initial_margin: 80.0,
//!     recurring_margin: 80.0,
//!     discount_rate: 0.10,
//!     horizon: Horizon::Infinite,
//!     retention_cost_timing: RetentionCostTiming::IncurredBeforeRenewal,
//! };
//!
//! let joint = optimize_unconstrained(&spec)?;
//! assert!(joint.optimal_acquisition_spend > 0.0);
//! assert!(joint.optimal_retention_spend > 0.0);
//! assert!(joint.optimal_equity_per_prospect > 0.0);
//!
//! let alloc = optimize_constrained_budget(&spec, 1_000.0, 500.0, 25_000.0)?;
//! assert!(alloc.total_acquisition_spend + alloc.total_retention_spend <= 25_000.0 + 1e-9);
//!
//! let romi = return_on_marketing(100_000.0, 145_000.0, 30_000.0)?;
//! assert!((romi.romi - 0.5).abs() < 1e-12);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::Error;
use crate::close_fit::{EndlessSum, same};

/// Exponential-ceiling probability response curve mapping spend `x >= 0` to a probability in
/// `[floor, ceiling]`:
///
/// `p(x) = floor + (ceiling - floor) * (1 - exp(-rate * x))`, this crate's formula.
///
/// Background reference: Blattberg & Deighton (1996, not opened).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CeilingCurve {
    /// Organic baseline probability at zero spend (`0.0 <= floor < ceiling`).
    pub floor: f64,
    /// Asymptotic saturation probability as spend approaches infinity (`floor < ceiling <= 1.0`).
    pub ceiling: f64,
    /// Positive exponential responsiveness parameter (`rate > 0.0`).
    pub rate: f64,
}

impl CeilingCurve {
    /// Construct a zero-floor ceiling curve `p(x) = ceiling * (1 - exp(-rate * x))`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `ceiling` is not in
    /// `(0, 1]` or `rate` is not finite and strictly positive.
    pub fn new(ceiling: f64, rate: f64) -> Result<Self, Error> {
        Self::with_floor(0.0, ceiling, rate)
    }

    /// Construct a ceiling curve with an optional organic baseline `floor` at zero spend.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `floor` is not in
    /// `[0, 1)`, `ceiling` is not in `(floor, 1]`, or `rate` is not finite and strictly positive.
    pub fn with_floor(floor: f64, ceiling: f64, rate: f64) -> Result<Self, Error> {
        let curve = Self {
            floor,
            ceiling,
            rate,
        };
        curve.validate()?;
        Ok(curve)
    }

    /// Calibrate a zero-floor curve from its asymptotic `ceiling` and one observed `(spend, observed_rate)`
    /// anchor point.
    ///
    /// Solves `observed_rate = ceiling * (1 - exp(-rate * spend))` via
    /// `rate = -ln(1 - observed_rate / ceiling) / spend`.
    ///
    /// The observed rate must come from people like those the money will reach: the rate of warm leads can be too
    /// high for all prospects.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `ceiling` is not in
    /// `(0, 1]`, spend is nonpositive or nonfinite, or the observed rate is outside `(0, ceiling)`
    /// or differs from an end only by [rounding](crate::panel#predictor-precision). Returns
    /// `OutOfRange` if the calibrated rate is nonfinite or rounds to zero.
    pub fn calibrate(ceiling: f64, spend: f64, observed_rate: f64) -> Result<Self, Error> {
        Self::calibrate_with_floor(0.0, ceiling, spend, observed_rate)
    }

    /// Calibrate a curve with baseline `floor` from `ceiling` and one observed `(spend, observed_rate)`
    /// anchor point.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `floor` is not in
    /// `[0, 1)`, the ceiling is outside `(floor, 1]`, spend is nonpositive or nonfinite, or the
    /// observed rate is outside `(floor, ceiling)` or differs from an end only by
    /// [rounding](crate::panel#predictor-precision). Returns `OutOfRange` if the calibrated rate
    /// is nonfinite or rounds to zero.
    pub fn calibrate_with_floor(
        floor: f64,
        ceiling: f64,
        spend: f64,
        observed_rate: f64,
    ) -> Result<Self, Error> {
        if !floor.is_finite() || !(0.0..1.0).contains(&floor) {
            return Err(Error::invalid("curve floor must be finite and in [0, 1)"));
        }
        if !ceiling.is_finite() || ceiling <= floor || ceiling > 1.0 {
            return Err(Error::invalid(
                "curve ceiling must be finite and in (floor, 1]",
            ));
        }
        if !spend.is_finite() || spend <= 0.0 {
            return Err(Error::invalid(
                "calibration spend must be finite and positive",
            ));
        }
        if !observed_rate.is_finite()
            || observed_rate <= floor
            || observed_rate >= ceiling
            || same(observed_rate, floor)
            || same(observed_rate, ceiling)
        {
            return Err(Error::invalid(
                "observed_rate must lie between floor and ceiling and differ from both by more than rounding",
            ));
        }
        let span = ceiling - floor;
        let frac = (observed_rate - floor) / span;
        let rate = -(-frac).ln_1p() / spend;
        if !rate.is_finite() || rate <= 0.0 {
            return Err(Error::out_of_range(
                "calibrated response rate is outside finite positive range",
            ));
        }
        Ok(Self {
            floor,
            ceiling,
            rate,
        })
    }

    /// Validate curve parameters.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any parameter is
    /// outside its admitted domain.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.floor.is_finite() || !(0.0..1.0).contains(&self.floor) {
            return Err(Error::invalid("curve floor must be finite and in [0, 1)"));
        }
        if !self.ceiling.is_finite() || self.ceiling <= self.floor || self.ceiling > 1.0 {
            return Err(Error::invalid(
                "curve ceiling must be finite and in (floor, 1]",
            ));
        }
        if !self.rate.is_finite() || self.rate <= 0.0 {
            return Err(Error::invalid("curve rate must be finite and positive"));
        }
        Ok(())
    }

    /// Amplitude `ceiling - floor > 0`.
    #[inline]
    fn span(&self) -> f64 {
        self.ceiling - self.floor
    }

    /// Cancellation-free `p(x)` assuming valid `self` and `spend >= 0`.
    #[inline]
    fn eval_unchecked(&self, spend: f64) -> f64 {
        let z = self.rate * spend;
        let frac = -(-z).exp_m1();
        (self.floor + self.span() * frac).clamp(self.floor, self.ceiling)
    }

    /// Cancellation-free complement `1 - p(x) = (1 - ceiling) + (ceiling - floor) * exp(-rate * x)`.
    #[inline]
    fn one_minus_eval_unchecked(&self, spend: f64) -> f64 {
        let z = self.rate * spend;
        (1.0 - self.ceiling) + self.span() * (-z).exp()
    }

    /// First derivative `p'(x) = rate * (ceiling - floor) * exp(-rate * x)`.
    #[inline]
    fn deriv_unchecked(&self, spend: f64) -> f64 {
        self.rate * self.span() * (-(self.rate * spend)).exp()
    }

    /// Second derivative `p''(x) = -rate * p'(x)`.
    #[inline]
    fn second_deriv_unchecked(&self, spend: f64) -> f64 {
        -self.rate * self.deriv_unchecked(spend)
    }

    /// Evaluate the response probability `p(spend)` at `spend >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the curve is invalid
    /// or `spend` is negative or nonfinite.
    pub fn probability(&self, spend: f64) -> Result<f64, Error> {
        self.validate()?;
        if !spend.is_finite() || spend < 0.0 {
            return Err(Error::invalid("spend must be finite and nonnegative"));
        }
        Ok(self.eval_unchecked(spend))
    }

    /// Evaluate the marginal response `p'(spend)` at `spend >= 0`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the curve is invalid
    /// or `spend` is negative or nonfinite.
    /// A nonfinite derivative returns `OutOfRange`.
    pub fn derivative(&self, spend: f64) -> Result<f64, Error> {
        self.validate()?;
        if !spend.is_finite() || spend < 0.0 {
            return Err(Error::invalid("spend must be finite and nonnegative"));
        }
        let d = self.deriv_unchecked(spend);
        if !d.is_finite() {
            return Err(Error::out_of_range("response derivative overflowed"));
        }
        Ok(d)
    }

    /// Compute the spend required to achieve `target` probability (`floor <= target < ceiling`).
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the curve is invalid
    /// or `target` is outside `[floor, ceiling)`, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange)
    /// if the required spend overflows.
    pub fn spend_for_probability(&self, target: f64) -> Result<f64, Error> {
        self.validate()?;
        if !target.is_finite() || target < self.floor || target >= self.ceiling {
            return Err(Error::invalid(
                "target probability must be finite and in [floor, ceiling)",
            ));
        }
        if target == self.floor {
            return Ok(0.0);
        }
        let frac = (target - self.floor) / self.span();
        let spend = -(-frac).ln_1p() / self.rate;
        if !spend.is_finite() {
            return Err(Error::out_of_range("required spend overflowed"));
        }
        Ok(spend)
    }
}

/// Accounting timing convention for per-period retention spend `R` relative to customer renewal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RetentionCostTiming {
    /// Retention spend `R` is incurred on every active customer before observing renewal
    /// (Pfeifer 2005; background reference: Blattberg & Deighton 1996, not opened).
    ///
    /// Period `t >= 1` contributes expected discounted net cash flow
    /// `(m * r(R) - R) * r(R)^(t - 1) / (1 + d)^t`, which in the infinite horizon equals
    /// `(m * r(R) - R) / (1 + d - r(R))`. Where `r(R) > 0` that is also
    /// `(m - R / r(R)) * r(R) / (1 + d - r(R))`.
    IncurredBeforeRenewal,
    /// Retention spend `R` is incurred per retained customer (Gupta & Lehmann 2003; background
    /// reference: Berger & Nasr 1998, not opened).
    ///
    /// Period `t >= 1` contributes expected discounted net cash flow `(m - R) * (r(R) / (1 + d))^t`,
    /// which in the infinite horizon equals `(m - R) * r(R) / (1 + d - r(R))`.
    IncurredOnRetained,
}

/// Valuation horizon for future discounted customer cash flows (`t >= 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Horizon {
    /// Infinite geometric horizon (`t = 1, 2, ...`).
    Infinite,
    /// Finite horizon of `periods` renewal cycles (`t = 1..=periods`, must be `>= 1`).
    Finite(u32),
}

/// Full specification of a customer equity acquisition-and-retention model.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CustomerEquitySpec {
    /// Acquisition probability curve `a(A)` per prospect.
    pub acquisition: CeilingCurve,
    /// Retention probability curve `r(R)` per active customer per period.
    pub retention: CeilingCurve,
    /// Initial contribution margin `m_0` earned immediately upon acquisition (`t = 0`, finite).
    /// Set to `0.0` if no period-0 margin is earned.
    pub initial_margin: f64,
    /// Recurring per-period contribution margin `m` earned in future periods before retention
    /// spend (`m > 0`).
    pub recurring_margin: f64,
    /// Per-period discount rate `d` (`d > -1.0`).
    pub discount_rate: f64,
    /// Valuation horizon (finite or infinite).
    pub horizon: Horizon,
    /// Timing convention for retention spend `R`.
    pub retention_cost_timing: RetentionCostTiming,
}

impl CustomerEquitySpec {
    /// Validate all fields of the specification.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for invalid curves,
    /// nonfinite or nonpositive `recurring_margin`, nonfinite `initial_margin`, `discount_rate <= -1`,
    /// or `Horizon::Finite(0)`. Returns [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent)
    /// for an infinite horizon when `discount_rate + (1 - retention.ceiling)` is negative, zero or no more than
    /// rounding.
    pub fn validate(&self) -> Result<(), Error> {
        self.acquisition.validate()?;
        validate_retention_problem(
            &self.retention,
            self.recurring_margin,
            self.discount_rate,
            self.horizon,
        )?;
        if !self.initial_margin.is_finite() {
            return Err(Error::invalid("initial_margin must be finite"));
        }
        Ok(())
    }
}

/// Evaluation of customer equity and unit cost ratios at a specific `(A, R)` spend pair.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProspectEvaluation {
    /// Acquisition spend `A` per prospect.
    pub acquisition_spend: f64,
    /// Retention spend `R` per active customer per period.
    pub retention_spend: f64,
    /// Acquisition probability `a(A)`.
    pub acquisition_rate: f64,
    /// Per-period retention probability `r(R)`.
    pub retention_rate: f64,
    /// Discounted future CLV (`t >= 1`, net of retention spend, excluding `initial_margin`).
    pub future_clv: f64,
    /// Total lifetime value of an acquired customer (`initial_margin + future_clv`).
    pub acquired_customer_value: f64,
    /// Expected customer equity per prospect (`a(A) * acquired_customer_value - A`).
    pub customer_equity_per_prospect: f64,
    /// Average acquisition cost per acquired customer `A / a(A)` (`None` for zero rate or overflow).
    pub average_acquisition_cost: Option<f64>,
    /// Average retention cost per retained customer: `R / r(R)` when `R` is spent on every active customer
    /// ([`RetentionCostTiming::IncurredBeforeRenewal`]), and `R` when it is spent only on those who renew
    /// ([`RetentionCostTiming::IncurredOnRetained`]). `None` for zero rate or overflow.
    pub average_retention_cost: Option<f64>,
    /// Marginal acquisition cost per additional acquired customer `1 / a'(A)` (`None` if overflow).
    pub marginal_acquisition_cost: Option<f64>,
    /// Ratio `AAC / ARC` when both average costs are positive and the quotient is finite
    /// (Pfeifer 2005, equations (3) and (6)). `ARC` is [`Self::average_retention_cost`], so it depends on the
    /// timing: `R / r(R)` before renewal, `R` on the retained.
    pub average_cost_ratio: Option<f64>,
}

/// Result of optimal acquisition spend sizing for a known acquired customer value `V`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AcquisitionOptimum {
    /// Optimal acquisition spend `A* >= 0` per prospect.
    pub spend: f64,
    /// Acquisition probability `a(A*)`.
    pub acquisition_rate: f64,
    /// Optimal expected customer equity per prospect `a(A*) * V - A*`.
    pub customer_equity_per_prospect: f64,
    /// Average acquisition cost per acquired customer `A* / a(A*)` (`None` for zero rate or overflow).
    pub average_acquisition_cost: Option<f64>,
    /// Marginal acquisition cost `1 / a'(A*)` (`None` if overflow). At an interior optimum
    /// the marginal cost equals customer value in the model. The computed values can differ.
    pub marginal_acquisition_cost: Option<f64>,
    /// `true` when the reported spend is zero, including rounding to zero.
    pub at_zero_boundary: bool,
}

/// Result of optimal per-period retention spend sizing.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RetentionOptimum {
    /// Selected per-period retention spend `R* >= 0` per active customer.
    pub spend: f64,
    /// Retention probability at the selected spend `r(R*)`.
    pub retention_rate: f64,
    /// Discounted future CLV at the selected spend (`t >= 1`, excluding `initial_margin`).
    pub future_clv: f64,
    /// Average retention cost per retained customer: `R* / r(R*)` with
    /// [`RetentionCostTiming::IncurredBeforeRenewal`], and `R*` with
    /// [`RetentionCostTiming::IncurredOnRetained`]. `None` for zero rate or overflow.
    pub average_retention_cost: Option<f64>,
    /// `true` when the reported spend is zero, including rounding to zero.
    pub at_zero_boundary: bool,
}

/// Result of joint unconstrained customer equity optimization (Pfeifer 2005) with this crate's
/// short-term first-period-margin acquisition benchmark (background reference: Blattberg & Deighton
/// 1996, not opened).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JointOptimum {
    /// Selected acquisition spend `A*` per prospect (maximizing full customer equity).
    pub optimal_acquisition_spend: f64,
    /// Selected retention spend `R*` per active customer per period.
    pub optimal_retention_spend: f64,
    /// Full evaluation at `(A*, R*)`.
    pub evaluation: ProspectEvaluation,
    /// Short-term acquisition spend `A_myopic` sizing acquisition solely against `initial_margin`
    /// (this crate's benchmark), evaluated together with `R*`.
    pub myopic_acquisition_spend: f64,
    /// Expected customer equity per prospect at `(A_myopic, R*)`.
    pub myopic_equity_per_prospect: f64,
    /// Computed equity gain over the short-term benchmark, floored at zero.
    pub long_term_acquisition_gain: f64,
    /// Optimal expected customer equity per prospect (`evaluation.customer_equity_per_prospect`).
    pub optimal_equity_per_prospect: f64,
}

/// Result of budget-constrained portfolio customer equity optimization across `N_p` prospects and
/// `N_e` existing customers, as this crate formulates it (background reference: Berger &
/// Nasr-Bechwati 2001, not opened).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BudgetAllocationResult {
    /// Selected acquisition spend `A` per prospect.
    pub acquisition_spend_per_prospect: f64,
    /// Selected retention spend `R` per existing (and future retained) customer.
    pub retention_spend_per_customer: f64,
    /// Total current-period acquisition outlay `prospects * A`.
    pub total_acquisition_spend: f64,
    /// Total current-period retention outlay `existing_customers * R`.
    pub total_retention_spend: f64,
    /// Unused budget `total_budget - (total_acquisition_spend + total_retention_spend)`, floored at zero.
    pub unused_budget: f64,
    /// `true` when the solver treats the budget as binding. Equality with the
    /// unconstrained outlay takes the nonbinding branch.
    pub budget_binding: bool,
    /// Lagrange multiplier (marginal total customer equity per additional unit of budget, `>= 0`).
    /// Equals `0.0` when the budget constraint does not bind.
    pub shadow_price: f64,
    /// Acquisition probability `a(A)`.
    pub acquisition_rate: f64,
    /// Retention probability `r(R)`.
    pub retention_rate: f64,
    /// Future CLV per customer (`t >= 1`) at `R`.
    pub future_clv: f64,
    /// Total expected customer equity from the prospect pool `prospects * (a(A) * (m_0 + future_clv) - A)`.
    pub prospect_equity: f64,
    /// Total expected future customer equity from existing customers `existing_customers * future_clv`.
    pub existing_base_equity: f64,
    /// Total portfolio customer equity `prospect_equity + existing_base_equity`.
    pub total_customer_equity: f64,
}

/// Return on Marketing Investment, as this crate computes it (background reference: Rust, Lemon,
/// and Zeithaml 2004, not opened).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RomiResult {
    /// Gross customer equity change `post_initiative_equity - baseline_equity`.
    pub delta_customer_equity: f64,
    /// Discounted marketing expenditure `E > 0`.
    pub discounted_expenditure: f64,
    /// Net value created `delta_customer_equity - discounted_expenditure`.
    pub net_value_created: f64,
    /// Return on Marketing Investment `(delta_customer_equity - E) / E`.
    pub romi: f64,
    /// Gross benefit-cost ratio `delta_customer_equity / E`.
    pub benefit_cost_ratio: f64,
}

/// Diagnostic decomposition of a current `(A, R)` spend policy relative to the same-budget optimal
/// reallocation and the unconstrained optimum.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImbalanceDiagnostic {
    /// Total portfolio customer equity at the current `(A, R)` spends.
    pub current_total_equity: f64,
    /// Total portfolio customer equity achievable with the same total current budget
    /// `B_curr = prospects * A + existing_customers * R`.
    pub same_budget_optimal_equity: f64,
    /// Total portfolio customer equity at the unconstrained optimum.
    pub unconstrained_optimal_equity: f64,
    /// Pure reallocation equity gain at zero extra budget:
    /// `same_budget_optimal_equity - current_total_equity`, or `0.0` when that difference is
    /// negative, as rounding can make it when the current spends are already at the optimum.
    pub reallocation_gain: f64,
    /// Total equity shortfall relative to the unconstrained optimum:
    /// `unconstrained_optimal_equity - current_total_equity`, or `0.0` when that difference is
    /// negative.
    pub unconstrained_gap: f64,
    /// Current total budget `prospects * A + existing_customers * R`.
    pub current_total_budget: f64,
    /// Optimal total budget at the unconstrained optimum `prospects * A* + existing_customers * R*`.
    pub unconstrained_optimal_budget: f64,
    /// Same-budget optimal allocation.
    pub same_budget_allocation: BudgetAllocationResult,
    /// Unconstrained optimal allocation.
    pub unconstrained_allocation: BudgetAllocationResult,
    /// Marginal portfolio customer equity per additional unit of total acquisition budget at the
    /// current policy (`d CE / d(N_p * A) = a'(A) * (m_0 + future_clv(R)) - 1`, or `0.0` when
    /// `prospects == 0`).
    pub marginal_equity_per_acquisition_unit: f64,
    /// Marginal portfolio customer equity per additional unit of total retention budget at the
    /// current policy (`d CE / d(N_e * R)`, or `None` when `existing_customers == 0`).
    pub marginal_equity_per_retention_unit: Option<f64>,
}

fn validate_retention_problem(
    retention: &CeilingCurve,
    recurring_margin: f64,
    discount_rate: f64,
    horizon: Horizon,
) -> Result<(), Error> {
    retention.validate()?;
    if !recurring_margin.is_finite() || recurring_margin <= 0.0 {
        return Err(Error::invalid(
            "recurring_margin must be finite and positive",
        ));
    }
    if !discount_rate.is_finite() || discount_rate <= -1.0 {
        return Err(Error::invalid(
            "discount_rate must be finite and greater than -1",
        ));
    }
    match horizon {
        Horizon::Infinite => {
            if discount_rate + (1.0 - retention.ceiling) <= 0.0
                || EndlessSum::of(retention.ceiling, 0.0, discount_rate) != EndlessSum::Decided
            {
                return Err(Error::not_convergent(
                    "an infinite horizon needs a retention ceiling below 1 + discount_rate, by more than rounding",
                ));
            }
        }
        Horizon::Finite(0) => {
            return Err(Error::invalid("finite horizon periods must be at least 1"));
        }
        Horizon::Finite(_) => {}
    }
    Ok(())
}

/// Evaluate `G_T(q) = sum_{j=0}^{T-1} q^j` and `G_T'(q) = sum_{j=1}^{T-1} j * q^(j-1)`
/// without subtractive cancellation near `q = 1`.
///
/// Caller supplies `one_minus_q = 1 - q` computed without cancellation (for example
/// `(discount_rate + (1 - r)) / (1 + discount_rate)`).
fn geom_sum_and_deriv(q: f64, one_minus_q: f64, periods: u32) -> Result<(f64, f64), Error> {
    if periods == 1 {
        return Ok((1.0, 0.0));
    }
    if q == 0.0 {
        return Ok((1.0, 1.0));
    }
    let t = f64::from(periods);
    let h = -one_minus_q; // q - 1
    if h.abs() <= 1e-3 && (t * h).abs() <= 0.5 {
        // Exact binomial Taylor series around q = 1:
        //   G_T(1 + h)  = sum_{k=0}^{T-1} C(T, k + 1) * h^k
        //   G_T'(1 + h) = sum_{k=0}^{T-2} (k + 1) * C(T, k + 2) * h^k
        let mut g = 0.0;
        let mut c = t;
        let mut hp = 1.0;
        for k in 0..periods {
            let term = c * hp;
            g += term;
            if k >= 4 && term.abs() <= 1e-17 * g.abs() {
                break;
            }
            let kf = f64::from(k);
            c = c * (t - (kf + 1.0)) / (kf + 2.0);
            hp *= h;
        }
        let mut dg = 0.0;
        let mut c2 = 0.5 * t * (t - 1.0);
        let mut hp2 = 1.0;
        for k in 0..(periods - 1) {
            let kf = f64::from(k);
            let term = (kf + 1.0) * c2 * hp2;
            dg += term;
            if k >= 4 && term.abs() <= 1e-17 * dg.abs() {
                break;
            }
            c2 = c2 * (t - (kf + 2.0)) / (kf + 3.0);
            hp2 *= h;
        }
        if !g.is_finite() || !dg.is_finite() {
            return Err(Error::out_of_range("finite-horizon multiple overflowed"));
        }
        return Ok((g, dg));
    }

    let ln_q = if h.abs() < 0.25 { h.ln_1p() } else { q.ln() };
    let t_ln_q = t * ln_q;
    if t_ln_q > 700.0 {
        return Err(Error::out_of_range("finite-horizon multiple overflowed"));
    }
    let (g, dg) = if t_ln_q < -700.0 {
        let inv = 1.0 / one_minus_q;
        (inv, inv * inv)
    } else {
        let g = -t_ln_q.exp_m1() / one_minus_q;
        let q_tm1 = (f64::from(periods - 1) * ln_q).exp();
        let dg = (g - t * q_tm1) / one_minus_q;
        (g, dg)
    };
    if !g.is_finite() || !dg.is_finite() {
        return Err(Error::out_of_range("finite-horizon multiple overflowed"));
    }
    Ok((g, dg))
}

/// Evaluate discounted future CLV (`t >= 1`) and its analytic first derivative with respect to `R`.
fn future_clv_and_deriv_unchecked(
    retention: &CeilingCurve,
    recurring_margin: f64,
    discount_rate: f64,
    horizon: Horizon,
    timing: RetentionCostTiming,
    retention_spend: f64,
) -> Result<(f64, f64), Error> {
    let r = retention.eval_unchecked(retention_spend);
    let one_minus_r = retention.one_minus_eval_unchecked(retention_spend);
    let rp = retention.deriv_unchecked(retention_spend);
    let opd = 1.0 + discount_rate;
    let denom = discount_rate + one_minus_r; // 1 + d - r, cancellation-free when d >= 0

    let (val, deriv) = match horizon {
        Horizon::Infinite => {
            if denom <= 0.0 {
                return Err(Error::not_convergent(
                    "an infinite horizon needs retention below 1 + discount_rate at this retention spend, by more than rounding",
                ));
            }
            match timing {
                RetentionCostTiming::IncurredBeforeRenewal => {
                    let v = (recurring_margin * r - retention_spend) / denom;
                    let dv =
                        (rp * (recurring_margin * opd - retention_spend) - denom) / (denom * denom);
                    (v, dv)
                }
                RetentionCostTiming::IncurredOnRetained => {
                    let net_m = recurring_margin - retention_spend;
                    let v = net_m * r / denom;
                    let dv = (opd * net_m * rp - r * denom) / (denom * denom);
                    (v, dv)
                }
            }
        }
        Horizon::Finite(periods) => {
            let q = r / opd;
            let one_minus_q = denom / opd;
            let (g, dg) = geom_sum_and_deriv(q, one_minus_q, periods)?;
            let dq = rp / opd;
            match timing {
                RetentionCostTiming::IncurredBeforeRenewal => {
                    let a = (recurring_margin * r - retention_spend) / opd;
                    let da = (recurring_margin * rp - 1.0) / opd;
                    (a * g, da * g + a * dg * dq)
                }
                RetentionCostTiming::IncurredOnRetained => {
                    let net_m = recurring_margin - retention_spend;
                    let a = net_m * q;
                    let da = -q + net_m * dq;
                    (a * g, da * g + a * dg * dq)
                }
            }
        }
    };

    if !val.is_finite() || !deriv.is_finite() {
        return Err(Error::out_of_range("future CLV evaluation overflowed"));
    }
    Ok((val, deriv))
}

/// Evaluate discounted future CLV (`t >= 1`, net of retention spend, excluding initial period-0
/// margin) at retention spend `retention_spend >= 0`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for invalid parameters or
/// negative/nonfinite `retention_spend`, [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent)
/// when the infinite-horizon denominator (discount rate plus the separately computed
/// nonrenewal probability) is nonpositive or no more than rounding, or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on numerical overflow.
pub fn future_clv(
    retention: &CeilingCurve,
    recurring_margin: f64,
    discount_rate: f64,
    horizon: Horizon,
    timing: RetentionCostTiming,
    retention_spend: f64,
) -> Result<f64, Error> {
    retention.validate()?;
    if !recurring_margin.is_finite() || recurring_margin <= 0.0 {
        return Err(Error::invalid(
            "recurring_margin must be finite and positive",
        ));
    }
    if !discount_rate.is_finite() || discount_rate <= -1.0 {
        return Err(Error::invalid(
            "discount_rate must be finite and greater than -1",
        ));
    }
    if matches!(horizon, Horizon::Finite(0)) {
        return Err(Error::invalid("finite horizon periods must be at least 1"));
    }
    if !retention_spend.is_finite() || retention_spend < 0.0 {
        return Err(Error::invalid(
            "retention_spend must be finite and nonnegative",
        ));
    }
    // Only a negative rate cancels against the share that leaves, and then rounding can hide that nothing is left.
    if horizon == Horizon::Infinite
        && discount_rate < 0.0
        && EndlessSum::of(
            retention.eval_unchecked(retention_spend),
            0.0,
            discount_rate,
        ) != EndlessSum::Decided
    {
        return Err(Error::not_convergent(
            "an infinite horizon needs retention below 1 + discount_rate at this retention spend, by more than rounding",
        ));
    }
    let (v, _) = future_clv_and_deriv_unchecked(
        retention,
        recurring_margin,
        discount_rate,
        horizon,
        timing,
        retention_spend,
    )?;
    Ok(v)
}

/// Evaluate customer equity per prospect and Pfeifer (2005) cost ratios at a given `(A, R)`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for invalid specification or
/// negative/nonfinite spends, [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if the
/// infinite-horizon series diverges, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on
/// overflow.
pub fn evaluate_prospect_equity(
    spec: &CustomerEquitySpec,
    acquisition_spend: f64,
    retention_spend: f64,
) -> Result<ProspectEvaluation, Error> {
    spec.acquisition.validate()?;
    if !spec.initial_margin.is_finite() {
        return Err(Error::invalid("initial_margin must be finite"));
    }
    if !acquisition_spend.is_finite() || acquisition_spend < 0.0 {
        return Err(Error::invalid(
            "acquisition_spend must be finite and nonnegative",
        ));
    }
    let f_clv = future_clv(
        &spec.retention,
        spec.recurring_margin,
        spec.discount_rate,
        spec.horizon,
        spec.retention_cost_timing,
        retention_spend,
    )?;
    build_prospect_evaluation(spec, acquisition_spend, retention_spend, f_clv)
}

/// What one retained customer costs in retention spend, or `None` when nobody is retained or the cost overflows.
fn average_retention_cost(timing: RetentionCostTiming, spend: f64, rate: f64) -> Option<f64> {
    if rate <= 0.0 {
        return None;
    }
    let cost = match timing {
        RetentionCostTiming::IncurredBeforeRenewal => spend / rate,
        RetentionCostTiming::IncurredOnRetained => spend,
    };
    cost.is_finite().then_some(cost)
}

fn build_prospect_evaluation(
    spec: &CustomerEquitySpec,
    acquisition_spend: f64,
    retention_spend: f64,
    f_clv: f64,
) -> Result<ProspectEvaluation, Error> {
    let acq_rate = spec.acquisition.eval_unchecked(acquisition_spend);
    let ret_rate = spec.retention.eval_unchecked(retention_spend);
    let acquired_val = spec.initial_margin + f_clv;
    let ce_prospect = acq_rate * acquired_val - acquisition_spend;
    if !acquired_val.is_finite() || !ce_prospect.is_finite() {
        return Err(Error::out_of_range("customer equity overflowed"));
    }

    let aac = if acq_rate > 0.0 {
        let v = acquisition_spend / acq_rate;
        v.is_finite().then_some(v)
    } else {
        None
    };
    let arc = average_retention_cost(spec.retention_cost_timing, retention_spend, ret_rate);
    let acq_deriv = spec.acquisition.deriv_unchecked(acquisition_spend);
    let mac = if acq_deriv > 0.0 {
        let v = 1.0 / acq_deriv;
        v.is_finite().then_some(v)
    } else {
        None
    };
    let ratio = match (aac, arc) {
        (Some(a), Some(r)) if a > 0.0 && r > 0.0 => {
            let q = a / r;
            q.is_finite().then_some(q)
        }
        _ => None,
    };

    Ok(ProspectEvaluation {
        acquisition_spend,
        retention_spend,
        acquisition_rate: acq_rate,
        retention_rate: ret_rate,
        future_clv: f_clv,
        acquired_customer_value: acquired_val,
        customer_equity_per_prospect: ce_prospect,
        average_acquisition_cost: aac,
        average_retention_cost: arc,
        marginal_acquisition_cost: mac,
        average_cost_ratio: ratio,
    })
}

/// Closed-form optimal acquisition spend `A* >= 0` maximizing `a(A) * customer_value - A`
/// (Pfeifer 2005, equation (11); background reference: Blattberg & Deighton 1996, not opened).
///
/// Because `a(A)` is strictly concave, the global optimum for a `customer_value` above 0 is:
///
/// `A* = max(0, ln(rate * (ceiling - floor) * customer_value) / rate)`.
///
/// When `customer_value <= 0` or `rate * (ceiling - floor) * customer_value <= 1`, optimal spend
/// is `0.0` (`at_zero_boundary = true`).
///
/// When the first unit of spend earns exactly its cost on paper, the last digit of the stored product decides
/// whether the spend is 0 or a last digit above it.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `acquisition` is invalid
/// or `customer_value` is not finite, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange)
/// on numerical overflow.
pub fn optimal_acquisition_spend(
    acquisition: &CeilingCurve,
    customer_value: f64,
) -> Result<AcquisitionOptimum, Error> {
    acquisition.validate()?;
    if !customer_value.is_finite() {
        return Err(Error::invalid("customer_value must be finite"));
    }
    let span = acquisition.span();
    let slope_at_zero = acquisition.rate * span;
    let marginal_value_at_zero = slope_at_zero * customer_value;
    let (spend, at_zero) = if customer_value <= 0.0 || marginal_value_at_zero <= 1.0 {
        (0.0, true)
    } else {
        let log_arg = if marginal_value_at_zero.is_finite() {
            marginal_value_at_zero.ln()
        } else {
            acquisition.rate.ln() + span.ln() + customer_value.ln()
        };
        let a_star = log_arg / acquisition.rate;
        if !a_star.is_finite() || a_star < 0.0 {
            return Err(Error::out_of_range("optimal acquisition spend overflowed"));
        }
        (a_star, a_star == 0.0)
    };

    let acq_rate = acquisition.eval_unchecked(spend);
    let ce = acq_rate * customer_value - spend;
    if !ce.is_finite() {
        return Err(Error::out_of_range("optimal acquisition equity overflowed"));
    }
    let aac = if acq_rate > 0.0 {
        let v = spend / acq_rate;
        v.is_finite().then_some(v)
    } else {
        None
    };
    let acq_deriv = acquisition.deriv_unchecked(spend);
    let mac = if acq_deriv > 0.0 {
        let v = 1.0 / acq_deriv;
        v.is_finite().then_some(v)
    } else {
        None
    };

    Ok(AcquisitionOptimum {
        spend,
        acquisition_rate: acq_rate,
        customer_equity_per_prospect: ce,
        average_acquisition_cost: aac,
        marginal_acquisition_cost: mac,
        at_zero_boundary: at_zero,
    })
}

/// Safeguarded Newton-bisection root solver for a strictly decreasing function `f` on `[lo, hi]`
/// with `f(lo) >= 0 >= f(hi)`.
fn solve_monotone_decreasing_root<F>(mut lo: f64, mut hi: f64, mut f_and_df: F) -> f64
where
    F: FnMut(f64) -> (f64, f64),
{
    let mut x = 0.5 * (lo + hi);
    for _ in 0..120 {
        let (fx, dfx) = f_and_df(x);
        if fx == 0.0 || (hi - lo) <= 4.0 * f64::EPSILON * (1.0 + x.abs()) {
            break;
        }
        if fx > 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let next = if dfx.is_finite() && dfx < 0.0 {
            let cand = x - fx / dfx;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - x).abs() <= 2.0 * f64::EPSILON * (1.0 + x.abs()) {
            x = next;
            break;
        }
        x = next;
    }
    x
}

/// Infinite-horizon retention search under [`RetentionCostTiming::IncurredBeforeRenewal`].
///
/// The first-order condition `r'(R) * (m*(1+d) - R) = 1 + d - r(R)` rearranges to:
/// `(r_c - r_0) * exp(-k * R) * (k * (m*(1+d) - R) - 1) = d + (1 - r_c)`.
///
/// Taking logs yields the strictly decreasing, strictly concave equation
/// `g(R) = ln(r_c - r_0) - k * R + ln(k * (m*(1+d) - R) - 1) - ln(d + 1 - r_c) = 0`
/// on `[0, m*(1+d) - 1/k)`. The log form avoids forming the exponential.
fn solve_infinite_before_renewal(
    retention: &CeilingCurve,
    recurring_margin: f64,
    discount_rate: f64,
) -> Result<(f64, bool), Error> {
    let span = retention.span();
    let k = retention.rate;
    let opd = 1.0 + discount_rate;
    let m_opd = recurring_margin * opd;
    let gap_c = discount_rate + (1.0 - retention.ceiling); // > 0 validated
    let gap_0 = discount_rate + (1.0 - retention.floor); // > 0

    // N(0) = k * span * m * (1 + d) - (1 + d - r_0)
    if k * span * m_opd <= gap_0 {
        return Ok((0.0, true));
    }

    let r_upper = m_opd - 1.0 / k;
    if !r_upper.is_finite() || r_upper <= 0.0 {
        return Ok((0.0, true));
    }

    let ln_ratio = span.ln() - gap_c.ln();
    // In x = kR, the equation is x = ln(span/gap_c) + ln(k*r_upper - x).
    // Evaluating its right side at zero gives a finite upper bound even
    // when the product k*r_upper overflows.
    let log_upper = k.ln() + r_upper.ln();
    let hi = (ln_ratio + log_upper).min(k * r_upper);
    // Near a unit slope the log and direct comparisons can round in opposite directions.
    if hi <= 0.0 {
        return Ok((0.0, true));
    }
    let x = solve_monotone_decreasing_root(0.0, hi, |x| {
        let q = x / (k * r_upper);
        (
            ln_ratio + log_upper + (-q).ln_1p() - x,
            -1.0 - 1.0 / (k * r_upper - x),
        )
    });
    let r_star = x / k;
    Ok((r_star, r_star == 0.0))
}

/// Infinite-horizon retention search under [`RetentionCostTiming::IncurredOnRetained`].
///
/// The first-order numerator `M(R) = (1 + d) * (m - R) * r'(R) - r(R) * (1 + d - r(R))` is
/// strictly decreasing on `[0, m]` with `M(m) <= 0`.
fn solve_infinite_on_retained(
    retention: &CeilingCurve,
    recurring_margin: f64,
    discount_rate: f64,
) -> Result<(f64, bool), Error> {
    let opd = 1.0 + discount_rate;
    let r0 = retention.floor;
    let rp0 = retention.deriv_unchecked(0.0);
    let m0 = opd * recurring_margin * rp0 - r0 * (discount_rate + (1.0 - r0));
    if m0 <= 0.0 {
        return Ok((0.0, true));
    }

    let k = retention.rate;
    if k * recurring_margin > 1e12 {
        // With x=kR the exponential remains resolvable even for a
        // response whose useful spend range is far below one ulp of m.
        let x = solve_monotone_decreasing_root(0.0, 2048.0, |x| {
            let r = retention.eval_unchecked(x / k);
            let gap = discount_rate + retention.one_minus_eval_unchecked(x / k);
            let g = opd.ln() + (recurring_margin - x / k).ln() + k.ln() + retention.span().ln()
                - x
                - r.ln()
                - gap.ln();
            (g, f64::NEG_INFINITY)
        });
        let spend = x / k;
        return Ok((spend, spend == 0.0));
    }
    let r_star = solve_monotone_decreasing_root(0.0, recurring_margin, |r_val| {
        let r = retention.eval_unchecked(r_val);
        let one_minus_r = retention.one_minus_eval_unchecked(r_val);
        let rp = retention.deriv_unchecked(r_val);
        let rpp = retention.second_deriv_unchecked(r_val);
        let denom = discount_rate + one_minus_r;
        let m_val = opd * (recurring_margin - r_val) * rp - r * denom;
        let dm_val = opd * (recurring_margin - r_val) * rpp - 2.0 * denom * rp;
        (m_val, dm_val)
    });
    Ok((r_star, r_star == 0.0))
}

/// Sample both endpoints and a linear and geometric grid. Refine sampled positive-to-nonpositive
/// derivative crossings by safeguarded secant steps and bisection. Narrow peaks can be missed.
fn maximize_1d_global<F>(lo: f64, hi: f64, mut val_and_deriv: F) -> Result<(f64, f64), Error>
where
    F: FnMut(f64) -> Result<(f64, f64), Error>,
{
    if hi <= lo {
        let (v, _) = val_and_deriv(lo)?;
        return Ok((lo, v));
    }

    // Build sorted sample grid combining linear points and log-spaced points near both ends.
    let mut grid = Vec::with_capacity(280);
    const N_LIN: usize = 200;
    for i in 0..=N_LIN {
        let frac = (i as f64) / (N_LIN as f64);
        grid.push(lo + (hi - lo) * frac);
    }
    let width = hi - lo;
    for k in 1..=32 {
        let offset = width * 0.5_f64.powi(k);
        if lo + offset > lo && lo + offset < hi {
            grid.push(lo + offset);
        }
        if hi - offset > lo && hi - offset < hi {
            grid.push(hi - offset);
        }
    }
    grid.sort_by(f64::total_cmp);
    // A fixed absolute tolerance can collapse an entire small budget to zero.
    grid.dedup();

    let mut best_x = lo;
    let (v_lo, mut prev_d) = val_and_deriv(lo)?;
    let mut best_v = v_lo;
    let mut best_is_root = false;
    let mut prev_x = lo;

    let mut brackets: Vec<(f64, f64)> = Vec::new();
    for &x in grid.iter().skip(1) {
        let (v, d) = val_and_deriv(x)?;
        if v > best_v {
            best_v = v;
            best_x = x;
        }
        if prev_d > 0.0 && d <= 0.0 {
            brackets.push((prev_x, x));
        }
        prev_x = x;
        prev_d = d;
    }

    // Refine each bracket using a relative width threshold.
    for (mut a, mut b) in brackets {
        let (_, mut da) = val_and_deriv(a)?;
        let (_, mut db) = val_and_deriv(b)?;
        for _ in 0..100 {
            if (b - a) <= 4.0 * f64::EPSILON * a.abs().max(b.abs()) {
                break;
            }
            // Safeguarded secant / bisection step.
            let mid = if (da - db).abs() > 0.0 {
                let sec = a + da * (b - a) / (da - db);
                let margin = 0.05 * (b - a);
                if sec.is_finite() && sec > a + margin && sec < b - margin {
                    sec
                } else {
                    a.midpoint(b)
                }
            } else {
                a.midpoint(b)
            };
            let (_, dm) = val_and_deriv(mid)?;
            if dm == 0.0 {
                a = mid;
                b = mid;
                break;
            } else if dm > 0.0 {
                a = mid;
                da = dm;
            } else {
                b = mid;
                db = dm;
            }
        }
        let x_cand = a.midpoint(b);
        let (v_cand, _) = val_and_deriv(x_cand)?;
        // Prefer a converged stationary root over a grid sample on a flat f64 plateau.
        if v_cand > best_v
            || (!best_is_root
                && (v_cand - best_v).abs() <= 8.0 * f64::EPSILON * best_v.abs().max(v_cand.abs()))
        {
            best_v = v_cand;
            best_x = x_cand;
            best_is_root = true;
        }
    }

    Ok((best_x, best_v))
}

/// Search for per-period retention spend `R* >= 0` to maximize discounted future CLV (`t >= 1`).
///
/// For [`Horizon::Infinite`], solves the strictly monotone first-order condition (in log-space
/// under [`RetentionCostTiming::IncurredBeforeRenewal`]) by a safeguarded Newton and bisection
/// search. It stops at a computed zero, a bracket width at most
/// `4 * f64::EPSILON * (1 + |x|)`, a step at most `2 * f64::EPSILON * (1 + |x|)`,
/// or 120 iterations. Here `x` is the rate times spend, except that for
/// [`RetentionCostTiming::IncurredOnRetained`] it is spend when the rate times margin
/// is at most `1e12`. These tests give no bound on spend error. At tiny discount rates
/// the last iterate can give much less value than the optimum. For
/// [`Horizon::Finite`], uses the closed form where one exists (one period with the cost incurred
/// before renewal) and otherwise searches `[0, R_upper]` for a maximum: a dense grid
/// finds each pair of neighbouring points between which the analytic derivative turns from
/// positive to nonpositive, a safeguarded root search refines each such bracket, and the
/// candidates are compared with the grid points and both ends. A maximum narrower than the grid
/// spacing can be missed.
///
/// When the first unit of spend earns exactly its cost on paper, the last digit of the stored product decides
/// whether the spend is 0 or a last digit above it.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for invalid parameters,
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if `horizon == Horizon::Infinite`
/// and `discount_rate + (1 - retention.ceiling)` is negative, zero or no more than rounding, or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn optimal_retention_spend(
    retention: &CeilingCurve,
    recurring_margin: f64,
    discount_rate: f64,
    horizon: Horizon,
    timing: RetentionCostTiming,
) -> Result<RetentionOptimum, Error> {
    validate_retention_problem(retention, recurring_margin, discount_rate, horizon)?;

    let (spend, at_zero) = match horizon {
        Horizon::Infinite => match timing {
            RetentionCostTiming::IncurredBeforeRenewal => {
                solve_infinite_before_renewal(retention, recurring_margin, discount_rate)?
            }
            RetentionCostTiming::IncurredOnRetained => {
                solve_infinite_on_retained(retention, recurring_margin, discount_rate)?
            }
        },
        Horizon::Finite(1) if timing == RetentionCostTiming::IncurredBeforeRenewal => {
            // Exact closed form: V_1(R) = (m * r(R) - R) / (1 + d)
            let slope = retention.rate * retention.span() * recurring_margin;
            if slope <= 1.0 {
                (0.0, true)
            } else {
                // Use the same rounded slope for the boundary test and its logarithm.
                let log_slope = if slope.is_finite() {
                    slope.ln()
                } else {
                    retention.rate.ln() + retention.span().ln() + recurring_margin.ln()
                };
                let r_star = log_slope / retention.rate;
                (r_star, r_star == 0.0)
            }
        }
        Horizon::Finite(_) => {
            let r_upper = match timing {
                RetentionCostTiming::IncurredBeforeRenewal => recurring_margin * retention.ceiling,
                RetentionCostTiming::IncurredOnRetained => recurring_margin,
            };
            let (r_star, _) = maximize_1d_global(0.0, r_upper, |r_val| {
                future_clv_and_deriv_unchecked(
                    retention,
                    recurring_margin,
                    discount_rate,
                    horizon,
                    timing,
                    r_val,
                )
            })?;
            (r_star, r_star == 0.0)
        }
    };

    let (f_clv, _) = future_clv_and_deriv_unchecked(
        retention,
        recurring_margin,
        discount_rate,
        horizon,
        timing,
        spend,
    )?;
    let ret_rate = retention.eval_unchecked(spend);
    let arc = average_retention_cost(timing, spend, ret_rate);

    Ok(RetentionOptimum {
        spend,
        retention_rate: ret_rate,
        future_clv: f_clv,
        average_retention_cost: arc,
        at_zero_boundary: at_zero,
    })
}

/// Jointly optimize unconstrained acquisition spend `A*` and retention spend `R*` to maximize
/// expected customer equity per prospect `a(A) * (m_0 + future_clv(R)) - A` (Pfeifer 2005, equations (8) to (10)).
///
/// In the model, `a(A) >= 0`, so the joint problem separates: `R*` maximizes `future_clv(R)` and
/// `A*` maximizes `a(A) * (m_0 + future_clv(R*)) - A` in closed form. The retention search has the limits of [`optimal_retention_spend`].
/// Also reports this crate's
/// short-term benchmark, where acquisition spend is sized against `initial_margin` alone
/// (background reference: Blattberg & Deighton 1996, not opened).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput),
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent), or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the specification is invalid,
/// divergent, or overflows.
pub fn optimize_unconstrained(spec: &CustomerEquitySpec) -> Result<JointOptimum, Error> {
    spec.validate()?;

    let ret_opt = optimal_retention_spend(
        &spec.retention,
        spec.recurring_margin,
        spec.discount_rate,
        spec.horizon,
        spec.retention_cost_timing,
    )?;
    let acquired_val = spec.initial_margin + ret_opt.future_clv;
    if !acquired_val.is_finite() {
        return Err(Error::out_of_range("acquired customer value overflowed"));
    }

    let acq_opt = optimal_acquisition_spend(&spec.acquisition, acquired_val)?;
    let evaluation =
        build_prospect_evaluation(spec, acq_opt.spend, ret_opt.spend, ret_opt.future_clv)?;

    let myopic_acq = optimal_acquisition_spend(&spec.acquisition, spec.initial_margin)?;
    let myopic_eval =
        build_prospect_evaluation(spec, myopic_acq.spend, ret_opt.spend, ret_opt.future_clv)?;

    let gain = (evaluation.customer_equity_per_prospect - myopic_eval.customer_equity_per_prospect)
        .max(0.0);

    Ok(JointOptimum {
        optimal_acquisition_spend: acq_opt.spend,
        optimal_retention_spend: ret_opt.spend,
        optimal_equity_per_prospect: evaluation.customer_equity_per_prospect,
        evaluation,
        myopic_acquisition_spend: myopic_acq.spend,
        myopic_equity_per_prospect: myopic_eval.customer_equity_per_prospect,
        long_term_acquisition_gain: gain,
    })
}

/// Maximize total portfolio customer equity across `prospects` (`N_p >= 0`) and
/// `existing_customers` (`N_e >= 0`) subject to a current-period total budget
/// `N_p * A + N_e * R <= total_budget`, as this crate formulates it (background reference: Berger &
/// Nasr-Bechwati 2001, not opened).
///
/// The portfolio objective is:
///
/// `CE_total(A, R) = N_p * [a(A) * (m_0 + future_clv(R)) - A] + N_e * future_clv(R)`.
///
/// With [`RetentionCostTiming::IncurredOnRetained`] the budget `N_e * R` is a reserve for the case that every
/// existing customer renews: the payment to expect is only `N_e * R * r(R)`.
///
/// When `total_budget` covers the computed unconstrained outlay `N_p * A* + N_e * R*`, the
/// unconstrained plan (with acquisition spend zero for no prospects) is returned with `budget_binding = false` and `shadow_price = 0.0`.
/// Otherwise, the solver searches the feasible triangle
/// `{A >= 0, R >= 0, N_p * A + N_e * R <= total_budget}` (checking both the budget boundary and
/// feasible interior candidates where `A = A*(V(R))`). A peak narrower than the spacing
/// of the retention grid can be missed.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `spec` is invalid,
/// `prospects < 0`, `existing_customers < 0`, both `prospects == 0 && existing_customers == 0`, or
/// `total_budget < 0` / nonfinite; [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent)
/// or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on divergence or overflow.
/// Returns [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision)
/// if both spending totals round to zero despite a positive budget and a
/// positive marginal return on an available activity.
pub fn optimize_constrained_budget(
    spec: &CustomerEquitySpec,
    prospects: f64,
    existing_customers: f64,
    total_budget: f64,
) -> Result<BudgetAllocationResult, Error> {
    spec.validate()?;
    if !prospects.is_finite() || prospects < 0.0 {
        return Err(Error::invalid("prospects must be finite and nonnegative"));
    }
    if !existing_customers.is_finite() || existing_customers < 0.0 {
        return Err(Error::invalid(
            "existing_customers must be finite and nonnegative",
        ));
    }
    if prospects == 0.0 && existing_customers == 0.0 {
        return Err(Error::invalid(
            "at least one of prospects or existing_customers must be positive",
        ));
    }
    if !total_budget.is_finite() || total_budget < 0.0 {
        return Err(Error::invalid(
            "total_budget must be finite and nonnegative",
        ));
    }

    let joint = optimize_unconstrained(spec)?;
    let unc_a = if prospects > 0.0 {
        joint.optimal_acquisition_spend
    } else {
        0.0
    };
    let unc_r = joint.optimal_retention_spend;
    let unc_cost = prospects * unc_a + existing_customers * unc_r;

    if unc_cost <= total_budget {
        return build_budget_result(
            spec,
            prospects,
            existing_customers,
            total_budget,
            unc_a,
            unc_r,
            false,
            0.0,
        );
    }

    // Special case: existing customers only (no prospects).
    if prospects == 0.0 {
        let r_max = total_budget / existing_customers;
        let (mut r_opt, _) = maximize_1d_global(0.0, r_max, |r_val| {
            let (v, dv) = future_clv_and_deriv_unchecked(
                &spec.retention,
                spec.recurring_margin,
                spec.discount_rate,
                spec.horizon,
                spec.retention_cost_timing,
                r_val,
            )?;
            Ok((existing_customers * v, existing_customers * dv))
        })?;
        while r_opt > 0.0 && existing_customers * r_opt > total_budget {
            r_opt = r_opt.next_down();
        }
        let binding = (r_max - r_opt).abs() <= 1e-9 * r_max.max(1.0);
        let shadow = if binding {
            let (_, dv) = future_clv_and_deriv_unchecked(
                &spec.retention,
                spec.recurring_margin,
                spec.discount_rate,
                spec.horizon,
                spec.retention_cost_timing,
                r_opt,
            )?;
            dv.max(0.0)
        } else {
            0.0
        };
        return build_budget_result(
            spec,
            0.0,
            existing_customers,
            total_budget,
            0.0,
            r_opt,
            binding,
            shadow,
        );
    }

    // Special case: prospects only (existing_customers == 0).
    // Current-period budget constrains only N_p * A <= total_budget; R is unconstrained!
    if existing_customers == 0.0 {
        let a_cap = total_budget / prospects;
        let mut a_opt = unc_a.min(a_cap);
        while a_opt > 0.0 && prospects * a_opt > total_budget {
            a_opt = a_opt.next_down();
        }
        let binding = a_opt < unc_a;
        let shadow = if binding {
            let acq_deriv = spec.acquisition.deriv_unchecked(a_opt);
            (acq_deriv * (spec.initial_margin + joint.evaluation.future_clv) - 1.0).max(0.0)
        } else {
            0.0
        };
        return build_budget_result(
            spec,
            prospects,
            0.0,
            total_budget,
            a_opt,
            unc_r,
            binding,
            shadow,
        );
    }

    // General case: N_p > 0 and N_e > 0, and unconstrained outlay exceeds total_budget.
    // Along the binding budget line N_p * A + N_e * R = B, A(R) = (B - N_e * R) / N_p
    // for R in [0, B / N_e], with dA/dR = -N_e / N_p.
    let r_max = total_budget / existing_customers;
    let da_dr = -existing_customers / prospects;

    // A retention spend above its unconstrained optimum can only
    // reduce CLV and consume more budget at the same acquisition spend.
    let r_cap = r_max.min(unc_r);
    let (r_bound, v_bound) = maximize_1d_global(0.0, r_cap, |r_val| {
        let a_val = ((total_budget - existing_customers * r_val) / prospects).max(0.0);
        let (f_clv, df_clv) = future_clv_and_deriv_unchecked(
            &spec.retention,
            spec.recurring_margin,
            spec.discount_rate,
            spec.horizon,
            spec.retention_cost_timing,
            r_val,
        )?;
        let acq = spec.acquisition.eval_unchecked(a_val);
        let dacq = spec.acquisition.deriv_unchecked(a_val);
        let v_new = spec.initial_margin + f_clv;
        let total_ce = prospects * (acq * v_new - a_val) + existing_customers * f_clv;
        // d CE / dR = N_p * [dacq * da_dr * v_new + acq * df_clv - da_dr] + N_e * df_clv
        let d_ce_dr =
            prospects * (dacq * da_dr * v_new + acq * df_clv - da_dr) + existing_customers * df_clv;
        if !total_ce.is_finite() || !d_ce_dr.is_finite() {
            return Err(Error::out_of_range(
                "constrained customer equity evaluation overflowed",
            ));
        }
        Ok((total_ce, d_ce_dr))
    })?;
    let a_max = total_budget / prospects;
    let (mut r_bound, mut a_bound) = if r_bound >= r_max
        || (total_budget - existing_customers * r_bound) <= 4.0 * f64::EPSILON * total_budget
    {
        (r_max, 0.0)
    } else if r_bound == 0.0 {
        (0.0, a_max)
    } else {
        (
            r_bound,
            ((total_budget - existing_customers * r_bound) / prospects).max(0.0),
        )
    };
    // The search compares totals, which cannot see a crumb on the other use. A corner takes the place of a plan inside
    // that is no better but for rounding, when at the corner the use that has the budget earns more than the other.
    let no_better = |corner: f64| corner >= v_bound - 1e-14 * (total_budget + v_bound.abs());
    if a_bound > 0.0 && r_bound > 0.0 {
        let corner = |a: f64, r: f64| {
            eval_portfolio_ce_and_partials(spec, prospects, existing_customers, a, r)
        };
        let (v_acq, (acq_at_acq, ret_at_acq)) = corner(a_max, 0.0)?;
        if acq_at_acq > ret_at_acq && no_better(v_acq) {
            (a_bound, r_bound) = (a_max, 0.0);
        }
        // Beyond its unconstrained optimum retention earns nothing.
        if r_cap == r_max {
            let (v_ret, (acq_at_ret, ret_at_ret)) = corner(0.0, r_max)?;
            if ret_at_ret > acq_at_ret && no_better(v_ret) {
                (a_bound, r_bound) = (0.0, r_max);
            }
        }
    }

    // Also check if leaving some budget unspent is strictly better (possible if A*(V(R)) < A_bound
    // when m_0 + future_clv(R) is negative or small at low R, though rare):
    // For any R in [0, r_max], optimal feasible A is min(A*(V(R)), (B - N_e * R) / N_p).
    let (f_clv_b, _) = future_clv_and_deriv_unchecked(
        &spec.retention,
        spec.recurring_margin,
        spec.discount_rate,
        spec.horizon,
        spec.retention_cost_timing,
        r_bound,
    )?;
    let a_star_at_r_bound =
        optimal_acquisition_spend(&spec.acquisition, spec.initial_margin + f_clv_b)?.spend;

    let (best_a, best_r, binding) = if a_star_at_r_bound < a_bound {
        // Check interior feasible curve A(R) = min(A*(V(R)), (B - N_e*R)/N_p) over [0, r_max].
        // Specifically evaluate the R = r_max corner with A = 0 as well as (a_star_at_r_bound, r_bound).
        let (v_int_r_bound, _) = eval_portfolio_ce_and_partials(
            spec,
            prospects,
            existing_customers,
            a_star_at_r_bound,
            r_bound,
        )?;
        let (v_all_ret, _) =
            eval_portfolio_ce_and_partials(spec, prospects, existing_customers, 0.0, r_max)?;
        if v_all_ret >= v_int_r_bound && v_all_ret > v_bound {
            (0.0, r_max, true)
        } else if v_int_r_bound > v_bound {
            (a_star_at_r_bound, r_bound, false)
        } else {
            (a_bound, r_bound, true)
        }
    } else {
        (a_bound, r_bound, true)
    };

    let (mut best_a, mut best_r, binding) = (best_a, best_r, binding);
    while prospects * best_a + existing_customers * best_r > total_budget {
        if prospects * best_a >= existing_customers * best_r && best_a > 0.0 {
            best_a = best_a.next_down();
        } else if best_r > 0.0 {
            best_r = best_r.next_down();
        } else {
            break;
        }
    }

    let shadow = if binding {
        let (_, (d_ce_d_acq_budget, d_ce_d_ret_budget)) =
            eval_portfolio_ce_and_partials(spec, prospects, existing_customers, best_a, best_r)?;
        if best_a > 0.0 && best_r > 0.0 {
            // Inside, both uses earn the same. With few existing customers the rounding of the retention side is
            // multiplied by the prospects for each of them, so the acquisition side stands for both.
            d_ce_d_acq_budget.max(0.0)
        } else {
            // One more unit of budget goes to the use that earns more.
            d_ce_d_acq_budget.max(d_ce_d_ret_budget).max(0.0)
        }
    } else {
        0.0
    };

    build_budget_result(
        spec,
        prospects,
        existing_customers,
        total_budget,
        best_a,
        best_r,
        binding,
        shadow,
    )
}

/// Evaluate total portfolio CE and `(d CE / d(N_p * A), d CE / d(N_e * R))`.
fn eval_portfolio_ce_and_partials(
    spec: &CustomerEquitySpec,
    prospects: f64,
    existing_customers: f64,
    a: f64,
    r: f64,
) -> Result<(f64, (f64, f64)), Error> {
    let (f_clv, df_clv) = future_clv_and_deriv_unchecked(
        &spec.retention,
        spec.recurring_margin,
        spec.discount_rate,
        spec.horizon,
        spec.retention_cost_timing,
        r,
    )?;
    let acq = spec.acquisition.eval_unchecked(a);
    let dacq = spec.acquisition.deriv_unchecked(a);
    let v_new = spec.initial_margin + f_clv;
    let total_ce = prospects * (acq * v_new - a) + existing_customers * f_clv;
    let d_acq_budget = if prospects > 0.0 {
        dacq * v_new - 1.0
    } else {
        0.0
    };
    let d_ret_budget = if existing_customers > 0.0 {
        ((prospects * acq + existing_customers) / existing_customers) * df_clv
    } else {
        0.0
    };
    if !total_ce.is_finite() || !d_acq_budget.is_finite() || !d_ret_budget.is_finite() {
        return Err(Error::out_of_range(
            "portfolio customer equity evaluation overflowed",
        ));
    }
    Ok((total_ce, (d_acq_budget, d_ret_budget)))
}

#[allow(clippy::too_many_arguments)]
fn build_budget_result(
    spec: &CustomerEquitySpec,
    prospects: f64,
    existing_customers: f64,
    total_budget: f64,
    a: f64,
    r: f64,
    budget_binding: bool,
    shadow_price: f64,
) -> Result<BudgetAllocationResult, Error> {
    let (f_clv, df_clv) = future_clv_and_deriv_unchecked(
        &spec.retention,
        spec.recurring_margin,
        spec.discount_rate,
        spec.horizon,
        spec.retention_cost_timing,
        r,
    )?;
    let acq_rate = spec.acquisition.eval_unchecked(a);
    let ret_rate = spec.retention.eval_unchecked(r);
    let total_acq_spend = prospects * a;
    let total_ret_spend = existing_customers * r;
    // With slack and a positive marginal, spending nothing cannot be
    // optimal. At tiny budgets the unit spend or its response can round
    // to zero, so the search cannot distinguish it from the origin.
    if total_budget > 0.0 && total_acq_spend == 0.0 && total_ret_spend == 0.0 {
        let value = spec.initial_margin + f_clv;
        if (existing_customers > 0.0 && df_clv > 0.0)
            || (prospects > 0.0 && spec.acquisition.deriv_unchecked(a) * value > 1.0)
        {
            return Err(Error::precision(
                "zero spending with a positive budget and positive marginal return",
            ));
        }
    }
    let unused_budget = (total_budget - (total_acq_spend + total_ret_spend)).max(0.0);
    let prospect_equity = prospects * (acq_rate * (spec.initial_margin + f_clv) - a);
    let existing_base_equity = existing_customers * f_clv;
    let total_customer_equity = prospect_equity + existing_base_equity;
    if !total_customer_equity.is_finite()
        || !prospect_equity.is_finite()
        || !existing_base_equity.is_finite()
    {
        return Err(Error::out_of_range("portfolio customer equity overflowed"));
    }
    Ok(BudgetAllocationResult {
        acquisition_spend_per_prospect: a,
        retention_spend_per_customer: r,
        total_acquisition_spend: total_acq_spend,
        total_retention_spend: total_ret_spend,
        unused_budget,
        budget_binding,
        shadow_price,
        acquisition_rate: acq_rate,
        retention_rate: ret_rate,
        future_clv: f_clv,
        prospect_equity,
        existing_base_equity,
        total_customer_equity,
    })
}

/// Compute Return on Marketing Investment, as this crate defines it (background reference: Rust,
/// Lemon, and Zeithaml 2004, not opened).
///
/// Given baseline customer equity `baseline_equity`, post-initiative gross customer equity
/// `post_initiative_equity` (before subtracting the incremental marketing outlay), and discounted
/// incremental marketing expenditure `discounted_expenditure > 0`:
///
/// - `delta_customer_equity = post_initiative_equity - baseline_equity`
/// - `net_value_created = delta_customer_equity - discounted_expenditure`
/// - `romi = (delta_customer_equity - discounted_expenditure) / discounted_expenditure`
/// - `benefit_cost_ratio = delta_customer_equity / discounted_expenditure`
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any input is nonfinite
/// or `discounted_expenditure <= 0`, or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if
/// any derived quantity overflows.
pub fn return_on_marketing(
    baseline_equity: f64,
    post_initiative_equity: f64,
    discounted_expenditure: f64,
) -> Result<RomiResult, Error> {
    if !baseline_equity.is_finite() || !post_initiative_equity.is_finite() {
        return Err(Error::invalid("customer equity values must be finite"));
    }
    if !discounted_expenditure.is_finite() || discounted_expenditure <= 0.0 {
        return Err(Error::invalid(
            "discounted_expenditure must be finite and positive",
        ));
    }
    let delta = post_initiative_equity - baseline_equity;
    let net = delta - discounted_expenditure;
    let romi = net / discounted_expenditure;
    let bcr = delta / discounted_expenditure;
    if !delta.is_finite() || !net.is_finite() || !romi.is_finite() || !bcr.is_finite() {
        return Err(Error::out_of_range("ROMI calculation overflowed"));
    }
    Ok(RomiResult {
        delta_customer_equity: delta,
        discounted_expenditure,
        net_value_created: net,
        romi,
        benefit_cost_ratio: bcr,
    })
}

/// Diagnose acquisition-versus-retention budget misallocation at a current `(A, R)` spend policy.
///
/// Compares total portfolio customer equity at `(current_acquisition_spend, current_retention_spend)`
/// against both:
/// 1. The reallocation returned by the constrained search for the same total current budget
///    `B_curr = prospects * A + existing_customers * R`, and
/// 2. The allocation returned by the unconstrained search.
///
/// With [`RetentionCostTiming::IncurredOnRetained`] that budget is a reserve for the case that every existing
/// customer renews, as in [`optimize_constrained_budget`].
///
/// Also reports the marginal portfolio customer equity per additional unit spent on acquisition
/// versus retention at the current policy.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for invalid specification,
/// negative/nonfinite spends or counts, or zero total population;
/// [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on divergence or overflow.
/// Propagates [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision)
/// when [`optimize_constrained_budget`] cannot resolve a positive spend.
pub fn diagnose_allocation_imbalance(
    spec: &CustomerEquitySpec,
    prospects: f64,
    existing_customers: f64,
    current_acquisition_spend: f64,
    current_retention_spend: f64,
) -> Result<ImbalanceDiagnostic, Error> {
    spec.validate()?;
    if !prospects.is_finite() || prospects < 0.0 {
        return Err(Error::invalid("prospects must be finite and nonnegative"));
    }
    if !existing_customers.is_finite() || existing_customers < 0.0 {
        return Err(Error::invalid(
            "existing_customers must be finite and nonnegative",
        ));
    }
    if prospects == 0.0 && existing_customers == 0.0 {
        return Err(Error::invalid(
            "at least one of prospects or existing_customers must be positive",
        ));
    }
    if !current_acquisition_spend.is_finite() || current_acquisition_spend < 0.0 {
        return Err(Error::invalid(
            "current_acquisition_spend must be finite and nonnegative",
        ));
    }
    if !current_retention_spend.is_finite() || current_retention_spend < 0.0 {
        return Err(Error::invalid(
            "current_retention_spend must be finite and nonnegative",
        ));
    }

    let (current_total_equity, (marg_acq, marg_ret)) = eval_portfolio_ce_and_partials(
        spec,
        prospects,
        existing_customers,
        current_acquisition_spend,
        current_retention_spend,
    )?;
    let current_total_budget =
        prospects * current_acquisition_spend + existing_customers * current_retention_spend;
    if !current_total_budget.is_finite() {
        return Err(Error::out_of_range("current total budget overflowed"));
    }

    let same_budget_allocation =
        optimize_constrained_budget(spec, prospects, existing_customers, current_total_budget)?;
    let joint = optimize_unconstrained(spec)?;
    let unc_a = if prospects > 0.0 {
        joint.optimal_acquisition_spend
    } else {
        0.0
    };
    let unc_r = joint.optimal_retention_spend;
    let unconstrained_optimal_budget = prospects * unc_a + existing_customers * unc_r;
    if !unconstrained_optimal_budget.is_finite() {
        return Err(Error::out_of_range(
            "unconstrained optimal budget overflowed",
        ));
    }
    let unconstrained_allocation = build_budget_result(
        spec,
        prospects,
        existing_customers,
        unconstrained_optimal_budget,
        unc_a,
        unc_r,
        false,
        0.0,
    )?;

    let reallocation_gain =
        (same_budget_allocation.total_customer_equity - current_total_equity).max(0.0);
    let unconstrained_gap =
        (unconstrained_allocation.total_customer_equity - current_total_equity).max(0.0);

    Ok(ImbalanceDiagnostic {
        current_total_equity,
        same_budget_optimal_equity: same_budget_allocation.total_customer_equity,
        unconstrained_optimal_equity: unconstrained_allocation.total_customer_equity,
        reallocation_gain,
        unconstrained_gap,
        current_total_budget,
        unconstrained_optimal_budget,
        same_budget_allocation,
        unconstrained_allocation,
        marginal_equity_per_acquisition_unit: marg_acq,
        marginal_equity_per_retention_unit: (existing_customers > 0.0).then_some(marg_ret),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn ceiling_curve_calibration_and_inverse_round_trip() {
        let curve = CeilingCurve::calibrate(0.50, 25.0, 0.30).unwrap();
        let p = curve.probability(25.0).unwrap();
        assert!((p - 0.30).abs() < 1e-14);
        let s = curve.spend_for_probability(0.30).unwrap();
        assert!((s - 25.0).abs() < 1e-13);
        assert_eq!(curve.probability(0.0).unwrap(), 0.0);
        assert_eq!(curve.spend_for_probability(0.0).unwrap(), 0.0);

        let with_floor = CeilingCurve::calibrate_with_floor(0.10, 0.90, 20.0, 0.50).unwrap();
        assert!((with_floor.probability(0.0).unwrap() - 0.10).abs() < 1e-15);
        assert!((with_floor.probability(20.0).unwrap() - 0.50).abs() < 1e-14);
        assert!((with_floor.spend_for_probability(0.50).unwrap() - 20.0).abs() < 1e-13);
    }

    #[test]
    fn refusals_cover_domain_and_divergence() {
        assert_eq!(
            CeilingCurve::new(0.0, 0.1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            CeilingCurve::new(1.1, 0.1).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            CeilingCurve::new(0.5, 0.0).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            CeilingCurve::calibrate(0.5, 10.0, 0.5).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );

        let ret = CeilingCurve::new(0.95, 0.05).unwrap();
        assert_eq!(
            optimal_retention_spend(
                &ret,
                100.0,
                -0.10,
                Horizon::Infinite,
                RetentionCostTiming::IncurredBeforeRenewal,
            )
            .unwrap_err()
            .kind(),
            ErrorKind::NotConvergent
        );
        assert_eq!(
            optimal_retention_spend(
                &ret,
                100.0,
                0.10,
                Horizon::Finite(0),
                RetentionCostTiming::IncurredBeforeRenewal,
            )
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            return_on_marketing(100.0, 150.0, 0.0).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn finite_horizon_converges_to_infinite_horizon() {
        let ret = CeilingCurve::new(0.85, 0.04).unwrap();
        let inf = optimal_retention_spend(
            &ret,
            100.0,
            0.10,
            Horizon::Infinite,
            RetentionCostTiming::IncurredBeforeRenewal,
        )
        .unwrap();
        let long = optimal_retention_spend(
            &ret,
            100.0,
            0.10,
            Horizon::Finite(200),
            RetentionCostTiming::IncurredBeforeRenewal,
        )
        .unwrap();
        assert!((inf.spend - long.spend).abs() < 1e-10);
        assert!((inf.future_clv - long.future_clv).abs() < 1e-10);
    }

    #[test]
    fn optimal_acquisition_boundary_and_interior_foc() {
        let acq = CeilingCurve::new(0.40, 0.05).unwrap();
        // Slope at 0 is 0.02; for V = 40 -> 0.8 <= 1 -> A* = 0.
        let zero = optimal_acquisition_spend(&acq, 40.0).unwrap();
        assert!(zero.at_zero_boundary);
        assert_eq!(zero.spend, 0.0);

        // For V = 250 -> 5.0 > 1 -> A* = ln(5) / 0.05; MAC == V.
        let interior = optimal_acquisition_spend(&acq, 250.0).unwrap();
        assert!(!interior.at_zero_boundary);
        assert!((interior.spend - 5.0_f64.ln() / 0.05).abs() < 1e-14);
        assert!((interior.marginal_acquisition_cost.unwrap() - 250.0).abs() < 1e-12);
    }
}
