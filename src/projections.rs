//! Customer-based accounting projections, capital budgeting, cash-flow valuation, and cohort
//! unit economics.
//!
//! This module implements:
//!
//! - **Capital budgeting and financial kernels:**
//!   - [`npv`] — Net present value via Neumaier compensated summation with `ln_1p` discounting and
//!     log-domain overflow/underflow handling.
//!   - [`irr`] and [`irr_in_bracket`] — Internal rate of return with Descartes' rule of signs
//!     checking (refusing zero or multiple sign changes in [`irr`]) and safeguarded
//!     Newton-Raphson / bisection root finding in log-accumulation coordinates `x = ln(1 + d)`.
//!   - [`payback_period`] — Fractional undiscounted and discounted payback period via linear
//!     interpolation within the first crossover period.
//!   - [`profitability_index`] — Present value of post-initial cash flows divided by the initial
//!     outlay (`PI = 1 + NPV / (-CF_0)`).
//! - **Multi-cohort accounting projections and corporate valuation ([`project_cohorts`]):**
//!   - Projects an existing customer base and scheduled future acquisition cohorts ([`CohortPlan`])
//!     over calendar periods `0..=horizon` under constant retention, shifted beta-geometric
//!     retention ([`crate::sbg::survival`]), or an arbitrary caller-supplied survival curve
//!     ([`SurvivalModel`]).
//!   - Produces a period-by-period customer roll-forward and cash-flow ledger
//!     ([`PeriodProjection`]) plus multi-cohort customer equity, operating NPV, optional Gordon
//!     growth terminal value, and enterprise value ([`ProjectionResult`]).
//! - **Per-customer cohort unit economics ([`unit_economics`]):**
//!   - Computes gross LTV, net LTV, LTV/CAC ratio, undiscounted and discounted CAC payback
//!     periods, first-year gross margin, and cohort IRR ([`UnitEconomics`]).
//!
//! All values are dimensionless floating-point scalars. Currency units, conversion, rounding
//! rules, tax carryforwards, and application-specific business rules belong in callers outside
//! this crate.
//!
//! # Sources and conventions
//!
//! - I. Fisher (1930, not opened), *The Theory of Interest*, Macmillan, New York, cited as background
//!   for present value discounting.
//! - M. J. Gordon and E. Shapiro (1956, not opened), "Capital Equipment Analysis: The Required Rate of
//!   Profit", *Management Science* 3(1), 102-110. <https://doi.org/10.1287/mnsc.3.1.102>.
//! - R. A. Brealey, S. C. Myers, and F. Allen (2020, not opened), *Principles of Corporate Finance*, 13th ed.,
//!   McGraw-Hill.
//! - S. Gupta, D. R. Lehmann, and J. A. Stuart (2004; read in the authors' version of February 2003), "Valuing Customers", *Journal of Marketing
//!   Research* 41(1), 7-18. <https://doi.org/10.1509/jmkr.41.1.7.25084>.
//! - D. M. McCarthy, P. S. Fader, and B. G. S. Hardie (2017), "Valuing Subscription-Based
//!   Businesses Using Publicly Disclosed Customer Data", *Journal of Marketing* 81(1), 17-35.
//!   <https://doi.org/10.1509/jm.15.0519>. Customer-based corporate valuation linking cohort
//!   acquisition, survival, revenue, costs, fixed overhead, taxes, and enterprise valuation.
//! - P. S. Fader and B. G. S. Hardie (2007), "How to Project Customer Retention", *Journal of
//!   Interactive Marketing* 21(1), 76-90. <https://doi.org/10.1002/dir.20074>. Shifted
//!   beta-geometric survival curve evaluated via [`crate::sbg::survival`]. When the
//!   probability becomes too small for that function, the projection continues
//!   by accumulating log retention and scaling before rounding each amount.
//!
//! # Timing and accounting conventions
//!
//! Each [`CohortPlan`] acquired in period `a = acquisition_period` incurs its acquisition spend
//! `initial_customers * cac_per_customer` at `t = a` (`age = 0`). At `age = t - a >= 0`, the
//! active fraction is `S(age)` with `S(0) = 1.0`, matching [`crate::sbg::survival`] and the
//! beginning-of-period timing of [`crate::markov::Timing::BeginningOfPeriod`] and
//! [`crate::clv::window_multiple`] with `first = 0`. Active customers at `age` generate per-customer revenue
//! `revenue_per_active * (1 + revenue_growth_rate)^age`, variable cost at `variable_cost_rate`,
//! and retention spend `retention_cost_per_active`. Fixed overhead is deducted each period in
//! `0..=horizon`, and flat corporate tax `tax_rate` applies to positive `operating_cash_flow`
//! (`max(operating_cash_flow, 0) * tax_rate`, with no loss carryforward).
//!
//! # Numerical formulation
//!
//! - **Discounting and compensated summation:** Discount factors `(1 + d)^{-t}` are computed as
//!   `exp(-t * ln_1p(d))` (exact `1.0` at `t = 0` or `d = 0`, and `1 / (1 + d)` at `t = 1` for
//!   `|d| >= 1e-4`), reducing cancellation for small rates. When `df`
//!   is non-normal (subnormal, zero, or infinite) or `cf * df` overflows or underflows below
//!   normal for a normal `cf`, the term is evaluated in the log domain
//!   `sign(cf) * exp(ln(|cf|) - t * ln_1p(d))`. Series totals use Neumaier compensated summation.
//! - **IRR root finding in log-accumulation space:** Substituting `x = ln(1 + d)` (`d = exp_m1(x)`)
//!   maps `d in (-1, +inf)` bijectively onto `x in (-inf, +inf)` with no cancellation near `d = 0`.
//!   Nonzero cash flows are stored in log-magnitude form `(j, sign_j, ln(|c_j|))` and evaluated
//!   using `shift(x) = max_j (ln(|c_j|) - j * x)` so that `sum_j sign_j * exp((ln(|c_j|) - j * x) - shift(x))`
//!   uses nonpositive exponents. Small terms can underflow. Near zero the solver can
//!   instead use `sum_j c_j + sum_{j>0} c_j * exp_m1(-j * x)`.
//!   The safeguarded Newton and bisection search accepts a computed zero, a bracket
//!   width at most `2 * f64::EPSILON * (1 + |x|)` or a midpoint equal to an endpoint.
//!   It returns `SearchFailed` after 256 unsuccessful iterations. These tests do
//!   not bound the error in the rate or the residual of [`npv`].
//!
//! ```
//! use marketing::projections::{
//!     CohortPlan, ProjectionConfig, SurvivalModel, irr, npv, payback_period,
//!     profitability_index, project_cohorts, unit_economics,
//! };
//!
//! let cf = [-100.0, 40.0, 40.0, 40.0, 40.0];
//! let v = npv(&cf, 0.10)?;
//! assert!((v - 26.794617853971723).abs() < 1e-11);
//!
//! let r = irr(&cf)?;
//! assert!(npv(&cf, r)?.abs() < 1e-12);
//! assert_eq!(payback_period(&cf, None)?, Some(2.5));
//! assert!((profitability_index(&cf, 0.10)? - (1.0 + v / 100.0)).abs() < 1e-12);
//!
//! let cohort = CohortPlan {
//!     acquisition_period: 0,
//!     initial_customers: 1_000.0,
//!     cac_per_customer: 120.0,
//!     revenue_per_active: 100.0,
//!     variable_cost_rate: 0.25,
//!     retention_cost_per_active: 10.0,
//!     revenue_growth_rate: 0.0,
//!     survival: SurvivalModel::ConstantRetention(0.80),
//! };
//! let cfg = ProjectionConfig::new(5, 0.10);
//! let proj = project_cohorts(std::slice::from_ref(&cohort), &cfg)?;
//! let ue = unit_economics(&cohort, 5, 0.10, 1)?;
//! assert!((proj.customer_equity_npv - 1_000.0 * ue.net_ltv).abs() < 1e-9);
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

use crate::close_fit::{Own, compounded};
use crate::experiment::typed::whole_steps;
use crate::{Error, ErrorKind};

/// Largest admitted cash-flow series length in [`npv`], [`irr`], [`irr_in_bracket`],
/// [`payback_period`], and [`profitability_index`].
pub const MAX_CASH_FLOWS: usize = 1_000_000;
/// Largest admitted projection horizon (`horizon`, producing `horizon + 1` periods) in
/// [`project_cohorts`] and [`unit_economics`].
pub const MAX_HORIZON: usize = 100_000;
/// Largest admitted number of cohorts in [`project_cohorts`].
pub const MAX_COHORTS: usize = 100_000;
/// Largest admitted total cohort-period evaluations across all cohorts in [`project_cohorts`].
pub const MAX_COHORT_PERIOD_EVALS: usize = 10_000_000;

/// Maximum log-accumulation `x = ln(1 + d)` for IRR bracketing (`exp(710) > f64::MAX`).
const MAX_IRR_X: f64 = 710.0;
/// Minimum log-accumulation `x = ln(1 + d)` for IRR bracketing (`exp_m1(-40) == -1.0` in `f64`).
const MIN_IRR_X: f64 = -40.0;
/// Maximum iterations for safeguarded Newton-Raphson + bisection root finding.
const MAX_IRR_ITERS: usize = 256;

const EMPTY_CASH_FLOWS: Error =
    Error::invalid("projections: cash_flows must contain at least one period");
const TOO_MANY_CASH_FLOWS: Error =
    Error::work_limit("projections: cash_flows length exceeds MAX_CASH_FLOWS");
const NONFINITE_CASH_FLOW: Error = Error::invalid("projections: all cash flows must be finite");
const INVALID_DISCOUNT_RATE: Error =
    Error::invalid("projections: discount_rate must be finite and greater than -1.0");
const VALUE_OVERFLOW: Error =
    Error::out_of_range("projections: computed value exceeds the finite numerical range");
const IRR_NO_SIGN_CHANGE: Error = Error::not_identified(
    "projections: IRR is not identified because cash flows have zero sign changes",
);
const IRR_MULTIPLE_SIGN_CHANGES: Error = Error::not_identified(
    "projections: cash flows have multiple sign changes, so more than one IRR is possible; use irr_in_bracket",
);
const IRR_INVALID_BRACKET: Error =
    Error::invalid("projections: IRR bracket bounds must be finite with -1.0 < lo < hi");
const IRR_NOT_BRACKETED: Error =
    Error::not_identified("projections: NPV does not change sign across the supplied IRR bracket");
const IRR_SEARCH_FAILED: Error =
    Error::search_failed("projections: IRR solver failed to converge within the iteration limit");
const PI_NONNEGATIVE_INITIAL: Error = Error::invalid(
    "projections: profitability index requires a strictly negative initial cash flow (CF_0 < 0)",
);
const EMPTY_COHORTS: Error =
    Error::invalid("projections: project_cohorts requires at least one cohort");
const TOO_MANY_COHORTS: Error = Error::work_limit("projections: cohort count exceeds MAX_COHORTS");
const HORIZON_LIMIT: Error = Error::work_limit("projections: horizon exceeds MAX_HORIZON");
const WORK_LIMIT_EVALS: Error = Error::work_limit(
    "projections: total cohort-period evaluations exceed MAX_COHORT_PERIOD_EVALS",
);
const ALLOCATION_FAILED: Error =
    Error::work_limit("projections: could not reserve memory for projection output");
const INVALID_INITIAL_CUSTOMERS: Error =
    Error::invalid("projections: initial_customers must be finite and nonnegative");
const INVALID_CAC: Error =
    Error::invalid("projections: cac_per_customer must be finite and nonnegative");
const INVALID_REVENUE: Error =
    Error::invalid("projections: revenue_per_active must be finite and nonnegative");
const INVALID_VARIABLE_COST_RATE: Error =
    Error::invalid("projections: variable_cost_rate must be finite and in [0, 1]");
const INVALID_RETENTION_COST: Error =
    Error::invalid("projections: retention_cost_per_active must be finite and nonnegative");
const INVALID_REVENUE_GROWTH: Error =
    Error::invalid("projections: revenue_growth_rate must be finite and greater than -1.0");
const INVALID_CONSTANT_RETENTION: Error =
    Error::invalid("projections: constant retention probability must be finite and in [0, 1]");
const EMPTY_EXPLICIT_CURVE: Error =
    Error::invalid("projections: explicit survival curve must not be empty");
const INVALID_EXPLICIT_CURVE_VALUE: Error =
    Error::invalid("projections: explicit survival curve values must be finite and in [0, 1]");
const INVALID_EXPLICIT_CURVE_START: Error =
    Error::invalid("projections: explicit survival curve must start at S(0) = 1.0");
const NONMONOTONE_EXPLICIT_CURVE: Error = Error::invalid(
    "projections: explicit survival curve must be non-increasing (S(t) <= S(t - 1))",
);
const SHORT_EXPLICIT_CURVE: Error = Error::invalid(
    "projections: explicit survival curve does not cover the requested projection horizon",
);
const INVALID_FIXED_OVERHEAD: Error =
    Error::invalid("projections: fixed_overhead_per_period must be finite and nonnegative");
const INVALID_TAX_RATE: Error =
    Error::invalid("projections: tax_rate must be finite and in [0, 1]");
const INVALID_TERMINAL_GROWTH: Error =
    Error::invalid("projections: terminal_growth_rate must be finite and greater than -1.0");
const TERMINAL_VALUE_DIVERGES: Error = Error::not_convergent(
    "projections: a Gordon growth terminal value needs discount_rate > terminal_growth_rate",
);
const INVALID_PERIODS_PER_YEAR: Error =
    Error::invalid("projections: periods_per_year must be at least 1");

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Survival model governing the active fraction `S(age)` of a cohort at `age = 0, 1, 2, ...`
/// periods after acquisition, with `S(0) = 1.0`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SurvivalModel {
    /// Constant per-period retention probability `r in [0, 1]`, giving `S(age) = r^age`
    /// with `S(0) = 1.0` (including when `r = 0.0`).
    ConstantRetention(f64),
    /// Shifted beta-geometric (sBG) heterogeneous retention model (Fader and Hardie, 2007),
    /// evaluated directly via [`crate::sbg::survival`] for positive shape parameters `alpha` and
    /// `beta`.
    ShiftedBetaGeometric {
        /// First beta shape parameter (`alpha > 0`).
        alpha: f64,
        /// Second beta shape parameter (`beta > 0`).
        beta: f64,
    },
    /// Caller-supplied discrete survival curve `[S(0), S(1), ..., S(K)]` satisfying
    /// `1.0 = S(0) >= S(1) >= ... >= S(K) >= 0.0`.
    ///
    /// Suitable for empirical Kaplan-Meier curves, Markov active-state survival curves, or
    /// custom retention schedules. Must cover every age evaluated over the requested horizon.
    ExplicitCurve(Vec<f64>),
}

/// Specification for a cohort of customers acquired now or later.
///
/// Its curve starts at age 0, with the losses of new customers. For customers who have already been there for `t`
/// periods, set `acquisition_period` and `cac_per_customer` to 0 and give the curve from now on: `S(t + k) / S(t)`
/// as a [`SurvivalModel::ExplicitCurve`], or `beta + t` for `beta` in the shifted beta-geometric model. The counts of
/// new customers in period 0 then include them.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CohortPlan {
    /// Calendar period in which this cohort is acquired (`0` for the current one).
    pub acquisition_period: usize,
    /// Number of customers acquired in `acquisition_period` (nonnegative).
    pub initial_customers: f64,
    /// Acquisition cost per acquired customer, incurred at `acquisition_period` (nonnegative).
    pub cac_per_customer: f64,
    /// Base revenue per active customer per period at `age = 0` (nonnegative).
    pub revenue_per_active: f64,
    /// Variable cost as a fraction of gross revenue in `[0, 1]` (gross margin rate is
    /// `1.0 - variable_cost_rate`).
    pub variable_cost_rate: f64,
    /// Retention or servicing spend per active customer per period (nonnegative).
    pub retention_cost_per_active: f64,
    /// Per-age compounding ARPU growth or expansion rate (`> -1.0`; `0.0` for flat ARPU).
    ///
    /// At cohort age `k`, revenue per active customer is
    /// `revenue_per_active * (1.0 + revenue_growth_rate)^k`.
    pub revenue_growth_rate: f64,
    /// Retention / survival curve `S(age)` for this cohort.
    pub survival: SurvivalModel,
}

impl CohortPlan {
    /// Gross margin rate `1.0 - self.variable_cost_rate`.
    pub fn gross_margin_rate(&self) -> f64 {
        1.0 - self.variable_cost_rate
    }
}

/// Configuration for multi-cohort accounting projections and corporate valuation in
/// [`project_cohorts`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProjectionConfig {
    /// Final calendar period projected (`0..=horizon`, producing `horizon + 1` rows).
    pub horizon: usize,
    /// Per-period discount rate / WACC (`> -1.0`).
    pub discount_rate: f64,
    /// Fixed operating overhead incurred each period across `0..=horizon` (nonnegative;
    /// defaults to `0.0`).
    pub fixed_overhead_per_period: f64,
    /// Flat tax rate in `[0, 1]` applied to positive `operating_cash_flow` (`0.0` by default).
    pub tax_rate: f64,
    /// Optional Gordon growth rate `g` (`-1.0 < g < discount_rate`) applied to final-period
    /// `free_cash_flow` to compute `terminal_value_pv` (background reference: Gordon and Shapiro,
    /// 1956, not opened).
    ///
    /// Evaluates the algebraic formula `FCF_H * (1 + g) / (wacc - g)` regardless of the sign of
    /// `FCF_H` (a negative `FCF_H` produces a negative terminal value).
    pub terminal_growth_rate: Option<f64>,
}

impl ProjectionConfig {
    /// Creates a [`ProjectionConfig`] with zero fixed overhead, zero tax, and no terminal value.
    pub fn new(horizon: usize, discount_rate: f64) -> Self {
        Self {
            horizon,
            discount_rate,
            fixed_overhead_per_period: 0.0,
            tax_rate: 0.0,
            terminal_growth_rate: None,
        }
    }
}

/// Period-by-period customer roll-forward, P&L, and cash-flow accounting ledger entry.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeriodProjection {
    /// Calendar period index (`0..=horizon`).
    pub period: usize,
    /// Active customers carried in from the end of `period - 1` (`0.0` at `period = 0`).
    pub starting_active_customers: f64,
    /// New customers acquired in this period.
    pub new_customers_acquired: f64,
    /// Active customers at the end of this period (`starting + new - churned`).
    pub ending_active_customers: f64,
    /// Customers who churned during this period from previously acquired cohorts.
    pub churned_customers: f64,
    /// Total gross revenue across active cohorts in this period.
    pub gross_revenue: f64,
    /// Total variable cost across active cohorts in this period.
    pub variable_cost: f64,
    /// Gross profit (`gross_revenue - variable_cost`).
    pub gross_profit: f64,
    /// Total retention / servicing spend across active cohorts in this period.
    pub retention_spend: f64,
    /// Total customer acquisition spend for cohorts acquired in this period.
    pub acquisition_spend: f64,
    /// Fixed operating overhead incurred in this period.
    pub fixed_overhead: f64,
    /// Operating cash flow (`gross_profit - retention_spend - acquisition_spend - fixed_overhead`).
    pub operating_cash_flow: f64,
    /// Tax expense on positive operating cash flow (`max(operating_cash_flow, 0) * tax_rate`).
    pub tax_expense: f64,
    /// Free cash flow after tax (`operating_cash_flow - tax_expense`). Investment and working capital are not in
    /// it: take them off yourself.
    pub free_cash_flow: f64,
    /// Present value of this period's `free_cash_flow` discounted to `t = 0`.
    pub discounted_cash_flow: f64,
    /// Cumulative undiscounted `free_cash_flow` through this period.
    pub cumulative_cash_flow: f64,
    /// Cumulative discounted `free_cash_flow` through this period.
    pub cumulative_discounted_cash_flow: f64,
}

/// Multi-cohort accounting projection ledger and valuation bridge produced by [`project_cohorts`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProjectionResult {
    /// Period-by-period accounting ledger covering `0..=horizon`.
    pub periods: Vec<PeriodProjection>,
    /// Total undiscounted `gross_revenue` across `0..=horizon`.
    pub total_revenue: f64,
    /// Total undiscounted `gross_profit` across `0..=horizon`.
    pub total_gross_profit: f64,
    /// Total undiscounted `acquisition_spend` across `0..=horizon`.
    pub total_acquisition_spend: f64,
    /// Total undiscounted `free_cash_flow` across `0..=horizon`.
    pub total_free_cash_flow: f64,
    /// Customer equity NPV: sum of discounted cohort net cash flows
    /// `(gross_profit - retention_spend - acquisition_spend) / (1 + d)^t` before fixed overhead
    /// and taxes (Gupta, Lehmann & Stuart, 2004, equations (6) and (7)).
    pub customer_equity_npv: f64,
    /// Operating NPV: sum of `discounted_cash_flow` (after fixed overhead and taxes) over
    /// `0..=horizon`.
    pub operating_npv: f64,
    /// Present value at `t = 0` of the optional Gordon growth terminal value, computed in this crate
    /// as `FCF_H * (1 + g) / ((wacc - g) * (1 + wacc)^H)` (background reference: Gordon and Shapiro,
    /// 1956, not opened), or `0.0` when
    /// `terminal_growth_rate` is `None`.
    ///
    /// Evaluates the algebraic formula regardless of the sign of `FCF_H`.
    pub terminal_value_pv: f64,
    /// Enterprise value (`operating_npv + terminal_value_pv`), without the investment and the changes in working
    /// capital that [`PeriodProjection::free_cash_flow`] leaves out.
    pub enterprise_value: f64,
}

/// Per-customer unit-economics summary for a single cohort over `0..=horizon`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UnitEconomics {
    /// Discounted lifetime net contribution per acquired customer before acquisition cost:
    /// `sum_{age=0}^{horizon} (revenue(age) * (1 - variable_cost_rate) - retention_cost) * S(age) / (1 + d)^age`.
    pub gross_ltv: f64,
    /// Net lifetime value per acquired customer (`gross_ltv - cac_per_customer`).
    pub net_ltv: f64,
    /// Ratio `gross_ltv / cac_per_customer`, or `None` when `cac_per_customer == 0.0`.
    pub ltv_cac_ratio: Option<f64>,
    /// Undiscounted fractional CAC payback period on the per-customer cohort cash-flow stream,
    /// or `None` if the cumulative undiscounted cash flow falls below `0.0` and does not recover
    /// within `0..=horizon`.
    pub cac_payback_periods_undiscounted: Option<f64>,
    /// Discounted fractional CAC payback period at `discount_rate`, or `None` if the cumulative
    /// discounted cash flow falls below `0.0` and does not recover within `0..=horizon`.
    pub cac_payback_periods_discounted: Option<f64>,
    /// Undiscounted gross profit (`revenue * (1 - variable_cost_rate)`) per acquired customer
    /// earned over the first year (`age = 0..periods_per_year.min(horizon + 1)`).
    pub first_year_gross_margin: f64,
    /// Internal rate of return of the per-customer cohort cash-flow stream, or `None` when no
    /// finite representable unique conventional IRR exists (for example, no sign change because
    /// period 0 already pays, multiple sign changes, or a root outside the representable `(-1,
    /// f64::MAX]` range).
    pub cohort_irr: Option<f64>,
}

// ---------------------------------------------------------------------------
// Capital budgeting & financial kernels
// ---------------------------------------------------------------------------

/// Computes the net present value of a period-by-period cash-flow series:
/// `NPV(d) = sum_{t=0}^{T} cash_flows[t] / (1 + d)^t`.
///
/// Uses `ln_1p(d)` discounting with log-domain overflow/underflow fallback and Neumaier
/// compensated summation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`] if `cash_flows` is empty, contains a non-finite entry, or
///   `discount_rate` is non-finite or `<= -1.0`.
/// - [`ErrorKind::WorkLimit`] if `cash_flows.len() > MAX_CASH_FLOWS`.
/// - [`ErrorKind::OutOfRange`] if any discounted term or the total overflows finite `f64`.
///
/// ```
/// // At 8.7% the two receipts are worth 73 and 56 today, covering the outlay.
/// let v = marketing::projections::npv(&[-129.0, 79.351, 66.167_864], 0.087)?;
/// assert!(v.abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn npv(cash_flows: &[f64], discount_rate: f64) -> Result<f64, Error> {
    validate_cash_flows(cash_flows)?;
    validate_discount_rate(discount_rate)?;

    let mut acc = NeumaierSum::default();
    for (t, &cf) in cash_flows.iter().enumerate() {
        let term = discounted_term(cf, t, discount_rate)?;
        acc.add(term);
    }
    let total = acc.total();
    if !total.is_finite() {
        return Err(VALUE_OVERFLOW);
    }
    Ok(total)
}

/// Estimates the unique internal rate of return `d* in (-1, +inf)` solving `npv(cash_flows, d*) = 0`
/// for conventional cash flows with exactly one sign change among non-zero entries.
///
/// By Descartes' rule of signs on the polynomial `sum_t CF_t * (1 + d)^{-t}`, a single sign
/// change guarantees a unique root in `(-1, +inf)`. Cash-flow streams with zero sign changes
/// (no root or identically zero) or two or more sign changes (non-conventional streams with
/// potentially multiple IRRs) are refused with [`ErrorKind::NotIdentified`]; use
/// [`irr_in_bracket`] to locate a root in a chosen interval for non-conventional cash flows.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`] if `cash_flows` is empty or contains non-finite values.
/// - [`ErrorKind::WorkLimit`] if `cash_flows.len() > MAX_CASH_FLOWS`.
/// - [`ErrorKind::NotIdentified`] if non-zero cash flows have `0` or `>= 2` sign changes.
/// - [`ErrorKind::OutOfRange`] if the unique root lies outside the representable `(-1, f64::MAX]`
///   domain (overflows `f64` or rounds to `-1.0`).
/// - [`ErrorKind::SearchFailed`] if the safeguarded root solver fails to converge.
///
/// ```
/// // Recover the rate used to compound 73 for one period and 56 for two.
/// let r = marketing::projections::irr(&[-129.0, 79.351, 66.167_864])?;
/// assert!((r - 0.087).abs() < 1e-13);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn irr(cash_flows: &[f64]) -> Result<f64, Error> {
    validate_cash_flows(cash_flows)?;
    let Some((first_nz, last_nz, sign_changes)) = inspect_sign_changes(cash_flows) else {
        return Err(IRR_NO_SIGN_CHANGE);
    };
    if sign_changes == 0 {
        return Err(IRR_NO_SIGN_CHANGE);
    }
    if sign_changes > 1 {
        return Err(IRR_MULTIPLE_SIGN_CHANGES);
    }

    let model = IrrModel::from_trimmed(&cash_flows[first_nz..=last_nz])?;
    let f0 = model.eval(0.0);
    if f0 == 0.0 {
        return Ok(0.0);
    }

    let first_pos = model.terms[0].sign > 0.0;
    let f0_pos = f0 > 0.0;

    // As x -> +inf, the j = 0 term dominates -> sign(terms[0]).
    // As x -> -inf, the largest-j term dominates -> sign(terms[last]) (opposite to terms[0]).
    let x_root = if f0_pos != first_pos {
        // Unique root lies in (0, +inf).
        let mut x_lo = 0.0;
        let mut f_lo = f0;
        let mut x_hi = 0.25;
        loop {
            let f_hi = model.eval(x_hi);
            if f_hi == 0.0 {
                break x_hi;
            }
            if (f_hi > 0.0) != (f_lo > 0.0) {
                break solve_x_bracket(&model, x_lo, x_hi)?;
            }
            if x_hi >= MAX_IRR_X {
                return Err(VALUE_OVERFLOW);
            }
            x_lo = x_hi;
            f_lo = f_hi;
            x_hi = (x_hi * 2.0).min(MAX_IRR_X);
        }
    } else {
        // Unique root lies in (-inf, 0).
        let mut x_hi = 0.0;
        let mut f_hi = f0;
        let mut x_lo = -0.25;
        loop {
            let f_lo = model.eval(x_lo);
            if f_lo == 0.0 {
                break x_lo;
            }
            if (f_lo > 0.0) != (f_hi > 0.0) {
                break solve_x_bracket(&model, x_lo, x_hi)?;
            }
            if x_lo <= MIN_IRR_X {
                return Err(VALUE_OVERFLOW);
            }
            x_hi = x_lo;
            f_hi = f_lo;
            x_lo = (x_lo * 2.0).max(MIN_IRR_X);
        }
    };

    let d = x_root.exp_m1();
    if !d.is_finite() || d <= -1.0 {
        return Err(VALUE_OVERFLOW);
    }
    Ok(normalize_zero(d))
}

/// Finds an internal rate of return `d* in [lo, hi]` solving `npv(cash_flows, d*) = 0` inside a
/// caller-chosen bracket `-1.0 < lo < hi`.
///
/// Admits non-conventional cash flows with multiple sign changes when the solver detects a sign change
/// or a zero endpoint. Its scaled residual can round differently from [`npv`].
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`] if `cash_flows` is empty or non-finite, or `lo`/`hi` are
///   non-finite or fail `-1.0 < lo < hi`.
/// - [`ErrorKind::WorkLimit`] if `cash_flows.len() > MAX_CASH_FLOWS`.
/// - [`ErrorKind::NotIdentified`] if all cash flows are zero, only one cash flow is non-zero, or
///   the solver residual has the same nonzero sign at `lo` and `hi`, and neither is a root on paper. An end is
///   one when rounding explains its whole net present value, and `lo` comes first.
/// - [`ErrorKind::OutOfRange`] if the converted rate lies outside finite `(-1, f64::MAX]`.
/// - [`ErrorKind::SearchFailed`] if the safeguarded root solver fails to converge.
///
/// ```
/// // With x = 1 + rate, the NPV times x² is -384(x - 35/32)(x - 43/32).
/// // Both rates are valid, so use separate brackets to select each one.
/// let cf = [-384.0, 936.0, -564.375];
/// assert!(marketing::projections::irr(&cf).is_err());
/// let r1 = marketing::projections::irr_in_bracket(&cf, 0.017, 0.219)?;
/// let r2 = marketing::projections::irr_in_bracket(&cf, 0.219, 0.413)?;
/// assert!((r1 - 0.09375).abs() < 1e-13);
/// assert!((r2 - 0.34375).abs() < 1e-13);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn irr_in_bracket(cash_flows: &[f64], lo: f64, hi: f64) -> Result<f64, Error> {
    validate_cash_flows(cash_flows)?;
    if !lo.is_finite() || !hi.is_finite() || lo <= -1.0 || lo >= hi {
        return Err(IRR_INVALID_BRACKET);
    }

    let Some((first_nz, last_nz, _)) = inspect_sign_changes(cash_flows) else {
        return Err(IRR_NO_SIGN_CHANGE);
    };
    if first_nz == last_nz {
        return Err(IRR_NOT_BRACKETED);
    }

    let trimmed = &cash_flows[first_nz..=last_nz];
    // Check exact endpoint roots directly via backward Horner division and npv so binary64
    // roots sitting on a bracket endpoint are recognized without log/exp rounding drift.
    let ep_lo = horner_div_trimmed(trimmed, lo).or_else(|| npv(trimmed, lo).ok());
    if ep_lo == Some(0.0) {
        return Ok(normalize_zero(lo));
    }
    let ep_hi = horner_div_trimmed(trimmed, hi).or_else(|| npv(trimmed, hi).ok());
    if ep_hi == Some(0.0) {
        return Ok(normalize_zero(hi));
    }

    let model = IrrModel::from_trimmed(trimmed)?;
    let x_lo = lo.ln_1p();
    let x_hi = hi.ln_1p();
    if !x_lo.is_finite() || !x_hi.is_finite() || x_lo >= x_hi {
        return Err(IRR_INVALID_BRACKET);
    }

    let f_lo = model.eval(x_lo);
    if f_lo == 0.0 {
        return Ok(normalize_zero(lo));
    }
    let f_hi = model.eval(x_hi);
    if f_hi == 0.0 {
        return Ok(normalize_zero(hi));
    }
    if (f_lo > 0.0) == (f_hi > 0.0) {
        // If direct endpoint evaluation saw opposite signs while the log-shifted evaluator
        // flipped sign by rounding at an endpoint root, return the near-zero endpoint.
        if let (Some(v_lo), Some(v_hi)) = (ep_lo, ep_hi)
            && (v_lo > 0.0) != (v_hi > 0.0)
        {
            return Ok(normalize_zero(if f_lo.abs() <= f_hi.abs() {
                lo
            } else {
                hi
            }));
        }
        // An end is the root when rounding explains its whole net present value.
        return [lo, hi]
            .into_iter()
            .find(|&end| is_root_on_paper(trimmed, end))
            .map(normalize_zero)
            .ok_or(IRR_NOT_BRACKETED);
    }

    let x_root = if x_lo < 0.0 && 0.0 < x_hi {
        let f0 = model.eval(0.0);
        if f0 == 0.0 {
            0.0
        } else if (f_lo > 0.0) != (f0 > 0.0) {
            solve_x_bracket(&model, x_lo, 0.0)?
        } else {
            solve_x_bracket(&model, 0.0, x_hi)?
        }
    } else {
        solve_x_bracket(&model, x_lo, x_hi)?
    };

    let d = x_root.exp_m1();
    if !d.is_finite() || d <= -1.0 {
        return Err(VALUE_OVERFLOW);
    }
    Ok(normalize_zero(d.clamp(lo, hi)))
}

/// Computes the fractional payback period (undiscounted when `discount_rate` is `None`,
/// discounted when `Some(d)` with `d > -1.0`).
///
/// Uses linear interpolation within the first recovery period `t` where cumulative cash flow
/// moves from `prev < 0` to `curr >= 0`: `(t - 1) + (-prev) / dcf_t`. Returns `Ok(Some(0.0))`
/// when cumulative discounted cash flow remains nonnegative across every period, and `Ok(None)`
/// if it becomes negative and never recovers by the final period.
///
/// Typed cash flows add up as on paper: -0.40, 0.10 and 0.30 pay back. Calculated ones are taken [as
/// stored](crate#numbers-as-stored). Round them to cents first.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`] if `cash_flows` is empty, contains non-finite values, or
///   `discount_rate` is `Some(d)` with `d` non-finite or `<= -1.0`.
/// - [`ErrorKind::WorkLimit`] if `cash_flows.len() > MAX_CASH_FLOWS`.
/// - [`ErrorKind::OutOfRange`] if a discounted term or cumulative sum up to the payback overflows
///   finite `f64`.
///
/// ```
/// let cf = [-100.0, 40.0, 40.0, 40.0];
/// assert_eq!(marketing::projections::payback_period(&cf, None)?, Some(2.5));
/// assert_eq!(marketing::projections::payback_period(&[-100.0, 30.0, 30.0], None)?, None);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn payback_period(
    cash_flows: &[f64],
    discount_rate: Option<f64>,
) -> Result<Option<f64>, Error> {
    validate_cash_flows(cash_flows)?;
    if let Some(d) = discount_rate {
        validate_discount_rate(d)?;
    }
    let discount_rate = discount_rate.filter(|&d| d != 0.0);
    // Typed amounts that are not discounted add up exactly.
    let steps = match discount_rate {
        None => whole_steps([cash_flows]).map(|steps| steps.lists.concat()),
        Some(_) => None,
    };
    let own = |t: usize| Own::of(cash_flows[t]);
    payback(cash_flows, own, steps, discount_rate)
}

/// The payback period of cash flows. `own` is each cash flow with its rounding. `steps` holds typed ones in whole
/// steps, which then decide when the balance is below zero and how much of the last period is needed.
fn payback(
    cash_flows: &[f64],
    own: impl Fn(usize) -> Own,
    steps: Option<Vec<f64>>,
    discount_rate: Option<f64>,
) -> Result<Option<f64>, Error> {
    let mut cum = NeumaierSum::default();
    let mut balance = Own::default();
    let mut exact_balance = 0_i128;
    let mut had_negative = false;

    for (t, &cf) in cash_flows.iter().enumerate() {
        let prev = cum.total();
        let term = match discount_rate {
            None => cf,
            Some(d) => discounted_term(cf, t, d)?,
        };
        cum.add(term);
        let next = cum.total();
        if !next.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        balance = balance
            + match discount_rate {
                None => own(t),
                Some(d) => own(t).scaled_to(term, compounded(d, t)),
            };
        let (is_below_zero, still_due, received) = match &steps {
            Some(steps) => {
                let due = -exact_balance as f64;
                exact_balance += steps[t] as i128;
                (exact_balance < 0, due, steps[t])
            }
            None => (balance.is_below_zero(), -prev, term),
        };
        if is_below_zero {
            had_negative = true;
        } else if had_negative {
            let frac = (still_due / received).clamp(0.0, 1.0);
            let pb = (t - 1) as f64 + frac;
            if !pb.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            return Ok(Some(normalize_zero(pb)));
        }
    }

    Ok(if had_negative { None } else { Some(0.0) })
}

/// Computes the profitability index `PI = PV(CF_1..CF_T) / (-CF_0)` for an initial outlay
/// `CF_0 < 0` and discount rate `d > -1.0`.
///
/// Satisfies the corporate-finance identity `PI = 1 + NPV(cash_flows, d) / (-CF_0)`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`] if `cash_flows` is empty or non-finite, `cash_flows[0] >= 0.0`,
///   or `discount_rate` is non-finite or `<= -1.0`.
/// - [`ErrorKind::WorkLimit`] if `cash_flows.len() > MAX_CASH_FLOWS`.
/// - [`ErrorKind::OutOfRange`] if present value or division overflows finite `f64`.
///
/// ```
/// // The receipts have present values of 91 and 87 against an outlay of 137.
/// let pi = marketing::projections::profitability_index(&[-137.0, 97.461, 99.792_567], 0.071)?;
/// assert!((pi - 178.0 / 137.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn profitability_index(cash_flows: &[f64], discount_rate: f64) -> Result<f64, Error> {
    validate_cash_flows(cash_flows)?;
    validate_discount_rate(discount_rate)?;
    if cash_flows[0] >= 0.0 {
        return Err(PI_NONNEGATIVE_INITIAL);
    }

    let mut pv_future = NeumaierSum::default();
    for (t, &cf) in cash_flows.iter().enumerate().skip(1) {
        let term = discounted_term(cf, t, discount_rate)?;
        pv_future.add(term);
    }
    let pv = pv_future.total();
    if !pv.is_finite() {
        return Err(VALUE_OVERFLOW);
    }
    let pi = pv / (-cash_flows[0]);
    if !pi.is_finite() {
        return Err(VALUE_OVERFLOW);
    }
    Ok(normalize_zero(pi))
}

// ---------------------------------------------------------------------------
// Multi-cohort accounting projections & corporate valuation
// ---------------------------------------------------------------------------

/// Projects customer counts, P&L lines, cash flows, customer equity, and enterprise value for
/// one or more existing and future customer cohorts across periods `0..=config.horizon`.
///
/// Implements the multi-cohort customer equity framework of Gupta, Lehmann, and Stuart (2004, equation (6))
/// and the customer-based corporate valuation bridge of McCarthy, Fader, and Hardie (2017).
///
/// A survival share is [compared as stored](crate#numbers-as-stored) with 1.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`] if `cohorts` is empty, any cohort parameter or survival model is
///   invalid, an [`SurvivalModel::ExplicitCurve`] is non-monotone or shorter than the evaluated
///   horizon, or any configuration rate is out of bounds.
/// - [`ErrorKind::NotConvergent`] if `terminal_growth_rate` is `Some(g)` with
///   `config.discount_rate <= g`.
/// - [`ErrorKind::WorkLimit`] if `cohorts.len() > MAX_COHORTS`, `config.horizon > MAX_HORIZON`,
///   total cohort-period evaluations exceed [`MAX_COHORT_PERIOD_EVALS`], or output memory cannot
///   be reserved.
/// - [`ErrorKind::OutOfRange`] if any projected quantity or terminal value overflows finite `f64`.
pub fn project_cohorts(
    cohorts: &[CohortPlan],
    config: &ProjectionConfig,
) -> Result<ProjectionResult, Error> {
    if cohorts.is_empty() {
        return Err(EMPTY_COHORTS);
    }
    if cohorts.len() > MAX_COHORTS {
        return Err(TOO_MANY_COHORTS);
    }
    validate_projection_config(config)?;

    let mut total_evals: usize = 0;
    for cohort in cohorts {
        let required_ages = if cohort.acquisition_period <= config.horizon {
            let ages = config.horizon - cohort.acquisition_period + 1;
            total_evals = total_evals.checked_add(ages).ok_or(WORK_LIMIT_EVALS)?;
            if total_evals > MAX_COHORT_PERIOD_EVALS {
                return Err(WORK_LIMIT_EVALS);
            }
            Some(ages)
        } else {
            None
        };
        validate_cohort_plan(cohort, required_ages)?;
    }

    let n_periods = config.horizon + 1;
    let mut accum = Vec::new();
    accum
        .try_reserve_exact(n_periods)
        .map_err(|_| ALLOCATION_FAILED)?;
    accum.resize(n_periods, PeriodAccum::default());

    for cohort in cohorts {
        if cohort.acquisition_period > config.horizon {
            continue;
        }
        let max_age = config.horizon - cohort.acquisition_period;
        let mut path = SurvivalPath::default();
        let mut prev_active = cohort.initial_customers;

        for age in 0..=max_age {
            let t = cohort.acquisition_period + age;
            let (curr_active, rev, ret) = path.amounts(cohort, age, cohort.initial_customers)?;
            if age == 0 {
                let acq_spend = cohort.initial_customers * cohort.cac_per_customer;
                if !acq_spend.is_finite() {
                    return Err(VALUE_OVERFLOW);
                }
                accum[t].new_acquired.add(curr_active);
                accum[t].ending_active.add(curr_active);
                accum[t].acquisition_spend.add(acq_spend);
            } else {
                let churned = (prev_active - curr_active).max(0.0);
                accum[t].starting_active.add(prev_active);
                accum[t].ending_active.add(curr_active);
                accum[t].churned.add(churned);
            }

            let vc = checked_finite(rev * cohort.variable_cost_rate)?;
            accum[t].gross_revenue.add(rev);
            accum[t].variable_cost.add(vc);
            accum[t].retention_spend.add(ret);

            prev_active = curr_active;
        }
    }

    let mut periods = Vec::new();
    periods
        .try_reserve_exact(n_periods)
        .map_err(|_| ALLOCATION_FAILED)?;

    let mut total_revenue = NeumaierSum::default();
    let mut total_gross_profit = NeumaierSum::default();
    let mut total_acquisition_spend = NeumaierSum::default();
    let mut cum_cf = NeumaierSum::default();
    let mut cum_dcf = NeumaierSum::default();
    let mut ce_npv = NeumaierSum::default();

    for (t, acc) in accum.into_iter().enumerate() {
        let starting_active_customers = checked_finite(acc.starting_active.total())?;
        let new_customers_acquired = checked_finite(acc.new_acquired.total())?;
        let ending_active_customers = checked_finite(acc.ending_active.total())?;
        let churned_customers = checked_finite(acc.churned.total())?;
        let gross_revenue = checked_finite(acc.gross_revenue.total())?;
        let variable_cost = checked_finite(acc.variable_cost.total())?;
        let gross_profit = checked_finite(normalize_zero(gross_revenue - variable_cost))?;
        let retention_spend = checked_finite(acc.retention_spend.total())?;
        let acquisition_spend = checked_finite(acc.acquisition_spend.total())?;
        let fixed_overhead = normalize_zero(config.fixed_overhead_per_period);

        let cohort_net_cf = checked_finite(normalize_zero(
            (gross_profit - retention_spend) - acquisition_spend,
        ))?;
        let operating_cash_flow = checked_finite(normalize_zero(cohort_net_cf - fixed_overhead))?;
        let tax_expense = if operating_cash_flow > 0.0 && config.tax_rate > 0.0 {
            checked_finite(normalize_zero(operating_cash_flow * config.tax_rate))?
        } else {
            0.0
        };
        let free_cash_flow = checked_finite(normalize_zero(operating_cash_flow - tax_expense))?;
        let discounted_cash_flow =
            normalize_zero(discounted_term(free_cash_flow, t, config.discount_rate)?);
        let discounted_cohort_cf = discounted_term(cohort_net_cf, t, config.discount_rate)?;

        total_revenue.add(gross_revenue);
        total_gross_profit.add(gross_profit);
        total_acquisition_spend.add(acquisition_spend);
        cum_cf.add(free_cash_flow);
        cum_dcf.add(discounted_cash_flow);
        ce_npv.add(discounted_cohort_cf);

        let cumulative_cash_flow = checked_finite(cum_cf.total())?;
        let cumulative_discounted_cash_flow = checked_finite(cum_dcf.total())?;

        periods.push(PeriodProjection {
            period: t,
            starting_active_customers,
            new_customers_acquired,
            ending_active_customers,
            churned_customers,
            gross_revenue,
            variable_cost,
            gross_profit,
            retention_spend,
            acquisition_spend,
            fixed_overhead,
            operating_cash_flow,
            tax_expense,
            free_cash_flow,
            discounted_cash_flow,
            cumulative_cash_flow,
            cumulative_discounted_cash_flow,
        });
    }

    let operating_npv = checked_finite(cum_dcf.total())?;
    let terminal_value_pv = match config.terminal_growth_rate {
        None => 0.0,
        Some(g) => {
            let fcf_h = periods[config.horizon].free_cash_flow;
            let tv_h = checked_finite(fcf_h * (1.0 + g) / (config.discount_rate - g))?;
            normalize_zero(discounted_term(tv_h, config.horizon, config.discount_rate)?)
        }
    };
    let enterprise_value = checked_finite(normalize_zero(operating_npv + terminal_value_pv))?;

    Ok(ProjectionResult {
        periods,
        total_revenue: checked_finite(total_revenue.total())?,
        total_gross_profit: checked_finite(total_gross_profit.total())?,
        total_acquisition_spend: checked_finite(total_acquisition_spend.total())?,
        total_free_cash_flow: checked_finite(cum_cf.total())?,
        customer_equity_npv: checked_finite(ce_npv.total())?,
        operating_npv,
        terminal_value_pv,
        enterprise_value,
    })
}

// ---------------------------------------------------------------------------
// Per-customer unit economics
// ---------------------------------------------------------------------------

/// Computes per-customer unit-economics metrics for a single [`CohortPlan`] over ages
/// `0..=horizon` at `discount_rate`.
///
/// The per-customer cash-flow stream is:
/// - `age = 0`: `(revenue_per_active * (1 - variable_cost_rate) - retention_cost_per_active) - cac_per_customer`,
/// - `age >= 1`: `S(age) * (revenue_per_active * (1 + revenue_growth_rate)^age * (1 - variable_cost_rate) - retention_cost_per_active)`.
///
/// `periods_per_year` defines the length of the first year for `first_year_gross_margin` (for
/// example, `1` for annual periods, `4` for quarterly, or `12` for monthly). If
/// `horizon + 1 < periods_per_year`, `first_year_gross_margin` sums over `0..=horizon`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`] if `cohort` parameters or survival curve are invalid,
///   `discount_rate` is non-finite or `<= -1.0`, or `periods_per_year == 0`.
/// - [`ErrorKind::WorkLimit`] if `horizon > MAX_HORIZON` or memory cannot be reserved.
/// - [`ErrorKind::OutOfRange`] if `gross_ltv`, `net_ltv`, `ltv_cac_ratio`,
///   `first_year_gross_margin`, or payback computation overflows finite `f64` (an out-of-range
///   or unidentified IRR, or a failed root search, yields `cohort_irr: None` instead of failing
///   the call).
pub fn unit_economics(
    cohort: &CohortPlan,
    horizon: usize,
    discount_rate: f64,
    periods_per_year: usize,
) -> Result<UnitEconomics, Error> {
    if horizon > MAX_HORIZON {
        return Err(HORIZON_LIMIT);
    }
    validate_discount_rate(discount_rate)?;
    if periods_per_year == 0 {
        return Err(INVALID_PERIODS_PER_YEAR);
    }
    let n_ages = horizon + 1;
    validate_cohort_plan(cohort, Some(n_ages))?;

    let mut per_customer_cf = Vec::new();
    per_customer_cf
        .try_reserve_exact(n_ages)
        .map_err(|_| ALLOCATION_FAILED)?;

    // The same cash flows with their rounding.
    let mut own_cf = Vec::new();
    own_cf
        .try_reserve_exact(n_ages)
        .map_err(|_| ALLOCATION_FAILED)?;

    let mut gross_ltv_sum = NeumaierSum::default();
    let mut first_year_gm_sum = NeumaierSum::default();
    let first_year_len = periods_per_year.min(n_ages);
    let mut path = SurvivalPath::default();

    for age in 0..=horizon {
        let (survival, rev, ret) = path.amounts(cohort, age, 1.)?;
        let vc = checked_finite(rev * cohort.variable_cost_rate)?;
        let gp = checked_finite(rev - vc)?;
        let mut contrib = checked_finite(gp - ret)?;
        let grown = |amount: f64| match age {
            0 => Own::of(amount),
            _ => Own::after(3.0 + compounded(cohort.revenue_growth_rate, age), amount),
        };
        let margin = grown(rev) - grown(rev) * Own::of(cohort.variable_cost_rate) - grown(ret);
        // The rounding of the survival moves the revenue and the costs alike.
        let mut own = margin.scaled_to(margin.value(), survival_roundings(cohort, age, survival));
        if margin.is_nothing() {
            (contrib, own) = (0.0, Own::default());
        }

        gross_ltv_sum.add(discounted_term(contrib, age, discount_rate)?);
        if age < first_year_len {
            first_year_gm_sum.add(gp);
        }

        let mut cf_age = contrib;
        if age == 0 {
            cf_age = checked_finite(contrib - cohort.cac_per_customer)?;
            own = margin - Own::of(cohort.cac_per_customer);
            if own.is_nothing() {
                (cf_age, own) = (0.0, Own::default());
            }
        }
        per_customer_cf.push(normalize_zero(cf_age));
        own_cf.push(own);
    }

    let gross_ltv = checked_finite(gross_ltv_sum.total())?;
    let net_ltv = checked_finite(normalize_zero(gross_ltv - cohort.cac_per_customer))?;
    let ltv_cac_ratio = if cohort.cac_per_customer == 0.0 {
        None
    } else {
        Some(checked_finite(normalize_zero(
            gross_ltv / cohort.cac_per_customer,
        ))?)
    };

    let paid_back = |rate| payback(&per_customer_cf, |age| own_cf[age], None, rate);
    let cac_payback_periods_undiscounted = paid_back(None)?;
    let cac_payback_periods_discounted = paid_back(Some(discount_rate).filter(|&d| d != 0.0))?;
    let first_year_gross_margin = checked_finite(first_year_gm_sum.total())?;
    let cohort_irr = match irr(&per_customer_cf) {
        Ok(rate) => Some(rate),
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::NotIdentified | ErrorKind::OutOfRange | ErrorKind::SearchFailed
            ) =>
        {
            None
        }
        Err(e) => return Err(e),
    };

    Ok(UnitEconomics {
        gross_ltv,
        net_ltv,
        ltv_cac_ratio,
        cac_payback_periods_undiscounted,
        cac_payback_periods_discounted,
        first_year_gross_margin,
        cohort_irr,
    })
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    fn total(self) -> f64 {
        normalize_zero(self.sum + self.comp)
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct PeriodAccum {
    starting_active: NeumaierSum,
    new_acquired: NeumaierSum,
    ending_active: NeumaierSum,
    churned: NeumaierSum,
    gross_revenue: NeumaierSum,
    variable_cost: NeumaierSum,
    retention_spend: NeumaierSum,
    acquisition_spend: NeumaierSum,
}

fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn checked_finite(x: f64) -> Result<f64, Error> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(VALUE_OVERFLOW)
    }
}

fn validate_cash_flows(cash_flows: &[f64]) -> Result<(), Error> {
    if cash_flows.is_empty() {
        return Err(EMPTY_CASH_FLOWS);
    }
    if cash_flows.len() > MAX_CASH_FLOWS {
        return Err(TOO_MANY_CASH_FLOWS);
    }
    for &cf in cash_flows {
        if !cf.is_finite() {
            return Err(NONFINITE_CASH_FLOW);
        }
    }
    Ok(())
}

fn validate_discount_rate(discount_rate: f64) -> Result<(), Error> {
    if !discount_rate.is_finite() || discount_rate <= -1.0 || (1.0 + discount_rate) <= 0.0 {
        return Err(INVALID_DISCOUNT_RATE);
    }
    Ok(())
}

fn validate_projection_config(config: &ProjectionConfig) -> Result<(), Error> {
    if config.horizon > MAX_HORIZON {
        return Err(HORIZON_LIMIT);
    }
    validate_discount_rate(config.discount_rate)?;
    if !config.fixed_overhead_per_period.is_finite() || config.fixed_overhead_per_period < 0.0 {
        return Err(INVALID_FIXED_OVERHEAD);
    }
    if !config.tax_rate.is_finite() || !(0.0..=1.0).contains(&config.tax_rate) {
        return Err(INVALID_TAX_RATE);
    }
    if let Some(g) = config.terminal_growth_rate {
        if !g.is_finite() || g <= -1.0 || (1.0 + g) <= 0.0 {
            return Err(INVALID_TERMINAL_GROWTH);
        }
        if config.discount_rate <= g {
            return Err(TERMINAL_VALUE_DIVERGES);
        }
    }
    Ok(())
}

fn validate_cohort_plan(cohort: &CohortPlan, required_ages: Option<usize>) -> Result<(), Error> {
    if !cohort.initial_customers.is_finite() || cohort.initial_customers < 0.0 {
        return Err(INVALID_INITIAL_CUSTOMERS);
    }
    if !cohort.cac_per_customer.is_finite() || cohort.cac_per_customer < 0.0 {
        return Err(INVALID_CAC);
    }
    if !cohort.revenue_per_active.is_finite() || cohort.revenue_per_active < 0.0 {
        return Err(INVALID_REVENUE);
    }
    if !cohort.variable_cost_rate.is_finite() || !(0.0..=1.0).contains(&cohort.variable_cost_rate) {
        return Err(INVALID_VARIABLE_COST_RATE);
    }
    if !cohort.retention_cost_per_active.is_finite() || cohort.retention_cost_per_active < 0.0 {
        return Err(INVALID_RETENTION_COST);
    }
    if !cohort.revenue_growth_rate.is_finite()
        || cohort.revenue_growth_rate <= -1.0
        || (1.0 + cohort.revenue_growth_rate) <= 0.0
    {
        return Err(INVALID_REVENUE_GROWTH);
    }

    match &cohort.survival {
        SurvivalModel::ConstantRetention(r) => {
            if !r.is_finite() || !(0.0..=1.0).contains(r) {
                return Err(INVALID_CONSTANT_RETENTION);
            }
        }
        SurvivalModel::ShiftedBetaGeometric { alpha, beta } => {
            crate::sbg::Parameters {
                alpha: *alpha,
                beta: *beta,
            }
            .validate()?;
        }
        SurvivalModel::ExplicitCurve(curve) => {
            if curve.is_empty() {
                return Err(EMPTY_EXPLICIT_CURVE);
            }
            for &s in curve {
                if !s.is_finite() || !(0.0..=1.0).contains(&s) {
                    return Err(INVALID_EXPLICIT_CURVE_VALUE);
                }
            }
            if curve[0] != 1.0 {
                return Err(INVALID_EXPLICIT_CURVE_START);
            }
            for w in curve.windows(2) {
                if w[1] > w[0] {
                    return Err(NONMONOTONE_EXPLICIT_CURVE);
                }
            }
            if let Some(req) = required_ages
                && curve.len() < req
            {
                return Err(SHORT_EXPLICIT_CURVE);
            }
        }
    }

    Ok(())
}

fn discounted_term(cf: f64, t: usize, discount_rate: f64) -> Result<f64, Error> {
    if cf == 0.0 {
        return Ok(0.0);
    }
    if t == 0 || discount_rate == 0.0 {
        return Ok(cf);
    }

    let ln1p_d = discount_rate.ln_1p();
    if !ln1p_d.is_finite() {
        return Err(VALUE_OVERFLOW);
    }

    let df = if t == 1 && discount_rate.abs() >= 1e-4 {
        1.0 / (1.0 + discount_rate)
    } else {
        (-(t as f64) * ln1p_d).exp()
    };

    if df.is_normal() {
        let prod = cf * df;
        if prod.is_normal() || (!cf.is_normal() && prod.is_finite()) {
            return Ok(prod);
        }
    }

    // Log-domain fallback handles huge cf * tiny df or tiny cf * huge df without false
    // underflow or premature overflow.
    let log_mag = cf.abs().ln() - (t as f64) * ln1p_d;
    let mag = log_mag.exp();
    if !mag.is_finite() {
        return Err(VALUE_OVERFLOW);
    }
    Ok(cf.signum() * mag)
}

fn growth_factor(rate: f64, age: usize) -> Result<f64, Error> {
    if age == 0 || rate == 0.0 {
        return Ok(1.0);
    }
    let val = if age == 1 {
        1.0 + rate
    } else {
        ((age as f64) * rate.ln_1p()).exp()
    };
    checked_finite(val)
}

#[derive(Default)]
struct SurvivalPath {
    previous: f64,
    log_tail: Option<f64>,
}

impl SurvivalPath {
    // Return active customers, revenue and retention cost. A probability
    // below binary64 range can still give a representable product.
    fn amounts(
        &mut self,
        cohort: &CohortPlan,
        age: usize,
        count: f64,
    ) -> Result<(f64, f64, f64), Error> {
        if age == 0 {
            self.previous = 1.;
        }
        if self.log_tail.is_none() {
            match eval_survival(&cohort.survival, age) {
                Ok(s) => {
                    self.previous = s.min(self.previous);
                    let active = count * self.previous;
                    let rev = if active == 0. || cohort.revenue_per_active == 0. {
                        0.
                    } else {
                        active
                            * (cohort.revenue_per_active
                                * growth_factor(cohort.revenue_growth_rate, age)?)
                    };
                    return Ok((
                        active,
                        checked_finite(rev)?,
                        checked_finite(active * cohort.retention_cost_per_active)?,
                    ));
                }
                Err(e) if e.kind() == ErrorKind::BelowNormal => {
                    self.log_tail = Some(self.previous.ln())
                }
                Err(e) => return Err(e),
            }
        }
        let SurvivalModel::ShiftedBetaGeometric { alpha, beta } = cohort.survival else {
            unreachable!()
        };
        let b = beta + (age - 1) as f64;
        let log_retention = if (alpha / b).is_finite() {
            -(alpha / b).ln_1p()
        } else {
            b.ln() - (alpha + b).ln()
        };
        let log_s = self.log_tail.unwrap() + log_retention;
        self.log_tail = Some(log_s);
        let log_active = log_s + count.ln();
        let log_rev = log_active
            + cohort.revenue_per_active.ln()
            + (age as f64) * cohort.revenue_growth_rate.ln_1p();
        let log_ret = log_active + cohort.retention_cost_per_active.ln();
        Ok((
            checked_finite(log_active.exp())?,
            checked_finite(log_rev.exp())?,
            checked_finite(log_ret.exp())?,
        ))
    }
}

/// How many roundings to allow for in the share of customers who stay until an age, with the last digits of its
/// parameters. A stored 0 or 1 counts as exact.
fn survival_roundings(cohort: &CohortPlan, age: usize, survival: f64) -> f64 {
    match cohort.survival {
        _ if age == 0 || survival == 0.0 || survival == 1.0 => 0.0,
        SurvivalModel::ExplicitCurve(_) => 1.0,
        _ => age as f64 + 4.0 - 4.0 * survival.ln(),
    }
}

fn eval_survival(model: &SurvivalModel, age: usize) -> Result<f64, Error> {
    if age == 0 {
        return Ok(1.0);
    }
    match model {
        SurvivalModel::ConstantRetention(r) => {
            let r = *r;
            if r == 0.0 {
                Ok(0.0)
            } else if r == 1.0 {
                Ok(1.0)
            } else if age == 1 {
                Ok(r)
            } else if r >= 0.5 {
                // Sterbenz-exact (r - 1.0) preserves full precision near r = 1.
                Ok(((age as f64) * (r - 1.0).ln_1p()).exp())
            } else {
                Ok(((age as f64) * r.ln()).exp())
            }
        }
        SurvivalModel::ShiftedBetaGeometric { alpha, beta } => {
            let period = u32::try_from(age).map_err(|_| HORIZON_LIMIT)?;
            crate::sbg::survival(
                crate::sbg::Parameters {
                    alpha: *alpha,
                    beta: *beta,
                },
                period,
            )
        }
        SurvivalModel::ExplicitCurve(curve) => curve.get(age).copied().ok_or(SHORT_EXPLICIT_CURVE),
    }
}

/// Returns `(first_nonzero_idx, last_nonzero_idx, sign_changes)` or `None` if all entries are zero.
fn inspect_sign_changes(cash_flows: &[f64]) -> Option<(usize, usize, usize)> {
    let mut first_nz: Option<usize> = None;
    let mut last_nz = 0;
    let mut prev_pos: Option<bool> = None;
    let mut changes = 0;

    for (i, &cf) in cash_flows.iter().enumerate() {
        if cf != 0.0 {
            if first_nz.is_none() {
                first_nz = Some(i);
            }
            last_nz = i;
            let pos = cf > 0.0;
            if let Some(prev) = prev_pos
                && prev != pos
            {
                changes += 1;
            }
            prev_pos = Some(pos);
        }
    }

    first_nz.map(|first| (first, last_nz, changes))
}

/// Backward Horner division `sum_j trimmed[j] / (1 + d)^j` for endpoint-root checks when
/// `1 + d` is well-conditioned and no intermediate overflows or becomes subnormal.
fn horner_div_trimmed(trimmed: &[f64], d: f64) -> Option<f64> {
    if trimmed.len() > 256 || (d != 0.0 && d.abs() < 1e-4) {
        return None;
    }
    let one_plus_d = 1.0 + d;
    if !one_plus_d.is_normal() {
        return None;
    }
    let mut acc = 0.0;
    for &cf in trimmed.iter().rev() {
        let prev = acc / one_plus_d;
        if !prev.is_finite() || (acc != 0.0 && !prev.is_normal()) {
            return None;
        }
        acc = prev + cf;
        if !acc.is_finite() {
            return None;
        }
    }
    Some(normalize_zero(acc))
}

/// Whether rounding explains the whole net present value of the flows at the rate `d`.
fn is_root_on_paper(trimmed: &[f64], d: f64) -> bool {
    let one_plus_d = 1.0 + d;
    // One for 1 + d, one for the quotient, and the storage of the rate, which weighs more the closer the rate is to -1.
    let roundings = 2.0 + d.abs() / one_plus_d;
    let mut acc = Own::default();
    for &cf in trimmed.iter().rev() {
        acc = acc.scaled_to(acc.value() / one_plus_d, roundings) + Own::of(cf);
    }
    acc.value().is_finite() && acc.is_nothing()
}

/// Multiplies `x` by `2^{-exp}` (exact power-of-two exponent shift with zero rounding error when
/// operands and result are normal binary64 numbers).
fn scale_by_neg_exp(x: f64, exp: i32) -> f64 {
    if (-1022..=1022).contains(&exp) {
        let s = f64::from_bits(((1023 - exp) as u64) << 52);
        x * s
    } else {
        let half = exp / 2;
        let rem = exp - half;
        let s1 = f64::from_bits(((1023 - half) as u64) << 52);
        let s2 = f64::from_bits(((1023 - rem) as u64) << 52);
        (x * s1) * s2
    }
}

#[derive(Debug, Clone, Copy)]
struct IrrTerm {
    j: usize,
    raw: f64,
    sign: f64,
    log_abs: f64,
}

struct IrrModel {
    terms: Vec<IrrTerm>,
    /// Neumaier sum of power-of-two-rescaled cash flows when dynamic range fits safely
    /// in direct evaluation (`|raw_j| in [1e-150, 2.0)` after exact `2^{-exp}` shift).
    raw_sum: Option<f64>,
    max_j: usize,
}

impl IrrModel {
    fn from_trimmed(trimmed: &[f64]) -> Result<Self, Error> {
        let nz_count = trimmed.iter().filter(|&&c| c != 0.0).count();
        let mut terms = Vec::new();
        terms
            .try_reserve_exact(nz_count)
            .map_err(|_| ALLOCATION_FAILED)?;

        let mut max_abs = 0.0_f64;
        for &cf in trimmed {
            if cf != 0.0 {
                max_abs = max_abs.max(cf.abs());
            }
        }
        let max_exp = if max_abs.is_normal() {
            Some(((max_abs.to_bits() >> 52) & 0x7ff) as i32 - 1023)
        } else {
            None
        };

        let mut min_scaled_abs = f64::INFINITY;
        let mut max_j = 0usize;

        for (j, &cf) in trimmed.iter().enumerate() {
            if cf == 0.0 {
                continue;
            }
            let abs = cf.abs();
            let scaled = match max_exp {
                Some(exp) => scale_by_neg_exp(cf, exp),
                None => cf,
            };
            min_scaled_abs = min_scaled_abs.min(scaled.abs());
            max_j = j;
            terms.push(IrrTerm {
                j,
                raw: scaled,
                sign: cf.signum(),
                log_abs: abs.ln(),
            });
        }

        let raw_sum = if max_exp.is_some() && min_scaled_abs >= 1e-150 {
            let mut acc = NeumaierSum::default();
            for t in &terms {
                acc.add(t.raw);
            }
            let s = acc.total();
            if s.is_finite() { Some(s) } else { None }
        } else {
            None
        };

        Ok(Self {
            terms,
            raw_sum,
            max_j,
        })
    }

    fn use_direct_small_x(&self, x: f64) -> bool {
        self.raw_sum.is_some() && x.abs() < 1e-3 && (self.max_j as f64) * x.abs() <= 0.5
    }

    fn use_direct_moderate(&self, x: f64) -> bool {
        self.raw_sum.is_some() && (self.max_j as f64) * x.abs() <= 300.0
    }

    fn eval(&self, x: f64) -> f64 {
        self.eval_and_deriv(x).0
    }

    fn eval_and_deriv(&self, x: f64) -> (f64, f64) {
        if self.use_direct_small_x(x) {
            self.eval_direct_small_x_and_deriv(x)
        } else if self.use_direct_moderate(x) {
            self.eval_direct_moderate_and_deriv(x)
        } else {
            self.eval_log_shifted_and_deriv(x)
        }
    }

    /// Direct evaluation without `ln(|c_j|)` roundtrip error for moderate-scale cash flows when
    /// `|max_j * x| <= 300`, keeping all exponents `<= 0` and returning `(s(x), s_prime(x))` with
    /// `s(x) / s_prime(x) == F(x) / F'(x)` in real arithmetic.
    fn eval_direct_moderate_and_deriv(&self, x: f64) -> (f64, f64) {
        let mut f_acc = NeumaierSum::default();
        let mut df_acc = NeumaierSum::default();
        if x >= 0.0 {
            for t in &self.terms {
                let jf = t.j as f64;
                let w = if t.j == 0 || x == 0.0 {
                    1.0
                } else {
                    (-jf * x).exp()
                };
                let term = t.raw * w;
                f_acc.add(term);
                if t.j > 0 {
                    df_acc.add(-jf * term);
                }
            }
        } else {
            for t in &self.terms {
                let k = self.max_j - t.j;
                let w = if k == 0 { 1.0 } else { ((k as f64) * x).exp() };
                let term = t.raw * w;
                f_acc.add(term);
                if t.j > 0 {
                    df_acc.add(-(t.j as f64) * term);
                }
            }
        }
        (f_acc.total(), df_acc.total())
    }

    /// Direct cancellation-free evaluation near `x = 0` for moderate-scale cash flows:
    /// `F(x) = (sum_j c_j) + sum_{j>0} c_j * exp_m1(-j * x)`.
    fn eval_direct_small_x_and_deriv(&self, x: f64) -> (f64, f64) {
        let mut f_acc = NeumaierSum::default();
        f_acc.add(self.raw_sum.unwrap_or(0.0));
        let mut df_acc = NeumaierSum::default();
        for t in &self.terms {
            if t.j == 0 {
                continue;
            }
            let jf = t.j as f64;
            let arg = -jf * x;
            f_acc.add(t.raw * arg.exp_m1());
            df_acc.add(-jf * t.raw * arg.exp());
        }
        (f_acc.total(), df_acc.total())
    }

    /// Log-shifted evaluation across wide cash-flow dynamic
    /// ranges: `shift(x) = max_j (ln|c_j| - j * x)`, summing `sign_j * exp((ln|c_j| - j * x) - shift(x))`
    /// and its unshifted derivative `-j * term` (so `f / df == F(x) / F'(x)` in real arithmetic).
    fn eval_log_shifted_and_deriv(&self, x: f64) -> (f64, f64) {
        let mut shift = f64::NEG_INFINITY;
        for t in &self.terms {
            let e = t.log_abs - (t.j as f64) * x;
            if e > shift {
                shift = e;
            }
        }

        let mut f_acc = NeumaierSum::default();
        let mut df_acc = NeumaierSum::default();
        for t in &self.terms {
            let jf = t.j as f64;
            let exponent = (t.log_abs - jf * x) - shift;
            let w = if exponent == 0.0 { 1.0 } else { exponent.exp() };
            let term = t.sign * w;
            f_acc.add(term);
            if t.j > 0 {
                df_acc.add(-jf * term);
            }
        }
        (f_acc.total(), df_acc.total())
    }
}

/// Safeguarded Newton-Raphson + bisection solver on `[lo, hi]` where `model.eval(lo)` and
/// `model.eval(hi)` have opposite signs.
fn solve_x_bracket(model: &IrrModel, mut lo: f64, mut hi: f64) -> Result<f64, Error> {
    let mut f_lo = model.eval(lo);
    let f_hi = model.eval(hi);
    if f_lo == 0.0 {
        return Ok(lo);
    }
    if f_hi == 0.0 {
        return Ok(hi);
    }

    let mut x = 0.5 * (lo + hi);
    let mut dx_old = hi - lo;
    let mut dx = dx_old;

    for _ in 0..MAX_IRR_ITERS {
        let (fx, dfx) = model.eval_and_deriv(x);
        if fx == 0.0 {
            return Ok(x);
        }

        if (fx > 0.0) == (f_lo > 0.0) {
            lo = x;
            f_lo = fx;
        } else {
            hi = x;
        }

        let tol = 2.0 * f64::EPSILON * (1.0 + x.abs());
        let mid = 0.5 * (lo + hi);
        if (hi - lo) <= tol || mid == lo || mid == hi {
            // Compare endpoint and midpoint residuals using a single consistent mode.
            let (e_lo, e_mid, e_hi) = if model.use_direct_small_x(mid) {
                (
                    model.eval_direct_small_x_and_deriv(lo).0.abs(),
                    model.eval_direct_small_x_and_deriv(mid).0.abs(),
                    model.eval_direct_small_x_and_deriv(hi).0.abs(),
                )
            } else if model.use_direct_moderate(mid) {
                (
                    model.eval_direct_moderate_and_deriv(lo).0.abs(),
                    model.eval_direct_moderate_and_deriv(mid).0.abs(),
                    model.eval_direct_moderate_and_deriv(hi).0.abs(),
                )
            } else {
                (
                    model.eval_log_shifted_and_deriv(lo).0.abs(),
                    model.eval_log_shifted_and_deriv(mid).0.abs(),
                    model.eval_log_shifted_and_deriv(hi).0.abs(),
                )
            };
            let best = if e_lo <= e_mid && e_lo <= e_hi {
                lo
            } else if e_hi <= e_mid {
                hi
            } else {
                mid
            };
            return Ok(best);
        }

        let step = if dfx != 0.0 && dfx.is_finite() {
            fx / dfx
        } else {
            f64::NAN
        };
        let x_newton = x - step;
        let newton_ok =
            step.is_finite() && x_newton > lo && x_newton < hi && 2.0 * step.abs() < dx_old;

        let mut x_next = if newton_ok { x_newton } else { mid };
        if !x_next.is_finite() || x_next <= lo || x_next >= hi || x_next == x {
            x_next = mid;
        }

        dx_old = dx;
        dx = (x_next - x).abs();
        x = x_next;
    }

    Err(IRR_SEARCH_FAILED)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neumaier_handles_large_cancellation() {
        let cf = [1e16, 1.0, -1e16];
        let v = npv(&cf, 0.0).unwrap();
        assert_eq!(v, 1.0);
    }

    #[test]
    fn irr_zero_percent_and_leading_zeros() {
        assert_eq!(irr(&[-100.0, 50.0, 50.0]).unwrap(), 0.0);
        let r = irr(&[0.0, -100.0, 120.0]).unwrap();
        assert!((r - 0.20).abs() < 1e-14);
        // Financing / loan stream (inflow first, outflow later) also has one sign change.
        let loan = irr(&[100.0, -110.0]).unwrap();
        assert!((loan - 0.10).abs() < 1e-14);
    }

    #[test]
    fn irr_negative_and_tiny_rates() {
        // Negative IRR: invest 100, receive 80 -> d = -0.20.
        let r_neg = irr(&[-100.0, 80.0]).unwrap();
        assert!((r_neg - (-0.20)).abs() < 1e-14);
        // Tiny positive IRR near 0: no cancellation in exp_m1(x).
        let r_tiny = irr(&[-1.0, 1.0 + 1e-9]).unwrap();
        assert!((r_tiny - 1e-9).abs() < 1e-15);
    }

    #[test]
    fn irr_extreme_scale_invariance() {
        let r_big = irr(&[-1e250, 1.25e250]).unwrap();
        let r_small = irr(&[-1e-250, 1.25e-250]).unwrap();
        assert!((r_big - 0.25).abs() < 1e-14);
        assert!((r_small - 0.25).abs() < 1e-14);
    }

    #[test]
    fn payback_immediate_exact_and_never() {
        assert_eq!(payback_period(&[0.0, 10.0], None).unwrap(), Some(0.0));
        assert_eq!(payback_period(&[5.0, -2.0], Some(0.1)).unwrap(), Some(0.0));
        assert_eq!(
            payback_period(&[-100.0, 50.0, 50.0], None).unwrap(),
            Some(2.0)
        );
        assert_eq!(payback_period(&[-100.0, 40.0, 40.0], None).unwrap(), None);
    }

    #[test]
    fn cohort_plan_gross_margin_rate_helper() {
        let plan = CohortPlan {
            acquisition_period: 0,
            initial_customers: 100.0,
            cac_per_customer: 50.0,
            revenue_per_active: 100.0,
            variable_cost_rate: 0.30,
            retention_cost_per_active: 5.0,
            revenue_growth_rate: 0.0,
            survival: SurvivalModel::ConstantRetention(0.85),
        };
        assert!((plan.gross_margin_rate() - 0.70).abs() < 1e-15);
    }
}
