//! Extended discounted customer lifetime value (CLV) analytics beyond constant margins, and
//! discounted expected residual transactions (DERT) and residual CLV for the lifetime models
//! listed below.
//!
//! This module implements:
//!
//! - **Discount-rate conversions** ([`effective_period_discount_rate`],
//!   [`continuous_discount_rate`]): cancellation-free annual-to-periodic effective rate
//!   `(1 + d_annual)^(1 / m) - 1` and continuous force of interest `delta = ln(1 + d_annual) / m`.
//! - **Time-varying schedule CLV** ([`schedule_clv`], [`PeriodSpec`], [`Timing`],
//!   [`TerminalRule`], [`PeriodCashflow`], [`ScheduleClvResult`]): period-by-period survival
//!   probabilities, expected net cash flows, discounted cash flows, cumulative CLV trajectories,
//!   and optional terminal perpetuities with compensated summation.
//! - **Growing-margin CLV** ([`growing_margin_clv`], [`GrowingMarginSpec`],
//!   [`GrowingMarginClv`]): constant-retention, constant-growth finite- and infinite-horizon CLV
//!   with optional constant per-period retention cost and upfront acquisition cost, using
//!   cancellation-free `ln_1p` / `exp_m1` evaluation when `r * (1 + g) / (1 + d)` approaches `1`.
//! - **Analytical CLV sensitivities and elasticities** ([`clv_elasticities`], [`ClvElasticities`]):
//!   analytical partial derivatives and elasticities `d ln CLV / d ln x` with respect to
//!   initial margin, retention rate, discount rate, margin growth rate, retention cost, and
//!   acquisition cost.
//! - **Unified DERT and combined Gamma-Gamma residual CLV** ([`SpendMarginSpec`],
//!   [`ZeroRepeatFallback`], [`SpendSource`], [`ResidualClv`], [`DiscountedHorizon`],
//!   [`resolve_expected_spend`]):
//!   - **BG/NBD** ([`bgnbd_discounted_transactions_horizon`], [`bgnbd_dert_continuous`],
//!     [`bgnbd_dert`], [`bgnbd_clv`]): finite discrete-period discounting via Abel summation
//!     and continuous infinite-horizon discounting via exp-sinh quadrature of
//!     `delta * int_0^inf e^{-delta t} E[X(t)] dt`, combined with Gamma-Gamma spend and explicit
//!     `x == 0` fallback.
//!   - **Pareto/NBD** ([`pareto_nbd_discounted_transactions_horizon`], [`pareto_nbd_dert`],
//!     [`pareto_nbd_clv`]): wraps continuous infinite-horizon DERT from
//!     [`crate::pareto_nbd::discounted_expected_purchases`] and adds finite discrete-period
//!     discounting, combined with Gamma-Gamma spend and explicit `x == 0` fallback.
//!   - **BG/CNBD-k** ([`bgcnbdk_discounted_transactions_horizon`], [`bgcnbdk_clv`]): finite
//!     discrete-period discounted residual transactions via [`crate::bgcnbdk::expected_purchases`],
//!     combined with Gamma-Gamma spend and explicit `x == 0` fallback.
//!   - **BG/BB** ([`bgbb_discounted_transactions_horizon`], [`bgbb_clv`]): finite- and
//!     infinite-horizon discrete-time discounted residual transactions, combined with Gamma-Gamma
//!     spend and explicit `x == 0` fallback.
//!   - **sBG** ([`SbgValuationPoint`], [`SbgClvResult`], [`SbgCohortValue`], [`SbgPeriodSpec`],
//!     [`SbgPeriodCashflow`], [`SbgCohortCashflowsResult`], [`sbg_clv`], [`sbg_cohort_value`],
//!     [`sbg_cohort_cashflows`]): contractual cohort and residual discounted CLV across all four
//!     valuation points plus finite-horizon time-varying cohort cash-flow schedules.
//!
//! All values are dimensionless floating-point scalars in a single caller-chosen monetary and time
//! unit. Currency conversion, accounting rounding, tax policy, and consent or access rules belong
//! outside this crate.
//!
//! # Sources and conventions
//!
//! - S. Gupta and D. R. Lehmann (2003), "Customers as Assets", *Journal of Interactive Marketing*
//!   17(1), 9-24. <https://doi.org/10.1002/dir.10045>.
//! - S. Gupta, D. R. Lehmann, and J. A. Stuart (2004; read in the authors' version of February 2003), "Valuing Customers", *Journal of Marketing
//!   Research* 41(1), 7-18. <https://doi.org/10.1509/jmkr.41.1.7.25084>.
//! - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "'Counting Your Customers' the Easy Way:
//!   An Alternative to the Pareto/NBD Model", *Marketing Science* 24(2), 275-284.
//!   <https://doi.org/10.1287/mksc.1040.0098>.
//! - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "RFM and CLV: Using Iso-Value Curves for
//!   Customer Base Analysis", *Journal of Marketing Research* 42(4), 415-430.
//!   <https://doi.org/10.1509/jmkr.2005.42.4.415>.
//! - P. S. Fader and B. G. S. Hardie (2007), "How to Project Customer Retention", *Journal of
//!   Interactive Marketing* 21(1), 76-90. <https://doi.org/10.1002/dir.20074>.
//! - P. S. Fader and B. G. S. Hardie (2010), "Customer-Base Valuation in a Contractual Setting:
//!   The Perils of Ignoring Heterogeneity", *Marketing Science* 29(1), 85-93.
//!   <https://doi.org/10.1287/mksc.1080.0482>.
//! - P. S. Fader, B. G. S. Hardie, and J. Shang (2010), "Customer-Base Analysis in a Discrete-Time
//!   Noncontractual Setting", *Marketing Science* 29(6), 1086-1108.
//!   <https://doi.org/10.1287/mksc.1100.0580>.
//! - T. Reutterer, M. Platzer, and N. Schröder (2021), "Leveraging Purchase Regularity for
//!   Predicting Customer Behavior the Easy Way", *International Journal of Research in Marketing*
//!   38(1), 194-215. <https://doi.org/10.1016/j.ijresmar.2020.09.002>. The BG/CNBD-k model only:
//!   the paper gives no discounted or monetary value, and its conditional expectation,
//!   Eqs. (11)-(15), p. 201, is an approximation that [`crate::bgcnbdk::expected_purchases`]
//!   does not use.
//! - H. Takahasi and M. Mori (1973/1974, not opened), "Double Exponential Formulas for Numerical Integration",
//!   *Publications of the Research Institute for Mathematical Sciences* 9(3), 721-741 (volume
//!   dated 1973, issued 1974). <https://doi.org/10.2977/prims/1195192451> (exp-sinh
//!   double-exponential quadrature used in [`bgnbd_dert_continuous`]).
//!
//! # Timing conventions
//!
//! - [`Timing::BeginningOfPeriod`] indexes explicit periods `t = 0, 1, ..., N - 1`. At period `t`,
//!   survival is `S_t = prod_{k < t} r_k` (so `S_0 = 1`) and the discount factor is
//!   `DF_t = prod_{k < t} (1 + d_k)^{-1}` (so `DF_0 = 1`). For [`growing_margin_clv`], margin at
//!   period `t` is `m_0 * (1 + g)^t`, so `t = 0` receives `m_0` undiscounted.
//! - [`Timing::EndOfPeriod`] indexes explicit periods `t = 1, 2, ..., N`. At period `t` (slice
//!   entry `t - 1`), survival is `S_t = prod_{k < t} r_k` (so `S_1 = r_0`) and the discount factor
//!   is `DF_t = prod_{k < t} (1 + d_k)^{-1}` (so `DF_1 = (1 + d_0)^{-1}`). For
//!   [`growing_margin_clv`], margin at period `t` is `m_0 * (1 + g)^t`, reducing at `g = 0`,
//!   `retention_cost = 0`, and `acquisition_cost = 0` to [`crate::clv::constant_margin_value`]
//!   (infinite horizon) and `m_0 * crate::clv::finite_multiple` (finite horizon).
//! - For [`TerminalRule::Perpetuity`], the terminal phase begins immediately after the explicit
//!   schedule with accumulated survival `S_N` and discount factor `DF_N`. Under
//!   [`Timing::BeginningOfPeriod`], the first terminal cash flow occurs at `t = N` with margin
//!   `margin` (unshifted), growing by `(1 + growth_rate)^j` for `j = 0, 1, ...`; under
//!   [`Timing::EndOfPeriod`], the first terminal cash flow occurs at `t = N + 1` with survival
//!   `S_N * retention`, discount factor `DF_N / (1 + discount_rate)`, and margin
//!   `margin * (1 + growth_rate)^j` for `j = 1, 2, ...`.
//!
//! ```
//! use marketing::clv_extended::{
//!     GrowingMarginSpec, Timing, clv_elasticities, effective_period_discount_rate,
//!     growing_margin_clv,
//! };
//!
//! let monthly_d = effective_period_discount_rate(0.12, 12)?;
//! assert!(monthly_d > 0.009 && monthly_d < 0.01);
//!
//! let spec = GrowingMarginSpec {
//!     initial_margin: 69.22,
//!     retention: 0.725,
//!     growth_rate: 0.044,
//!     discount_rate: 0.103,
//!     retention_cost: 0.0,
//!     acquisition_cost: 43.71,
//!     timing: Timing::EndOfPeriod,
//!     horizon: None,
//! };
//! let res = growing_margin_clv(&spec)?;
//! // Each period, 0.725 × 1.044 = 0.7569 of the previous expected margin remains.
//! // The end-of-period sum is 69.22 × 0.7569 / (1.103 - 0.7569) = 151.38.
//! assert!((res.gross_clv - 151.38).abs() < 1e-12);
//! assert!((res.net_clv - (151.38 - 43.71)).abs() < 1e-12);
//!
//! let elast = clv_elasticities(&spec)?;
//! assert!(elast.retention_elasticity > 0.0);
//! assert!(elast.discount_elasticity < 0.0);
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

use std::f64::consts::FRAC_PI_2;

use crate::close_fit::{EndlessSum, Own};
use crate::{Error, bgbb, bgcnbdk, bgnbd, clv, gamma_gamma, pareto_nbd, sbg};

/// Largest admitted number of explicit periods in [`schedule_clv`] and [`sbg_cohort_cashflows`].
pub const MAX_SCHEDULE_PERIODS: usize = 100_000;

/// Largest admitted discrete horizon in finite-horizon discounted transaction functions
/// ([`bgnbd_discounted_transactions_horizon`], [`pareto_nbd_discounted_transactions_horizon`],
/// [`bgcnbdk_discounted_transactions_horizon`], and [`bgbb_discounted_transactions_horizon`]).
pub const MAX_DISCRETE_HORIZON: u32 = 100_000;

/// Maximum refinement level for adaptive exp-sinh quadrature in [`bgnbd_dert_continuous`].
const MAX_QUADRATURE_LEVEL: usize = 11;

/// Relative convergence tolerance for adaptive exp-sinh quadrature in [`bgnbd_dert_continuous`].
const QUADRATURE_REL_TOL: f64 = 1e-12;

/// Cutoff relative to the running peak integrand below which exp-sinh tail nodes are omitted.
const QUADRATURE_TAIL_CUTOFF: f64 = 1e-18;

/// Relative rounding-loss guard for infinite-horizon denominators `1 + d - r * (1 + g)`.
const DENOM_ROUNDING_LIMIT: f64 = 1e-9;
const DIVERGENT_SUM: Error = Error::not_convergent(
    "clv_extended: infinite-horizon geometric series diverges (require r * (1 + g) < 1 + d)",
);
const UNRESOLVED_DENOMINATOR: Error = Error::precision(
    "clv_extended: infinite-horizon denominator 1 + d - r * (1 + g) is too small for reliable precision",
);

// ---------------------------------------------------------------------------
// Internal numerical helpers
// ---------------------------------------------------------------------------

/// Neumaier compensated summation for floating-point sequences that may vary in sign or scale.
#[derive(Debug, Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    fn total(self) -> f64 {
        self.sum + self.comp
    }
}

/// Knuth's error-free TwoSum: returns `(s, e)` with `s + e = a + b` exactly.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_virt = s - a;
    let e = (a - (s - b_virt)) + (b - b_virt);
    (s, e)
}

/// Computes `1 + d - r * (1 + g)` accurately without catastrophic cancellation near zero,
/// returning `(denominator, error_bound)` where `error_bound` bounds the rounding error of
/// `denominator`.
///
/// Algebraically: `1 + d - r * (1 + g) = (1 - r) + d - r * g`.
/// When `r` is near `1`, `1 - r` is exact by Sterbenz's lemma; `r * g` is split into
/// `(rg, rg_err)` via fused multiply-add; and all terms are accumulated with `two_sum`.
fn exact_infinite_denominator(r: f64, g: f64, d: f64) -> (f64, f64) {
    let (s_1r, e_1r) = two_sum(1.0, -r);
    let rg = r * g;
    let rg_err = r.mul_add(g, -rg);
    let (s1, e1) = two_sum(s_1r, d);
    let (s2, e2) = two_sum(s1, -rg);
    let corr = e_1r + e1 + e2 - rg_err;
    let denom = s2 + corr;
    // Scale each term before summing so |d| + |r * g| > f64::MAX cannot overflow `bound`.
    let eps = 4.0 * f64::EPSILON;
    let eps2 = eps * f64::EPSILON;
    let err_sum = eps * e_1r.abs() + eps * e1.abs() + eps * e2.abs() + eps * rg_err.abs();
    let mag_sum = eps2 * s_1r.abs() + eps2 * d.abs() + eps2 * rg.abs();
    let bound = err_sum + mag_sum;
    (denom, bound)
}

/// The denominator of an endless sum that has an end, known well enough to divide by.
fn infinite_denominator(r: f64, g: f64, d: f64) -> Result<f64, Error> {
    let (denom, bound) = exact_infinite_denominator(r, g, d);
    // The stored numbers refuse first, so the numbers on paper only stop an answer.
    let unresolved = bound > DENOM_ROUNDING_LIMIT * denom.abs();
    match EndlessSum::of(r, g, d) {
        _ if denom <= 0.0 => Err(DIVERGENT_SUM),
        _ if unresolved => Err(UNRESOLVED_DENOMINATOR),
        EndlessSum::Diverges => Err(DIVERGENT_SUM),
        EndlessSum::Unknown => Err(UNRESOLVED_DENOMINATOR),
        EndlessSum::Decided => Ok(denom),
    }
}

/// Computes `ln(r * (1 + g) / (1 + d))` without cancellation when `r * (1 + g) / (1 + d)` is
/// close to `1`. Requires `r > 0`, `g > -1`, `d > -1`.
fn accurate_log_ratio(r: f64, g: f64, d: f64) -> f64 {
    let (denom_diff, _) = exact_infinite_denominator(r, g, d);
    // q - 1 = (r * (1 + g) - (1 + d)) / (1 + d) = -denom_diff / (1 + d).
    let one_plus_d = 1.0 + d;
    if one_plus_d.is_finite() && one_plus_d > 0.0 {
        let rel = -denom_diff / one_plus_d;
        if (-0.5..=1.0).contains(&rel) {
            return rel.ln_1p();
        }
    }
    r.ln() + g.ln_1p() - d.ln_1p()
}

/// Computes `ln(exp(v) - 1)` for `v > 0` without overflow for large `v`.
fn log_expm1(v: f64) -> f64 {
    if v > 1.0 {
        v + (-(-v).exp()).ln_1p()
    } else {
        v.exp_m1().ln()
    }
}

/// Computes `h(u) = (exp(u) - 1 - u) / u^2` without cancellation near `u = 0`.
///
/// For `|u| <= 1e-2`, uses the Taylor polynomial `sum_{k=0}^{6} u^k / (k + 2)!` (relative
/// truncation error below `1e-18`; the computed value also carries binary64 rounding);
/// otherwise evaluates `(u.exp_m1() - u) / (u * u)`.
fn exp_minus_1_minus_u_over_u2(u: f64) -> f64 {
    if u.abs() <= 1e-2 {
        // Horner evaluation of 1/2 + u/6 + u^2/24 + u^3/120 + u^4/720 + u^5/5040 + u^6/40320.
        ((((((1.0 / 40_320.0) * u + 1.0 / 5_040.0) * u + 1.0 / 720.0) * u + 1.0 / 120.0) * u
            + 1.0 / 24.0)
            * u
            + 1.0 / 6.0)
            * u
            + 0.5
    } else {
        (u.exp_m1() - u) / (u * u)
    }
}

/// Evaluates `F_beg(q, n) = sum_{t=0}^{n-1} q^t` and `F_end(q, n) = sum_{t=1}^{n} q^t`
/// accurately for `q = r * (1 + g) / (1 + d)` and `n = horizon`.
fn finite_geometric_factor(
    r: f64,
    g: f64,
    d: f64,
    timing: Timing,
    horizon: u32,
) -> Result<f64, Error> {
    if horizon == 0 {
        return Ok(0.0);
    }
    if r == 0.0 {
        return Ok(match timing {
            Timing::BeginningOfPeriod => 1.0,
            Timing::EndOfPeriod => 0.0,
        });
    }
    let log_q = accurate_log_ratio(r, g, d);
    let n = f64::from(horizon);
    let value = if log_q == 0.0 {
        n
    } else {
        let nx = n * log_q;
        let first_shift = match timing {
            Timing::BeginningOfPeriod => 0.0,
            Timing::EndOfPeriod => log_q,
        };
        if log_q < 0.0 || nx < 700.0 {
            let base = nx.exp_m1() / log_q.exp_m1();
            match timing {
                Timing::BeginningOfPeriod => base,
                Timing::EndOfPeriod => base * log_q.exp(),
            }
        } else {
            let log_sum = log_expm1(nx) - log_expm1(log_q);
            (first_shift + log_sum).exp()
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::out_of_range(
            "clv_extended: finite geometric factor overflows binary64 range",
        ))
    }
}

/// Evaluates the geometric factor `F(q)` alone (without computing `dF/dq`) for either a finite
/// or infinite horizon, avoiding unnecessary derivative overflow when only the value is needed.
fn geometric_factor_only(
    r: f64,
    g: f64,
    d: f64,
    timing: Timing,
    horizon: Option<u32>,
) -> Result<f64, Error> {
    match horizon {
        None => {
            let denom = infinite_denominator(r, g, d)?;
            let one_plus_d = 1.0 + d;
            let f_val = match timing {
                Timing::BeginningOfPeriod => one_plus_d / denom,
                Timing::EndOfPeriod => (r * (1.0 + g)) / denom,
            };
            if f_val.is_finite() {
                Ok(f_val)
            } else {
                Err(Error::out_of_range(
                    "clv_extended: infinite-horizon CLV overflows binary64 range",
                ))
            }
        }
        Some(horizon_n) => finite_geometric_factor(r, g, d, timing, horizon_n),
    }
}

/// Evaluates `(F(q), dF/dq)` for a geometric sum with ratio `q = r * (1 + g) / (1 + d)` over
/// either a finite or infinite horizon, without cancellation near `q = 1` or division by zero at
/// `q = 0`.
fn geometric_factor_and_derivative(
    r: f64,
    g: f64,
    d: f64,
    timing: Timing,
    horizon: Option<u32>,
) -> Result<(f64, f64), Error> {
    match horizon {
        None => {
            let denom = infinite_denominator(r, g, d)?;
            let one_plus_d = 1.0 + d;
            let one_minus_q = denom / one_plus_d;
            let f_val = match timing {
                Timing::BeginningOfPeriod => one_plus_d / denom,
                Timing::EndOfPeriod => (r * (1.0 + g)) / denom,
            };
            // d/dq [1 / (1 - q)] = d/dq [q / (1 - q)] = 1 / (1 - q)^2.
            let df_dq = 1.0 / (one_minus_q * one_minus_q);
            if f_val.is_finite() && df_dq.is_finite() {
                Ok((f_val, df_dq))
            } else {
                Err(Error::out_of_range(
                    "clv_extended: infinite-horizon CLV or derivative overflows binary64 range",
                ))
            }
        }
        Some(0) => Ok((0.0, 0.0)),
        Some(horizon_n) => {
            let f_val = finite_geometric_factor(r, g, d, timing, horizon_n)?;
            let n = f64::from(horizon_n);
            if r == 0.0 {
                let df_dq = match timing {
                    Timing::BeginningOfPeriod => {
                        if horizon_n >= 2 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    Timing::EndOfPeriod => 1.0,
                };
                return Ok((f_val, df_dq));
            }
            let log_q = accurate_log_ratio(r, g, d);
            let q = log_q.exp();
            // Compute df_beg_dq = sum_{t=1}^{n-1} t * q^{t-1} and df_beg_dx = q * df_beg_dq.
            let (f_beg, df_beg_dx, df_beg_dq) = if horizon_n == 1 {
                (1.0, 0.0, 0.0)
            } else if log_q == 0.0 {
                let d_val = 0.5 * n * (n - 1.0);
                (n, d_val, d_val)
            } else {
                let f_b = finite_geometric_factor(r, g, d, Timing::BeginningOfPeriod, horizon_n)?;
                let x = log_q;
                let nx = n * x;
                if nx.abs() <= 0.5 {
                    // Cancellation-free formula in terms of h(u) = (e^u - 1 - u) / u^2:
                    // (B/x) = 1 + x*h(x), (A/x) = n + n^2*x*h(nx),
                    // dF_beg/dx = [n*h(x) - n^2*h(nx) + (n - 1)*(A/x)*(B/x)] / (B/x)^2.
                    let hx = exp_minus_1_minus_u_over_u2(x);
                    let hnx = exp_minus_1_minus_u_over_u2(nx);
                    let bx = 1.0 + x * hx;
                    let ax = n + n * n * x * hnx;
                    let num = n * hx - n * n * hnx + (n - 1.0) * ax * bx;
                    let d_dx = num / (bx * bx);
                    (f_b, d_dx, d_dx / q)
                } else if q < 1e-100 {
                    // For tiny q, sum_{t=1}^{n-1} t * q^{t-1} = 1 + 2*q + ... without dividing by q.
                    let d_dq = 1.0 + 2.0 * q;
                    (f_b, q * d_dq, d_dq)
                } else if nx < -50.0 {
                    // exp(nx) is negligible (< 2e-22), so F_beg = 1/(1-q), dF_beg/dq = 1/(1-q)^2.
                    let one_minus_q = -x.exp_m1();
                    let d_dq = 1.0 / (one_minus_q * one_minus_q);
                    (f_b, q * d_dq, d_dq)
                } else if nx < 700.0 {
                    let a = nx.exp_m1();
                    let b = x.exp_m1();
                    let num = n * b - a + (n - 1.0) * a * b;
                    let d_dx = num / (b * b);
                    (f_b, d_dx, d_dx / q)
                } else {
                    // Large positive nx: factor e^{nx + x} out of numerator in log space so
                    // n * (e^x - 1) never overflows when x is large.
                    let log_expm1_x = log_expm1(x);
                    let log_lead = x + (n * (-(-x).exp_m1()) - 1.0).ln();
                    let log_d_dx = nx + log_lead - 2.0 * log_expm1_x;
                    let d_dx = log_d_dx.exp();
                    let d_dq = (log_d_dx - x).exp();
                    (f_b, d_dx, d_dq)
                }
            };
            let df_dq = match timing {
                Timing::BeginningOfPeriod => df_beg_dq,
                // F_end(q) = q * F_beg(q) => dF_end/dq = F_beg(q) + q * dF_beg/dq = F_beg(q) + dF_beg/dx.
                Timing::EndOfPeriod => f_beg + df_beg_dx,
            };
            if f_val.is_finite() && df_dq.is_finite() {
                Ok((f_val, df_dq))
            } else {
                Err(Error::out_of_range(
                    "clv_extended: finite-horizon CLV or derivative overflows binary64 range",
                ))
            }
        }
    }
}

/// Validates a retention probability `r` in `[0, 1]`.
fn validate_retention(r: f64) -> Result<(), Error> {
    if !r.is_finite() || !(0.0..=1.0).contains(&r) {
        return Err(Error::invalid(
            "clv_extended: retention probability must be finite and in [0, 1]",
        ));
    }
    Ok(())
}

/// Validates a per-period discount rate `d > -1`.
fn validate_discount_rate(d: f64) -> Result<(), Error> {
    if !d.is_finite() || d <= -1.0 {
        return Err(Error::invalid(
            "clv_extended: discount rate must be finite and strictly greater than -1",
        ));
    }
    Ok(())
}

/// Validates a nonnegative per-period discrete discount rate `d >= 0`.
fn validate_nonnegative_discount_rate(d: f64) -> Result<(), Error> {
    if !d.is_finite() || d < 0.0 {
        return Err(Error::invalid(
            "clv_extended: per-period discount rate must be finite and nonnegative",
        ));
    }
    Ok(())
}

/// Validates a per-period growth rate `g > -1`.
fn validate_growth_rate(g: f64) -> Result<(), Error> {
    if !g.is_finite() || g <= -1.0 {
        return Err(Error::invalid(
            "clv_extended: growth rate must be finite and strictly greater than -1",
        ));
    }
    Ok(())
}

/// Validates a finite nonnegative cost.
fn validate_nonnegative_cost(cost: f64, msg: &'static str) -> Result<(), Error> {
    if !cost.is_finite() || cost < 0.0 {
        return Err(Error::invalid(msg));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Section 1: Discount rate conversions
// ---------------------------------------------------------------------------

/// Converts an annual effective discount rate `annual_rate` (`> -1`) to the equivalent
/// per-period discrete discount rate over `periods_per_year` equal periods:
///
/// `d_period = (1 + annual_rate)^(1 / periods_per_year) - 1 = expm1(ln1p(annual_rate) / m)`.
///
/// Uses `ln_1p` and `exp_m1` to reduce cancellation for small discount rates. Zero maps to
/// zero.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] if `annual_rate` is not finite or `<= -1`, or if
/// `periods_per_year == 0`. Returns [`crate::ErrorKind::OutOfRange`] if a nonzero input
/// underflows below `f64::MIN_POSITIVE` or overflows.
pub fn effective_period_discount_rate(
    annual_rate: f64,
    periods_per_year: u32,
) -> Result<f64, Error> {
    validate_discount_rate(annual_rate)?;
    if periods_per_year == 0 {
        return Err(Error::invalid(
            "clv_extended: periods_per_year must be at least 1",
        ));
    }
    if annual_rate == 0.0 {
        return Ok(0.0);
    }
    if periods_per_year == 1 {
        return Ok(annual_rate);
    }
    let value = (annual_rate.ln_1p() / f64::from(periods_per_year)).exp_m1();
    if value.is_finite()
        && value > -1.0
        && value.signum() == annual_rate.signum()
        && value.abs() >= f64::MIN_POSITIVE
    {
        Ok(value)
    } else {
        Err(Error::out_of_range(
            "clv_extended: effective per-period discount rate is outside the normal binary64 range",
        ))
    }
}

/// Converts an annual effective discount rate `annual_rate` (`> -1`) to the equivalent continuous
/// force of interest per period over `periods_per_year` equal periods:
///
/// `delta = ln(1 + annual_rate) / periods_per_year`.
///
/// Passing `periods_per_year = 1` converts a per-period discrete rate `d` directly to its
/// continuous equivalent `delta = ln(1 + d)`. Zero maps to zero.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] if `annual_rate` is not finite or `<= -1`, or if
/// `periods_per_year == 0`. Returns [`crate::ErrorKind::OutOfRange`] if a nonzero input
/// underflows below `f64::MIN_POSITIVE` or overflows.
pub fn continuous_discount_rate(annual_rate: f64, periods_per_year: u32) -> Result<f64, Error> {
    validate_discount_rate(annual_rate)?;
    if periods_per_year == 0 {
        return Err(Error::invalid(
            "clv_extended: periods_per_year must be at least 1",
        ));
    }
    if annual_rate == 0.0 {
        return Ok(0.0);
    }
    let value = annual_rate.ln_1p() / f64::from(periods_per_year);
    if value.is_finite()
        && value.signum() == annual_rate.signum()
        && value.abs() >= f64::MIN_POSITIVE
    {
        Ok(value)
    } else {
        Err(Error::out_of_range(
            "clv_extended: continuous discount rate is outside the normal binary64 range",
        ))
    }
}

// ---------------------------------------------------------------------------
// Section 2: Time-varying schedule CLV
// ---------------------------------------------------------------------------

/// Timing of cash flows within each period.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Timing {
    /// Cash flows occur at the start of each period (`t = 0, 1, ..., N - 1`). Period `0` has
    /// survival probability `1` and discount factor `1`.
    BeginningOfPeriod,
    /// Cash flows occur at the end of each period (`t = 1, 2, ..., N`). Period `1` survives with
    /// `r_0` and is discounted by `1 / (1 + d_0)`.
    EndOfPeriod,
}

/// One period's cash-flow, retention, and discounting parameters for [`schedule_clv`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeriodSpec {
    /// Contribution margin earned if the customer is active in this period (may be negative).
    pub margin: f64,
    /// Retention probability `r_t` in `[0, 1]`.
    pub retention: f64,
    /// Retention spend `c_t >= 0` incurred if the customer is active in this period.
    pub retention_cost: f64,
    /// Per-period discount rate `d_t > -1`.
    pub discount_rate: f64,
}

/// Optional terminal valuation rule applied after the explicit schedule in [`schedule_clv`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TerminalRule {
    /// No cash flows after the explicit schedule (pure finite horizon).
    None,
    /// Infinite-horizon constant-retention perpetuity after the explicit schedule, with margin
    /// growing at `growth_rate` per period and constant per-period `retention_cost`.
    Perpetuity {
        /// Constant per-period retention probability `r` in `[0, 1]`.
        retention: f64,
        /// Base margin `m` of the terminal phase (first terminal period earns `m` under
        /// [`Timing::BeginningOfPeriod`] or `m * (1 + growth_rate)` under
        /// [`Timing::EndOfPeriod`]).
        margin: f64,
        /// Constant per-period retention cost `c >= 0` in the terminal phase.
        retention_cost: f64,
        /// Constant per-period discount rate `d > -1` in the terminal phase.
        discount_rate: f64,
        /// Constant per-period margin growth rate `g > -1` in the terminal phase.
        growth_rate: f64,
    },
}

/// Period-level output row in [`ScheduleClvResult`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PeriodCashflow {
    /// Period index: `0..N` for [`Timing::BeginningOfPeriod`], `1..=N` for [`Timing::EndOfPeriod`].
    pub period: usize,
    /// Cumulative survival probability `S_t = prod_{k < t} r_k` at this period.
    pub survival_probability: f64,
    /// Cumulative discount factor `DF_t = prod_{k < t} (1 + d_k)^{-1}` at this period.
    pub discount_factor: f64,
    /// Undiscounted expected net cash flow `S_t * (margin_t - retention_cost_t)`.
    pub expected_net_cashflow: f64,
    /// Discounted expected net cash flow `DF_t * expected_net_cashflow`.
    pub discounted_expected_cashflow: f64,
    /// Cumulative gross CLV through this period (compensated sum).
    pub cumulative_gross_clv: f64,
}

/// Full trajectory and summary returned by [`schedule_clv`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScheduleClvResult {
    /// Period-by-period survival, expected cash flow, discounted cash flow, and cumulative CLV.
    pub periods: Vec<PeriodCashflow>,
    /// Sum of discounted expected cash flows across the explicit schedule periods.
    pub finite_gross_clv: f64,
    /// Present value of the terminal perpetuity (`0.0` when [`TerminalRule::None`]).
    pub terminal_value: f64,
    /// Total gross CLV (`finite_gross_clv + terminal_value`), before acquisition cost.
    pub gross_clv: f64,
    /// Net CLV (`gross_clv - acquisition_cost`).
    pub net_clv: f64,
    /// Survival probability `S_N = prod_{k=0}^{N-1} r_k` entering the terminal phase.
    pub ending_survival: f64,
    /// Discount factor `DF_N = prod_{k=0}^{N-1} (1 + d_k)^{-1}` entering the terminal phase.
    pub ending_discount_factor: f64,
}

/// Computes time-varying discounted CLV over an explicit schedule of periods with an optional
/// terminal perpetuity.
///
/// Accumulates survival probabilities `S_t = prod_{k < t} r_k`, discount factors
/// `DF_t = prod_{k < t} (1 + d_k)^{-1}`, period expected net cash flows, discounted cash flows,
/// and cumulative gross CLV using Neumaier compensated summation.
///
/// A retention rate is [compared as stored](crate#numbers-as-stored) with 1.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::WorkLimit`] if `periods.len() > MAX_SCHEDULE_PERIODS`;
/// [`crate::ErrorKind::InvalidInput`] for nonfinite margins, retention outside `[0, 1]`, negative
/// retention or acquisition cost, or discount/growth rate `<= -1`;
/// [`crate::ErrorKind::NotConvergent`] or [`crate::ErrorKind::InsufficientPrecision`] if a
/// [`TerminalRule::Perpetuity`] diverges or has an under-resolved denominator; and
/// [`crate::ErrorKind::OutOfRange`] if any intermediate or final value overflows binary64.
pub fn schedule_clv(
    periods: &[PeriodSpec],
    acquisition_cost: f64,
    timing: Timing,
    terminal: TerminalRule,
) -> Result<ScheduleClvResult, Error> {
    if periods.len() > MAX_SCHEDULE_PERIODS {
        return Err(Error::work_limit(
            "clv_extended: schedule length exceeds MAX_SCHEDULE_PERIODS",
        ));
    }
    validate_nonnegative_cost(
        acquisition_cost,
        "clv_extended: acquisition_cost must be finite and nonnegative",
    )?;
    for spec in periods {
        if !spec.margin.is_finite() {
            return Err(Error::invalid("clv_extended: period margin must be finite"));
        }
        validate_retention(spec.retention)?;
        validate_nonnegative_cost(
            spec.retention_cost,
            "clv_extended: period retention_cost must be finite and nonnegative",
        )?;
        validate_discount_rate(spec.discount_rate)?;
    }

    let mut rows = Vec::with_capacity(periods.len());
    let mut survival = 1.0_f64;
    let mut log_df = 0.0_f64;
    let mut acc = NeumaierSum::default();

    for (idx, spec) in periods.iter().enumerate() {
        let (period, s_t, df_t) = match timing {
            Timing::BeginningOfPeriod => {
                let s_cur = survival;
                let df_cur = log_df.exp();
                survival *= spec.retention;
                log_df -= spec.discount_rate.ln_1p();
                (idx, s_cur, df_cur)
            }
            Timing::EndOfPeriod => {
                survival *= spec.retention;
                log_df -= spec.discount_rate.ln_1p();
                (idx + 1, survival, log_df.exp())
            }
        };
        if !s_t.is_finite() || !df_t.is_finite() {
            return Err(Error::out_of_range(
                "clv_extended: survival or discount factor overflows binary64 range",
            ));
        }
        let net_cf = spec.margin - spec.retention_cost;
        let expected_net = s_t * net_cf;
        let discounted = df_t * expected_net;
        if !expected_net.is_finite() || !discounted.is_finite() {
            return Err(Error::out_of_range(
                "clv_extended: period cash flow overflows binary64 range",
            ));
        }
        acc.add(discounted);
        let cumulative = acc.total();
        if !cumulative.is_finite() {
            return Err(Error::out_of_range(
                "clv_extended: cumulative CLV overflows binary64 range",
            ));
        }
        rows.push(PeriodCashflow {
            period,
            survival_probability: s_t,
            discount_factor: df_t,
            expected_net_cashflow: expected_net,
            discounted_expected_cashflow: discounted,
            cumulative_gross_clv: cumulative,
        });
    }

    let ending_survival = survival;
    let ending_discount_factor = log_df.exp();
    if !ending_survival.is_finite() || !ending_discount_factor.is_finite() {
        return Err(Error::out_of_range(
            "clv_extended: ending survival or discount factor overflows binary64 range",
        ));
    }

    let finite_gross_clv = acc.total();
    let terminal_value = match terminal {
        TerminalRule::None => 0.0,
        TerminalRule::Perpetuity {
            retention,
            margin,
            retention_cost,
            discount_rate,
            growth_rate,
        } => {
            if !margin.is_finite() {
                return Err(Error::invalid(
                    "clv_extended: terminal margin must be finite",
                ));
            }
            validate_retention(retention)?;
            validate_nonnegative_cost(
                retention_cost,
                "clv_extended: terminal retention_cost must be finite and nonnegative",
            )?;
            validate_discount_rate(discount_rate)?;
            validate_growth_rate(growth_rate)?;

            let f_m = geometric_factor_only(retention, growth_rate, discount_rate, timing, None)?;
            let margin_term = margin * f_m;
            let cost_term = if retention_cost == 0.0 {
                0.0
            } else {
                let f_c = geometric_factor_only(retention, 0.0, discount_rate, timing, None)?;
                retention_cost * f_c
            };
            let pv = ending_survival * ending_discount_factor * (margin_term - cost_term);
            if !pv.is_finite() {
                return Err(Error::out_of_range(
                    "clv_extended: terminal perpetuity value overflows binary64 range",
                ));
            }
            pv
        }
    };

    let gross_clv = finite_gross_clv + terminal_value;
    let net_clv = gross_clv - acquisition_cost;
    if !gross_clv.is_finite() || !net_clv.is_finite() {
        return Err(Error::out_of_range(
            "clv_extended: total CLV overflows binary64 range",
        ));
    }

    Ok(ScheduleClvResult {
        periods: rows,
        finite_gross_clv,
        terminal_value,
        gross_clv,
        net_clv,
        ending_survival,
        ending_discount_factor,
    })
}

// ---------------------------------------------------------------------------
// Section 3: Growing-margin CLV & exact elasticities
// ---------------------------------------------------------------------------

/// Input parameters for [`growing_margin_clv`] and [`clv_elasticities`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GrowingMarginSpec {
    /// Base contribution margin `m_0`. Period `t` earns `m_0 * (1 + growth_rate)^t`.
    pub initial_margin: f64,
    /// Constant per-period retention probability `r` in `[0, 1]`.
    pub retention: f64,
    /// Constant per-period margin growth rate `g > -1`.
    pub growth_rate: f64,
    /// Constant per-period discount rate `d > -1`.
    pub discount_rate: f64,
    /// Constant per-period retention cost `c >= 0`.
    pub retention_cost: f64,
    /// Upfront one-time acquisition cost `A >= 0`.
    pub acquisition_cost: f64,
    /// Payment timing within each period.
    pub timing: Timing,
    /// Optional finite horizon `T` (number of periods). `None` evaluates the infinite horizon.
    pub horizon: Option<u32>,
}

/// Output of [`growing_margin_clv`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GrowingMarginClv {
    /// Present value of expected future margins.
    pub margin_pv: f64,
    /// Present value of expected future retention costs.
    pub retention_cost_pv: f64,
    /// Gross CLV (`margin_pv - retention_cost_pv`), before acquisition cost.
    pub gross_clv: f64,
    /// Net CLV (`gross_clv - acquisition_cost`).
    pub net_clv: f64,
    /// Effective per-period margin ratio `q_m = r * (1 + g) / (1 + d)`.
    pub margin_ratio: f64,
}

fn validate_growing_margin_spec(spec: &GrowingMarginSpec) -> Result<(), Error> {
    if !spec.initial_margin.is_finite() {
        return Err(Error::invalid(
            "clv_extended: initial_margin must be finite",
        ));
    }
    validate_retention(spec.retention)?;
    validate_growth_rate(spec.growth_rate)?;
    validate_discount_rate(spec.discount_rate)?;
    validate_nonnegative_cost(
        spec.retention_cost,
        "clv_extended: retention_cost must be finite and nonnegative",
    )?;
    validate_nonnegative_cost(
        spec.acquisition_cost,
        "clv_extended: acquisition_cost must be finite and nonnegative",
    )?;
    Ok(())
}

/// Computes finite- or infinite-horizon CLV with constant retention `r`, geometrically growing
/// margins `m_t = m_0 * (1 + g)^t`, constant discount rate `d`, optional constant per-period
/// retention cost `c`, and optional upfront acquisition cost `A` (Gupta & Lehmann 2003).
///
/// For finite horizons, evaluates the geometric sum using `ln_1p` and `exp_m1` to avoid
/// cancellation when `r * (1 + g) / (1 + d)` approaches `1`. For infinite horizons, requires
/// `r * (1 + g) < 1 + d` (and `r < 1 + d` when `retention_cost > 0`).
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid rates or costs;
/// [`crate::ErrorKind::NotConvergent`] when an infinite-horizon series diverges;
/// [`crate::ErrorKind::InsufficientPrecision`] when an infinite-horizon denominator cannot be
/// resolved accurately; and [`crate::ErrorKind::OutOfRange`] on floating-point overflow.
pub fn growing_margin_clv(spec: &GrowingMarginSpec) -> Result<GrowingMarginClv, Error> {
    validate_growing_margin_spec(spec)?;

    let f_m = geometric_factor_only(
        spec.retention,
        spec.growth_rate,
        spec.discount_rate,
        spec.timing,
        spec.horizon,
    )?;
    let margin_pv = spec.initial_margin * f_m;

    let retention_cost_pv = if spec.retention_cost == 0.0 {
        0.0
    } else {
        let f_c = geometric_factor_only(
            spec.retention,
            0.0,
            spec.discount_rate,
            spec.timing,
            spec.horizon,
        )?;
        spec.retention_cost * f_c
    };

    let gross_clv = margin_pv - retention_cost_pv;
    let net_clv = gross_clv - spec.acquisition_cost;
    let margin_ratio = spec.retention * ((1.0 + spec.growth_rate) / (1.0 + spec.discount_rate));

    if !margin_pv.is_finite()
        || !retention_cost_pv.is_finite()
        || !gross_clv.is_finite()
        || !net_clv.is_finite()
        || !margin_ratio.is_finite()
    {
        return Err(Error::out_of_range(
            "clv_extended: growing-margin CLV overflows binary64 range",
        ));
    }

    Ok(GrowingMarginClv {
        margin_pv,
        retention_cost_pv,
        gross_clv,
        net_clv,
        margin_ratio,
    })
}

/// Analytical partial derivatives and elasticities (`d ln CLV / d ln x`) of net CLV under
/// [`GrowingMarginSpec`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ClvElasticities {
    /// Net CLV at which sensitivities and elasticities are evaluated.
    pub net_clv: f64,
    /// Gross CLV (before acquisition cost).
    pub gross_clv: f64,
    /// Partial derivative `d(net_clv) / d(initial_margin)`.
    pub d_margin: f64,
    /// Partial derivative `d(net_clv) / d(retention)`.
    pub d_retention: f64,
    /// Partial derivative `d(net_clv) / d(discount_rate)`.
    pub d_discount: f64,
    /// Partial derivative `d(net_clv) / d(growth_rate)`.
    pub d_growth: f64,
    /// Partial derivative `d(net_clv) / d(retention_cost)`.
    pub d_retention_cost: f64,
    /// Partial derivative `d(net_clv) / d(acquisition_cost)` (`-1.0`).
    pub d_acquisition_cost: f64,
    /// Margin elasticity `(initial_margin / net_clv) * d_margin`.
    pub margin_elasticity: f64,
    /// Retention elasticity `(retention / net_clv) * d_retention`.
    pub retention_elasticity: f64,
    /// Discount-rate elasticity `(discount_rate / net_clv) * d_discount`.
    pub discount_elasticity: f64,
    /// Margin-growth elasticity `(growth_rate / net_clv) * d_growth`.
    pub growth_elasticity: f64,
    /// Retention-cost elasticity `(retention_cost / net_clv) * d_retention_cost`.
    pub retention_cost_elasticity: f64,
    /// Acquisition-cost elasticity `(acquisition_cost / net_clv) * d_acquisition_cost`.
    pub acquisition_cost_elasticity: f64,
}

/// Computes analytical partial derivatives and elasticities (`d ln net_clv / d ln x`) for a
/// [`GrowingMarginSpec`] across both finite and infinite horizons (Gupta & Lehmann 2003;
/// Gupta, Lehmann & Stuart 2004).
///
/// # Errors
///
/// Zero `net_clv` gives `NotIdentified` because its elasticities are undefined.
/// An invalid valuation input gives `InvalidInput`. A divergent infinite sum gives
/// `NotConvergent`, an unresolved denominator gives `InsufficientPrecision` and
/// overflow in the value, derivatives or elasticities gives `OutOfRange`.
pub fn clv_elasticities(spec: &GrowingMarginSpec) -> Result<ClvElasticities, Error> {
    validate_growing_margin_spec(spec)?;

    let (f_m, df_m_dq) = geometric_factor_and_derivative(
        spec.retention,
        spec.growth_rate,
        spec.discount_rate,
        spec.timing,
        spec.horizon,
    )?;
    let (f_c, df_c_dq) = if spec.retention_cost == 0.0 {
        // When retention_cost == 0, only f_c is needed (for d_retention_cost = -f_c);
        // avoid computing df_c_dq so large 1/(1 - q_c)^2 cannot falsely overflow, and
        // preserve the exact underlying ErrorKind if f_c itself refuses.
        let f_c = geometric_factor_only(
            spec.retention,
            0.0,
            spec.discount_rate,
            spec.timing,
            spec.horizon,
        )?;
        (f_c, 0.0)
    } else {
        geometric_factor_and_derivative(
            spec.retention,
            0.0,
            spec.discount_rate,
            spec.timing,
            spec.horizon,
        )?
    };

    let margin_pv = spec.initial_margin * f_m;
    let retention_cost_pv = if spec.retention_cost == 0.0 {
        0.0
    } else {
        spec.retention_cost * f_c
    };
    let gross_clv = margin_pv - retention_cost_pv;
    let net_clv = gross_clv - spec.acquisition_cost;

    if !net_clv.is_finite() || !gross_clv.is_finite() {
        return Err(Error::out_of_range(
            "clv_extended: CLV overflows binary64 range",
        ));
    }
    // An acquisition cost that equals the value leaves nothing that a change could be a share of. The rounding of
    // the rate `q` moves the factor by at most as many last digits as there are periods, or as `1 / (1 - q)`.
    let periods = spec.horizon.map_or(f64::INFINITY, f64::from);
    let value = |amount: f64, factor: f64| Own::after(4.0 + 6.0 * factor.min(periods), amount);
    let own =
        value(margin_pv, f_m) - value(retention_cost_pv, f_c) - Own::of(spec.acquisition_cost);
    if own.is_nothing() {
        return Err(Error::not_identified(
            "clv_extended: elasticities are undefined when net_clv is zero within rounding",
        ));
    }

    let one_plus_g = 1.0 + spec.growth_rate;
    let one_plus_d = 1.0 + spec.discount_rate;
    let ratio_g_d = one_plus_g / one_plus_d;
    let d_over_1pd = spec.discount_rate / one_plus_d;

    // Stage divisions by (1 + d) rather than pre-squaring 1 / (1 + d)^2 so large discount rates
    // (d >= 1e162) do not underflow d_discount or discount_elasticity to zero.
    let term_m = (spec.initial_margin * ratio_g_d) * (df_m_dq * spec.retention);
    let term_c = if spec.retention_cost == 0.0 {
        0.0
    } else {
        (spec.retention_cost / one_plus_d) * (df_c_dq * spec.retention)
    };
    let cost_ret_part = if spec.retention_cost == 0.0 {
        0.0
    } else {
        (spec.retention_cost / one_plus_d) * df_c_dq
    };

    let d_margin = f_m;
    let d_retention = (spec.initial_margin * ratio_g_d) * df_m_dq - cost_ret_part;
    let d_discount = (-term_m + term_c) / one_plus_d;
    let d_growth = (spec.initial_margin / one_plus_d) * (df_m_dq * spec.retention);
    let d_retention_cost = -f_c;
    let d_acquisition_cost = -1.0;

    let margin_elasticity = margin_pv / net_clv;
    let retention_elasticity = (term_m - term_c) / net_clv;
    let discount_elasticity = d_over_1pd * ((-term_m + term_c) / net_clv);
    let growth_elasticity = ((spec.initial_margin * (spec.growth_rate / one_plus_d))
        * (df_m_dq * spec.retention))
        / net_clv;
    let retention_cost_elasticity = if spec.retention_cost == 0.0 {
        0.0
    } else {
        -retention_cost_pv / net_clv
    };
    let acquisition_cost_elasticity = if spec.acquisition_cost == 0.0 {
        0.0
    } else {
        -spec.acquisition_cost / net_clv
    };

    let all = [
        d_margin,
        d_retention,
        d_discount,
        d_growth,
        d_retention_cost,
        d_acquisition_cost,
        margin_elasticity,
        retention_elasticity,
        discount_elasticity,
        growth_elasticity,
        retention_cost_elasticity,
        acquisition_cost_elasticity,
    ];
    if all.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "clv_extended: CLV derivative or elasticity overflows binary64 range",
        ));
    }

    Ok(ClvElasticities {
        net_clv,
        gross_clv,
        d_margin,
        d_retention,
        d_discount,
        d_growth,
        d_retention_cost,
        d_acquisition_cost,
        margin_elasticity,
        retention_elasticity,
        discount_elasticity,
        growth_elasticity,
        retention_cost_elasticity,
        acquisition_cost_elasticity,
    })
}

// ---------------------------------------------------------------------------
// Section 4: Unified Spend + Margin Specification & Residual CLV Result
// ---------------------------------------------------------------------------

/// Policy for estimating expected spend per transaction when a customer has zero observed repeat
/// purchases (`x == 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ZeroRepeatFallback {
    /// Use the unconditional Gamma-Gamma population mean `p * v / (q - 1)` from
    /// [`crate::gamma_gamma::population_mean`] (requires `q > 1`).
    PriorMean,
    /// Use a caller-supplied nonnegative fallback expected spend per transaction (for example,
    /// acquisition-order spend or a tenure/cohort average). For [`bgbb_clv`] it is the spend per opportunity with
    /// a purchase.
    FixedSpend(f64),
}

/// Records how expected spend per transaction was obtained in a [`ResidualClv`] calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SpendSource {
    /// Gamma-Gamma posterior conditional mean `E[M | x, m_x]` for `x >= 1`.
    GammaGammaConditional,
    /// Unconditional Gamma-Gamma prior population mean `p * v / (q - 1)` for `x == 0`.
    GammaGammaPriorFallback,
    /// Caller-supplied fallback spend per transaction for `x == 0`.
    CallerFallback,
}

/// Spend and profit-margin specification shared by [`bgnbd_clv`], [`pareto_nbd_clv`],
/// [`bgcnbdk_clv`], and [`bgbb_clv`].
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpendMarginSpec {
    /// Gamma-Gamma monetary-value model parameters `(p, q, v)`.
    pub gamma_gamma: gamma_gamma::Parameters,
    /// Observed mean spend per repeat transaction `m_x`: must be `Some(m)` with `m > 0` when
    /// `repeat_purchases >= 1`, and `None` when `repeat_purchases == 0`.
    pub observed_mean_spend: Option<f64>,
    /// Contribution profit margin as a fraction of revenue (`<= 1.0`, e.g., `0.35` for 35%).
    pub profit_margin: f64,
    /// Fallback policy when `repeat_purchases == 0`.
    pub zero_repeat_fallback: ZeroRepeatFallback,
}

impl PartialEq for SpendMarginSpec {
    fn eq(&self, other: &Self) -> bool {
        self.gamma_gamma.p == other.gamma_gamma.p
            && self.gamma_gamma.q == other.gamma_gamma.q
            && self.gamma_gamma.v == other.gamma_gamma.v
            && self.observed_mean_spend == other.observed_mean_spend
            && self.profit_margin == other.profit_margin
            && self.zero_repeat_fallback == other.zero_repeat_fallback
    }
}

/// Combined residual CLV returned by [`bgnbd_clv`], [`pareto_nbd_clv`], [`bgcnbdk_clv`], and
/// [`bgbb_clv`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ResidualClv {
    /// Discounted expected residual transactions (DERT) over the chosen horizon.
    pub discounted_transactions: f64,
    /// Expected spend per future transaction (posterior conditional mean or `x == 0` fallback).
    pub expected_spend: f64,
    /// Source of `expected_spend`.
    pub spend_source: SpendSource,
    /// Discounted residual CLV: `profit_margin * expected_spend * discounted_transactions`.
    pub clv: f64,
}

/// Horizon and discounting mode for continuous-time transaction models ([`bgnbd_dert`],
/// [`bgnbd_clv`], [`pareto_nbd_dert`], [`pareto_nbd_clv`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DiscountedHorizon {
    /// Finite discrete-period horizon `t = 1..=periods` in the model's time unit, discounting
    /// period `t` by `(1 + rate_per_period)^{-t}`.
    DiscreteFinite {
        /// Nonnegative per-period discrete discount rate `d >= 0`.
        rate_per_period: f64,
        /// Number of future periods `H` (`<= MAX_DISCRETE_HORIZON`).
        periods: u32,
    },
    /// Infinite continuous-time horizon with continuous discount rate `delta > 0` per unit of
    /// the model's time unit (`delta = ln(1 + d)`).
    ContinuousInfinite {
        /// Strictly positive continuous discount rate `delta > 0`.
        continuous_rate: f64,
    },
}

/// Resolves expected spend per transaction from a [`SpendMarginSpec`] and observed repeat count
/// `repeat_purchases`, applying [`ZeroRepeatFallback`] when `repeat_purchases == 0`.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] if `gamma_gamma` parameters, `profit_margin`,
/// `observed_mean_spend`, or `ZeroRepeatFallback::FixedSpend` are invalid or inconsistent with
/// `repeat_purchases`; and propagates Gamma-Gamma convergence or range errors from
/// [`crate::gamma_gamma::conditional_mean`] and [`crate::gamma_gamma::population_mean`].
pub fn resolve_expected_spend(
    repeat_purchases: u32,
    spec: &SpendMarginSpec,
) -> Result<(f64, SpendSource), Error> {
    spec.gamma_gamma.validate()?;
    if !spec.profit_margin.is_finite() {
        return Err(Error::invalid("clv_extended: profit_margin must be finite"));
    }
    if spec.profit_margin > 1.0 {
        return Err(Error::invalid(
            "clv_extended: profit_margin is a fraction of revenue and must not exceed 1",
        ));
    }
    if let ZeroRepeatFallback::FixedSpend(v) = spec.zero_repeat_fallback
        && (!v.is_finite() || v < 0.0)
    {
        return Err(Error::invalid(
            "clv_extended: fallback spend must be finite and nonnegative",
        ));
    }

    if repeat_purchases == 0 {
        if spec.observed_mean_spend.is_some() {
            return Err(Error::invalid(
                "clv_extended: observed_mean_spend must be None when repeat_purchases == 0",
            ));
        }
        match spec.zero_repeat_fallback {
            ZeroRepeatFallback::PriorMean => {
                let mean = gamma_gamma::population_mean(spec.gamma_gamma)?;
                Ok((mean, SpendSource::GammaGammaPriorFallback))
            }
            ZeroRepeatFallback::FixedSpend(v) => {
                Ok((if v == 0.0 { 0.0 } else { v }, SpendSource::CallerFallback))
            }
        }
    } else {
        let m = spec.observed_mean_spend.ok_or_else(|| {
            Error::invalid(
                "clv_extended: observed_mean_spend is required when repeat_purchases > 0",
            )
        })?;
        let mean = gamma_gamma::conditional_mean(spec.gamma_gamma, repeat_purchases, m)?;
        Ok((mean, SpendSource::GammaGammaConditional))
    }
}

fn combine_residual_clv(
    discounted_transactions: f64,
    repeat_purchases: u32,
    spend: &SpendMarginSpec,
) -> Result<ResidualClv, Error> {
    let (expected_spend, spend_source) = resolve_expected_spend(repeat_purchases, spend)?;
    let value = clv::discounted_transactions_value(
        spend.profit_margin,
        expected_spend,
        discounted_transactions,
    )?;
    Ok(ResidualClv {
        discounted_transactions,
        expected_spend,
        spend_source,
        clv: value,
    })
}

/// Shared exact Abel-summation kernel for finite discrete-period discounting:
///
/// `sum_{t=1}^{H} (1 + d)^{-t} * (E(t) - E(t - 1))`
/// `= (1 + d)^{-H} * E(H) + (d / (1 + d)) * sum_{t=1}^{H-1} (1 + d)^{-t} * E(t)`.
///
/// Every term is nonnegative, eliminating subtractive cancellation between consecutive cumulative
/// expectations `E(t)` and `E(t - 1)`.
fn abel_discrete_discounted_sum<F>(
    rate_per_period: f64,
    horizon_periods: u32,
    mut expected_at: F,
) -> Result<f64, Error>
where
    F: FnMut(u32) -> Result<f64, Error>,
{
    validate_nonnegative_discount_rate(rate_per_period)?;
    if horizon_periods > MAX_DISCRETE_HORIZON {
        return Err(Error::work_limit(
            "clv_extended: horizon_periods exceeds MAX_DISCRETE_HORIZON",
        ));
    }
    if horizon_periods == 0 {
        return Ok(0.0);
    }
    if rate_per_period == 0.0 {
        return expected_at(horizon_periods);
    }

    let log_one_plus_d = rate_per_period.ln_1p();
    let one_minus_v = rate_per_period / (1.0 + rate_per_period);
    let mut interior = NeumaierSum::default();

    for t in 1..horizon_periods {
        let e_t = expected_at(t)?;
        let df_t = (-f64::from(t) * log_one_plus_d).exp();
        let term = df_t * e_t;
        if !term.is_finite() {
            return Err(Error::out_of_range(
                "clv_extended: discounted transaction term overflows binary64 range",
            ));
        }
        interior.add(term);
    }

    let e_h = expected_at(horizon_periods)?;
    let df_h = (-f64::from(horizon_periods) * log_one_plus_d).exp();
    let total = df_h * e_h + one_minus_v * interior.total();
    if total.is_finite() && total >= 0.0 {
        Ok(total)
    } else {
        Err(Error::out_of_range(
            "clv_extended: discounted expected transactions overflow binary64 range",
        ))
    }
}

// ---------------------------------------------------------------------------
// Section 5: BG/NBD DERT & Combined BG/NBD + Gamma-Gamma Residual CLV
// ---------------------------------------------------------------------------

/// Finite-horizon discrete-period discounted expected residual transactions for BG/NBD:
///
/// `sum_{t=1}^{H} (1 + d)^{-t} * (E[X(t) | x, t_x, T] - E[X(t - 1) | x, t_x, T])`,
///
/// evaluated via Abel summation with [`crate::bgnbd::Predictor`] and Neumaier compensated
/// summation (Fader, Hardie & Lee 2005).
///
/// At `rate_per_period == 0.0`, equals [`crate::bgnbd::predict`]`(p, h, H as f64)?.expected_purchases`.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid BG/NBD parameters, history, or negative
/// discount rate; [`crate::ErrorKind::WorkLimit`] when `horizon_periods > MAX_DISCRETE_HORIZON`;
/// [`crate::ErrorKind::OutOfRange`] when discounted terms or sums overflow binary64; and
/// propagates any evaluation error (such as [`crate::ErrorKind::InsufficientPrecision`] or
/// [`crate::ErrorKind::OutOfRange`]) from [`crate::bgnbd::Predictor`].
pub fn bgnbd_discounted_transactions_horizon(
    p: bgnbd::Parameters,
    h: bgnbd::History,
    rate_per_period: f64,
    horizon_periods: u32,
) -> Result<f64, Error> {
    validate_nonnegative_discount_rate(rate_per_period)?;
    if horizon_periods > MAX_DISCRETE_HORIZON {
        return Err(Error::work_limit(
            "clv_extended: horizon_periods exceeds MAX_DISCRETE_HORIZON",
        ));
    }
    let mut predictor = bgnbd::Predictor::new(p, h)?;
    if horizon_periods == 0 {
        return Ok(0.0);
    }
    if rate_per_period == 0.0 {
        return Ok(predictor
            .predict(f64::from(horizon_periods))?
            .expected_purchases);
    }

    let log_one_plus_d = rate_per_period.ln_1p();
    let one_minus_v = rate_per_period / (1.0 + rate_per_period);
    let mut interior = NeumaierSum::default();

    const LANES: usize = bgnbd::LANES;
    let mut t_cur: u32 = 1;
    let mut h_buf = [0.0_f64; LANES];
    let mut out_buf: [Result<bgnbd::Prediction, Error>; LANES] =
        std::array::from_fn(|_| Err(Error::invalid("uninitialized")));

    while t_cur < horizon_periods {
        let count = usize::try_from(horizon_periods - t_cur)
            .unwrap_or(LANES)
            .min(LANES);
        for (l, slot) in h_buf.iter_mut().take(count).enumerate() {
            *slot = f64::from(t_cur + l as u32);
        }
        predictor.predict_lanes(&h_buf, count, &mut out_buf);
        for (l, res) in out_buf.iter().take(count).enumerate() {
            let e_t = (*res)?.expected_purchases;
            let df_t = (-f64::from(t_cur + l as u32) * log_one_plus_d).exp();
            let term = df_t * e_t;
            if !term.is_finite() {
                return Err(Error::out_of_range(
                    "clv_extended: discounted transaction term overflows binary64 range",
                ));
            }
            interior.add(term);
        }
        t_cur += count as u32;
    }

    let e_h = predictor
        .predict(f64::from(horizon_periods))?
        .expected_purchases;
    let df_h = (-f64::from(horizon_periods) * log_one_plus_d).exp();
    let total = df_h * e_h + one_minus_v * interior.total();
    if total.is_finite() && total >= 0.0 {
        Ok(total)
    } else {
        Err(Error::out_of_range(
            "clv_extended: discounted expected transactions overflow binary64 range",
        ))
    }
}

/// Infinite-horizon continuous-time discounted expected residual transactions (DERT) for BG/NBD
/// at continuous discount rate `continuous_rate` (`delta > 0`):
///
/// `DERT = int_0^inf e^{-delta * t} dE[X(t)] = delta * int_0^inf e^{-delta * t} E[X(t)] dt`
/// `     = int_0^inf e^{-u} E[X(u / delta)] du`.
///
/// Evaluates the Laplace integral over `u = delta * t` using adaptive nested exp-sinh
/// double-exponential quadrature (`u(s) = exp((pi / 2) * sinh(s))`) backed by
/// [`crate::bgnbd::Predictor`]. If a long-horizon prediction loses precision, the
/// integral can instead use the discounted purchase intensity directly. Both
/// forms apply when `a <= 1` and undiscounted lifetime purchases diverge.
///
/// A probability of being active that rounds to zero gives zero.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid BG/NBD parameters, history, or
/// nonpositive/nonfinite `continuous_rate`; [`crate::ErrorKind::OutOfRange`] when
/// `alpha + observed_age`, a quadrature horizon, an integrand term, or the integral overflows
/// binary64; [`crate::ErrorKind::InsufficientPrecision`] if quadrature does not converge within
/// the refinement cap; and propagates any non-negligible evaluation error from
/// [`crate::bgnbd::Predictor`].
pub fn bgnbd_dert_continuous(
    p: bgnbd::Parameters,
    h: bgnbd::History,
    continuous_rate: f64,
) -> Result<f64, Error> {
    if !continuous_rate.is_finite() || continuous_rate <= 0.0 {
        return Err(Error::invalid(
            "clv_extended: continuous_rate must be finite and strictly positive",
        ));
    }
    let mut predictor = bgnbd::Predictor::new(p, h)?;
    let alive = predictor.probability_active();
    if alive == 0.0 {
        return Ok(0.0);
    }
    let alpha_plus_t = p.alpha + h.observed_age;
    if !alpha_plus_t.is_finite() || alpha_plus_t <= 0.0 {
        return Err(Error::out_of_range(
            "clv_extended: BG/NBD alpha + observed_age exceeds binary64 range",
        ));
    }
    // Exact global upper bound: E[X(t)] <= P(alive) * ((r + x) / (alpha + T)) * t for all t >= 0,
    // and when a > 1, E[X(t)] <= P(alive) * (a + b + x - 1) / (a - 1).
    let x = f64::from(h.repeat_purchases);
    let linear_rate_bound = alive * (p.r + x) / alpha_plus_t;
    let infinite_ceiling = if p.a > 1.0 {
        alive * (p.a + p.b + x - 1.0) / (p.a - 1.0)
    } else {
        f64::INFINITY
    };

    let result = discounted_count_integral(
        &mut predictor,
        continuous_rate,
        linear_rate_bound,
        infinite_ceiling,
    );
    let Err(err) = result else { return result };
    let shape = p.r + x;
    let b = p.b + x;
    // Keep the alternative within the tested range of the beta power
    // quadrature, up to 45 discount time constants.
    if err.kind() != crate::ErrorKind::InsufficientPrecision
        || !(0.05..=1000.0).contains(&p.a)
        || !(0.05..=1000.0).contains(&b)
        || shape > 99.0
        || 45.0 / continuous_rate / alpha_plus_t > 1e6
        || !linear_rate_bound.is_normal()
    {
        return Err(err);
    }

    // Conditional on activity, Gamma(shape, alpha + T) purchase rates
    // give intensity shape/(alpha+T) * E[(1 + P t/(alpha+T))^(-shape-1)]
    // with P ~ Beta(a, b+x). This avoids the cumulative hypergeometric series.
    let integrate = |n| {
        crate::bgnbd_complaints::discounted_survival_integral(
            shape,
            alpha_plus_t,
            p.a,
            b,
            continuous_rate,
            n,
        )
        .map(|v| v * linear_rate_bound)
    };
    if let (Ok(coarse), Ok(fine)) = (integrate(32), integrate(64))
        && fine > 0.0
        && fine.is_finite()
        && (coarse - fine).abs() <= QUADRATURE_REL_TOL * fine
        && fine
            <= (linear_rate_bound / continuous_rate).min(infinite_ceiling)
                * (1.0 + QUADRATURE_REL_TOL)
    {
        return Ok(fine);
    }
    Err(err)
}

fn discounted_count_integral(
    predictor: &mut bgnbd::Predictor,
    continuous_rate: f64,
    linear_rate_bound: f64,
    infinite_ceiling: f64,
) -> Result<f64, Error> {
    #[derive(Clone, Copy)]
    struct NodeSpec {
        s: f64,
        t: f64,
        neg_exp_u: f64,
        jac: f64,
        upper_integrand: f64,
    }

    // Prepare quadrature node metadata before batching predictor calls via predict_lanes.
    let prep_node = |s: f64, peak: f64| -> Result<Option<NodeSpec>, Error> {
        let sinh_s = s.sinh();
        let arg = FRAC_PI_2 * sinh_s;
        if !(-700.0..=6.62).contains(&arg) {
            return Ok(None);
        }
        let u = arg.exp();
        let neg_exp_u = (-u).exp();
        if neg_exp_u == 0.0 || u == 0.0 {
            return Ok(None);
        }
        let jac = FRAC_PI_2 * s.cosh() * u;
        let t = u / continuous_rate;
        if !t.is_finite() {
            return if peak > 0.0
                && neg_exp_u * infinite_ceiling * jac < QUADRATURE_TAIL_CUTOFF * peak
            {
                Ok(None)
            } else {
                Err(Error::out_of_range(
                    "clv_extended: BG/NBD continuous DERT quadrature horizon overflows binary64",
                ))
            };
        }
        let e_upper = (linear_rate_bound * t).min(infinite_ceiling);
        let upper_integrand = neg_exp_u * e_upper * jac;
        if peak > 0.0 && upper_integrand < QUADRATURE_TAIL_CUTOFF * peak {
            return Ok(None);
        }
        Ok(Some(NodeSpec {
            s,
            t,
            neg_exp_u,
            jac,
            upper_integrand,
        }))
    };

    // Level 0: step h = 0.5, starting from s = 0 (included in the positive-tail batch) and
    // scanning both tails.
    let mut h_step = 0.5_f64;
    let mut peak = 0.0_f64;
    let mut sum_acc = NeumaierSum::default();

    const LANES: usize = bgnbd::LANES;

    let scan_tail = |predictor: &mut bgnbd::Predictor,
                     sign: f64,
                     step: f64,
                     stride: usize,
                     start_idx: usize,
                     peak: &mut f64,
                     acc: &mut NeumaierSum|
     -> Result<(), Error> {
        let mut idx = start_idx;
        let mut below_streak = 0_u32;
        let mut specs = [NodeSpec {
            s: 0.0,
            t: 0.0,
            neg_exp_u: 0.0,
            jac: 0.0,
            upper_integrand: 0.0,
        }; LANES];
        let mut h_buf = [0.0_f64; LANES];
        let mut out_buf: [Result<bgnbd::Prediction, Error>; LANES] =
            std::array::from_fn(|_| Err(Error::invalid("uninitialized")));

        loop {
            let mut batch_len = 0usize;
            let mut hit_end = false;
            while batch_len < LANES {
                if idx > 100_000 {
                    return Err(Error::precision(
                        "clv_extended: BG/NBD continuous DERT quadrature tail did not decay within limit",
                    ));
                }
                let s = sign * (idx as f64) * step;
                match prep_node(s, *peak)? {
                    Some(spec) => {
                        specs[batch_len] = spec;
                        h_buf[batch_len] = spec.t;
                        batch_len += 1;
                        idx += stride;
                    }
                    None => {
                        hit_end = true;
                        break;
                    }
                }
            }
            if batch_len == 0 {
                break;
            }
            predictor.predict_lanes(&h_buf, batch_len, &mut out_buf);
            let mut stopped_early = false;
            for l in 0..batch_len {
                let spec = specs[l];
                // Re-check exact tail cutoff against any peak growth from earlier nodes in this batch.
                if *peak > 0.0 && spec.upper_integrand < QUADRATURE_TAIL_CUTOFF * *peak {
                    stopped_early = true;
                    break;
                }
                let val = if spec.t == 0.0 {
                    0.0
                } else {
                    match out_buf[l] {
                        Ok(pred) => {
                            let v = spec.neg_exp_u * pred.expected_purchases * spec.jac;
                            if v.is_finite() {
                                v
                            } else {
                                return Err(Error::out_of_range(
                                    "clv_extended: BG/NBD continuous DERT integrand overflows binary64",
                                ));
                            }
                        }
                        Err(err) => {
                            if spec.s > 0.0 && *peak > 0.0 && spec.upper_integrand < 1e-15 * *peak {
                                stopped_early = true;
                                break;
                            }
                            return Err(err);
                        }
                    }
                };
                if val > *peak {
                    *peak = val;
                }
                acc.add(val);
                if *peak > 0.0 && val < QUADRATURE_TAIL_CUTOFF * *peak {
                    below_streak += 1;
                    if below_streak >= 3 {
                        stopped_early = true;
                        break;
                    }
                } else {
                    below_streak = 0;
                }
            }
            if stopped_early || hit_end {
                break;
            }
        }
        Ok(())
    };

    scan_tail(predictor, 1.0, h_step, 1, 0, &mut peak, &mut sum_acc)?;
    scan_tail(predictor, -1.0, h_step, 1, 1, &mut peak, &mut sum_acc)?;

    let mut prev_est = h_step * sum_acc.total();
    let mut prev_prev_est = f64::NAN;

    for level in 1..=MAX_QUADRATURE_LEVEL {
        h_step *= 0.5;
        let mut odd_acc = NeumaierSum::default();
        scan_tail(predictor, 1.0, h_step, 2, 1, &mut peak, &mut odd_acc)?;
        scan_tail(predictor, -1.0, h_step, 2, 1, &mut peak, &mut odd_acc)?;

        let est = 0.5 * prev_est + h_step * odd_acc.total();
        if !est.is_finite() {
            return Err(Error::out_of_range(
                "clv_extended: BG/NBD continuous DERT overflows binary64 range",
            ));
        }
        if level >= 3 {
            let scale = est.abs().max(f64::MIN_POSITIVE);
            let diff1 = (est - prev_est).abs();
            let diff2 = (prev_est - prev_prev_est).abs();
            if diff1 <= QUADRATURE_REL_TOL * scale && diff2 <= 1e-8 * scale {
                return Ok(est);
            }
        }
        prev_prev_est = prev_est;
        prev_est = est;
    }

    Err(Error::precision(
        "clv_extended: BG/NBD continuous DERT quadrature did not reach target precision",
    ))
}

/// Discounted expected residual transactions (DERT) for BG/NBD over either a finite
/// discrete-period horizon or an infinite continuous-time horizon.
///
/// Dispatches to [`bgnbd_discounted_transactions_horizon`] or [`bgnbd_dert_continuous`].
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid BG/NBD parameters, history, or discount
/// rate; [`crate::ErrorKind::WorkLimit`] when a discrete horizon exceeds
/// [`MAX_DISCRETE_HORIZON`]; [`crate::ErrorKind::OutOfRange`] on floating-point overflow; and
/// [`crate::ErrorKind::InsufficientPrecision`] if BG/NBD evaluation or quadrature cannot achieve
/// target precision.
pub fn bgnbd_dert(
    p: bgnbd::Parameters,
    h: bgnbd::History,
    horizon: DiscountedHorizon,
) -> Result<f64, Error> {
    match horizon {
        DiscountedHorizon::DiscreteFinite {
            rate_per_period,
            periods,
        } => bgnbd_discounted_transactions_horizon(p, h, rate_per_period, periods),
        DiscountedHorizon::ContinuousInfinite { continuous_rate } => {
            bgnbd_dert_continuous(p, h, continuous_rate)
        }
    }
}

/// Combined BG/NBD + Gamma-Gamma discounted residual CLV (Fader, Hardie & Lee 2005), with
/// explicit zero-repeat spend fallback when `h.repeat_purchases == 0`.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid BG/NBD, Gamma-Gamma, discount, margin,
/// or spend inputs; [`crate::ErrorKind::WorkLimit`] when a discrete horizon exceeds
/// [`MAX_DISCRETE_HORIZON`]; [`crate::ErrorKind::NotConvergent`] when the required Gamma-Gamma
/// mean does not exist (`p * x + q <= 1` or `q <= 1` for [`ZeroRepeatFallback::PriorMean`]);
/// [`crate::ErrorKind::InsufficientPrecision`] if BG/NBD evaluation or quadrature cannot achieve
/// target precision; [`crate::ErrorKind::OutOfRange`] on overflow; and
/// [`crate::ErrorKind::BelowNormal`] when a nonzero product underflows below `f64::MIN_POSITIVE`
/// in [`crate::clv::discounted_transactions_value`].
pub fn bgnbd_clv(
    p: bgnbd::Parameters,
    h: bgnbd::History,
    horizon: DiscountedHorizon,
    spend: &SpendMarginSpec,
) -> Result<ResidualClv, Error> {
    let dert = bgnbd_dert(p, h, horizon)?;
    combine_residual_clv(dert, h.repeat_purchases, spend)
}

// ---------------------------------------------------------------------------
// Section 6: Pareto/NBD DERT & Combined Pareto/NBD + Gamma-Gamma Residual CLV
// ---------------------------------------------------------------------------

/// Finite-horizon discrete-period discounted expected residual transactions for Pareto/NBD:
///
/// `sum_{t=1}^{H} (1 + d)^{-t} * (E[X(t) | x, t_x, T] - E[X(t - 1) | x, t_x, T])`,
///
/// evaluated via Abel summation using [`crate::pareto_nbd::predict`].
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid Pareto/NBD parameters, history, or
/// negative discount rate; [`crate::ErrorKind::WorkLimit`] when
/// `horizon_periods > MAX_DISCRETE_HORIZON`; [`crate::ErrorKind::OutOfRange`] on arithmetic
/// overflow; and propagates any numerical-support or evaluation error (including
/// [`crate::ErrorKind::BelowNormal`] or [`crate::ErrorKind::InsufficientPrecision`]) from
/// [`crate::pareto_nbd::predict`].
pub fn pareto_nbd_discounted_transactions_horizon(
    p: pareto_nbd::Parameters,
    h: pareto_nbd::History,
    rate_per_period: f64,
    horizon_periods: u32,
) -> Result<f64, Error> {
    validate_nonnegative_discount_rate(rate_per_period)?;
    if horizon_periods > MAX_DISCRETE_HORIZON {
        return Err(Error::work_limit(
            "clv_extended: horizon_periods exceeds MAX_DISCRETE_HORIZON",
        ));
    }
    // Validate p, h and numerical support even when horizon_periods == 0.
    let _ = pareto_nbd::predict(p, h, 0.0)?;
    if horizon_periods == 0 {
        return Ok(0.0);
    }
    abel_discrete_discounted_sum(rate_per_period, horizon_periods, |t| {
        Ok(pareto_nbd::predict(p, h, f64::from(t))?.expected_purchases)
    })
}

/// Discounted expected residual transactions (DERT) for Pareto/NBD over either a finite
/// discrete-period horizon or an infinite continuous-time horizon (Fader, Hardie & Lee 2005).
///
/// Dispatches to [`pareto_nbd_discounted_transactions_horizon`] or
/// [`crate::pareto_nbd::discounted_expected_purchases`].
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid Pareto/NBD parameters, history, or
/// discount rate; [`crate::ErrorKind::WorkLimit`] when a discrete horizon exceeds
/// [`MAX_DISCRETE_HORIZON`]; [`crate::ErrorKind::OutOfRange`] on overflow or out-of-range
/// `delta * (beta + T)`; [`crate::ErrorKind::InsufficientPrecision`] when the Pareto/NBD error
/// bound exceeds tolerance; and [`crate::ErrorKind::BelowNormal`] when a positive probability or
/// expectation underflows in [`crate::pareto_nbd::predict`].
pub fn pareto_nbd_dert(
    p: pareto_nbd::Parameters,
    h: pareto_nbd::History,
    horizon: DiscountedHorizon,
) -> Result<f64, Error> {
    match horizon {
        DiscountedHorizon::DiscreteFinite {
            rate_per_period,
            periods,
        } => pareto_nbd_discounted_transactions_horizon(p, h, rate_per_period, periods),
        DiscountedHorizon::ContinuousInfinite { continuous_rate } => {
            pareto_nbd::discounted_expected_purchases(p, h, continuous_rate)
        }
    }
}

/// Combined Pareto/NBD + Gamma-Gamma discounted residual CLV (Fader, Hardie & Lee 2005), with
/// explicit zero-repeat spend fallback when `h.repeat_purchases == 0`.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid Pareto/NBD, Gamma-Gamma, discount,
/// margin, or spend inputs; [`crate::ErrorKind::WorkLimit`] when a discrete horizon exceeds
/// [`MAX_DISCRETE_HORIZON`]; [`crate::ErrorKind::NotConvergent`] when the required Gamma-Gamma
/// mean does not exist; [`crate::ErrorKind::InsufficientPrecision`] when Pareto/NBD cannot bound
/// precision; [`crate::ErrorKind::OutOfRange`] on overflow; and [`crate::ErrorKind::BelowNormal`]
/// when a nonzero value underflows below `f64::MIN_POSITIVE` in [`crate::pareto_nbd::predict`] or
/// [`crate::clv::discounted_transactions_value`].
pub fn pareto_nbd_clv(
    p: pareto_nbd::Parameters,
    h: pareto_nbd::History,
    horizon: DiscountedHorizon,
    spend: &SpendMarginSpec,
) -> Result<ResidualClv, Error> {
    let dert = pareto_nbd_dert(p, h, horizon)?;
    combine_residual_clv(dert, h.repeat_purchases, spend)
}

// ---------------------------------------------------------------------------
// Section 7: BG/CNBD-k DERT & Combined BG/CNBD-k + Gamma-Gamma Residual CLV
// ---------------------------------------------------------------------------

/// Finite-horizon discrete-period discounted expected residual transactions for the BG/CNBD-k
/// model of Reutterer, Platzer & Schröder (2021), which defines no discounted value; the
/// discounting below is this crate's:
///
/// `sum_{t=1}^{H} (1 + d)^{-t} * (E[Y(t) | x, t_x, T] - E[Y(t - 1) | x, t_x, T])`,
///
/// evaluated via Abel summation using [`crate::bgcnbdk::expected_purchases`]. At `k = 1`,
/// agrees with [`bgnbd_discounted_transactions_horizon`] up to rounding.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid BG/CNBD-k parameters, history, or
/// negative discount rate; [`crate::ErrorKind::WorkLimit`] when
/// `horizon_periods > MAX_DISCRETE_HORIZON` or `params.k > bgcnbdk::MAX_K`;
/// [`crate::ErrorKind::OutOfRange`] on arithmetic overflow; and propagates any evaluation error
/// (such as [`crate::ErrorKind::InsufficientPrecision`]) from
/// [`crate::bgcnbdk::expected_purchases`].
pub fn bgcnbdk_discounted_transactions_horizon(
    params: &bgcnbdk::BgCnbdKParams,
    history: &bgcnbdk::CustomerHistory,
    rate_per_period: f64,
    horizon_periods: u32,
) -> Result<f64, Error> {
    validate_nonnegative_discount_rate(rate_per_period)?;
    if horizon_periods > MAX_DISCRETE_HORIZON {
        return Err(Error::work_limit(
            "clv_extended: horizon_periods exceeds MAX_DISCRETE_HORIZON",
        ));
    }
    // Validate params and history even when horizon_periods == 0.
    let _ = bgcnbdk::expected_purchases(params, history.x, history.tx, history.t, 0.0)?;
    if horizon_periods == 0 {
        return Ok(0.0);
    }
    abel_discrete_discounted_sum(rate_per_period, horizon_periods, |t| {
        bgcnbdk::expected_purchases(params, history.x, history.tx, history.t, f64::from(t))
    })
}

/// Combined BG/CNBD-k + Gamma-Gamma finite-horizon discounted residual CLV (BG/CNBD-k model:
/// Reutterer, Platzer & Schröder 2021, who give no value formula; Fader, Hardie & Lee 2005), with
/// explicit zero-repeat spend fallback when `history.x == 0`.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid BG/CNBD-k, Gamma-Gamma, discount,
/// margin, or spend inputs; [`crate::ErrorKind::WorkLimit`] when
/// `horizon_periods > MAX_DISCRETE_HORIZON` or `params.k > bgcnbdk::MAX_K`;
/// [`crate::ErrorKind::NotConvergent`] when the required Gamma-Gamma mean does not exist;
/// [`crate::ErrorKind::InsufficientPrecision`] if BG/CNBD-k evaluation cannot reach target
/// precision; [`crate::ErrorKind::OutOfRange`] on overflow; and [`crate::ErrorKind::BelowNormal`]
/// when a nonzero product underflows below `f64::MIN_POSITIVE` in
/// [`crate::clv::discounted_transactions_value`].
pub fn bgcnbdk_clv(
    params: &bgcnbdk::BgCnbdKParams,
    history: &bgcnbdk::CustomerHistory,
    rate_per_period: f64,
    horizon_periods: u32,
    spend: &SpendMarginSpec,
) -> Result<ResidualClv, Error> {
    let dert =
        bgcnbdk_discounted_transactions_horizon(params, history, rate_per_period, horizon_periods)?;
    combine_residual_clv(dert, history.x, spend)
}

// ---------------------------------------------------------------------------
// Section 8: BG/BB DERT & Combined BG/BB + Gamma-Gamma Residual CLV
// ---------------------------------------------------------------------------

/// Finite-horizon discrete-opportunity discounted expected residual transactions for BG/BB
/// (Fader, Hardie & Shang 2010):
///
/// `sum_{k=1}^{H} (1 + d)^{-k} * P(buy at opportunity n + k | history)`,
///
/// computed in `O(H)` time using the BG/BB opportunity recurrence anchored at
/// [`crate::bgbb::predict`]`(p, h, 1)` and accumulated with Neumaier compensated summation.
///
/// At `rate_per_period == 0.0`, agrees with [`crate::bgbb::predict`]`(p, h, H)?.expected_purchases`.
/// In the model, as `future_periods -> inf` for `rate_per_period > 0`, converges to
/// [`crate::bgbb::discounted_expected_purchases`].
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid BG/BB parameters, history, or negative
/// discount rate; [`crate::ErrorKind::WorkLimit`] if `future_periods > MAX_DISCRETE_HORIZON` or
/// the history exceeds BG/BB's work budget; and [`crate::ErrorKind::OutOfRange`] on nonfinite
/// arithmetic.
pub fn bgbb_discounted_transactions_horizon(
    p: bgbb::Parameters,
    h: bgbb::History,
    rate_per_period: f64,
    future_periods: u32,
) -> Result<f64, Error> {
    validate_nonnegative_discount_rate(rate_per_period)?;
    if future_periods > MAX_DISCRETE_HORIZON {
        return Err(Error::work_limit(
            "clv_extended: future_periods exceeds MAX_DISCRETE_HORIZON",
        ));
    }
    if future_periods == 0 {
        let _ = bgbb::predict(p, h, 0)?;
        return Ok(0.0);
    }
    // Anchored at opportunity n + 1 via bgbb::predict(p, h, 1), which validates p, h, and work.
    let first_expected = bgbb::predict(p, h, 1)?.expected_purchases;
    let z = 1.0 / (1.0 + rate_per_period);
    let n = f64::from(h.opportunities);
    let mut term = first_expected * z;
    let mut acc = NeumaierSum::default();
    acc.add(term);

    for k in 1..future_periods {
        let shift = n + f64::from(k);
        term *= ((p.delta + shift) / (p.gamma + p.delta + shift)) * z;
        if !term.is_finite() {
            return Err(Error::out_of_range(
                "clv_extended: BG/BB discounted term overflows binary64 range",
            ));
        }
        acc.add(term);
        if term == 0.0 {
            break;
        }
    }

    let total = acc.total();
    if total.is_finite() && total >= 0.0 {
        Ok(total)
    } else {
        Err(Error::out_of_range(
            "clv_extended: BG/BB discounted expected transactions overflow binary64 range",
        ))
    }
}

/// Combined BG/BB + Gamma-Gamma discounted residual CLV (Fader, Hardie & Shang 2010; Fader,
/// Hardie & Lee 2005), with explicit zero-repeat spend fallback when `h.repeat_purchases == 0`.
///
/// BG/BB counts the opportunities with a purchase, not the orders. Both spends in `spend` must be the amount per
/// opportunity with a purchase: two orders of 50 in one week are 100.
///
/// When `future_periods` is `None`, uses the infinite-horizon DERT from
/// [`crate::bgbb::discounted_expected_purchases`] (requiring `rate_per_period > 0`). When
/// `future_periods` is `Some(H)`, uses [`bgbb_discounted_transactions_horizon`] (allowing
/// `rate_per_period >= 0`).
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid BG/BB, Gamma-Gamma, discount, margin,
/// or spend inputs; [`crate::ErrorKind::WorkLimit`] when `future_periods` exceeds
/// [`MAX_DISCRETE_HORIZON`] or BG/BB exceeds its work or series-term cap;
/// [`crate::ErrorKind::NotConvergent`] when the required Gamma-Gamma mean does not exist;
/// [`crate::ErrorKind::InsufficientPrecision`] when `rate_per_period` is too small for BG/BB
/// infinite-horizon evaluation; [`crate::ErrorKind::OutOfRange`] on overflow; and
/// [`crate::ErrorKind::BelowNormal`] when a nonzero product underflows below `f64::MIN_POSITIVE`
/// in [`crate::clv::discounted_transactions_value`].
pub fn bgbb_clv(
    p: bgbb::Parameters,
    h: bgbb::History,
    rate_per_period: f64,
    future_periods: Option<u32>,
    spend: &SpendMarginSpec,
) -> Result<ResidualClv, Error> {
    let dert = match future_periods {
        None => bgbb::discounted_expected_purchases(p, h, rate_per_period)?.value,
        Some(periods) => bgbb_discounted_transactions_horizon(p, h, rate_per_period, periods)?,
    };
    combine_residual_clv(dert, h.repeat_purchases, spend)
}

// ---------------------------------------------------------------------------
// Section 9: sBG Contractual Cohort & Residual Discounted CLV
// ---------------------------------------------------------------------------

/// Valuation timing point for sBG contractual customer lifetime value (Fader & Hardie 2007, 2010).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SbgValuationPoint {
    /// Standing just before the initial acquisition payment (`t = 0`): counts the initial payment
    /// undiscounted (`S(0) = 1`) plus all discounted renewals `sum_{t >= 0} S(t) / (1 + d)^t`.
    BeforeAcquisition,
    /// Standing immediately after the initial payment (`t = 0`): excludes the initial payment and
    /// discounts renewal `t >= 1` by `(1 + d)^{-t}`.
    AfterAcquisition,
    /// Standing just before renewal decision `n` (`n >= 1`, customer has completed `n - 1`
    /// renewals): counts renewal `n` with conditional probability `S(n) / S(n - 1)` undiscounted
    /// and later renewals `n + k` discounted by `(1 + d)^{-k}`.
    BeforeRenewal(u32),
    /// Standing immediately after payment of renewal `n` (`n >= 1`): excludes renewal `n` and
    /// discounts renewal `n + k` (`k >= 1`) by `(1 + d)^{-k}`.
    AfterRenewal(u32),
}

/// Output of [`sbg_clv`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SbgClvResult {
    /// Discounted expected number of unit payments from the chosen [`SbgValuationPoint`].
    pub discounted_periods: f64,
    /// Gross CLV (`(margin - retention_cost) * discounted_periods`), before acquisition cost.
    pub gross_clv: f64,
    /// Net CLV (`gross_clv - acquisition_cost`).
    pub net_clv: f64,
}

/// Computes infinite-horizon discounted CLV or residual CLV under the shifted-Beta-Geometric
/// (sBG) contractual retention model (Fader & Hardie 2007, 2010).
///
/// Uses [`crate::sbg::discounted_lifetime`] and [`crate::sbg::discounted_remaining_lifetime`] for
/// certified precision across all four valuation points in [`SbgValuationPoint`].
///
/// `acquisition_cost` is subtracted at every valuation point. For a customer who is already there it is spent: give
/// 0.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] for invalid sBG parameters, negative or nonfinite
/// `rate_per_period`, nonfinite `margin`, negative costs, or renewal index `0` in
/// [`SbgValuationPoint::BeforeRenewal`] / [`SbgValuationPoint::AfterRenewal`];
/// [`crate::ErrorKind::OutOfRange`] on overflow (including `AfterRenewal(u32::MAX)`); and
/// propagates convergence, precision, or work-limit errors from [`crate::sbg`].
pub fn sbg_clv(
    p: sbg::Parameters,
    rate_per_period: f64,
    point: SbgValuationPoint,
    margin: f64,
    retention_cost: f64,
    acquisition_cost: f64,
) -> Result<SbgClvResult, Error> {
    p.validate()?;
    validate_nonnegative_discount_rate(rate_per_period)?;
    if !margin.is_finite() {
        return Err(Error::invalid("clv_extended: sBG margin must be finite"));
    }
    validate_nonnegative_cost(
        retention_cost,
        "clv_extended: sBG retention_cost must be finite and nonnegative",
    )?;
    validate_nonnegative_cost(
        acquisition_cost,
        "clv_extended: sBG acquisition_cost must be finite and nonnegative",
    )?;

    let discounted_periods = match point {
        SbgValuationPoint::BeforeAcquisition => sbg::discounted_lifetime(p, rate_per_period)?.value,
        SbgValuationPoint::AfterAcquisition => {
            sbg::discounted_remaining_lifetime(p, rate_per_period, 1)?.value
                / (1.0 + rate_per_period)
        }
        SbgValuationPoint::BeforeRenewal(n) => {
            if n == 0 {
                return Err(Error::invalid(
                    "clv_extended: sBG renewal period n must be at least 1",
                ));
            }
            sbg::discounted_remaining_lifetime(p, rate_per_period, n)?.value
        }
        SbgValuationPoint::AfterRenewal(n) => {
            if n == 0 {
                return Err(Error::invalid(
                    "clv_extended: sBG renewal period n must be at least 1",
                ));
            }
            let next_n = n.checked_add(1).ok_or_else(|| {
                Error::out_of_range("clv_extended: sBG renewal period n + 1 overflows u32")
            })?;
            sbg::discounted_remaining_lifetime(p, rate_per_period, next_n)?.value
                / (1.0 + rate_per_period)
        }
    };

    let net_period_margin = margin - retention_cost;
    let gross_clv = net_period_margin * discounted_periods;
    let net_clv = gross_clv - acquisition_cost;
    if !discounted_periods.is_finite() || !gross_clv.is_finite() || !net_clv.is_finite() {
        return Err(Error::out_of_range(
            "clv_extended: sBG CLV overflows binary64 range",
        ));
    }

    Ok(SbgClvResult {
        discounted_periods,
        gross_clv,
        net_clv,
    })
}

/// Infinite-horizon cohort valuation summary returned by [`sbg_cohort_value`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SbgCohortValue {
    /// Initial cohort size (number of acquired customers).
    pub cohort_size: f64,
    /// Discounted expected lifetime payments per acquired customer (`BeforeAcquisition`).
    pub per_customer_discounted_periods: f64,
    /// Gross CLV per acquired customer, before acquisition cost.
    pub per_customer_gross_clv: f64,
    /// Net CLV per acquired customer (`per_customer_gross_clv - acquisition_cost`).
    pub per_customer_net_clv: f64,
    /// Total gross cohort value (`cohort_size * per_customer_gross_clv`).
    pub total_gross_value: f64,
    /// Total cohort acquisition cost (`cohort_size * acquisition_cost`).
    pub total_acquisition_cost: f64,
    /// Total net cohort value (`total_gross_value - total_acquisition_cost`).
    pub total_net_value: f64,
}

/// Computes infinite-horizon cohort valuation for a cohort of `cohort_size` newly acquired
/// customers under the sBG retention model (standing just before acquisition, Fader & Hardie
/// 2010).
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] if `cohort_size` is not finite or is negative, or
/// if any argument fails [`sbg_clv`] validation; [`crate::ErrorKind::NotConvergent`],
/// [`crate::ErrorKind::InsufficientPrecision`], or [`crate::ErrorKind::WorkLimit`] when
/// propagated from [`sbg_clv`] and [`crate::sbg`]; and [`crate::ErrorKind::OutOfRange`] on
/// overflow.
pub fn sbg_cohort_value(
    p: sbg::Parameters,
    rate_per_period: f64,
    cohort_size: f64,
    margin: f64,
    retention_cost: f64,
    acquisition_cost: f64,
) -> Result<SbgCohortValue, Error> {
    if !cohort_size.is_finite() || cohort_size < 0.0 {
        return Err(Error::invalid(
            "clv_extended: cohort_size must be finite and nonnegative",
        ));
    }
    let per = sbg_clv(
        p,
        rate_per_period,
        SbgValuationPoint::BeforeAcquisition,
        margin,
        retention_cost,
        acquisition_cost,
    )?;
    let total_gross_value = cohort_size * per.gross_clv;
    let total_acquisition_cost = cohort_size * acquisition_cost;
    let total_net_value = cohort_size * per.net_clv;
    if !total_gross_value.is_finite()
        || !total_acquisition_cost.is_finite()
        || !total_net_value.is_finite()
    {
        return Err(Error::out_of_range(
            "clv_extended: sBG cohort value overflows binary64 range",
        ));
    }
    Ok(SbgCohortValue {
        cohort_size,
        per_customer_discounted_periods: per.discounted_periods,
        per_customer_gross_clv: per.gross_clv,
        per_customer_net_clv: per.net_clv,
        total_gross_value,
        total_acquisition_cost,
        total_net_value,
    })
}

/// Period-level margin and retention-cost input for [`sbg_cohort_cashflows`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SbgPeriodSpec {
    /// Contribution margin earned per active customer in this period (may be negative).
    pub margin: f64,
    /// Retention cost incurred per active customer in this period (`>= 0`).
    pub retention_cost: f64,
}

/// One period's row in [`SbgCohortCashflowsResult`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SbgPeriodCashflow {
    /// Zero-based period index (`0` is acquisition, `t >= 1` is renewal `t`).
    pub period: usize,
    /// Cohort survival probability `S(t)` under sBG (`S(0) = 1`).
    pub survival_probability: f64,
    /// Conditional retention probability `r(t) = (beta + t - 1) / (alpha + beta + t - 1)` for
    /// `t >= 1`, or `None` at `t = 0`.
    pub conditional_retention: Option<f64>,
    /// Expected number of active customers `cohort_size * S(t)`.
    pub expected_active: f64,
    /// Discount factor `(1 + d)^{-t}`.
    pub discount_factor: f64,
    /// Expected undiscounted cohort net cash flow `expected_active * (margin_t - retention_cost_t)`.
    pub expected_net_cashflow: f64,
    /// Discounted expected cohort net cash flow `discount_factor * expected_net_cashflow`.
    pub discounted_cashflow: f64,
    /// Cumulative gross cohort value through period `t` (compensated sum).
    pub cumulative_gross_value: f64,
}

/// Full period-by-period cohort cash-flow schedule returned by [`sbg_cohort_cashflows`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SbgCohortCashflowsResult {
    /// Initial cohort size.
    pub cohort_size: f64,
    /// Period-by-period cohort survival, active counts, cash flows, and cumulative value.
    pub periods: Vec<SbgPeriodCashflow>,
    /// Total discounted gross cohort value over the finite horizon `0..H`.
    pub finite_gross_value: f64,
    /// Total cohort acquisition cost (`cohort_size * acquisition_cost`).
    pub total_acquisition_cost: f64,
    /// Net finite-horizon cohort value (`finite_gross_value - total_acquisition_cost`).
    pub finite_net_value: f64,
}

/// Computes a period-by-period discounted cohort value table for `H = period_specs.len()` periods
/// (`t = 0..H`) under the sBG retention model, supporting arbitrary time-varying margins and
/// retention costs (Fader & Hardie 2007, 2010).
///
/// Period `t = 0` represents initial acquisition (`S(0) = 1`, discount factor `1`); each
/// subsequent period `t >= 1` multiplies survival by the sBG conditional retention rate
/// `r(t) = (beta + t - 1) / (alpha + beta + t - 1)` and discounts by `(1 + rate_per_period)^{-t}`.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::WorkLimit`] if `period_specs.len() > MAX_SCHEDULE_PERIODS`;
/// [`crate::ErrorKind::InvalidInput`] for invalid sBG parameters, negative or nonfinite
/// `rate_per_period`, `cohort_size`, `acquisition_cost`, or period costs, or nonfinite period
/// margins; and [`crate::ErrorKind::OutOfRange`] on overflow.
pub fn sbg_cohort_cashflows(
    p: sbg::Parameters,
    rate_per_period: f64,
    cohort_size: f64,
    period_specs: &[SbgPeriodSpec],
    acquisition_cost: f64,
) -> Result<SbgCohortCashflowsResult, Error> {
    p.validate()?;
    validate_nonnegative_discount_rate(rate_per_period)?;
    if !cohort_size.is_finite() || cohort_size < 0.0 {
        return Err(Error::invalid(
            "clv_extended: cohort_size must be finite and nonnegative",
        ));
    }
    if period_specs.len() > MAX_SCHEDULE_PERIODS {
        return Err(Error::work_limit(
            "clv_extended: sBG cohort horizon exceeds MAX_SCHEDULE_PERIODS",
        ));
    }
    validate_nonnegative_cost(
        acquisition_cost,
        "clv_extended: acquisition_cost must be finite and nonnegative",
    )?;
    for spec in period_specs {
        if !spec.margin.is_finite() {
            return Err(Error::invalid("clv_extended: period margin must be finite"));
        }
        validate_nonnegative_cost(
            spec.retention_cost,
            "clv_extended: period retention_cost must be finite and nonnegative",
        )?;
    }

    let log_one_plus_d = rate_per_period.ln_1p();
    let mut rows = Vec::with_capacity(period_specs.len());
    let mut survival = 1.0_f64;
    let mut acc = NeumaierSum::default();

    for (t, spec) in period_specs.iter().enumerate() {
        let cond_ret = if t == 0 {
            None
        } else {
            let tm1 = (t - 1) as f64;
            let num = p.beta + tm1;
            let den = (p.alpha + p.beta) + tm1;
            if !num.is_finite() || !den.is_finite() || den <= 0.0 {
                return Err(Error::out_of_range(
                    "clv_extended: sBG retention parameters overflow binary64 range",
                ));
            }
            let r_t = num / den;
            survival *= r_t;
            Some(r_t)
        };
        let expected_active = cohort_size * survival;
        let discount_factor = if rate_per_period == 0.0 {
            1.0
        } else {
            (-(t as f64) * log_one_plus_d).exp()
        };
        let expected_net_cashflow = expected_active * (spec.margin - spec.retention_cost);
        let discounted_cashflow = discount_factor * expected_net_cashflow;
        if !expected_active.is_finite()
            || !discount_factor.is_finite()
            || !expected_net_cashflow.is_finite()
            || !discounted_cashflow.is_finite()
        {
            return Err(Error::out_of_range(
                "clv_extended: sBG cohort cash flow overflows binary64 range",
            ));
        }
        acc.add(discounted_cashflow);
        let cumulative_gross_value = acc.total();
        if !cumulative_gross_value.is_finite() {
            return Err(Error::out_of_range(
                "clv_extended: cumulative sBG cohort value overflows binary64 range",
            ));
        }
        rows.push(SbgPeriodCashflow {
            period: t,
            survival_probability: survival,
            conditional_retention: cond_ret,
            expected_active,
            discount_factor,
            expected_net_cashflow,
            discounted_cashflow,
            cumulative_gross_value,
        });
    }

    let finite_gross_value = acc.total();
    let total_acquisition_cost = cohort_size * acquisition_cost;
    let finite_net_value = finite_gross_value - total_acquisition_cost;
    if !finite_gross_value.is_finite()
        || !total_acquisition_cost.is_finite()
        || !finite_net_value.is_finite()
    {
        return Err(Error::out_of_range(
            "clv_extended: total sBG cohort value overflows binary64 range",
        ));
    }

    Ok(SbgCohortCashflowsResult {
        cohort_size,
        periods: rows,
        finite_gross_value,
        total_acquisition_cost,
        finite_net_value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_conversions_invert_cleanly() {
        let monthly = effective_period_discount_rate(0.10, 12).unwrap();
        let annual_back = (1.0 + monthly).powi(12) - 1.0;
        assert!((annual_back - 0.10).abs() < 1e-15);

        let delta = continuous_discount_rate(0.10, 12).unwrap();
        assert!(((delta * 12.0).exp_m1() - 0.10).abs() < 1e-15);
        assert!((delta - monthly.ln_1p()).abs() < 1e-15);
    }

    #[test]
    fn growing_margin_near_one_ratio_no_cancellation() {
        // Choose r, g, d so q = r*(1+g)/(1+d) = 1 + 1e-11.
        let r = 0.8;
        let d = 0.04;
        let g = (1.0 + d) / r * (1.0 + 1e-11) - 1.0;
        let spec = GrowingMarginSpec {
            initial_margin: 100.0,
            retention: r,
            growth_rate: g,
            discount_rate: d,
            retention_cost: 0.0,
            acquisition_cost: 0.0,
            timing: Timing::BeginningOfPeriod,
            horizon: Some(12),
        };
        let res = growing_margin_clv(&spec).unwrap();
        // sum_{t=0}^{11} (1 + 1e-11)^t ≈ 12 + 66 * 1e-11.
        let expected = 100.0 * (12.0 + 66.0e-11);
        assert!((res.gross_clv - expected).abs() < 1e-10);
    }

    #[test]
    fn elasticities_match_central_finite_differences() {
        let base = GrowingMarginSpec {
            initial_margin: 120.0,
            retention: 0.82,
            growth_rate: 0.04,
            discount_rate: 0.10,
            retention_cost: 15.0,
            acquisition_cost: 80.0,
            timing: Timing::EndOfPeriod,
            horizon: Some(10),
        };
        let el = clv_elasticities(&base).unwrap();
        let eps = 1e-5;

        let fd = |s1: GrowingMarginSpec, s2: GrowingMarginSpec, h: f64| {
            (growing_margin_clv(&s1).unwrap().net_clv - growing_margin_clv(&s2).unwrap().net_clv)
                / (2.0 * h)
        };

        let mut p = base;
        let mut m = base;
        p.initial_margin += eps;
        m.initial_margin -= eps;
        assert!((el.d_margin - fd(p, m, eps)).abs() < 1e-7);

        let mut p = base;
        let mut m = base;
        p.retention += eps;
        m.retention -= eps;
        assert!((el.d_retention - fd(p, m, eps)).abs() < 1e-5);

        let mut p = base;
        let mut m = base;
        p.discount_rate += eps;
        m.discount_rate -= eps;
        assert!((el.d_discount - fd(p, m, eps)).abs() < 1e-5);

        let mut p = base;
        let mut m = base;
        p.growth_rate += eps;
        m.growth_rate -= eps;
        assert!((el.d_growth - fd(p, m, eps)).abs() < 1e-5);

        let mut p = base;
        let mut m = base;
        p.retention_cost += eps;
        m.retention_cost -= eps;
        assert!((el.d_retention_cost - fd(p, m, eps)).abs() < 1e-7);
    }
}
