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

//! Time-Driven Activity-Based Costing (TDABC) for service, sales, and support resource pools.
//!
//! Computes the practical capacity cost rate `c = K / H`, evaluates linear multi-driver time
//! equations per account or service case `T_i = b_i + sum_j a_j n_{ij}`, assigns resource
//! costs `C_i = c * T_i`, and reconciles total used capacity against practical capacity to
//! isolate unused capacity time and unallocated capacity cost rather than forcing unused
//! capacity onto active accounts.
//!
//! # Source
//!
//! - R. S. Kaplan and S. R. Anderson (2003), "Time-Driven Activity-Based Costing," Harvard
//!   Business School Working Paper No. 04-045 (dated November 2003 on p. 1, copyright 2004 on
//!   cover; pp. 7–13 covering practical capacity cost rate `K/H`, time equations, and unused
//!   capacity reporting).

use crate::Error;
use crate::exact_sum::ExactSum;

/// Maximum total case-driver evaluations (`cases.len() * max(driver_unit_times.len(), 1)`)
/// admitted by [`tdabc_pool`] before refusing with [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit).
pub const MAX_TDABC_OPERATIONS: usize = 10_000_000;

/// Demand parameters for one account, order, or service case evaluated against a resource pool.
///
/// The assigned time for case `i` follows the additive time equation
/// `T_i = base_time + sum_j driver_unit_times[j] * driver_counts[j]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdabcCase<'a> {
    /// Fixed per-case baseline time (same time unit as practical capacity, `>= 0.0`).
    pub base_time: f64,
    /// Non-negative driver counts aligned element-for-element with `driver_unit_times`.
    pub driver_counts: &'a [f64],
}

/// Allocated time and cost for a single case or account under TDABC.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TdabcCaseResult {
    /// Assigned time consumed by this case (`T_i = base_time + sum_j a_j * n_{ij}`).
    pub assigned_time: f64,
    /// Assigned resource cost (`C_i = capacity_cost_rate * T_i`).
    pub assigned_cost: f64,
}

/// Resource-pool TDABC cost assignment and unused-capacity reconciliation report.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TdabcPoolResult {
    /// Total cost supplied to the resource pool over the period (`K >= 0.0`).
    pub supplied_cost: f64,
    /// Practical capacity supplied in time units (`H > 0.0`).
    pub practical_capacity: f64,
    /// Capacity cost rate (`c = K / H`).
    pub capacity_cost_rate: f64,
    /// Assigned times and costs for each input case, preserving input order.
    pub cases: Vec<TdabcCaseResult>,
    /// Total time assigned across all cases (`sum_i T_i`).
    pub used_capacity: f64,
    /// Total cost assigned across all cases (`sum_i C_i`).
    pub assigned_cost_total: f64,
    /// Unassigned capacity time (`practical_capacity - used_capacity`; negative if over capacity).
    pub unused_capacity: f64,
    /// Cost of unassigned capacity (`supplied_cost - assigned_cost_total`; never positive if over
    /// capacity).
    pub unused_capacity_cost: f64,
    /// Capacity utilization ratio (`used_capacity / practical_capacity`).
    pub utilization_ratio: f64,
    /// `true` when `used_capacity > practical_capacity` by more than rounding can explain.
    pub over_capacity: bool,
    /// Total fixed baseline time summed across all cases (`sum_i base_time_i`).
    pub base_time_total: f64,
    /// Total resource cost attributable to fixed baseline time (`capacity_cost_rate * base_time_total`).
    pub base_cost_total: f64,
    /// Total time attributable to each activity driver across all cases (`sum_i a_j * n_{ij}`,
    /// length `driver_unit_times.len()`).
    pub driver_time_totals: Vec<f64>,
    /// Total resource cost attributable to each activity driver across all cases
    /// (`capacity_cost_rate * driver_time_totals[j]`, length `driver_unit_times.len()`).
    pub driver_cost_totals: Vec<f64>,
}

/// The share of the capacity that rounding can add to or take from the time used: half a last digit for each unit
/// time, count, product, case total and pool total, and for the capacity.
const CAPACITY_ROUNDING: f64 = 3.0 * f64::EPSILON;

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Named inputs for [`tdabc_pool`].
///
/// The field names show at the call site which number is the cost and which is the capacity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdabcPoolInput<'a> {
    /// Total cost supplied to the resource pool (currency, finite and `>= 0.0`).
    pub supplied_cost: f64,
    /// Practical resource capacity supplied (time units such as minutes, finite and `> 0.0`).
    pub practical_capacity: f64,
    /// Per-unit time consumed by each cost driver (same time unit as `practical_capacity`).
    pub driver_unit_times: &'a [f64],
    /// Activity cases evaluated against the pool.
    pub cases: &'a [TdabcCase<'a>],
}

/// Evaluates a Time-Driven Activity-Based Costing (TDABC) resource pool across accounts or cases.
///
/// Computes:
/// - `capacity_cost_rate = supplied_cost / practical_capacity`,
/// - per-case assigned time `T_i = case.base_time + sum_j driver_unit_times[j] * case.driver_counts[j]`,
/// - per-case assigned cost `C_i = capacity_cost_rate * T_i`,
/// - pool-level time and cost attribution across fixed baseline time and each activity driver, and
/// - pool totals preserving `assigned_cost_total + unused_capacity_cost == supplied_cost` (up to
///   floating-point rounding). When demand exceeds `practical_capacity`, `unused_capacity` is
///   negative, `unused_capacity_cost` is negative too unless the supplied cost is zero, and
///   `over_capacity` is `true` so analysts can spot capacity bottlenecks without distorting unit
///   rates. A use that differs from the capacity by no more than rounding can explain, such as three
///   cases of `0.1` hours against `0.3` hours, uses it up exactly: both unused amounts are `0.0`,
///   the ratio is `1.0` and `over_capacity` is `false`.
///
/// Allocated TDABC cost reflects committed practical resource cost at modeled driver times; it
/// does not by itself imply short-run avoidable cost savings from dropping a single account.
///
/// Times enter the sum [as stored](crate#numbers-as-stored). A difference within
/// `3 * f64::EPSILON` times the practical capacity counts as zero.
///
/// # Units
///
/// - `supplied_cost`: total committed resource cost in currency units for the period.
/// - `practical_capacity`, `driver_unit_times`, and `cases[i].base_time`: time units (e.g.,
///   minutes or hours; all time inputs must share one unit).
/// - `cases[i].driver_counts`: non-negative driver event counts.
/// - Returned `capacity_cost_rate`: currency per time unit; assigned/driver/base/unused times:
///   same time unit as `practical_capacity`; assigned/driver/base/unused costs: same currency as
///   `supplied_cost`; `utilization_ratio`: dimensionless ratio (may exceed `1.0` when over
///   capacity).
///
/// # Limits
///
/// Total driver-term operations `cases.len() * max(driver_unit_times.len(), 1)` capped at
/// [`MAX_TDABC_OPERATIONS`] (`10,000,000`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `supplied_cost < 0.0`,
///   `practical_capacity <= 0.0`, any non-finite input, any negative `driver_unit_times`, any
///   negative `base_time` or `driver_counts`, or a `driver_counts` slice length differing from
///   `driver_unit_times.len()`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `cases.len() * max(driver_unit_times.len(), 1)`
///   exceeds [`MAX_TDABC_OPERATIONS`], or output memory reservation fails.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): capacity cost rate, assigned
///   times/costs, pool sums or the utilization ratio overflow `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): a nonzero rate, product term,
///   assigned time or cost, base or driver cost total, or utilization ratio underflows into `0.0` or subnormal `binary64`.
///
/// # Source
///
/// R. S. Kaplan and S. R. Anderson (2003), "Time-Driven Activity-Based Costing," Harvard Business
/// School Working Paper No. 04-045, pp. 7–13 (`K / H`, time equations, unused capacity, and
/// Hunter Company illustration).
///
/// # Examples
///
/// ```
/// use marketing::costing::{TdabcCase, TdabcPoolInput, tdabc_pool};
///
/// let cases = [TdabcCase {
///     base_time: 5.0,
///     driver_counts: &[2.0, 1.0],
/// }];
/// let report = tdabc_pool(&TdabcPoolInput {
///     supplied_cost: 1800.0,
///     practical_capacity: 120.0,
///     driver_unit_times: &[3.0, 8.0],
///     cases: &cases,
/// })?;
/// assert!((report.capacity_cost_rate - 15.0).abs() < 1e-12);
/// assert!((report.cases[0].assigned_time - 19.0).abs() < 1e-12);
/// assert!((report.cases[0].assigned_cost - 285.0).abs() < 1e-12);
/// assert!((report.unused_capacity - 101.0).abs() < 1e-12);
/// assert!((report.unused_capacity_cost - 1515.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::costing::{TdabcCase, tdabc_pool};
///
/// let cases = [TdabcCase { base_time: 5.0, driver_counts: &[2.0] }];
/// let _ = tdabc_pool(120.0, 1800.0, &[3.0], &cases);
/// ```
pub fn tdabc_pool(input: &TdabcPoolInput<'_>) -> Result<TdabcPoolResult, Error> {
    let TdabcPoolInput {
        supplied_cost,
        practical_capacity,
        driver_unit_times,
        cases,
    } = *input;
    if !supplied_cost.is_finite() || supplied_cost < 0.0 {
        return Err(Error::invalid(
            "Supplied pool cost must be finite and non-negative.",
        ));
    }
    if !practical_capacity.is_finite() || practical_capacity <= 0.0 {
        return Err(Error::invalid(
            "Practical capacity must be finite and strictly positive.",
        ));
    }
    let work = cases.len().saturating_mul(driver_unit_times.len().max(1));
    if work > MAX_TDABC_OPERATIONS {
        return Err(Error::work_limit(
            "TDABC evaluation exceeds MAX_TDABC_OPERATIONS case-driver work limit.",
        ));
    }
    if driver_unit_times.iter().any(|&t| !t.is_finite() || t < 0.0) {
        return Err(Error::invalid(
            "All driver unit times must be finite and non-negative.",
        ));
    }
    for case in cases {
        if !case.base_time.is_finite() || case.base_time < 0.0 {
            return Err(Error::invalid(
                "Case base_time must be finite and non-negative.",
            ));
        }
        if case.driver_counts.len() != driver_unit_times.len() {
            return Err(Error::invalid(
                "Case driver_counts length must match driver_unit_times length.",
            ));
        }
        if case
            .driver_counts
            .iter()
            .any(|&c| !c.is_finite() || c < 0.0)
        {
            return Err(Error::invalid(
                "All case driver_counts must be finite and non-negative.",
            ));
        }
    }

    let supplied_cost = normalize_zero(supplied_cost);
    let capacity_cost_rate = normalize_zero(supplied_cost / practical_capacity);
    if !capacity_cost_rate.is_finite() {
        return Err(Error::out_of_range(
            "Capacity cost rate overflowed binary64.",
        ));
    }
    if supplied_cost > 0.0 && (capacity_cost_rate == 0.0 || !capacity_cost_rate.is_normal()) {
        return Err(Error::below_normal(
            "Capacity cost rate underflowed to zero or subnormal binary64.",
            capacity_cost_rate,
        ));
    }

    let mut case_results = Vec::new();
    case_results
        .try_reserve_exact(cases.len())
        .map_err(|_| Error::work_limit("Failed to reserve memory for TDABC case results."))?;
    let mut driver_time_sums = Vec::new();
    driver_time_sums
        .try_reserve_exact(driver_unit_times.len())
        .map_err(|_| Error::work_limit("Failed to reserve memory for TDABC driver totals."))?;
    driver_time_sums.resize_with(driver_unit_times.len(), ExactSum::new);

    let mut base_time_sum = ExactSum::new();
    let mut times_sum = ExactSum::new();
    let mut costs_sum = ExactSum::new();

    for case in cases {
        let mut case_time = ExactSum::new();
        let bt = normalize_zero(case.base_time);
        case_time.add(bt);
        base_time_sum.add(bt);
        for (j, (&a, &n)) in driver_unit_times
            .iter()
            .zip(case.driver_counts.iter())
            .enumerate()
        {
            let prod = normalize_zero(a * n);
            if !prod.is_finite() {
                return Err(Error::out_of_range(
                    "Activity driver time term overflowed binary64.",
                ));
            }
            if a != 0.0 && n != 0.0 && (prod == 0.0 || !prod.is_normal()) {
                return Err(Error::below_normal(
                    "Activity driver time term underflowed to zero or subnormal binary64.",
                    prod,
                ));
            }
            case_time.add(prod);
            driver_time_sums[j].add(prod);
        }
        let assigned_time = case_time.sum("TDABC summation overflowed binary64.")?;
        if assigned_time != 0.0 && !assigned_time.is_normal() {
            return Err(Error::below_normal(
                "Assigned case time is nonzero subnormal binary64.",
                assigned_time,
            ));
        }
        let assigned_cost = normalize_zero(capacity_cost_rate * assigned_time);
        if !assigned_cost.is_finite() {
            return Err(Error::out_of_range(
                "Assigned case cost overflowed binary64.",
            ));
        }
        if capacity_cost_rate != 0.0
            && assigned_time != 0.0
            && (assigned_cost == 0.0 || !assigned_cost.is_normal())
        {
            return Err(Error::below_normal(
                "Assigned case cost underflowed to zero or subnormal binary64.",
                assigned_cost,
            ));
        }
        times_sum.add(assigned_time);
        costs_sum.add(assigned_cost);
        case_results.push(TdabcCaseResult {
            assigned_time,
            assigned_cost,
        });
    }

    let used_capacity = times_sum.sum("TDABC summation overflowed binary64.")?;
    let assigned_cost_total = costs_sum.sum("TDABC summation overflowed binary64.")?;
    let base_time_total =
        normalize_zero(base_time_sum.sum("TDABC summation overflowed binary64.")?);
    let base_cost_total = normalize_zero(capacity_cost_rate * base_time_total);
    if !base_cost_total.is_finite() {
        return Err(Error::out_of_range(
            "Baseline time cost total overflowed binary64.",
        ));
    }
    // A share of a pool can be too small to store although every case costs enough.
    let is_lost =
        |cost: f64, time: f64| capacity_cost_rate != 0.0 && time != 0.0 && cost < f64::MIN_POSITIVE;
    if is_lost(base_cost_total, base_time_total) {
        return Err(Error::below_normal(
            "Baseline time cost total underflowed to zero or subnormal binary64.",
            base_cost_total,
        ));
    }
    let mut driver_time_totals = Vec::with_capacity(driver_unit_times.len());
    let mut driver_cost_totals = Vec::with_capacity(driver_unit_times.len());
    for acc in driver_time_sums {
        let dt = normalize_zero(acc.sum("TDABC summation overflowed binary64.")?);
        let dc = normalize_zero(capacity_cost_rate * dt);
        if !dc.is_finite() {
            return Err(Error::out_of_range(
                "Driver cost total overflowed binary64.",
            ));
        }
        if is_lost(dc, dt) {
            return Err(Error::below_normal(
                "Driver cost total underflowed to zero or subnormal binary64.",
                dc,
            ));
        }
        driver_time_totals.push(dt);
        driver_cost_totals.push(dc);
    }

    // Times, counts and capacity are given to the last digit, and each product and sum is rounded once.
    let used_up =
        (used_capacity - practical_capacity).abs() <= CAPACITY_ROUNDING * practical_capacity;
    let unused_capacity = if used_up {
        0.0
    } else {
        normalize_zero(practical_capacity - used_capacity)
    };
    if !unused_capacity.is_finite() {
        return Err(Error::out_of_range("Unused capacity overflowed binary64."));
    }
    let unused_capacity_cost = if used_up {
        0.0
    } else {
        normalize_zero(supplied_cost - assigned_cost_total)
    };
    if !unused_capacity_cost.is_finite() {
        return Err(Error::out_of_range(
            "Unused capacity cost overflowed binary64.",
        ));
    }
    let utilization_ratio = if used_up {
        1.0
    } else {
        normalize_zero(used_capacity / practical_capacity)
    };
    if !utilization_ratio.is_finite() {
        return Err(Error::out_of_range(
            "Capacity utilization ratio overflowed binary64.",
        ));
    }
    if used_capacity != 0.0 && (utilization_ratio == 0.0 || !utilization_ratio.is_normal()) {
        return Err(Error::below_normal(
            "Capacity utilization ratio underflowed to zero or subnormal binary64.",
            utilization_ratio,
        ));
    }
    let over_capacity = !used_up && used_capacity > practical_capacity;

    Ok(TdabcPoolResult {
        supplied_cost,
        practical_capacity,
        capacity_cost_rate,
        cases: case_results,
        used_capacity,
        assigned_cost_total,
        unused_capacity,
        unused_capacity_cost,
        utilization_ratio,
        over_capacity,
        base_time_total,
        base_cost_total,
        driver_time_totals,
        driver_cost_totals,
    })
}
