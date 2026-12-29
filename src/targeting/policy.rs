// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use crate::Error;
use crate::close_fit::{Own, constant, rounding};
use crate::exact_sum::{ExactSum, centered_squares, exact_mean};
use crate::experiment::typed::whole_steps;
use statrs::distribution::{ContinuousCDF, Normal};
use std::f64::consts::PI;

/// Maximum dynamic-programming table cells (`n_active * (budget + 1)`) admitted by
/// [`budgeted_uplift_knapsack`], where `n_active` counts the candidates with a positive uplift
/// and a cost from 1 to `budget`.
pub const MAX_KNAPSACK_CELLS: usize = 5_000_000;

/// Maximum number of candidates or holdout observations admitted by
/// [`budgeted_uplift_knapsack`], [`fractional_uplift_allocation`], and [`evaluate_policy_ope`].
pub const MAX_TARGETING_CANDIDATES: usize = 1_000_000;

/// 0–1 budgeted uplift selection produced by [`budgeted_uplift_knapsack`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct UpliftKnapsackResult {
    /// Boolean selection mask aligned with input candidates (`true` = targeted).
    pub selected: Vec<bool>,
    /// Sorted 0-based indices of selected candidates.
    pub selected_indices: Vec<usize>,
    /// Total expected incremental uplift `sum_{i in S} uplifts[i]`.
    pub total_uplift: f64,
    /// Total resource cost consumed `sum_{i in S} costs[i] <= budget`.
    pub total_cost: u64,
    /// Unused budget `budget - total_cost`.
    pub remaining_budget: u64,
}

/// Stochastic (fractional) budgeted uplift allocation produced by
/// [`fractional_uplift_allocation`] (Luedtke and van der Laan 2016, Theorem 2).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FractionalUpliftResult {
    /// Treatment probability `d_i in [0, 1]` for each candidate.
    pub probabilities: Vec<f64>,
    /// Expected incremental uplift of the allocation, `sum_i d_i * uplifts[i]`.
    pub expected_uplift: f64,
    /// Expected budget spent `sum_i d_i * costs[i]`. The reported cost is capped
    /// at `budget` and equals it when the allocation uses up the budget.
    pub expected_cost: f64,
    /// Shadow price (canonical Luedtke and van der Laan 2016 eq. 3 / Theorem 2 threshold
    /// `eta_0 = inf { t >= 0 : sum_{u_i / c_i > t} c_i <= budget } >= 0`, equal to the
    /// right-hand marginal uplift per unit of additional budget).
    pub marginal_ratio: f64,
}

/// One holdout observation for off-policy evaluation in [`evaluate_policy_ope`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OpeObservation {
    /// Action actually assigned in the logged experiment (`A_i`).
    pub logged_action: usize,
    /// Action prescribed by the target policy (`pi(x_i)`).
    pub policy_action: usize,
    /// Known logging propensity `p(A_i | x_i) in (0, 1]`.
    pub propensity: f64,
    /// Observed reward / net outcome `Y_i`.
    pub outcome: f64,
    /// Optional outcome-model prediction `rho_hat(A_i, x_i)` for the logged action.
    /// Must be `Some` for all rows (enabling Doubly Robust estimation) or `None` for all rows.
    pub predicted_logged_outcome: Option<f64>,
    /// Optional outcome-model prediction `rho_hat(pi(x_i), x_i)` for the target policy action.
    /// Must be `Some` for all rows or `None` for all rows.
    pub predicted_policy_outcome: Option<f64>,
}

/// Holdout Inverse Propensity Scoring (IPS) and optional Direct Method (DM) / Doubly Robust
/// (DR) off-policy value evaluation produced by [`evaluate_policy_ope`] (Dudík, Langford,
/// and Li 2011).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OpeResult {
    /// Total number of holdout observations `n`.
    pub n_observations: usize,
    /// Number of observations whose logged action matched the target policy (`A_i == pi(x_i)`).
    pub matched_count: usize,
    /// Kish effective sample size `(sum w_i)^2 / sum w_i^2` over importance weights
    /// `w_i = I(A_i == pi(x_i)) / p_i` (`0.0` when `matched_count == 0`).
    pub effective_sample_size: f64,
    /// IPS estimated policy value `(1 / n) * sum_i I(A_i == pi(x_i)) * Y_i / p_i`. `None` when
    /// `matched_count == 0`: no record then followed the policy, and the sum of nothing is no estimate.
    pub ips_value: Option<f64>,
    /// Sample standard error of [`Self::ips_value`]. `None` when `n < 2`, when `matched_count == 0`,
    /// and when the `n` terms of the sum are all equal, for example when no record that followed the
    /// policy has a sale. Equal terms do not show how much a term varies.
    pub ips_standard_error: Option<f64>,
    /// Lower normal Wald confidence endpoint for [`Self::ips_value`], if `confidence_level` is
    /// requested and there is an [`Self::ips_standard_error`].
    pub ips_ci_lower: Option<f64>,
    /// Upper normal Wald confidence endpoint for [`Self::ips_value`], if `confidence_level` is
    /// requested and there is an [`Self::ips_standard_error`].
    pub ips_ci_upper: Option<f64>,
    /// Direct-method value `(1 / n) * sum_i rho_hat(pi(x_i), x_i)` when outcome predictions are supplied.
    /// It is what the model predicts. The outcomes do not enter it.
    pub dm_value: Option<f64>,
    /// Doubly Robust policy value (Dudík, Langford, and Li 2011, eq. 1) when outcome predictions are
    /// supplied. `None` when `matched_count == 0`: no outcome then corrects the model, and the value would
    /// only repeat [`Self::dm_value`].
    pub dr_value: Option<f64>,
    /// Sample standard error of [`Self::dr_value`]. `None` without a `dr_value`, when `n < 2`, and when
    /// the `n` terms are all equal.
    pub dr_standard_error: Option<f64>,
    /// Lower normal Wald confidence endpoint for [`Self::dr_value`], if `confidence_level` is
    /// requested and there is a [`Self::dr_standard_error`].
    pub dr_ci_lower: Option<f64>,
    /// Upper normal Wald confidence endpoint for [`Self::dr_value`], if `confidence_level` is
    /// requested and there is a [`Self::dr_standard_error`].
    pub dr_ci_upper: Option<f64>,
    /// Requested confidence level `1 - alpha`, if provided.
    pub confidence_level: Option<f64>,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Named inputs for [`budgeted_uplift_knapsack`].
///
/// Naming `uplifts`, `costs`, and `budget` makes the resource units and budget explicit at the
/// call site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UpliftKnapsackInput<'a> {
    /// Expected incremental uplift per candidate (same value units across candidates).
    pub uplifts: &'a [f64],
    /// Non-negative integer resource cost per candidate (aligned with `uplifts`).
    pub costs: &'a [u64],
    /// Maximum total integer resource budget.
    pub budget: u64,
}

/// Solves the 0–1 budgeted uplift targeting problem
/// `max_{z in {0, 1}^n} sum_i z_i * uplifts[i]` subject to `sum_i z_i * costs[i] <= budget`
/// (Luedtke and van der Laan 2016, Sec. 2 eq. 1).
///
/// Candidates with `uplifts[i] <= 0.0` are never selected; zero-cost candidates with
/// strictly positive uplift are always selected without consuming budget. Positive-cost,
/// positive-uplift candidates are solved by dynamic programming over integer `budget` units,
/// which compares every affordable total cost. Of selections with one total uplift the cheapest is
/// taken. Totals of uplifts typed with one number of decimals are compared exactly, as long as all of them add
/// up to at most `2^53` steps of the last decimal, and other totals as they are rounded to binary64. The
/// selection is only as good as the uplift estimates supplied.
///
/// Calculated uplifts enter the totals [as stored](crate#numbers-as-stored).
/// Round them to the same number of decimals first if they are to tie.
///
/// # Units
///
/// - `uplifts`: expected incremental value per treated unit (e.g., currency or conversions).
/// - `costs` and `budget`: non-negative integer cost units (e.g., cents, mailings, or tokens).
/// - Returned `total_uplift`: same units as `uplifts`; `total_cost` and `remaining_budget`:
///   same integer units as `budget`.
///
/// # Limits
///
/// - At most [`MAX_TARGETING_CANDIDATES`] (`1,000,000`) candidates.
/// - DP table `n_active * (budget + 1)` capped at [`MAX_KNAPSACK_CELLS`] (`5,000,000`), where
///   `n_active` counts the candidates with a positive uplift and a cost from 1 to `budget`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty inputs, mismatched
///   lengths, or non-finite uplift values.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `uplifts.len() > MAX_TARGETING_CANDIDATES`
///   or DP table size `n_active * (budget + 1)` exceeds [`MAX_KNAPSACK_CELLS`] (`5,000,000`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): summed uplifts overflow
///   `binary64`.
///
/// # Source
///
/// A. R. Luedtke and M. J. van der Laan (2016), "Optimal Individualized Treatments in
/// Resource-Limited Settings," *International Journal of Biostatistics* 12(1), 283–303,
/// DOI `10.1515/ijb-2015-0007` (author manuscript `PMC6052884`, Sec. 2,
/// eq. 1 and Theorem 1).
///
/// # Examples
///
/// ```
/// use marketing::targeting::{UpliftKnapsackInput, budgeted_uplift_knapsack};
///
/// // Item 1 has the highest uplift per unit of cost, but after buying it
/// // the remaining 12 cannot cover another positive item. Items 0 and 2 fit together.
/// let res = budgeted_uplift_knapsack(&UpliftKnapsackInput {
///     uplifts: &[26.47, 37.91, 21.71, -1.63],
///     costs: &[23, 31, 19, 7],
///     budget: 43,
/// })?;
/// assert_eq!(res.selected_indices, vec![0, 2]);
/// assert_eq!(res.total_cost, 42);
/// assert!((res.total_uplift - 48.18).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::targeting::budgeted_uplift_knapsack;
///
/// let _ = budgeted_uplift_knapsack(&[26.47, 37.91, 21.71, -1.63], &[23, 31, 19, 7], 43);
/// ```
pub fn budgeted_uplift_knapsack(
    input: &UpliftKnapsackInput<'_>,
) -> Result<UpliftKnapsackResult, Error> {
    let UpliftKnapsackInput {
        uplifts,
        costs,
        budget,
    } = *input;
    let n = uplifts.len();
    if n == 0 {
        return Err(Error::invalid(
            "Budgeted uplift knapsack requires at least one candidate.",
        ));
    }
    if n > MAX_TARGETING_CANDIDATES {
        return Err(Error::work_limit(
            "Candidate count exceeds MAX_TARGETING_CANDIDATES (1,000,000).",
        ));
    }
    if n != costs.len() {
        return Err(Error::invalid("Uplifts and costs must have equal lengths."));
    }
    if uplifts.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("All expected uplifts must be finite."));
    }

    let mut selected = Vec::new();
    selected
        .try_reserve_exact(n)
        .map_err(|_| Error::work_limit("Knapsack mask allocation exceeded available memory."))?;
    selected.resize(n, false);
    let mut active: Vec<(usize, u64, f64)> = Vec::new();

    for i in 0..n {
        if uplifts[i] <= 0.0 {
            continue;
        }
        if costs[i] == 0 {
            selected[i] = true;
        } else if costs[i] <= budget {
            active.push((i, costs[i], uplifts[i]));
        }
    }

    let mut total_cost = 0_u64;

    if !active.is_empty() && budget > 0 {
        let cap = usize::try_from(budget).map_err(|_| {
            Error::work_limit("Knapsack budget exceeds platform usize / MAX_KNAPSACK_CELLS.")
        })?;
        let stride = cap
            .checked_add(1)
            .ok_or_else(|| Error::work_limit("Knapsack DP stride overflowed usize."))?;
        let cells = active
            .len()
            .checked_mul(stride)
            .ok_or_else(|| Error::work_limit("Knapsack DP size exceeds MAX_KNAPSACK_CELLS."))?;
        if cells > MAX_KNAPSACK_CELLS {
            return Err(Error::work_limit(
                "Knapsack DP table exceeds MAX_KNAPSACK_CELLS (5,000,000).",
            ));
        }

        let mut dp = Vec::new();
        dp.try_reserve_exact(stride)
            .map_err(|_| Error::work_limit("Knapsack DP buffer allocation exceeded memory."))?;
        dp.resize(stride, 0.0_f64);
        let mut keep = Vec::new();
        keep.try_reserve_exact(cells)
            .map_err(|_| Error::work_limit("Knapsack keep buffer allocation exceeded memory."))?;
        keep.resize(cells, false);

        // Typed uplifts are added up as whole steps of their last decimal.
        let values: Vec<f64> = active.iter().map(|&(_, _, u)| u).collect();
        let steps = whole_steps([&values])
            .map(|steps| steps.lists[0].clone())
            .filter(|steps| steps.iter().sum::<f64>() <= 2f64.powi(53));
        let values = steps.unwrap_or(values);

        for (item_pos, (&(_, c_u64, _), &u)) in active.iter().zip(&values).enumerate() {
            let c = c_u64 as usize;
            let row_offset = item_pos * stride;
            for b in (c..=cap).rev() {
                let cand = dp[b - c] + u;
                if !cand.is_finite() {
                    return Err(Error::out_of_range(
                        "Knapsack total uplift overflowed binary64.",
                    ));
                }
                if cand > dp[b] {
                    dp[b] = cand;
                    keep[row_offset + b] = true;
                }
            }
        }

        // Choose smallest cost attaining the maximum uplift.
        let mut best_b = 0_usize;
        let mut best_val = dp[0];
        for (b, &val) in dp.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best_b = b;
            }
        }

        let mut rem = best_b;
        for (item_pos, &(orig_idx, c_u64, _)) in active.iter().enumerate().rev() {
            if keep[item_pos * stride + rem] {
                selected[orig_idx] = true;
                rem -= c_u64 as usize;
                total_cost += c_u64;
            }
        }
    }

    let selected_indices: Vec<usize> = selected
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| s.then_some(i))
        .collect();

    let mut total_uplift_acc = ExactSum::new();
    for &idx in &selected_indices {
        total_uplift_acc.add(uplifts[idx]);
    }
    let total_uplift = total_uplift_acc.sum("Targeting policy sum overflowed binary64.")?;
    if !total_uplift.is_finite() {
        return Err(Error::out_of_range(
            "Knapsack total uplift overflowed binary64.",
        ));
    }

    Ok(UpliftKnapsackResult {
        selected,
        selected_indices,
        total_uplift: normalize_zero(total_uplift),
        total_cost,
        remaining_budget: budget - total_cost,
    })
}

/// Named inputs for [`fractional_uplift_allocation`].
///
/// Naming `uplifts`, `costs`, and `budget` guards against swapping two equal-length `&[f64]` slices
/// (`uplifts` vs `costs`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FractionalUpliftInput<'a> {
    /// Expected incremental uplift per candidate (same value units across candidates).
    pub uplifts: &'a [f64],
    /// Non-negative real resource cost per candidate (aligned with `uplifts`).
    pub costs: &'a [f64],
    /// Maximum total resource budget (same units as `costs`).
    pub budget: f64,
}

/// Solves the stochastic (fractional) resource-constrained optimal individualized treatment
/// problem `max_{d in [0, 1]^n} sum_i d_i * uplifts[i]` subject to `sum_i d_i * costs[i] <= budget`
/// (Luedtke and van der Laan 2016, Sec. 2 eq. 2 and Theorem 2).
///
/// The allowance for rounding uses the spending implied by the budget left
/// after subtracting each stored cost from the original budget.
///
/// Ranks positive-uplift, positive-cost candidates by descending uplift-to-cost ratio
/// `uplifts[i] / costs[i]`, selects all zero-cost positive-uplift candidates with probability
/// `1.0`, and splits remaining budget symmetrically across any tied candidates at the
/// boundary ratio, so their order does not decide who is treated. Ratios are tied when the last digits of
/// the two uplifts and costs explain their difference, as for `0.1 / 1` and `0.3 / 3`. Costs that miss the
/// budget by no more than the rounding of the stored amounts, on either side, count as using it up.
/// Examples are `0.1 + 0.2` for a budget of `0.3`, or three times `0.15` for `0.45`.
///
/// The ranking uses uplift and cost [as stored](crate#numbers-as-stored). The tie check allows for
/// rounding both inputs and the division. Round calculated uplifts and costs first.
///
/// # Units
///
/// - `uplifts`: expected incremental value per treated unit (e.g., currency or conversions).
/// - `costs` and `budget`: non-negative real cost units (e.g., currency).
/// - Returned `probabilities`: dimensionless treatment probabilities in `[0, 1]`;
///   `expected_uplift`: `uplifts` units; `expected_cost`: `costs` units; `marginal_ratio`:
///   `uplift_unit / cost_unit`.
///
/// # Limits
///
/// At most [`MAX_TARGETING_CANDIDATES`] (`1,000,000`) candidates.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty inputs, mismatched
///   lengths, non-finite values, or negative costs or budget.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit):
///   `uplifts.len() > MAX_TARGETING_CANDIDATES`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): arithmetic overflow.
///
/// # Source
///
/// A. R. Luedtke and M. J. van der Laan (2016), *International Journal of Biostatistics*
/// 12(1), 283–303 (`PMC6052884`, Sec. 2 eqs. 2–4, Theorem 2; Sec. 8 variable-cost extension).
///
/// # Examples
///
/// ```
/// use marketing::targeting::{FractionalUpliftInput, fractional_uplift_allocation};
///
/// let res = fractional_uplift_allocation(&FractionalUpliftInput {
///     uplifts: &[10.0, 6.0, -1.0],
///     costs: &[4.0, 4.0, 1.0],
///     budget: 6.0,
/// })?;
/// assert!((res.probabilities[0] - 1.0).abs() < 1e-12);
/// assert!((res.probabilities[1] - 0.5).abs() < 1e-12);
/// assert!((res.expected_uplift - 13.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional slice arguments (which would allow swapping `uplifts` and `costs`) are rejected at
/// compile time:
///
/// ```compile_fail
/// use marketing::targeting::fractional_uplift_allocation;
///
/// let _ = fractional_uplift_allocation(&[4.0, 4.0, 1.0], &[10.0, 6.0, -1.0], 6.0);
/// ```
pub fn fractional_uplift_allocation(
    input: &FractionalUpliftInput<'_>,
) -> Result<FractionalUpliftResult, Error> {
    let FractionalUpliftInput {
        uplifts,
        costs,
        budget,
    } = *input;
    let n = uplifts.len();
    if n == 0 {
        return Err(Error::invalid(
            "Fractional uplift allocation requires at least one candidate.",
        ));
    }
    if n > MAX_TARGETING_CANDIDATES {
        return Err(Error::work_limit(
            "Candidate count exceeds MAX_TARGETING_CANDIDATES (1,000,000).",
        ));
    }
    if n != costs.len() {
        return Err(Error::invalid("Uplifts and costs must have equal lengths."));
    }
    if !budget.is_finite() || budget < 0.0 {
        return Err(Error::invalid("Budget must be finite and non-negative."));
    }
    if uplifts.iter().any(|v| !v.is_finite()) || costs.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(Error::invalid(
            "All uplifts must be finite and all costs must be finite and non-negative.",
        ));
    }

    let mut probabilities = Vec::new();
    probabilities
        .try_reserve_exact(n)
        .map_err(|_| Error::work_limit("Fractional allocation buffer exceeded memory."))?;
    probabilities.resize(n, 0.0_f64);
    let mut ranked: Vec<(f64, usize)> = Vec::new();
    for i in 0..n {
        if uplifts[i] <= 0.0 {
            continue;
        }
        if costs[i] == 0.0 {
            probabilities[i] = 1.0;
        } else {
            let ratio = uplifts[i] / costs[i];
            if !ratio.is_finite() {
                return Err(Error::out_of_range(
                    "Uplift-to-cost ratio overflowed binary64.",
                ));
            }
            ranked.push((ratio, i));
        }
    }

    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    // A ratio is rounded three times: its uplift and its cost when they are stored, and the quotient.
    let is_tied = |a: f64, b: f64| (Own::after(3.0, a) - Own::after(3.0, b)).is_nothing();

    // The budget less the costs of the funded candidates, exactly, and its rounded value.
    let mut left = ExactSum::new();
    left.add(budget);
    let mut remaining = budget;
    let mut marginal_ratio = 0.0_f64;
    let mut split_boundary = false;
    let mut pos = 0_usize;
    let mut group_cost_acc = ExactSum::new();

    while pos < ranked.len() && remaining > 0.0 {
        let ratio = ranked[pos].0;
        let mut end = pos + 1;
        while end < ranked.len() && is_tied(ratio, ranked[end].0) {
            end += 1;
        }
        let group_cost = if end == pos + 1 {
            costs[ranked[pos].1]
        } else {
            group_cost_acc.clear();
            for &(_, idx) in &ranked[pos..end] {
                group_cost_acc.add(costs[idx]);
            }
            group_cost_acc.sum("Targeting policy sum overflowed binary64.")?
        };
        if !group_cost.is_finite() {
            return Err(Error::out_of_range(
                "Fractional uplift group cost overflowed binary64.",
            ));
        }
        for &(_, idx) in &ranked[pos..end] {
            left.add(-costs[idx]);
        }
        let after = left.sum("Targeting policy sum overflowed binary64.")?;
        // Decimal amounts are stored to within half a unit in their last place. Costs that miss the budget by no
        // more than that, over or under, use it up exactly.
        let half = 0.5 * f64::EPSILON;
        let rounding = half * budget + half * (budget - remaining) + half * group_cost;
        if after >= -rounding {
            for &(_, idx) in &ranked[pos..end] {
                probabilities[idx] = 1.0;
            }
            remaining = if after <= rounding { 0.0 } else { after };
        } else {
            let frac = (remaining / group_cost).clamp(0.0, 1.0);
            for &(_, idx) in &ranked[pos..end] {
                probabilities[idx] = frac;
            }
            marginal_ratio = ratio;
            split_boundary = true;
            remaining = 0.0;
        }
        pos = end;
    }
    if !split_boundary && remaining == 0.0 && pos < ranked.len() {
        marginal_ratio = ranked[pos].0;
    }

    let mut expected_uplift_acc = ExactSum::new();
    let mut expected_cost_acc = ExactSum::new();
    for i in 0..n {
        let u_term = probabilities[i] * uplifts[i];
        let c_term = probabilities[i] * costs[i];
        if !u_term.is_finite() || !c_term.is_finite() {
            return Err(Error::out_of_range(
                "Fractional uplift allocation totals overflowed binary64.",
            ));
        }
        expected_uplift_acc.add(u_term);
        expected_cost_acc.add(c_term);
    }
    let expected_uplift = expected_uplift_acc.sum("Targeting policy sum overflowed binary64.")?;
    let expected_cost = expected_cost_acc.sum("Targeting policy sum overflowed binary64.")?;
    if !expected_uplift.is_finite() || !expected_cost.is_finite() {
        return Err(Error::out_of_range(
            "Fractional uplift allocation totals overflowed binary64.",
        ));
    }

    Ok(FractionalUpliftResult {
        probabilities,
        expected_uplift: normalize_zero(expected_uplift),
        // The rounded amounts can miss a budget that is used up by a last digit.
        expected_cost: if remaining == 0.0 {
            normalize_zero(budget)
        } else {
            normalize_zero(expected_cost.min(budget))
        },
        marginal_ratio: normalize_zero(marginal_ratio),
    })
}

/// The largest lower and the smallest upper end of the terms, each with the rounding of the numbers it was made of.
struct Room(f64, f64);

impl Room {
    fn new() -> Self {
        Self(f64::NEG_INFINITY, f64::INFINITY)
    }

    /// Adds `base + (outcome - predicted) / propensity`, where the division enlarges the rounding of the difference.
    fn add(&mut self, term: f64, base: f64, [outcome, predicted, propensity]: [f64; 3]) {
        let share = (outcome - predicted).abs() * (rounding(propensity) / propensity);
        let room = rounding(base) + (rounding(outcome) + rounding(predicted) + share) / propensity;
        self.0 = self.0.max(term - room);
        self.1 = self.1.min(term + room);
    }

    /// Whether rounding explains every difference between the terms.
    fn is_constant(&self) -> bool {
        self.0 <= self.1
    }
}

/// Computes the scale-safe sample standard error `sqrt(sum (v_i - mean)^2 / (n * (n - 1)))`, or `None` for
/// fewer than two terms and for terms without spread.
fn scaled_sample_se(terms: &[f64], room: &Room, mean: f64) -> Result<Option<f64>, Error> {
    let n = terms.len();
    if n < 2 {
        return Ok(None);
    }
    // Terms that are equal or differ by rounding alone have no spread.
    if room.is_constant() || constant(terms.iter().copied()) {
        return Ok(None);
    }
    let mut max_dev = 0.0_f64;
    for &v in terms {
        let d = (v - mean).abs();
        if !d.is_finite() {
            // Rescale by 2^-512 when v - mean overflows near f64::MAX.
            let scale = 2.0_f64.powi(512);
            let inv = 1.0 / scale;
            let mean_s = mean * inv;
            let mut max_ds = 0.0_f64;
            for &x in terms {
                max_ds = max_ds.max((x * inv - mean_s).abs());
            }
            if max_ds == 0.0 {
                return Ok(None);
            }
            let squares = centered_squares(
                terms.iter().map(|x| (x * inv - mean_s) / max_ds),
                "Targeting policy sum overflowed binary64.",
            )?;
            let se = (max_ds * (squares / (((n - 1) * n) as f64)).sqrt()) * scale;
            if !se.is_finite() {
                return Err(Error::out_of_range(
                    "Off-policy standard error overflowed binary64.",
                ));
            }
            return Ok(Some(normalize_zero(se)));
        }
        max_dev = max_dev.max(d);
    }
    if max_dev == 0.0 {
        return Ok(None);
    }
    let squares = centered_squares(
        terms.iter().map(|v| (v - mean) / max_dev),
        "Targeting policy sum overflowed binary64.",
    )?;
    let denom = ((n - 1) as f64) * (n as f64);
    let se = max_dev * (squares / denom).sqrt();
    if !se.is_finite() {
        return Err(Error::out_of_range(
            "Off-policy standard error overflowed binary64.",
        ));
    }
    if se == 0.0 {
        return Err(Error::below_normal(
            "Off-policy standard error underflowed binary64 normal range.",
            0.0,
        ));
    }
    Ok(Some(normalize_zero(se)))
}

/// Named inputs for [`evaluate_policy_ope`].
///
/// Naming `confidence_level` distinguishes a confidence fraction such as `Some(0.95)` from a
/// significance level `alpha` or clipping threshold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolicyOpeInput<'a> {
    /// Holdout observations from the logged randomized experiment.
    pub observations: &'a [OpeObservation],
    /// Optional two-sided Wald confidence level `1 - alpha` as a fraction strictly inside `(0, 1)`
    /// (for example `Some(0.95)`, not `Some(95.0)`).
    pub confidence_level: Option<f64>,
}

/// Evaluates a deterministic targeting policy on independent logged holdout records using
/// Inverse Propensity Scoring (IPS) and, when outcome-model predictions are provided, the
/// Direct Method (DM) and Doubly Robust (DR) estimator of Dudík, Langford, and Li (2011).
///
/// For each holdout record `i` with logged action `A_i`, policy action `pi(x_i)`, known
/// propensity `p_i in (0, 1]`, and outcome `Y_i`:
///
/// - `V_hat_IPS = (1 / n) * sum_i I(A_i == pi(x_i)) * Y_i / p_i` (Sec. 2.1).
/// - `V_hat_DR = (1 / n) * sum_i [ rho_hat(pi(x_i), x_i) + I(A_i == pi(x_i)) * (Y_i - rho_hat(A_i, x_i)) / p_i ]` (Sec. 2.2, eq. 1).
///
/// Every customer must have had a chance of the action that the policy chooses. For customers who could never
/// get it the log says nothing about it, and no refusal shows that: leave them out.
///
/// A propensity is [compared as stored](crate#numbers-as-stored) with 1.
///
/// # When there is no value or no interval
///
/// - No logged action follows the policy: there is no IPS and no DR value.
/// - All terms of a sum are equal, as those of the IPS value are when no record that follows the policy has a
///   sale: the value is given without a standard error and an interval. Their spread is zero, but that does
///   not make the value certain.
///
/// # How far to trust the interval
///
/// The intervals use the normal distribution, which suits many records that follow the policy and have
/// an outcome other than zero. With few of them the interval is mostly too narrow and too low. In simulated samples
/// of a sale of 1 or 0 and a propensity of 0.5, 16% of the 95% intervals missed the true value when three such
/// sales were expected, 12% when five, 7% when ten and 5% when fifty. For spending, where a few amounts are very
/// large, it was 26% with 30 records. Samples that gave no interval are not counted. Do not decide on the interval
/// with fewer than about ten sales that follow the policy: see [How far to trust a small
/// sample](crate#how-far-to-trust-a-small-sample).
///
/// # Units
///
/// - `observations[i].outcome` and optional outcome-model predictions: reward per subject (e.g.,
///   currency or conversion indicator).
/// - `observations[i].propensity` and `confidence_level`: dimensionless probabilities (`(0, 1]`
///   and `(0, 1)` respectively).
/// - Returned `ips_value`, `dm_value`, `dr_value`, standard errors, and confidence interval
///   endpoints: same reward-per-subject units as `outcome`; `effective_sample_size`: observation
///   count units.
///
/// # Limits
///
/// At most [`MAX_TARGETING_CANDIDATES`] (`1,000,000`) holdout observations.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `observations`,
///   non-finite values, a negative propensity or one above `1`, mixed
///   `Some`/`None` outcome-model predictions across observations, `confidence_level` outside
///   `(0, 1)`, or `confidence_level.is_some()` with `n < 2`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit):
///   `observations.len() > MAX_TARGETING_CANDIDATES`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): a propensity
///   of exactly zero, which violates the positivity assumption required for unbiased IPS/DR.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): weighted terms or confidence
///   bounds overflow `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): positive standard error
///   underflows `binary64` to zero.
///
/// # Source
///
/// M. Dudík, J. Langford, and L. Li (2011), "Doubly Robust Policy Evaluation and Learning,"
/// *Proc. 28th International Conference on Machine Learning (ICML 2011)*, pp. 1097–1104
/// (author manuscript `https://arxiv.org/pdf/1103.4601`, Sec. 2.1 p. 2; Sec. 2.2
/// eq. 1 p. 3; Theorems 1–2 pp. 3–4).
///
/// # Examples
///
/// ```
/// use marketing::targeting::{OpeObservation, PolicyOpeInput, evaluate_policy_ope};
///
/// let obs = [
///     OpeObservation { logged_action: 1, policy_action: 1, propensity: 0.5, outcome: 8.0, predicted_logged_outcome: None, predicted_policy_outcome: None },
///     OpeObservation { logged_action: 0, policy_action: 1, propensity: 0.5, outcome: 3.0, predicted_logged_outcome: None, predicted_policy_outcome: None },
///     OpeObservation { logged_action: 1, policy_action: 0, propensity: 0.5, outcome: 3.0, predicted_logged_outcome: None, predicted_policy_outcome: None },
///     OpeObservation { logged_action: 0, policy_action: 0, propensity: 0.5, outcome: 4.0, predicted_logged_outcome: None, predicted_policy_outcome: None },
/// ];
/// let res = evaluate_policy_ope(&PolicyOpeInput {
///     observations: &obs,
///     confidence_level: None,
/// })?;
/// assert!((res.ips_value.unwrap() - 6.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::targeting::{OpeObservation, evaluate_policy_ope};
///
/// let obs = [OpeObservation {
///     logged_action: 1,
///     policy_action: 1,
///     propensity: 0.5,
///     outcome: 8.0,
///     predicted_logged_outcome: None,
///     predicted_policy_outcome: None,
/// }];
/// let _ = evaluate_policy_ope(&obs, Some(0.95));
/// ```
pub fn evaluate_policy_ope(input: &PolicyOpeInput<'_>) -> Result<OpeResult, Error> {
    let PolicyOpeInput {
        observations,
        confidence_level,
    } = *input;
    let n = observations.len();
    if n == 0 {
        return Err(Error::invalid(
            "Off-policy evaluation requires at least one holdout observation.",
        ));
    }
    if n > MAX_TARGETING_CANDIDATES {
        return Err(Error::work_limit(
            "Holdout observation count exceeds MAX_TARGETING_CANDIDATES (1,000,000).",
        ));
    }
    if let Some(conf) = confidence_level {
        if !conf.is_finite() || conf <= 0.0 || conf >= 1.0 {
            return Err(Error::invalid(
                "confidence_level must be a fraction strictly inside (0, 1) (for example 0.95, not 95.0).",
            ));
        }
        if n < 2 {
            return Err(Error::invalid(
                "Confidence intervals require at least 2 holdout observations.",
            ));
        }
    }

    let first_has_dr = observations[0].predicted_logged_outcome.is_some()
        && observations[0].predicted_policy_outcome.is_some();

    // Pass 1: validate domain across all observations before positivity identification checks,
    // matching `recommend::ips_ranking_evaluation`.
    for obs in observations {
        if !obs.propensity.is_finite() || !obs.outcome.is_finite() {
            return Err(Error::invalid(
                "Observation propensity and outcome must be finite.",
            ));
        }
        if obs.propensity < 0.0 || obs.propensity > 1.0 {
            return Err(Error::invalid(
                "Observation propensity must be a probability in (0, 1] (pass a fraction such as 0.25, not a percentage or inverse weight).",
            ));
        }
        let row_has_both =
            obs.predicted_logged_outcome.is_some() && obs.predicted_policy_outcome.is_some();
        let row_has_none =
            obs.predicted_logged_outcome.is_none() && obs.predicted_policy_outcome.is_none();
        if !(row_has_both || row_has_none) || row_has_both != first_has_dr {
            return Err(Error::invalid(
                "Outcome-model predictions must be supplied for every row or omitted for every row.",
            ));
        }
        if let (Some(mu_a), Some(mu_pi)) =
            (obs.predicted_logged_outcome, obs.predicted_policy_outcome)
            && (!mu_a.is_finite() || !mu_pi.is_finite())
        {
            return Err(Error::invalid("Outcome-model predictions must be finite."));
        }
    }
    if observations.iter().any(|obs| obs.propensity == 0.0) {
        return Err(Error::not_identified(
            "Observation propensity must be strictly positive for off-policy evaluation.",
        ));
    }

    let mut ips_terms = Vec::new();
    ips_terms
        .try_reserve_exact(n)
        .map_err(|_| Error::work_limit("OPE buffer allocation exceeded available memory."))?;
    let mut dm_terms = Vec::new();
    let mut dr_terms = Vec::new();
    if first_has_dr {
        dm_terms
            .try_reserve_exact(n)
            .map_err(|_| Error::work_limit("OPE buffer allocation exceeded available memory."))?;
        dr_terms
            .try_reserve_exact(n)
            .map_err(|_| Error::work_limit("OPE buffer allocation exceeded available memory."))?;
    }

    let (mut ips_room, mut dr_room) = (Room::new(), Room::new());
    let mut matched_weights = Vec::new();
    let mut max_w = 0.0_f64;

    for obs in observations {
        let matched = obs.logged_action == obs.policy_action;
        let w = if matched {
            let inv_p = 1.0 / obs.propensity;
            if !inv_p.is_finite() {
                return Err(Error::out_of_range(
                    "Importance weight 1 / propensity overflowed binary64.",
                ));
            }
            max_w = max_w.max(inv_p);
            matched_weights.push(inv_p);
            inv_p
        } else {
            0.0
        };
        let ips_i = if matched {
            obs.outcome / obs.propensity
        } else {
            0.0
        };
        if !ips_i.is_finite() {
            return Err(Error::out_of_range(
                "Importance-weighted outcome overflowed binary64.",
            ));
        }
        ips_terms.push(ips_i);
        // A row without a match adds zero, as an outcome of zero would.
        let seen = |outcome: f64, predicted: f64| {
            if matched {
                [outcome, predicted, obs.propensity]
            } else {
                [0.0, 0.0, 1.0]
            }
        };
        ips_room.add(ips_i, 0.0, seen(obs.outcome, 0.0));

        if let (Some(mu_a), Some(mu_pi)) =
            (obs.predicted_logged_outcome, obs.predicted_policy_outcome)
        {
            if !mu_a.is_finite() || !mu_pi.is_finite() {
                return Err(Error::invalid("Outcome-model predictions must be finite."));
            }
            let corr = if matched {
                (obs.outcome - mu_a) / obs.propensity
            } else {
                0.0
            };
            let dr_i = mu_pi + corr;
            if !corr.is_finite() || !dr_i.is_finite() {
                return Err(Error::out_of_range(
                    "Doubly robust influence term overflowed binary64.",
                ));
            }
            dm_terms.push(mu_pi);
            dr_terms.push(dr_i);
            dr_room.add(dr_i, mu_pi, seen(obs.outcome, mu_a));
        }
        let _ = w;
    }

    let matched_count = matched_weights.len();
    let ips_value = exact_mean(&ips_terms, "Targeting policy sum overflowed binary64.")?;

    // Scale-invariant Kish ESS: normalize weights by max_w so w^2 never overflows at tiny propensity.
    let effective_sample_size = if matched_count > 0 && max_w > 0.0 {
        let mut sw = ExactSum::new();
        let mut sw2 = ExactSum::new();
        for &w in &matched_weights {
            let wh = w / max_w;
            sw.add(wh);
            sw2.add(wh * wh);
        }
        let s1 = sw.sum("Targeting policy sum overflowed binary64.")?;
        let s2 = sw2.sum("Targeting policy sum overflowed binary64.")?;
        (s1 * s1) / s2
    } else {
        0.0
    };
    if !ips_value.is_finite() || !effective_sample_size.is_finite() {
        return Err(Error::out_of_range(
            "Off-policy summary statistic overflowed binary64.",
        ));
    }

    let z_crit = if let Some(conf) = confidence_level {
        let z = if conf < 1e-12 {
            // First term of the Maclaurin expansion of Phi^{-1}(0.5 + conf / 2):
            // z = conf * sqrt(pi / 2) * (1 + pi * conf^2 / 12 + ...). The terms left out are
            // below 1e-24 relative.
            conf * (PI / 2.0).sqrt()
        } else {
            let std_norm = Normal::new(0.0, 1.0)
                .map_err(|_| Error::invalid("Failed to construct standard normal distribution."))?;
            std_norm.inverse_cdf(0.5 * (1.0 + conf))
        };
        if !z.is_finite() {
            return Err(Error::out_of_range(
                "Normal critical value overflowed binary64.",
            ));
        }
        Some(z)
    } else {
        None
    };

    let ips_standard_error = if matched_count == 0 {
        None
    } else {
        scaled_sample_se(&ips_terms, &ips_room, ips_value)?
    };
    let (ips_ci_lower, ips_ci_upper) = match (z_crit, ips_standard_error) {
        (Some(z), Some(se)) => {
            let lo = ips_value - z * se;
            let hi = ips_value + z * se;
            if !lo.is_finite() || !hi.is_finite() {
                return Err(Error::out_of_range(
                    "Off-policy confidence interval overflowed binary64.",
                ));
            }
            (Some(normalize_zero(lo)), Some(normalize_zero(hi)))
        }
        _ => (None, None),
    };

    let (dm_value, dr_value, dr_standard_error, dr_ci_lower, dr_ci_upper) = if first_has_dr {
        let dm = exact_mean(&dm_terms, "Targeting policy sum overflowed binary64.")?;
        let dr = exact_mean(&dr_terms, "Targeting policy sum overflowed binary64.")?;
        if !dm.is_finite() || !dr.is_finite() {
            return Err(Error::out_of_range(
                "Direct-method or doubly robust value overflowed binary64.",
            ));
        }
        let se = if matched_count == 0 {
            None
        } else {
            scaled_sample_se(&dr_terms, &dr_room, dr)?
        };
        let (lo, hi) = match (z_crit, se) {
            (Some(z), Some(s)) => {
                let l = dr - z * s;
                let h = dr + z * s;
                if !l.is_finite() || !h.is_finite() {
                    return Err(Error::out_of_range(
                        "Doubly robust confidence interval overflowed binary64.",
                    ));
                }
                (Some(normalize_zero(l)), Some(normalize_zero(h)))
            }
            _ => (None, None),
        };
        (
            Some(normalize_zero(dm)),
            (matched_count > 0).then(|| normalize_zero(dr)),
            se,
            lo,
            hi,
        )
    } else {
        (None, None, None, None, None)
    };

    Ok(OpeResult {
        n_observations: n,
        matched_count,
        effective_sample_size: normalize_zero(effective_sample_size),
        ips_value: (matched_count > 0).then(|| normalize_zero(ips_value)),
        ips_standard_error,
        ips_ci_lower,
        ips_ci_upper,
        dm_value,
        dr_value,
        dr_standard_error,
        dr_ci_lower,
        dr_ci_upper,
        confidence_level,
    })
}
