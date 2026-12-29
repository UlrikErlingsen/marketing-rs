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

//! Tail-loss risk measures: Value-at-Risk (VaR) and Conditional Value-at-Risk (CVaR).
//!
//! Computes Value-at-Risk (`VaR_beta`) for a finite set of scenarios and Conditional
//! Value-at-Risk (`CVaR_beta`, also known as Expected Shortfall) via the convex
//! minimization formulation of Rockafellar and Uryasev (2000), which they extended to scenarios in 2002. When tied losses
//! straddle the `beta`-quantile, only the part of their probability beyond `beta`
//! counts towards the tail, and no tie is dropped. No distribution is fitted to
//! the losses. The results are rounded to binary64.
//!
//! # Sources
//!
//! - R. T. Rockafellar and S. Uryasev (2000), "Optimization of Conditional
//!   Value-at-Risk," *Journal of Risk* 2(3), 21–41,
//!   [DOI: 10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038)
//!   (author PDF <https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf>:
//!   Section 2, Theorem 1 and eqs. (1)–(9), pp. 4–6; Section 3, eq. (17), p. 8).
//! - R. T. Rockafellar and S. Uryasev (2002), "Conditional Value-at-Risk for General Loss
//!   Distributions," *Journal of Banking & Finance* 26(7), 1443–1471,
//!   [DOI: 10.1016/S0378-4266(02)00271-6](https://doi.org/10.1016/S0378-4266(02)00271-6)
//!   (author PDF <https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf>:
//!   Proposition 8, p. 13; Theorem 10, p. 14).

use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::exact_sum::{CountedSum, ExactSum, power_of_two_below, storage_rounding, whole_number};

/// How far the last digits of the weights and of the level can have moved a cumulative share of the weights from a
/// level that it equals on paper. `within` and `all` are the rounding of the weights up to there and of all of them.
fn share_rounding(level: f64, [within, all]: [f64; 2], total: f64) -> f64 {
    // The level and the quotient are rounded too.
    2.0 * storage_rounding(level)
        + ((1.0 - level) * within + level * (all - within).max(0.0)) / total
}

/// The losses beyond a level: those above VaR with their mass, and the part of the mass at VaR that belongs to them.
struct Tail {
    var: f64,
    /// The largest loss, above `var`.
    largest: f64,
    /// The smallest loss above `var`.
    next: f64,
    /// The mass above `var`.
    above: Dd,
    /// The part of the mass at `var` that lies beyond the level. Zero when the level ends at `var`.
    at_var: Dd,
}

impl Tail {
    /// CVaR and its excess over VaR: the mean of the tail's own losses, from one exact sum that is rounded once.
    fn means(
        &self,
        add_losses: impl FnOnce(&mut CountedSum),
        [overflow_msg, excess_msg, below_msg]: [&'static str; 3],
    ) -> Result<[f64; 2], Error> {
        if !(self.largest - self.var).is_finite() {
            return Err(Error::out_of_range(excess_msg));
        }
        let mass = dd::add(self.above, self.at_var);
        let mut sum = CountedSum::up_to(self.var.abs().max(self.largest.abs()));
        add_losses(&mut sum);
        let mut excess = sum.clone();
        excess.add(-self.var, self.above);
        sum.add(self.var, self.at_var);

        // Rounding the sum and then the quotient can take a mean of equal losses past them.
        let low = if self.at_var.hi > 0.0 {
            self.var
        } else {
            self.next
        };
        let cvar = sum.over(mass, overflow_msg)?.clamp(low, self.largest);
        let is_zero = sum.is_exact_zero() && self.var != 0.0;
        if !(cvar.is_normal() || (cvar == 0.0 && is_zero)) {
            return Err(Error::below_normal(below_msg, cvar));
        }
        Ok([cvar, excess.over(mass, excess_msg)?.max(0.0)])
    }
}

/// Maximum number of loss scenarios admitted by [`cvar`], [`weighted_cvar`] and
/// [`weighted_exceedance_curve`], and of quantiles admitted by the last one.
pub const MAX_SCENARIOS: usize = 5_000_000;

/// Value-at-Risk (`VaR_beta`) and Conditional Value-at-Risk
/// (`CVaR_beta`) for a finite scenario loss distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CvarResult {
    /// Confidence level `beta` in `(0, 1)`.
    pub confidence: f64,
    /// Tail probability `1 - beta`, which rounds to 1 for a tiny `beta`.
    pub tail_probability: f64,
    /// Value-at-Risk `alpha_beta`: the left endpoint of the minimizer interval
    /// `argmin_alpha F_beta(alpha)` (Rockafellar and Uryasev 2000, eqs. 6–7),
    /// equivalently `inf { z : P(L <= z) >= beta }`.
    pub var: f64,
    /// Right endpoint of the minimizer interval `A_beta = argmin_alpha F_beta(alpha)`.
    /// Equals `var` unless cumulative probability hits `beta` exactly at a jump point.
    pub var_upper: f64,
    /// Conditional Value-at-Risk `phi_beta = min_alpha F_beta(alpha)`
    /// (Rockafellar and Uryasev 2000, Theorem 1, eqs. 5 and 8–9).
    pub cvar: f64,
    /// Expected tail excess above VaR (`cvar - var >= 0.0`), rounded once from the losses
    /// themselves.
    pub tail_excess: f64,
    /// Tail severity ratio `cvar / var` when `var > 0.0` and the ratio is finite, or `None`
    /// otherwise.
    pub tail_severity_ratio: Option<f64>,
    /// Width of the flat VaR minimizer interval `var_upper - var >= 0.0`.
    pub flat_minimizer_width: f64,
    /// Number of strictly positive-weight scenarios contributing to the distribution.
    pub scenario_count: usize,
    /// Sum of supplied positive scenario weights (`n` for equal-weight [`cvar`]).
    pub total_weight: f64,
}

/// One point on an empirical (weighted) loss exceedance curve from [`weighted_exceedance_curve`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExceedancePoint {
    /// Requested quantile probability `q in (0, 1)`.
    pub quantile: f64,
    /// Discrete lower quantile loss threshold `z_q = inf { z : P(L <= z) >= q }`.
    pub loss: f64,
    /// Weighted share of scenarios with a loss above the threshold, `P(L > z_q)`, in `[0, 1]`.
    pub exceedance_probability: f64,
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Named inputs for [`cvar`].
///
/// `confidence_level` is a confidence fraction such as `0.95`. A percentage such as `95.0` is
/// refused. A tail probability such as `0.05` is accepted and read as a confidence of 5%.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvarInput<'a> {
    /// Scenario loss outcomes (higher values represent worse losses; finite).
    pub losses: &'a [f64],
    /// Confidence level `beta` as a fraction in `(0, 1)` (for example, `0.95` for 95% CVaR).
    pub confidence_level: f64,
}

/// Computes Value-at-Risk (`VaR_beta`) and Conditional Value-at-Risk
/// (`CVaR_beta`) for equally weighted scenario losses `L_1, ..., L_n`
/// (positive values denote larger losses; negative values denote gains).
///
/// Minimizes the Rockafellar and Uryasev (2000) piecewise-linear convex
/// objective (Section 2, eq. 9):
///
/// ```text
/// F_beta(z) = z + (1 / (n * (1 - beta))) * sum_{i=1}^n max(L_i - z, 0)
/// ```
///
/// For `n` equal-weight scenarios, `var` is the left endpoint of
/// `argmin_z F_beta(z)`, `var_upper` is its right endpoint, and
/// `cvar = F_beta(var)` splits any probability atom straddling `beta`
/// fractionally without dropping ties.
///
/// The level is compared with the shares `k / n` as `binary64` rounds them, so that `0.95` of 20
/// scenarios is exactly 19.
///
/// Losses are ranked [as stored](crate#numbers-as-stored), so two that are equal on paper can be parted when
/// one of them was calculated. Round them to cents first.
///
/// The answer describes the given scenarios. When these are a sample, such as past losses, the worst cases are
/// mostly missing. With at most `1 / (1 - beta)` losses, 20 at a level of 0.95, CVaR is the largest of them. For
/// log-normal losses with a true CVaR of 8.6 at that level, it averaged 5.6 over simulated samples of 10 losses and
/// 8.3 of 100.
///
/// # Units
///
/// - `losses`: scenario losses in consistent units (e.g., currency; larger values = worse loss).
/// - `confidence_level`: dimensionless confidence level `beta` in `(0, 1)`.
/// - Returned `var`, `var_upper`, `cvar`, `tail_excess`, and `flat_minimizer_width`: same loss
///   units as `losses`; `tail_probability` and `tail_severity_ratio`: dimensionless;
///   `total_weight`: scenario count (`losses.len() as f64`).
///
/// # Limits
///
/// At most [`MAX_SCENARIOS`] (`5,000,000`) loss scenarios.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty
///   `losses`, any non-finite loss, or `confidence_level` non-finite or outside `(0, 1)`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `losses.len() > MAX_SCENARIOS`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): excess-loss
///   difference or tail division overflows finite binary64.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): a nonzero
///   computed `cvar` underflows into subnormal binary64 or zero.
///
/// # Source
///
/// - R. T. Rockafellar and S. Uryasev (2000), "Optimization of Conditional
///   Value-at-Risk," *Journal of Risk* 2(3), 21–41,
///   [DOI: 10.21314/JOR.2000.038](https://doi.org/10.21314/JOR.2000.038)
///   (author PDF <https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf>:
///   Section 2, Theorem 1 and eqs. (4)–(9), pp. 4–6).
///
/// # Examples
///
/// ```
/// use marketing::risk::{CvarInput, cvar};
///
/// // Four equally likely losses 1, 3, 9, 15 at confidence 0.5:
/// // VaR = 3 (flat minimizer interval [3, 9]), CVaR = (9 + 15) / 2 = 12.
/// let res = cvar(&CvarInput {
///     losses: &[15.0, 1.0, 9.0, 3.0],
///     confidence_level: 0.5,
/// })?;
/// assert!((res.var - 3.0).abs() < 1e-12);
/// assert!((res.var_upper - 9.0).abs() < 1e-12);
/// assert!((res.cvar - 12.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::risk::cvar;
///
/// let _ = cvar(&[15.0, 1.0, 9.0, 3.0], 0.5);
/// ```
pub fn cvar(input: &CvarInput<'_>) -> Result<CvarResult, Error> {
    let CvarInput {
        losses,
        confidence_level: confidence,
    } = *input;
    if losses.is_empty() {
        return Err(Error::invalid("CVaR requires at least one loss scenario."));
    }
    if losses.len() > MAX_SCENARIOS {
        return Err(Error::work_limit(
            "CVaR scenario count exceeds MAX_SCENARIOS.",
        ));
    }
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(Error::invalid(
            "Confidence level must be a finite fraction strictly between 0 and 1 (for example, 0.95 for 95%, not 95).",
        ));
    }
    let tail_prob = 1.0 - confidence;
    if tail_prob <= 0.0 || !tail_prob.is_normal() {
        return Err(Error::invalid(
            "Tail probability (1 - confidence) must be positive normal binary64.",
        ));
    }

    let mut sorted = Vec::new();
    sorted
        .try_reserve_exact(losses.len())
        .map_err(|_| Error::work_limit("Unable to allocate CVaR sorting buffer."))?;
    for &l in losses {
        if !l.is_finite() {
            return Err(Error::invalid("All scenario losses must be finite."));
        }
        sorted.push(normalize_zero(l));
    }
    let n = sorted.len();
    let nf = n as f64;
    // Integer threshold: smallest k in 1..=n such that k / n >= confidence.
    // Evaluate k / n directly against binary64 `confidence` to avoid intermediate
    // rounding of `confidence * n`.
    let mut k_lo = ((confidence * nf).floor() as usize).clamp(1, n);
    while k_lo > 1 && ((k_lo - 1) as f64) / nf >= confidence {
        k_lo -= 1;
    }
    while k_lo < n && (k_lo as f64) / nf < confidence {
        k_lo += 1;
    }
    let (_, var_ref, right) = sorted.select_nth_unstable_by(k_lo - 1, f64::total_cmp);
    let var = *var_ref;

    // Every element in `right` is >= `var` under IEEE 754 total order (with -0.0 normalized).
    let mut ties_right = 0usize;
    let mut next = f64::INFINITY;
    let mut largest = var;
    for &l in right.iter() {
        if l == var {
            ties_right += 1;
        } else {
            next = next.min(l);
            largest = largest.max(l);
        }
    }
    let k_end = k_lo + ties_right;
    let ends_at_level = k_end < n && (k_end as f64) / nf == confidence;
    let var_upper = if ends_at_level { next } else { var };
    let [cvar_val, tail_excess] = if k_end < n {
        let at_var = if ends_at_level {
            dd::ZERO
        } else {
            dd::sub(whole_number(k_end as u128), dd::two_prod(nf, confidence))
        };
        let tail = Tail {
            var,
            largest,
            next,
            above: whole_number((n - k_end) as u128),
            at_var,
        };
        tail.means(
            |sum| {
                for &l in right.iter().filter(|&&l| l != var) {
                    sum.add_once(l);
                }
            },
            [
                "CVaR overflowed binary64.",
                "CVaR excess loss difference overflowed binary64.",
                "CVaR underflowed into subnormal binary64 or zero.",
            ],
        )?
    } else if var == 0.0 || var.is_normal() {
        [var, 0.0]
    } else {
        return Err(Error::below_normal(
            "CVaR underflowed into subnormal binary64 or zero.",
            var,
        ));
    };

    let tail_severity_ratio = if var > 0.0 {
        let r = cvar_val / var;
        r.is_finite().then_some(normalize_zero(r))
    } else {
        None
    };
    let flat_minimizer_width = normalize_zero((var_upper - var).max(0.0));

    Ok(CvarResult {
        confidence,
        tail_probability: tail_prob,
        var,
        var_upper,
        cvar: cvar_val,
        tail_excess,
        tail_severity_ratio,
        flat_minimizer_width,
        scenario_count: n,
        total_weight: nf,
    })
}

/// Named inputs for [`weighted_cvar`].
///
/// The field names show at the call site which slice holds the losses and which the weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedCvarInput<'a> {
    /// Scenario loss outcomes (higher values represent worse losses; finite).
    pub losses: &'a [f64],
    /// Non-negative scenario weights aligned with `losses` (at least one strictly positive).
    pub weights: &'a [f64],
    /// Confidence level `beta` as a fraction in `(0, 1)` (for example, `0.95` for 95% CVaR).
    pub confidence_level: f64,
}

/// Computes Value-at-Risk (`VaR_beta`) and Conditional Value-at-Risk
/// (`CVaR_beta`) for scenario losses with arbitrary nonnegative weights.
///
/// Weights are scaled internally by a power of two, the largest that is not above
/// their maximum, so that forming probabilities `p_i = w_i / sum_j w_j` does not overflow (a weight that is tiny
/// next to the largest can still be lost); zero-weight scenarios are ignored after validation. Minimizes the
/// objective of Rockafellar and Uryasev (2002, Theorem 10) for scenarios with unequal probabilities (their
/// Proposition 8):
///
/// ```text
/// F_beta(z) = z + (1 / (1 - beta)) * sum_{i=1}^n p_i * max(L_i - z, 0)
/// ```
///
/// A confidence that equals a cumulative share of the weights is reached at that loss. The
/// comparison allows for the last digit with which each weight and the level are stored, so that three
/// weights of `0.1` of a total of 1 reach `0.3`.
///
/// Losses are ranked [as stored](crate#numbers-as-stored), so two that are equal on paper can be parted when
/// one of them was calculated. Round them to cents first.
///
/// # Units
///
/// - `losses`: scenario losses in consistent units (e.g., currency; larger values = worse loss).
/// - `weights`: non-negative scenario probability/frequency weights (internally normalized).
/// - `confidence_level`: dimensionless confidence level `beta` in `(0, 1)`.
/// - Returned `var`, `var_upper`, `cvar`, `tail_excess`, and `flat_minimizer_width`: same loss
///   units as `losses`; `tail_probability` and `tail_severity_ratio`: dimensionless;
///   `total_weight`: sum of raw input `weights`.
///
/// # Limits
///
/// At most [`MAX_SCENARIOS`] (`5,000,000`) loss scenarios.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty
///   `losses`, length mismatch between `losses` and `weights`, any non-finite
///   loss or weight, any negative weight, all weights equal to `0.0`, or
///   `confidence_level` non-finite or outside `(0, 1)`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `losses.len() > MAX_SCENARIOS`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): total weight,
///   excess-loss accumulation, or final CVaR overflows finite binary64.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): a nonzero
///   computed `cvar` underflows into subnormal binary64 or zero, or a weight more than about 300
///   powers of ten below the largest one carries a visible part of `cvar`.
///
/// # Source
///
/// - R. T. Rockafellar and S. Uryasev (2002), "Conditional Value-at-Risk for General Loss
///   Distributions," *Journal of Banking & Finance* 26(7), 1443–1471,
///   [DOI: 10.1016/S0378-4266(02)00271-6](https://doi.org/10.1016/S0378-4266(02)00271-6)
///   (author PDF <https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf>:
///   Proposition 8, p. 13; Theorem 10, p. 14).
///
/// # Examples
///
/// ```
/// use marketing::risk::{WeightedCvarInput, weighted_cvar};
///
/// // The probability atom of 0.5 at loss 10 ends exactly at confidence 0.8:
/// // 0.3 at 0, 0.5 at 10, 0.2 at 30 => VaR_0.8 = 10, CVaR_0.8 = 30.
/// let res = weighted_cvar(&WeightedCvarInput {
///     losses: &[0.0, 10.0, 30.0],
///     weights: &[0.3, 0.5, 0.2],
///     confidence_level: 0.8,
/// })?;
/// assert!((res.var - 10.0).abs() < 1e-12);
/// assert!((res.cvar - 30.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::risk::weighted_cvar;
///
/// let _ = weighted_cvar(&[0.3, 0.5, 0.2], &[0.0, 10.0, 30.0], 0.8);
/// ```
pub fn weighted_cvar(input: &WeightedCvarInput<'_>) -> Result<CvarResult, Error> {
    let WeightedCvarInput {
        losses,
        weights,
        confidence_level: confidence,
    } = *input;
    if losses.is_empty() {
        return Err(Error::invalid("CVaR requires at least one loss scenario."));
    }
    if losses.len() != weights.len() {
        return Err(Error::invalid(
            "Losses and weights slices must have equal length.",
        ));
    }
    if losses.len() > MAX_SCENARIOS {
        return Err(Error::work_limit(
            "CVaR scenario count exceeds MAX_SCENARIOS.",
        ));
    }
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(Error::invalid(
            "Confidence level must be a finite fraction strictly between 0 and 1 (for example, 0.95 for 95%, not 95).",
        ));
    }
    let tail_prob = 1.0 - confidence;
    if tail_prob <= 0.0 || !tail_prob.is_normal() {
        return Err(Error::invalid(
            "Tail probability (1 - confidence) must be positive normal binary64.",
        ));
    }

    let mut max_w = 0.0_f64;
    let mut pos_count = 0usize;
    for (&l, &w) in losses.iter().zip(weights.iter()) {
        if !l.is_finite() {
            return Err(Error::invalid("All scenario losses must be finite."));
        }
        if !w.is_finite() || w < 0.0 {
            return Err(Error::invalid(
                "All scenario weights must be finite and nonnegative.",
            ));
        }
        if w > 0.0 {
            pos_count += 1;
            if w > max_w {
                max_w = w;
            }
        }
    }
    if pos_count == 0 {
        return Err(Error::invalid(
            "At least one scenario weight must be strictly positive.",
        ));
    }

    // Collect positive-weight scenarios sorted ascending by loss, with weights scaled by a power of
    // two. That scaling does not round, so a share that equals the confidence stays equal to it.
    let weight_unit = power_of_two_below(max_w);
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    pairs
        .try_reserve_exact(pos_count)
        .map_err(|_| Error::work_limit("Unable to allocate weighted CVaR sorting buffer."))?;
    let mut inexact_weights = 0usize;
    let mut raw_w_acc = ExactSum::new();
    let mut scaled_w_acc = ExactSum::new();
    for (&l, &w) in losses.iter().zip(weights.iter()) {
        if w > 0.0 {
            raw_w_acc.add(w);
            let u = w / weight_unit;
            if !u.is_finite() {
                return Err(Error::out_of_range(
                    "Scaled scenario weight overflowed binary64.",
                ));
            }
            // Only a scaled weight below the normal range can lose digits here.
            if u * weight_unit != w {
                inexact_weights += 1;
            }
            scaled_w_acc.add(u);
            pairs.push((normalize_zero(l), u));
        }
    }
    let total_weight = raw_w_acc.sum("Total scenario weight overflowed binary64.")?;
    let total_scaled = scaled_w_acc.sum("Scaled scenario weight sum overflowed binary64.")?;
    if !total_weight.is_finite() || !total_scaled.is_finite() || total_scaled <= 0.0 {
        return Err(Error::out_of_range(
            "Total scenario weight overflowed binary64.",
        ));
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    // Stream distinct loss atoms directly over `pairs` without allocating an atom vector.
    let mut cum_acc = ExactSum::new();
    let mut cum_rounding = 0.0_f64;
    let all_rounding: f64 = pairs.iter().map(|&(_, u)| storage_rounding(u)).sum();
    let mut approx_cum = 0.0_f64;
    let fast_threshold = confidence * total_scaled * (1.0 - 1e-6);
    let mut var = pairs[pairs.len() - 1].0;
    let mut tail_start = pairs.len();
    let mut ends_at_level = false;
    let mut idx = 0usize;
    while idx < pairs.len() {
        let z = pairs[idx].0;
        let mut run_end = idx + 1;
        while run_end < pairs.len() && pairs[run_end].0 == z {
            run_end += 1;
        }
        for &(_, u) in &pairs[idx..run_end] {
            cum_acc.add(u);
            cum_rounding += storage_rounding(u);
            approx_cum += u;
        }
        if approx_cum >= fast_threshold || run_end == pairs.len() {
            let cdf =
                cum_acc.share_of(&scaled_w_acc, "Cumulative weight sum overflowed binary64.")?;
            let allowance = share_rounding(confidence, [cum_rounding, all_rounding], total_scaled);
            if cdf >= confidence - allowance || run_end == pairs.len() {
                var = z;
                tail_start = run_end;
                ends_at_level = (cdf - confidence).abs() <= allowance;
                break;
            }
        }
        idx = run_end;
    }

    let var_upper = if tail_start < pairs.len() && ends_at_level {
        pairs[tail_start].0
    } else {
        var
    };

    let [cvar_val, tail_excess] = if tail_start < pairs.len() {
        let msg = "Weighted CVaR tail weight overflowed binary64.";
        let double = |sum: &ExactSum| match sum.double_or_zero() {
            Some(v) => Ok(v),
            None => Ok(Dd {
                hi: sum.sum(msg)?,
                lo: 0.0,
            }),
        };
        let mut above_acc = ExactSum::new();
        for &(_, u) in &pairs[tail_start..] {
            above_acc.add(u);
        }
        let above = double(&above_acc)?;
        let total = double(&scaled_w_acc)?;
        // Beside a level that is itself within its rounding of 1, almost no weight may be left above it.
        let at_var = if ends_at_level && above.hi >= 0.5 * tail_prob * total_scaled {
            dd::ZERO
        } else {
            dd::sub(double(&cum_acc)?, dd::mul_f64(total, confidence))
        };
        let largest = pairs[pairs.len() - 1].0;
        let tail = Tail {
            var,
            largest,
            next: pairs[tail_start].0,
            above,
            at_var,
        };
        let means = tail.means(
            |sum| {
                for &(l, u) in &pairs[tail_start..] {
                    sum.add(l, Dd { hi: u, lo: 0.0 });
                }
            },
            [
                "Weighted CVaR overflowed binary64.",
                "Weighted CVaR excess loss difference overflowed binary64.",
                "Weighted CVaR underflowed into subnormal binary64 or zero.",
            ],
        )?;
        if inexact_weights > 0 {
            // Each of these scaled weights is off by less than the smallest subnormal.
            let mass = tail_prob * total_scaled;
            let lost = (largest - var) * f64::from_bits(1) * inexact_weights as f64 / mass;
            if lost > 1e-12 * means[0].abs() {
                return Err(Error::below_normal(
                    "A scenario weight is too small beside the largest weight for an accurate weighted CVaR.",
                    means[0],
                ));
            }
        }
        means
    } else if var == 0.0 || var.is_normal() {
        [var, 0.0]
    } else {
        return Err(Error::below_normal(
            "Weighted CVaR underflowed into subnormal binary64 or zero.",
            var,
        ));
    };

    let tail_severity_ratio = if var > 0.0 {
        let r = cvar_val / var;
        r.is_finite().then_some(normalize_zero(r))
    } else {
        None
    };
    let flat_minimizer_width = normalize_zero((var_upper - var).max(0.0));

    Ok(CvarResult {
        confidence,
        tail_probability: tail_prob,
        var,
        var_upper,
        cvar: cvar_val,
        tail_excess,
        tail_severity_ratio,
        flat_minimizer_width,
        scenario_count: pos_count,
        total_weight,
    })
}

/// Named inputs for [`weighted_exceedance_curve`].
///
/// The field names show at the call site which slice holds the losses, the weights and the
/// quantiles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightedExceedanceInput<'a> {
    /// Scenario loss outcomes (higher values represent worse losses; finite).
    pub losses: &'a [f64],
    /// Optional non-negative scenario weights aligned with `losses` (uniform if `None`).
    pub weights: Option<&'a [f64]>,
    /// Requested quantile fractions strictly in `(0, 1)` (for example, `&[0.5, 0.9, 0.95]`).
    pub quantiles: &'a [f64],
}

/// Evaluates the empirical weighted (or unweighted) loss exceedance curve at the requested
/// quantile grid `quantiles` (each strictly in `(0, 1)`).
///
/// For each requested probability `q`, returns the discrete lower quantile threshold
/// `z_q = inf { z : P(L <= z) >= q }` (matching the Rockafellar–Uryasev [`CvarResult::var`]
/// convention) together with its strict exceedance probability `P(L > z_q)`.
///
/// A quantile level that equals a cumulative share of the weights is reached at that loss. The
/// comparison allows for the last digit with which each weight and the level are stored, so that three
/// weights of `0.1` of a total of 1 reach `0.3`.
///
/// Losses are ranked [as stored](crate#numbers-as-stored), so two that are equal on paper can be parted when
/// one of them was calculated. Round them to cents first.
///
/// # Units
///
/// - `losses` and returned `loss`: scenario loss units (e.g., currency).
/// - `weights`: optional non-negative scenario weights (internally normalized).
/// - `quantiles` and returned `quantile` / `exceedance_probability`: dimensionless probabilities
///   in `[0, 1]`.
///
/// # Limits
///
/// `losses.len()` and `quantiles.len()` are each capped at [`MAX_SCENARIOS`] (`5,000,000`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `losses` or `quantiles`,
///   length mismatch between `losses` and `weights`, non-finite losses/weights/quantiles, negative
///   or all-zero weights, or any quantile outside `(0, 1)`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `losses.len() > MAX_SCENARIOS` or
///   `quantiles.len() > MAX_SCENARIOS`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): weight scaling or accumulation
///   overflows `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): the weights above a returned loss
///   are not all zero, but their share of the total underflows into subnormal binary64 or zero.
///
/// # Examples
///
/// ```
/// use marketing::risk::{WeightedExceedanceInput, weighted_exceedance_curve};
///
/// let curve = weighted_exceedance_curve(&WeightedExceedanceInput {
///     losses: &[1.0, 3.0, 9.0, 15.0],
///     weights: None,
///     quantiles: &[0.25, 0.5, 0.75],
/// })?;
/// assert!((curve[0].loss - 1.0).abs() < 1e-12);
/// assert!((curve[0].exceedance_probability - 0.75).abs() < 1e-12);
/// assert!((curve[1].loss - 3.0).abs() < 1e-12);
/// assert!((curve[1].exceedance_probability - 0.5).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::risk::weighted_exceedance_curve;
///
/// let _ = weighted_exceedance_curve(&[0.25, 0.5, 0.75], None, &[1.0, 3.0, 9.0, 15.0]);
/// ```
pub fn weighted_exceedance_curve(
    input: &WeightedExceedanceInput<'_>,
) -> Result<Vec<ExceedancePoint>, Error> {
    let WeightedExceedanceInput {
        losses,
        weights,
        quantiles,
    } = *input;
    if losses.is_empty() {
        return Err(Error::invalid(
            "Exceedance curve requires at least one loss scenario.",
        ));
    }
    if losses.len() > MAX_SCENARIOS {
        return Err(Error::work_limit(
            "Exceedance curve scenario count exceeds MAX_SCENARIOS.",
        ));
    }
    if quantiles.is_empty() {
        return Err(Error::invalid(
            "Exceedance curve requires at least one quantile level.",
        ));
    }
    if quantiles.len() > MAX_SCENARIOS {
        return Err(Error::work_limit(
            "Exceedance curve quantile grid exceeds MAX_SCENARIOS.",
        ));
    }
    if quantiles
        .iter()
        .any(|&q| !q.is_finite() || q <= 0.0 || q >= 1.0)
    {
        return Err(Error::invalid(
            "All exceedance curve quantiles must be finite fractions strictly inside (0, 1) (for example, 0.95 for 95%, not 95).",
        ));
    }
    if losses.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("All scenario losses must be finite."));
    }

    let mut pairs: Vec<(f64, f64)> = Vec::new();
    let mut total_acc = ExactSum::new();
    match weights {
        Some(ws) => {
            if ws.len() != losses.len() {
                return Err(Error::invalid(
                    "Losses and weights slices must have equal length.",
                ));
            }
            let mut max_w = 0.0_f64;
            let mut pos_count = 0usize;
            for &w in ws {
                if !w.is_finite() || w < 0.0 {
                    return Err(Error::invalid(
                        "All scenario weights must be finite and nonnegative.",
                    ));
                }
                if w > 0.0 {
                    pos_count += 1;
                    if w > max_w {
                        max_w = w;
                    }
                }
            }
            if pos_count == 0 {
                return Err(Error::invalid(
                    "At least one scenario weight must be strictly positive.",
                ));
            }
            pairs
                .try_reserve_exact(pos_count)
                .map_err(|_| Error::work_limit("Unable to allocate exceedance sorting buffer."))?;
            let weight_unit = power_of_two_below(max_w);
            for (&l, &w) in losses.iter().zip(ws) {
                if w > 0.0 {
                    let u = w / weight_unit;
                    if !u.is_finite() {
                        return Err(Error::out_of_range(
                            "Scaled scenario weight overflowed binary64.",
                        ));
                    }
                    total_acc.add(u);
                    pairs.push((normalize_zero(l), u));
                }
            }
        }
        None => {
            pairs
                .try_reserve_exact(losses.len())
                .map_err(|_| Error::work_limit("Unable to allocate exceedance sorting buffer."))?;
            for &l in losses {
                pairs.push((normalize_zero(l), 1.0));
            }
            total_acc.add(losses.len() as f64);
        }
    }
    let total_scaled = total_acc.sum("Scaled scenario weight sum overflowed binary64.")?;
    if !total_scaled.is_finite() || total_scaled <= 0.0 {
        return Err(Error::out_of_range(
            "Total scenario weight overflowed binary64.",
        ));
    }

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let q_len = quantiles.len();
    let mut q_order: Vec<(f64, usize)> = Vec::new();
    q_order
        .try_reserve_exact(q_len)
        .map_err(|_| Error::work_limit("Unable to allocate exceedance quantile buffer."))?;
    for (i, &q) in quantiles.iter().enumerate() {
        q_order.push((q, i));
    }
    q_order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut out = Vec::new();
    out.try_reserve_exact(q_len)
        .map_err(|_| Error::work_limit("Unable to allocate exceedance curve output."))?;
    out.resize(
        q_len,
        ExceedancePoint {
            quantile: 0.0,
            loss: 0.0,
            exceedance_probability: 0.0,
        },
    );
    let mut matched: Vec<(usize, usize)> = Vec::new();
    matched
        .try_reserve_exact(q_len)
        .map_err(|_| Error::work_limit("Unable to allocate exceedance match buffer."))?;

    // Forward sweep over distinct loss atoms: evaluate the exact share only near query hits.
    let mut cum_acc = ExactSum::new();
    let mut cum_rounding = 0.0_f64;
    let all_rounding: f64 = pairs.iter().map(|&(_, u)| storage_rounding(u)).sum();
    let mut approx_cum = 0.0_f64;
    let mut q_ptr = 0usize;
    let mut idx = 0usize;
    while idx < pairs.len() && q_ptr < q_len {
        let z = pairs[idx].0;
        let mut run_end = idx + 1;
        while run_end < pairs.len() && pairs[run_end].0 == z {
            run_end += 1;
        }
        for &(_, u) in &pairs[idx..run_end] {
            cum_acc.add(u);
            cum_rounding += storage_rounding(u);
            approx_cum += u;
        }
        let next_q = q_order[q_ptr].0;
        if approx_cum >= next_q * total_scaled * (1.0 - 1e-6) || run_end == pairs.len() {
            let cdf = cum_acc
                .share_of(&total_acc, "Cumulative weight sum overflowed binary64.")?
                .clamp(0.0, 1.0);
            let reaches =
                |q: f64| cdf >= q - share_rounding(q, [cum_rounding, all_rounding], total_scaled);
            while q_ptr < q_len && (reaches(q_order[q_ptr].0) || run_end == pairs.len()) {
                let (q, orig_idx) = q_order[q_ptr];
                out[orig_idx].quantile = q;
                out[orig_idx].loss = z;
                matched.push((run_end, orig_idx));
                q_ptr += 1;
            }
        }
        idx = run_end;
    }

    // Backward cancellation-free suffix sweep for exact P(L > z_q) at matched atom boundaries.
    let mut suf_acc = ExactSum::new();
    let mut cur_pos = pairs.len();
    let mut last_eval: Option<(usize, f64)> = None;
    for &(run_end, orig_idx) in matched.iter().rev() {
        if let Some((prev_end, prev_ex)) = last_eval
            && prev_end == run_end
        {
            out[orig_idx].exceedance_probability = prev_ex;
            continue;
        }
        while cur_pos > run_end {
            let z_tail = pairs[cur_pos - 1].0;
            let mut r_start = cur_pos - 1;
            while r_start > run_end && pairs[r_start - 1].0 == z_tail {
                r_start -= 1;
            }
            for &(_, u) in &pairs[r_start..cur_pos] {
                suf_acc.add(u);
            }
            cur_pos = r_start;
        }
        let ex = normalize_zero(
            suf_acc
                .share_of(&total_acc, "Exceedance probability overflowed binary64.")?
                .clamp(0.0, 1.0),
        );
        if run_end < pairs.len() && ex < f64::MIN_POSITIVE {
            return Err(Error::below_normal(
                "Exceedance probability underflowed into subnormal binary64 or zero.",
                ex,
            ));
        }
        out[orig_idx].exceedance_probability = ex;
        last_eval = Some((run_end, ex));
    }

    Ok(out)
}
