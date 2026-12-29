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

//! Weighted survey inference, multi-wave tracking comparisons, linear trend tests, and Net
//! Promoter Score (NPS) inference.
//!
//! This module provides pure-Rust statistical primitives for repeated cross-sectional and
//! overlapping-panel marketing trackers:
//!
//! - **Survey weighting diagnostics** ([`kish_summary`]): Kish unequal-weighting design
//!   effect (`deff`) and effective sample size (`n_eff`). Both depend on the ratios to the
//!   largest weight. Even power-of-two scaling can change them if a scaled weight rounds
//!   in the subnormal range.
//! - **Weighted point estimates and intervals** ([`weighted_proportion`], [`weighted_mean`]):
//!   weighted proportions with both Kish-adjusted and Taylor-linearized standard errors plus
//!   effective-base Wilson score intervals, and weighted means with unbiased reliability-weighted
//!   variance and Student-`t` confidence intervals.
//! - **Wave-to-wave change tests** ([`compare_waves_proportion`], [`compare_waves_mean`]):
//!   two-wave difference inference supporting both independent cross-sectional samples
//!   (`overlap_fraction = 0`) and partially or fully overlapping longitudinal panels
//!   (`0 < overlap_fraction <= 1`), with this crate's overlap variance formula. The fraction comes from the
//!   weights of the people in both waves, see [`compare_waves_proportion`].
//! - **Multi-wave linear trend testing** ([`cochran_armitage_trend`]): Cochran (1954, not opened) and
//!   Armitage (1955, not opened) linear trend statistic across three or more ordered waves, decomposing
//!   Pearson's `chi^2` into 1-df linear trend and `(K - 2)`-df departure from linearity.
//! - **Net Promoter Score (NPS) inference** ([`nps_from_counts`], [`nps_from_scores`],
//!   [`compare_nps_waves`]): trinomial variance (`p_P + p_D - (p_P - p_D)^2`) scaled by the Kish
//!   effective sample size `n_eff` with two-wave comparison support.
//!
//! # Sources and conventions
//!
//! - L. Kish (1992), "Weighting for Unequal P_i", *Journal of Official Statistics* 8(2), 183–200
//!   (open at Statistics Sweden,
//!   <https://www.scb.se/contentassets/ca21efb41fee47d293bbee5bf7be7fb3/weighting-for-unequal-empemsubemiemsub.pdf>).
//!   Eq. (4.3), p. 191, gives the design effect `deff = n * sum(w_i^2) / (sum(w_i))^2`, an
//!   approximation for roughly equal element variances. By eq. (4.4) on that page, `deff - 1` is
//!   the squared coefficient of variation of the weights. The effective sample size `n / deff`
//!   (p. 192) is `n_eff = (sum(w_i))^2 / sum(w_i^2)`. The overlapping-sample difference variance
//!   stated in [`compare_waves_proportion`] and [`compare_waves_mean`] is this crate's.
//! - W. G. Cochran (1954, not opened), "Some Methods for Strengthening the Common χ² Tests", *Biometrics*
//!   10(4), 417–451, <https://doi.org/10.2307/3001616>, and P. Armitage (1955, not opened), "Tests for Linear
//!   Trends in Proportions and Frequencies", *Biometrics* 11(3), 375–386,
//!   <https://doi.org/10.2307/3001775>, cited as the usual references for the Cochran-Armitage
//!   linear trend test. The statistic and the residual departure-from-linearity partition are
//!   computed as [`cochran_armitage_trend`] defines them.
//! - E. B. Wilson (1927), "Probable Inference, the Law of Succession, and Statistical Inference",
//!   *Journal of the American Statistical Association* 22(158), 209–212,
//!   <https://doi.org/10.1080/01621459.1927.10502953>, for the binomial score confidence interval.
//! - F. F. Reichheld (2003, not opened), "The One Number You Need to Grow", *Harvard Business Review* 81(12),
//!   46–54, cited for the name Net Promoter Score. The classification (`0..=6` detractor, `7..=8`
//!   passive, `9..=10` promoter) and `NPS = p_promoter - p_detractor` are this crate's convention.
//!
//! Conventions of this crate:
//!
//! - All weight vectors require finite nonnegative entries with strictly positive sum; zero-weight
//!   rows are excluded from `n_positive`, `effective_sample_size`, and `design_effect` so adding
//!   zero-weight rows does not distort Kish's `deff`.
//! - [`weighted_proportion`] substitutes Kish's effective sample size `n_eff` for the unweighted
//!   trial count `n` inside Wilson's (1927) score interval formula. Equal positive weights give the usual
//!   Wilson formula in real arithmetic.
//! - Both [`weighted_proportion`] (`se_linearized`) and [`weighted_mean`] (`standard_error`) use
//!   the ratio-estimator Taylor-linearized standard error with finite-sample `n / (n - 1)`
//!   adjustment: `sqrt((n / (n - 1)) * sum(w_i^2 (y_i - y_bar)^2)) / sum(w_i)` over positive-weight
//!   observations (`0.0` when `n <= 1`).
//! - Answers that are all equal do not show how far an estimate can be off. A mean or a
//!   score is then refused, and [`Error::value`] gives it. A comparison is refused too, but
//!   [`compare_waves_mean`] accepts one wave without spread when the other varies.
//!   [`weighted_proportion`] still answers: its standard errors are `0.0` for a share of 0 or 1, but
//!   the Wilson interval does not use them and keeps its width.
//! - [`weighted_mean`] reports Student-`t` confidence intervals with degrees of freedom
//!   `df = (n_eff - 1.0).max(1.0)` when `n_eff > 1.0` and refuses when `n_eff <= 1.0`.
//! - [`nps_from_scores`] reports `nps` on `[-1.0, 1.0]` alongside `nps_points = 100.0 * nps` on
//!   `[-100.0, 100.0]` and scales the trinomial variance `p_P + p_D - nps^2` by `n_eff` when
//!   weights are supplied.
//!
//! ```
//! use marketing::tracking::{
//!     TrendWave, cochran_armitage_trend, compare_waves_proportion, kish_summary, nps_from_counts,
//! };
//!
//! let kish = kish_summary(&[1.0, 1.0, 2.0, 2.0])?;
//! assert!((kish.effective_sample_size - 3.6).abs() < 1e-12);
//! assert!((kish.design_effect - (4.0 / 3.6)).abs() < 1e-12);
//!
//! let diff = compare_waves_proportion(0.42, 500.0, 0.49, 520.0, 0.0, 0.0, 0.95)?;
//! assert!(diff.p_value < 0.05);
//!
//! let trend = cochran_armitage_trend(&[
//!     TrendWave { score: 1.0, successes: 80.0, total: 200.0 },
//!     TrendWave { score: 2.0, successes: 95.0, total: 200.0 },
//!     TrendWave { score: 3.0, successes: 112.0, total: 200.0 },
//! ])?;
//! assert!(trend.z_statistic > 3.0);
//!
//! let nps = nps_from_counts(180.0, 70.0, 50.0, 0.95)?;
//! assert!((nps.nps_points - (130.0 / 3.0)).abs() < 1e-10);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::Error;
use crate::close_fit::{beyond_decimals, constant, is_no_spread, level, leveled, one_difference};
use crate::exact_sum::{ExactSum, power_of_two_below};
use crate::experiment::student_t_central_quantile;
use statrs::distribution::{ChiSquared, ContinuousCDF, Normal};
use std::borrow::Cow;

mod randomized_response;
pub use randomized_response::{
    RandomizedResponseDesign, RandomizedResponseInput, RandomizedResponsePowerInput,
    RandomizedResponseResult, randomized_response_power, randomized_response_prevalence,
};

const INVALID_CONFIDENCE: Error =
    Error::invalid("tracking: confidence_level must be finite and in (0, 1)");
const EMPTY_INPUT: Error = Error::invalid("tracking: input slices must not be empty");
const NO_SPREAD: &str = "tracking: the answers that count show no spread beyond rounding, which does not show how far the estimate can be off";
/// The refusal of a comparison whose standard error would be zero.
const NO_SPREAD_IN_CHANGE: Error = Error::not_identified(
    "tracking: the waves show no spread, so the error of their difference is unknown",
);
const DIFFERENCE_OVERFLOWED: Error =
    Error::out_of_range("tracking: wave difference overflowed finite binary64");
const LOST_IN_ROUNDING: Error = Error::not_identified(
    "tracking: the changes of the respondents have no spread, or one that the rounding of the standard errors and the correlation hides; test the differences per respondent, for example with weighted_mean",
);
/// The share of its size to which a number counts as known that a caller calculated with running sums: 32 last digits.
const KNOWN: f64 = 32.0 * f64::EPSILON;
const LENGTH_MISMATCH: Error =
    Error::invalid("tracking: values and weights must have equal length");

fn neumaier_sum(iter: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for x in iter {
        let next = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - next) + x;
        } else {
            comp += (x - next) + sum;
        }
        sum = next;
    }
    sum + comp
}

fn require_confidence(confidence_level: f64) -> Result<(), Error> {
    if confidence_level > 0.0 && confidence_level < 1.0 {
        Ok(())
    } else {
        Err(INVALID_CONFIDENCE)
    }
}

fn normal_z(confidence_level: f64) -> Result<f64, Error> {
    require_confidence(confidence_level)?;
    if confidence_level < 1e-8 {
        // Phi^{-1}(1/2 + c/2) = sqrt(pi / 2) * c + O(c^3); for c < 1e-8 the relative cubic
        // remainder is below 3e-17 (< f64::EPSILON / 4), avoiding rounding 0.5 + 0.5 * c to 0.5.
        let z = std::f64::consts::FRAC_PI_2.sqrt() * confidence_level;
        if !z.is_finite() || z <= 0.0 {
            return Err(Error::out_of_range(
                "tracking: confidence_level underflowed binary64 quantiles",
            ));
        }
        return Ok(z);
    }
    let std_norm = Normal::new(0.0, 1.0).map_err(|_| Error::precision("normal init failed"))?;
    let z = std_norm.inverse_cdf(0.5 + 0.5 * confidence_level);
    if !z.is_finite() || z <= 0.0 {
        return Err(Error::out_of_range(
            "tracking: confidence_level is too close to 1 for binary64 quantiles",
        ));
    }
    Ok(z)
}

fn two_sided_normal_p(z: f64) -> f64 {
    let std_norm = Normal::new(0.0, 1.0).expect("standard normal");
    (2.0 * std_norm.sf(z.abs())).clamp(0.0, 1.0)
}

fn wilson_bounds(p: f64, n_eff: f64, z: f64) -> (f64, f64) {
    let z2 = z * z;
    let denom = 1.0 + z2 / n_eff;
    let center = (p + z2 / (2.0 * n_eff)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) + z2 / (4.0 * n_eff)) / n_eff).sqrt();
    (
        if p == 0.0 {
            0.0
        } else {
            (center - half).clamp(0.0, 1.0)
        },
        if p == 1.0 {
            1.0
        } else {
            (center + half).clamp(0.0, 1.0)
        },
    )
}

struct ScaledKish {
    n_positive: usize,
    max_w: f64,
    min_pos: f64,
    sum_scaled: f64,
    effective_sample_size: f64,
    design_effect: f64,
}

/// The values, or one value for all with a positive weight when these differ by rounding alone. Values
/// above `2^53` have no decimals and stay as they are.
fn leveled_where_counted<'a>(values: &'a [f64], weights: &[f64]) -> Cow<'a, [f64]> {
    let counted = || (values.iter().zip(weights)).filter_map(|(&v, &w)| (w > 0.0).then_some(v));
    if !constant(counted()) || beyond_decimals(counted()) {
        return values.into();
    }
    match level(&counted().collect::<Vec<f64>>()) {
        Some(level) => (values.iter().zip(weights))
            .map(|(&v, &w)| if w > 0.0 { level } else { v })
            .collect(),
        None => values.into(),
    }
}

/// The values through the door of [`leveled`], unless they are above `2^53`.
fn leveled_decimals(values: &[f64]) -> Cow<'_, [f64]> {
    if beyond_decimals(values.iter().copied()) {
        values.into()
    } else {
        leveled(values)
    }
}

fn kish_scaled_stats(weights: &[f64]) -> Result<ScaledKish, Error> {
    if weights.is_empty() {
        return Err(EMPTY_INPUT);
    }
    let mut max_w = 0.0_f64;
    let mut min_pos = f64::INFINITY;
    let mut n_positive = 0usize;
    for &w in weights {
        if !w.is_finite() || w < 0.0 {
            return Err(Error::invalid(
                "tracking: survey weights must be finite and nonnegative",
            ));
        }
        if w > 0.0 {
            n_positive += 1;
            if w > max_w {
                max_w = w;
            }
            if w < min_pos {
                min_pos = w;
            }
        }
    }
    if n_positive == 0 || max_w <= 0.0 {
        return Err(Error::invalid(
            "tracking: at least one survey weight must be strictly positive",
        ));
    }
    let sum_scaled = neumaier_sum(weights.iter().map(|&w| w / max_w));
    let sum_sq_scaled = neumaier_sum(weights.iter().map(|&w| {
        let u = w / max_w;
        u * u
    }));
    if !sum_scaled.is_finite() || !sum_sq_scaled.is_finite() || sum_sq_scaled <= 0.0 {
        return Err(Error::out_of_range(
            "tracking: scaled survey weight totals overflowed finite binary64",
        ));
    }
    let effective_sample_size = (sum_scaled * sum_scaled) / sum_sq_scaled;
    let design_effect = ((n_positive as f64) / effective_sample_size).max(1.0);

    Ok(ScaledKish {
        n_positive,
        max_w,
        min_pos,
        sum_scaled,
        effective_sample_size,
        design_effect,
    })
}

/// The population spread divided by the mean, including its low part when
/// centering. Keep zero weights out of both the count and the deviations.
fn weight_spread(weights: &[f64], scaled: &ScaledKish) -> Result<f64, Error> {
    if scaled.min_pos == scaled.max_w {
        return Ok(0.);
    }
    // Outside the ordinary range, scale by a power of two before taking
    // the mean. This preserves even a one-step difference in tiny weights.
    let mut normalized;
    let values = if !(1e-100..=1e100).contains(&scaled.max_w) || weights.len() != scaled.n_positive
    {
        let unit = power_of_two_below(scaled.max_w);
        normalized = Vec::with_capacity(scaled.n_positive);
        normalized.extend(weights.iter().filter(|&&w| w > 0.).map(|w| w / unit));
        &normalized[..]
    } else {
        weights
    };
    let mean =
        ExactSum::column(values).mean_parts(values.len(), "tracking: weight mean overflowed")?;
    let squares = crate::products::mapped_sum(values, |w| ((w - mean.hi) - mean.lo).powi(2));
    Ok((squares / values.len() as f64).sqrt() / mean.hi)
}

/// Kish unequal-weighting design effect and effective sample size summary.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KishSummary {
    /// Total number of supplied weights (including any zero weights).
    pub n_raw: usize,
    /// Number of strictly positive weights.
    pub n_positive: usize,
    /// Sum of weights `sum_i w_i`.
    pub sum_weights: f64,
    /// Kish effective sample size `n_eff = (sum_i w_i)^2 / sum_i w_i^2`.
    pub effective_sample_size: f64,
    /// Kish unequal-weighting design effect `deff = n_positive / effective_sample_size >= 1.0`.
    pub design_effect: f64,
    /// Population standard deviation of the positive weights divided by their mean.
    /// This can be positive even when `design_effect` rounds to one.
    pub weight_cv: f64,
    /// Smallest strictly positive weight.
    pub min_positive_weight: f64,
    /// Largest weight.
    pub max_weight: f64,
}

/// Computes Kish unequal-weighting diagnostics (`n_eff` and `deff`) for a slice of
/// nonnegative survey weights (Kish 1992, eqs. 4.3 and 4.4, p. 191, and p. 192).
///
/// Zero weights are left out of the count `n`. That is this crate's convention.
/// The coefficient of variation uses squared distances from the mean of the positive
/// weights. Subtracting one from the rounded design effect can lose the entire spread.
///
/// Division by the largest weight keeps the squares at most one. Small ratios or their
/// squares can underflow. The unscaled total must still be finite.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `weights` is empty,
///   contains any nonfinite or negative entry, or has no strictly positive weight.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the unscaled `sum_weights`
///   overflows finite binary64.
pub fn kish_summary(weights: &[f64]) -> Result<KishSummary, Error> {
    let weights = &leveled_where_counted(weights, weights)[..];
    let scaled = kish_scaled_stats(weights)?;
    let sum_weights = scaled.sum_scaled * scaled.max_w;
    if !sum_weights.is_finite() {
        return Err(Error::out_of_range(
            "tracking: survey weight totals overflowed finite binary64",
        ));
    }

    let weight_cv = weight_spread(weights, &scaled)?;
    Ok(KishSummary {
        n_raw: weights.len(),
        n_positive: scaled.n_positive,
        sum_weights,
        effective_sample_size: scaled.effective_sample_size,
        design_effect: scaled.design_effect,
        weight_cv,
        min_positive_weight: scaled.min_pos,
        max_weight: scaled.max_w,
    })
}

/// Weighted proportion estimate with Kish effective base, linearized standard error, and Wilson
/// confidence interval.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WeightedProportion {
    /// Weighted proportion estimate `sum(w_i y_i) / sum(w_i)` in `[0, 1]`.
    pub proportion: f64,
    /// Number of strictly positive-weight observations.
    pub n_positive: usize,
    /// Kish effective sample size `n_eff`.
    pub effective_sample_size: f64,
    /// Kish unequal-weighting design effect `deff`.
    pub design_effect: f64,
    /// Kish-adjusted binomial standard error `sqrt(p * (1 - p) / n_eff)`.
    pub se_kish: f64,
    /// Ratio-estimator Taylor-linearized standard error
    /// `sqrt((n / (n - 1)) * sum(w_i^2 (y_i - p)^2)) / sum(w_i)` (zero when `n_positive <= 1`).
    pub se_linearized: f64,
    /// Lower endpoint of the effective-base Wilson score confidence interval.
    pub ci_lower: f64,
    /// Upper endpoint of the effective-base Wilson score confidence interval.
    pub ci_upper: f64,
    /// Requested nominal confidence level.
    pub confidence_level: f64,
}

/// Estimates a weighted binary proportion with Kish effective sample size, linearized standard
/// error, and effective-base Wilson (1927) confidence interval.
///
/// Passing `weights = None` assigns equal unit weights (`deff = 1.0`, `n_eff = indicators.len()`).
///
/// At 0% and at 100%, `se_kish` and `se_linearized` are zero. The interval does not use them and keeps its width.
///
/// Counts are whole numbers, so a 95% interval can miss the true share a little more or less often than 5%: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample). Every row counts as independent: see
/// [Rows that belong together](crate#rows-that-belong-together).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `indicators` is empty,
/// `weights` length disagrees or contains invalid/all-zero weights, or `confidence_level` is
/// outside `(0, 1)`.
/// Returns `OutOfRange` if the requested confidence level produces an unrepresentable quantile.
pub fn weighted_proportion(
    indicators: &[bool],
    weights: Option<&[f64]>,
    confidence_level: f64,
) -> Result<WeightedProportion, Error> {
    if indicators.is_empty() {
        return Err(EMPTY_INPUT);
    }
    let z = normal_z(confidence_level)?;
    let unit_weights;
    let w_slice: &[f64] = match weights {
        Some(w) => {
            if w.len() != indicators.len() {
                return Err(LENGTH_MISMATCH);
            }
            w
        }
        None => {
            unit_weights = vec![1.0; indicators.len()];
            &unit_weights
        }
    };
    let w_slice = &leveled_where_counted(w_slice, w_slice)[..];
    let kish = kish_scaled_stats(w_slice)?;
    let max_w = kish.max_w;
    let sum_u = kish.sum_scaled;
    let sum_uy = neumaier_sum(
        indicators
            .iter()
            .zip(w_slice)
            .map(|(&y, &w)| if y { w / max_w } else { 0.0 }),
    );
    let proportion = (sum_uy / sum_u).clamp(0.0, 1.0);
    let se_kish = (proportion * (1.0 - proportion) / kish.effective_sample_size).sqrt();
    let se_linearized = if kish.n_positive <= 1 {
        0.0
    } else {
        let n_pos = kish.n_positive as f64;
        let sum_sq = neumaier_sum(indicators.iter().zip(w_slice).filter_map(|(&y, &w)| {
            if w > 0.0 {
                let u = w / max_w;
                let diff = f64::from(u8::from(y)) - proportion;
                Some((u * diff) * (u * diff))
            } else {
                None
            }
        }));
        ((n_pos / (n_pos - 1.0)) * sum_sq).sqrt() / sum_u
    };
    let (ci_lower, ci_upper) = wilson_bounds(proportion, kish.effective_sample_size, z);

    Ok(WeightedProportion {
        proportion,
        n_positive: kish.n_positive,
        effective_sample_size: kish.effective_sample_size,
        design_effect: kish.design_effect,
        se_kish,
        se_linearized,
        ci_lower,
        ci_upper,
        confidence_level,
    })
}

/// Weighted sample mean with reliability-weighted standard deviation, linearized standard error,
/// and Student-`t` confidence interval.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WeightedMean {
    /// Weighted mean `sum(w_i x_i) / sum(w_i)`.
    pub mean: f64,
    /// Reliability-weighted sample standard deviation `sqrt(sum(w_i (x_i - mean)^2) / (sum(w_i) -
    /// sum(w_i^2) / sum(w_i)))`.
    pub std_dev: f64,
    /// Ratio-estimator Taylor-linearized standard error of the weighted mean.
    pub standard_error: f64,
    /// Number of strictly positive-weight observations.
    pub n_positive: usize,
    /// Kish effective sample size `n_eff`.
    pub effective_sample_size: f64,
    /// Kish unequal-weighting design effect `deff`.
    pub design_effect: f64,
    /// Effective degrees of freedom `(n_eff - 1.0).max(1.0)` used for the Student-`t` interval.
    pub df: f64,
    /// Lower confidence bound.
    pub ci_lower: f64,
    /// Upper confidence bound.
    pub ci_upper: f64,
    /// Requested nominal confidence level.
    pub confidence_level: f64,
}

/// Estimates a weighted mean, reliability-weighted standard deviation, linearized standard error,
/// and Student-`t` confidence interval.
///
/// The interval suits many respondents of about equal size. For spending, where a few customers buy
/// most, the 95% interval of 30 customers missed the true mean in 21 of 100 simulated samples: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample). With several rows of one
/// person, make one row of them first: see
/// [Rows that belong together](crate#rows-that-belong-together).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `values` is empty or
/// contains nonfinite numbers, `weights` is invalid or mismatched, or `confidence_level` is
/// outside `(0, 1)`. Returns [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if
/// one respondent has all the weight or if all values are equal: such data do not show how far the mean
/// can be off, and [`Error::value`] gives the mean. Returns [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange)
/// if dispersion, confidence bounds, or extreme quantiles overflow binary64.
pub fn weighted_mean(
    values: &[f64],
    weights: Option<&[f64]>,
    confidence_level: f64,
) -> Result<WeightedMean, Error> {
    if values.is_empty() {
        return Err(EMPTY_INPUT);
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("tracking: values must be finite"));
    }
    require_confidence(confidence_level)?;
    let unit_weights;
    let w_slice: &[f64] = match weights {
        Some(w) => {
            if w.len() != values.len() {
                return Err(LENGTH_MISMATCH);
            }
            w
        }
        None => {
            unit_weights = vec![1.0; values.len()];
            &unit_weights
        }
    };
    let values = &leveled_where_counted(values, w_slice)[..];
    let w_slice = &leveled_where_counted(w_slice, w_slice)[..];
    let kish = kish_scaled_stats(w_slice)?;
    if kish.n_positive < 2 {
        let only = (values.iter().zip(w_slice)).find(|&(_, &w)| w > 0.0);
        return Err(Error::no_spread(
            "tracking: one answer does not show how far the mean can be off; weighted_mean needs at least two with a positive weight",
            only.map_or(0.0, |(&v, _)| v),
        ));
    }
    let max_w = kish.max_w;
    let sum_u = kish.sum_scaled;
    let sum_u2 = neumaier_sum(w_slice.iter().map(|&w| {
        let u = w / max_w;
        u * u
    }));
    // Shift by first positive-weight value to avoid cancellation when values have large offsets.
    let anchor = values
        .iter()
        .zip(w_slice)
        .find_map(|(&x, &w)| (w > 0.0).then_some(x))
        .unwrap_or(0.0);
    // Retain the mean offset separately. Adding a large common origin can
    // round it to an endpoint even for two equally weighted observations.
    let scale = values
        .iter()
        .zip(w_slice)
        .filter(|&(_, &w)| w > 0.0)
        .map(|(&x, _)| (x - anchor).abs())
        .fold(0.0, f64::max);
    if scale == 0.0 {
        return Err(Error::no_spread(NO_SPREAD, anchor));
    }
    let offset = |x: f64| (x - anchor) / scale;
    let center = neumaier_sum(
        values
            .iter()
            .zip(w_slice)
            .filter(|&(_, &w)| w > 0.0)
            .map(|(&x, &w)| (w / max_w) * offset(x)),
    ) / sum_u;
    let mean = center.mul_add(scale, anchor);
    if !mean.is_finite() {
        return Err(Error::out_of_range(
            "tracking: weighted mean overflowed finite binary64",
        ));
    }

    let denom_rel = sum_u - sum_u2 / sum_u;
    if kish.effective_sample_size <= 1.0 || !(denom_rel > 0.0 && denom_rel.is_finite()) {
        return Err(Error::no_spread(
            "tracking: one answer has all the weight, which does not show how far the mean can be off",
            mean,
        ));
    }
    let sum_u_dev2 = neumaier_sum(values.iter().zip(w_slice).filter_map(|(&x, &w)| {
        if w > 0.0 {
            let d = offset(x) - center;
            Some((w / max_w) * d * d)
        } else {
            None
        }
    }));
    let std_dev = (sum_u_dev2 / denom_rel).sqrt() * scale;

    let n_pos = kish.n_positive as f64;
    let sum_u2_dev2 = neumaier_sum(values.iter().zip(w_slice).filter_map(|(&x, &w)| {
        if w > 0.0 {
            let ud = (w / max_w) * (offset(x) - center);
            Some(ud * ud)
        } else {
            None
        }
    }));
    let standard_error = ((n_pos / (n_pos - 1.0)) * sum_u2_dev2).sqrt() / sum_u * scale;
    if !std_dev.is_finite() || !standard_error.is_finite() {
        return Err(Error::out_of_range(
            "tracking: weighted dispersion overflowed finite binary64",
        ));
    }

    let df = (kish.effective_sample_size - 1.0).max(1.0);
    let t_crit = student_t_central_quantile(confidence_level, df)?;
    let half = t_crit * standard_error;
    let ci_lower = mean - half;
    let ci_upper = mean + half;
    if !half.is_finite() || !ci_lower.is_finite() || !ci_upper.is_finite() {
        return Err(Error::out_of_range(
            "tracking: weighted confidence interval overflowed finite binary64",
        ));
    }

    Ok(WeightedMean {
        mean,
        std_dev,
        standard_error,
        n_positive: kish.n_positive,
        effective_sample_size: kish.effective_sample_size,
        design_effect: kish.design_effect,
        df,
        ci_lower,
        ci_upper,
        confidence_level,
    })
}

/// Two-wave difference test result (wave 2 minus wave 1), supporting independent cross-sectional
/// waves and overlapping longitudinal panels.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WaveComparison {
    /// Wave 1 estimate.
    pub wave1_estimate: f64,
    /// Wave 2 estimate.
    pub wave2_estimate: f64,
    /// Change `wave2_estimate - wave1_estimate`.
    pub difference: f64,
    /// Standard error of `difference` accounting for optional panel overlap.
    pub standard_error: f64,
    /// Two-sided Wald `z`-statistic `difference / standard_error`.
    pub z_statistic: f64,
    /// Two-sided asymptotic normal `p`-value.
    pub p_value: f64,
    /// Lower confidence bound on `difference`.
    pub ci_lower: f64,
    /// Upper confidence bound on `difference`.
    pub ci_upper: f64,
    /// Requested nominal confidence level.
    pub confidence_level: f64,
}

fn validate_overlap(overlap_fraction: f64, overlap_correlation: f64) -> Result<(), Error> {
    if !overlap_fraction.is_finite() || !(0.0..=1.0).contains(&overlap_fraction) {
        return Err(Error::invalid(
            "tracking: overlap_fraction must be finite and in [0, 1]",
        ));
    }
    if !overlap_correlation.is_finite() || !(-1.0..=1.0).contains(&overlap_correlation) {
        return Err(Error::invalid(
            "tracking: overlap_correlation must be finite and in [-1, 1]",
        ));
    }
    Ok(())
}

/// The standard error of one wave, and what one last digit of the numbers it comes from moves it by, in last digits.
struct WaveError {
    error: f64,
    moved: f64,
}

/// The error of a change, `sqrt((s1 - s2)^2 + 2 (1 - f rho) s1 s2)`. The two parts are kept in units of the errors, also
/// for a full panel.
///
/// With errors above zero there is no spread only when they are equal and `f rho` is 1. Both count as known to 32 last
/// digits, which covers the running sums they usually come from. With equal errors the variance has to be at least eight
/// times what that can put into it. Errors that are apart are a spread, whatever the correlation.
fn change_se(waves: [WaveError; 2], f: f64, rho: f64) -> Result<f64, Error> {
    let [s1, s2] = [waves[0].error, waves[1].error];
    let largest = s1.max(s2);
    if largest == 0.0 {
        return Err(NO_SPREAD_IN_CHANGE);
    }
    let own = (-f).mul_add(rho, 1.0);
    let [a, b] = [s1 / largest, s2 / largest];
    let [da, db] = waves.map(|w| KNOWN * ((w.error + w.moved) / largest));
    let gap = (a - b).abs();
    let equal = gap <= da + db;
    let variance = gap * gap + 2.0 * own * a * b;
    let rounding = (2.0 * gap + da + db) * (da + db)
        + 2.0 * own * (a * db + b * da + da * db)
        + 2.0 * KNOWN * a * b;
    if equal && variance < 8.0 * rounding {
        return Err(LOST_IN_ROUNDING);
    }
    let cross = (2.0 * own).sqrt() * s1.sqrt() * s2.sqrt();
    Ok((s1 - s2).hypot(cross))
}

fn finish_wave_comparison(
    w1: f64,
    w2: f64,
    se: f64,
    confidence_level: f64,
) -> Result<WaveComparison, Error> {
    let z_crit = normal_z(confidence_level)?;
    if !se.is_finite() {
        return Err(Error::out_of_range(
            "tracking: wave standard error overflowed binary64",
        ));
    }
    let diff = w2 - w1;
    if !diff.is_finite() {
        return Err(DIFFERENCE_OVERFLOWED);
    }
    if se == 0.0 {
        return Err(NO_SPREAD_IN_CHANGE);
    }
    let z_stat = diff / se;
    if !z_stat.is_finite() {
        return Err(Error::out_of_range(
            "tracking: wave Wald z-statistic overflowed finite binary64",
        ));
    }
    let p_val = two_sided_normal_p(z_stat);
    let half = z_crit * se;
    let ci_lower = diff - half;
    let ci_upper = diff + half;
    if !half.is_finite() || !ci_lower.is_finite() || !ci_upper.is_finite() {
        return Err(Error::out_of_range(
            "tracking: wave confidence interval overflowed finite binary64",
        ));
    }
    Ok(WaveComparison {
        wave1_estimate: w1,
        wave2_estimate: w2,
        difference: diff,
        standard_error: se,
        z_statistic: z_stat,
        p_value: p_val,
        ci_lower,
        ci_upper,
        confidence_level,
    })
}

/// Compares two wave proportions `(wave2_p - wave1_p)` using effective sample sizes and optional
/// panel overlap, with this crate's variance formula below.
///
/// With `se1 = sqrt(p1 (1 - p1) / n_eff_1)` and `se2 = sqrt(p2 (1 - p2) / n_eff_2)`, the variance
/// of the wave change is evaluated in cancellation-free form as
/// `(se1 - se2)^2 + 2 * (1 - overlap_fraction * overlap_correlation) * se1 * se2`, which equals
/// `se1^2 + se2^2 - 2 * overlap_fraction * overlap_correlation * se1 * se2`.
///
/// `overlap_fraction` is the overlap of the two weighted samples, in `[0, 1]`: the sum of `w1 * w2` over the people
/// who are in both waves, divided by `sqrt(sum(w1^2) * sum(w2^2))`, where each sum is over its whole wave. With equal
/// weights it is `n_overlap / sqrt(n_1 * n_2)`. With unequal weights that count can be far off, because people with large
/// weights carry most of the error. `overlap_correlation` is the correlation in
/// `[-1, 1]` between the two answers of the people who are in both waves.
///
/// The p-value uses the normal distribution, which is rough for few people and for shares near 0 or 1. When half say
/// yes in both waves, it is below 0.05 in 8.5% of pairs of waves with 10 people, and in 9.3% with 100 against 10: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample). The people of a wave count as
/// independent: see [Rows that belong together](crate#rows-that-belong-together).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if proportions are outside
/// `[0, 1]`, effective sample sizes are not positive, overlap arguments are out of range, or
/// `confidence_level` is outside `(0, 1)`. Returns
/// [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if either proportion is 0 or 1, or within 32 times
/// [`f64::EPSILON`] of it. The formula `p (1 - p)` then gives that wave no error, or one made of rounding, however
/// few people it has. For two independent waves with counts, use
/// [`two_proportion_test`](crate::experiment::two_proportion_test). It is also refused when the changes of a full
/// panel [show no spread](compare_waves_mean#a-full-panel). Returns
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if extreme quantiles or derived bounds overflow finite
/// binary64.
pub fn compare_waves_proportion(
    wave1_p: f64,
    wave1_n_eff: f64,
    wave2_p: f64,
    wave2_n_eff: f64,
    overlap_fraction: f64,
    overlap_correlation: f64,
    confidence_level: f64,
) -> Result<WaveComparison, Error> {
    if !wave1_p.is_finite() || !(0.0..=1.0).contains(&wave1_p) {
        return Err(Error::invalid("tracking: wave1_p must be in [0, 1]"));
    }
    if !wave2_p.is_finite() || !(0.0..=1.0).contains(&wave2_p) {
        return Err(Error::invalid("tracking: wave2_p must be in [0, 1]"));
    }
    if !wave1_n_eff.is_finite()
        || wave1_n_eff <= 0.0
        || !wave2_n_eff.is_finite()
        || wave2_n_eff <= 0.0
    {
        return Err(Error::invalid(
            "tracking: effective sample sizes must be finite and positive",
        ));
    }
    validate_overlap(overlap_fraction, overlap_correlation)?;
    if [wave1_p, wave2_p].iter().any(|p| p.min(1.0 - p) <= KNOWN) {
        return Err(Error::not_identified(
            "tracking: a wave with a share of 0 or 1 does not show its own error; use experiment::two_proportion_test for two independent waves with counts",
        ));
    }
    let se1 = (wave1_p * (1.0 - wave1_p) / wave1_n_eff).sqrt();
    let se2 = (wave2_p * (1.0 - wave2_p) / wave2_n_eff).sqrt();
    // One last digit of `p` is one of `p` in the variance `p (1 - p) / n` too.
    let wave = |error: f64, p: f64, n: f64| WaveError {
        error,
        moved: p / (2.0 * n * error),
    };
    let waves = [
        wave(se1, wave1_p, wave1_n_eff),
        wave(se2, wave2_p, wave2_n_eff),
    ];
    let se = change_se(waves, overlap_fraction, overlap_correlation)?;
    finish_wave_comparison(wave1_p, wave2_p, se, confidence_level)
}

/// Compares two wave means `(wave2_mean - wave1_mean)` given standard deviations, effective
/// sample sizes, and optional panel overlap, with this crate's variance formula below.
///
/// With `se1 = wave1_sd / sqrt(wave1_n_eff)` and `se2 = wave2_sd / sqrt(wave2_n_eff)`, the
/// difference variance is `(se1 - se2)^2 + 2 * (1 - overlap_fraction * overlap_correlation) * se1 * se2`,
/// with `overlap_fraction` as defined for [`compare_waves_proportion`], from the products of the weights, and
/// `overlap_correlation` the correlation in `[-1, 1]` between the two answers of the people who are in both waves.
///
/// The p-value uses the normal distribution. Without any change it was below 0.05 in 12 of 100
/// simulated pairs of waves with 3 answers, 7 with 10, 5 with 30, and 7 with 100 answers against 10: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample). For two independent waves of few people,
/// [`welch_t_test`](crate::experiment::welch_t_test) on their answers allows for the small number. The people of a
/// wave count as independent: see [Rows that belong together](crate#rows-that-belong-together).
///
/// # A full panel
///
/// When the answers vary and everybody moved by the same amount and kept the same weight, the correlation is 1 and
/// the standard errors are equal. The changes then have no spread, and the comparison is refused. Both count as such
/// when their last digits explain the rest. Standard errors that are apart are a spread, also with a correlation of
/// 1.
///
/// Near a correlation of 1 its last digit decides. It alone is worth an error of 15 billionths of the standard
/// error of one wave. An error of the change that is not well above that is made of rounding, in either
/// direction. Calculate the change of each person instead, and use [`weighted_mean`] on the changes.
/// Correlations of 0.9, 0.99 or 0.999 are far from this limit.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if means are nonfinite,
/// standard deviations are negative or nonfinite, effective sample sizes are not positive,
/// overlap arguments are out of range, or `confidence_level` is outside `(0, 1)`. Returns
/// [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if both standard deviations are zero
/// or the changes of a [full panel](#a-full-panel) show no spread: the data then do not show how far
/// the difference can be off. One wave with a standard deviation of zero is accepted and adds nothing
/// to the error. Returns
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the
/// wave difference, the Wald z statistic (for example with a subnormal standard error), the
/// confidence interval bounds, or extreme quantiles overflow finite binary64.
#[allow(clippy::too_many_arguments)]
pub fn compare_waves_mean(
    wave1_mean: f64,
    wave1_sd: f64,
    wave1_n_eff: f64,
    wave2_mean: f64,
    wave2_sd: f64,
    wave2_n_eff: f64,
    overlap_fraction: f64,
    overlap_correlation: f64,
    confidence_level: f64,
) -> Result<WaveComparison, Error> {
    if !wave1_mean.is_finite() || !wave2_mean.is_finite() {
        return Err(Error::invalid("tracking: wave means must be finite"));
    }
    if !wave1_sd.is_finite() || wave1_sd < 0.0 || !wave2_sd.is_finite() || wave2_sd < 0.0 {
        return Err(Error::invalid(
            "tracking: wave standard deviations must be finite and nonnegative",
        ));
    }
    if !wave1_n_eff.is_finite()
        || wave1_n_eff <= 0.0
        || !wave2_n_eff.is_finite()
        || wave2_n_eff <= 0.0
    {
        return Err(Error::invalid(
            "tracking: effective sample sizes must be finite and positive",
        ));
    }
    validate_overlap(overlap_fraction, overlap_correlation)?;
    let se1 = wave1_sd / wave1_n_eff.sqrt();
    let se2 = wave2_sd / wave2_n_eff.sqrt();
    // The rounding of the values, which are about as large as their mean, is in their standard deviation.
    let wave = |error: f64, mean: f64, n: f64| WaveError {
        error,
        moved: mean.abs() / n.sqrt(),
    };
    if !(wave2_mean - wave1_mean).is_finite() {
        return Err(DIFFERENCE_OVERFLOWED);
    }
    let waves = [
        wave(se1, wave1_mean, wave1_n_eff),
        wave(se2, wave2_mean, wave2_n_eff),
    ];
    let se = change_se(waves, overlap_fraction, overlap_correlation)?;
    finish_wave_comparison(wave1_mean, wave2_mean, se, confidence_level)
}

/// One ordered wave input for [`cochran_armitage_trend`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrendWave {
    /// Numeric wave score (for example wave index `1.0, 2.0, 3.0` or elapsed weeks).
    pub score: f64,
    /// Number of successes (integer or effective count, `0 <= successes <= total`).
    pub successes: f64,
    /// Total sample size (integer or effective base, `total > 0`).
    pub total: f64,
}

/// Output of the Cochran (1954, not opened) and Armitage (1955, not opened) test for linear trend in proportions across
/// `K >= 3` ordered waves.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CochranArmitageResult {
    /// Number of waves `K`.
    pub n_waves: usize,
    /// Pooled proportion across all waves `sum(x_i) / sum(n_i)`.
    pub pooled_proportion: f64,
    /// Weighted linear trend slope `b` (change in proportion per unit of `score`).
    pub linear_slope: f64,
    /// Signed Cochran-Armitage `Z` statistic (positive for an upward trend in `score`).
    pub z_statistic: f64,
    /// 1-df linear trend chi-square `Z^2`.
    pub chi_square_trend: f64,
    /// Two-sided `p`-value for the linear trend test.
    pub p_value: f64,
    /// Overall `(K - 1)`-df Pearson chi-square for homogeneity across waves.
    pub chi_square_pearson: f64,
    /// Residual `(K - 2)`-df departure-from-linearity chi-square (`chi_square_pearson - chi_square_trend`).
    pub chi_square_departure: f64,
    /// Degrees of freedom `K - 2` for the departure-from-linearity test.
    pub departure_df: usize,
    /// Asymptotic `p`-value for departure from linearity.
    pub departure_p_value: f64,
}

/// Performs the Cochran (1954, not opened) and Armitage (1955, not opened) test for a linear trend in binary proportions
/// across `K >= 3` ordered waves, alongside the `(K - 2)`-df departure-from-linearity partition.
///
/// The mix of respondents must be the same in every wave. Another mix can look like a trend: compare within
/// groups.
///
/// Every row counts as independent: see [Rows that belong together](crate#rows-that-belong-together).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if fewer than three waves are
///   provided, any score/count is nonfinite, `total <= 0`, or `successes` is outside `[0, total]`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if all wave scores are
///   identical or if the pooled proportion is `0.0` or `1.0` (zero variance). Scores that vary by
///   rounding alone are identical: see [Predictor precision](crate::panel#predictor-precision).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if totals or the slope overflow.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if the
///   denominator cannot be resolved.
pub fn cochran_armitage_trend(waves: &[TrendWave]) -> Result<CochranArmitageResult, Error> {
    if waves.len() < 3 {
        return Err(Error::invalid(
            "tracking: cochran_armitage_trend requires at least 3 waves",
        ));
    }
    for w in waves {
        if !w.score.is_finite()
            || !w.successes.is_finite()
            || !w.total.is_finite()
            || w.total <= 0.0
            || w.successes < 0.0
            || w.successes > w.total
        {
            return Err(Error::invalid(
                "tracking: each TrendWave requires finite score, total > 0, and 0 <= successes <= total",
            ));
        }
    }
    let total_n = neumaier_sum(waves.iter().map(|w| w.total));
    let total_x = neumaier_sum(waves.iter().map(|w| w.successes));
    if !total_n.is_finite() || total_n <= 0.0 || !total_x.is_finite() {
        return Err(Error::out_of_range(
            "tracking: wave totals overflowed finite binary64",
        ));
    }
    let p_bar = total_x / total_n;
    if p_bar <= 0.0 || p_bar >= 1.0 {
        return Err(Error::not_identified(
            "tracking: pooled proportion is 0 or 1; trend test variance is zero",
        ));
    }
    if crate::close_fit::constant(waves.iter().map(|w| w.score)) {
        return Err(Error::not_identified(
            "tracking: the wave scores are the same up to rounding",
        ));
    }
    // Translate before rescaling to retain small gaps on a large offset.
    let anchor = waves[0].score;
    let span = waves
        .iter()
        .map(|w| (w.score - anchor).abs())
        .fold(0.0, f64::max);
    let (origin, scale) = if span.is_finite() {
        (anchor, span)
    } else {
        (0.0, f64::MAX)
    };
    let score = |w: &TrendWave| (w.score - origin) / scale;
    let t_bar = neumaier_sum(waves.iter().map(|w| w.total * score(w))) / total_n;
    let s_tt = neumaier_sum(waves.iter().map(|w| {
        let dt = score(w) - t_bar;
        w.total * dt * dt
    }));
    if !(s_tt > 0.0 && s_tt.is_finite()) {
        return Err(Error::not_identified(
            "tracking: the wave scores are the same up to rounding",
        ));
    }
    let numerator = neumaier_sum(waves.iter().map(|w| w.successes * (score(w) - t_bar)));
    let pq = p_bar * (1.0 - p_bar);
    let denom = (pq * s_tt).sqrt();
    if !(denom > 0.0 && denom.is_finite()) {
        return Err(Error::precision(
            "tracking: Cochran-Armitage denominator could not be formed",
        ));
    }
    let z_statistic = numerator / denom;
    let chi_square_trend = z_statistic * z_statistic;
    let linear_slope = (numerator / s_tt) / scale;
    if !linear_slope.is_finite() {
        return Err(Error::out_of_range(
            "tracking: trend slope overflowed binary64",
        ));
    }
    let p_value = two_sided_normal_p(z_statistic);

    // Overall Pearson chi-square for homogeneity across the K x 2 table.
    let chi_square_pearson = neumaier_sum(waves.iter().map(|w| {
        let pi = w.successes / w.total;
        let dp = pi - p_bar;
        w.total * dp * dp / pq
    }));
    let chi_square_departure = (chi_square_pearson - chi_square_trend).max(0.0);
    let departure_df = waves.len() - 2;
    let chi_dep = ChiSquared::new(departure_df as f64)
        .map_err(|_| Error::precision("chi-square init failed"))?;
    let departure_p_value = chi_dep.sf(chi_square_departure).clamp(0.0, 1.0);

    Ok(CochranArmitageResult {
        n_waves: waves.len(),
        pooled_proportion: p_bar,
        linear_slope,
        z_statistic,
        chi_square_trend,
        p_value,
        chi_square_pearson,
        chi_square_departure,
        departure_df,
        departure_p_value,
    })
}

/// Net Promoter Score (Reichheld 2003, not opened) summary with effective-base trinomial standard error and
/// confidence interval.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NpsSummary {
    /// Share of promoters (ratings 9–10) in `[0, 1]`.
    pub promoter_share: f64,
    /// Share of passives (ratings 7–8) in `[0, 1]`.
    pub passive_share: f64,
    /// Share of detractors (ratings 0–6) in `[0, 1]`.
    pub detractor_share: f64,
    /// Net Promoter Score `promoter_share - detractor_share` on `[-1, 1]`.
    pub nps: f64,
    /// Net Promoter Score in percentage points `100 * nps` on `[-100, 100]`.
    pub nps_points: f64,
    /// Effective sample size `n_eff`.
    pub effective_sample_size: f64,
    /// Standard error of `nps` (on the `[-1, 1]` scale).
    pub standard_error: f64,
    /// Standard error of `nps_points` (`100 * standard_error`).
    pub standard_error_points: f64,
    /// Lower confidence bound on `nps` (clamped to `[-1, 1]`).
    pub ci_lower: f64,
    /// Upper confidence bound on `nps` (clamped to `[-1, 1]`).
    pub ci_upper: f64,
    /// Lower confidence bound on `nps_points` (`100 * ci_lower`).
    pub ci_lower_points: f64,
    /// Upper confidence bound on `nps_points` (`100 * ci_upper`).
    pub ci_upper_points: f64,
    /// Requested nominal confidence level.
    pub confidence_level: f64,
}

/// The variance of one answer, refused when everybody is in one group.
fn answer_variance(promoters: f64, detractors: f64, nps: f64) -> Result<f64, Error> {
    let variance = promoters + detractors - nps * nps;
    if variance <= KNOWN {
        return Err(Error::no_spread(NO_SPREAD, nps.round()));
    }
    Ok(variance)
}

/// Computes Net Promoter Score and a trinomial standard error and normal interval from
/// promoter, passive, and detractor counts (integer or Kish-effective).
///
/// The trinomial variance of `NPS = p_P - p_D` is `(p_P + p_D - (p_P - p_D)^2) / n_total`.
///
/// The interval uses the normal distribution. With 10 answers it missed the true score in 10 of 100
/// simulated samples, and in 6 with 30. When nearly everybody promotes, a true score of 0.88, it was
/// still 12 with 30, and 7 with 100: see [How far to trust a small sample](crate#how-far-to-trust-a-small-sample).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any count is nonfinite
/// or negative, total count is zero, or `confidence_level` is outside `(0, 1)`.
/// Returns [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if all respondents are in one
/// of the three groups: such data do not show how far the score can be off, and [`Error::value`] gives
/// the score `nps`, which is 1, 0 or -1.
/// Returns `OutOfRange` if the requested confidence level produces an unrepresentable quantile.
pub fn nps_from_counts(
    promoters: f64,
    passives: f64,
    detractors: f64,
    confidence_level: f64,
) -> Result<NpsSummary, Error> {
    if !promoters.is_finite()
        || !passives.is_finite()
        || !detractors.is_finite()
        || promoters < 0.0
        || passives < 0.0
        || detractors < 0.0
    {
        return Err(Error::invalid(
            "tracking: NPS counts must be finite and nonnegative",
        ));
    }
    let total = promoters + passives + detractors;
    if !total.is_finite() || total <= 0.0 {
        return Err(Error::invalid(
            "tracking: NPS total count must be finite and positive",
        ));
    }
    let z = normal_z(confidence_level)?;
    let p_p = promoters / total;
    let p_m = passives / total;
    let p_d = detractors / total;
    let nps = (p_p - p_d).clamp(-1.0, 1.0);
    let var = answer_variance(p_p, p_d, nps)? / total;
    let se = var.sqrt();
    let ci_lower = (nps - z * se).clamp(-1.0, 1.0);
    let ci_upper = (nps + z * se).clamp(-1.0, 1.0);

    Ok(NpsSummary {
        promoter_share: p_p,
        passive_share: p_m,
        detractor_share: p_d,
        nps,
        nps_points: 100.0 * nps,
        effective_sample_size: total,
        standard_error: se,
        standard_error_points: 100.0 * se,
        ci_lower,
        ci_upper,
        ci_lower_points: 100.0 * ci_lower,
        ci_upper_points: 100.0 * ci_upper,
        confidence_level,
    })
}

/// Computes Net Promoter Score from individual 0–10 ratings and optional survey weights.
///
/// Ratings `0..=6` are classified as detractors (`-1`), `7..=8` as passives (`0`), and `9..=10`
/// as promoters (`+1`). When unweighted, `standard_error` uses the trinomial formula
/// `sqrt((p_P + p_D - nps^2) / n)`; when weighted, `standard_error` uses the Kish effective-base
/// trinomial formula `sqrt((p_P + p_D - nps^2) / n_eff)` so it matches [`nps_from_counts`] on
/// effective counts.
///
/// The interval is as rough for few answers as that of [`nps_from_counts`]. With 30 answers, three of which count ten
/// times, it missed the true score in 9 of 100 simulated samples: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample). Every row counts as independent: see
/// [Rows that belong together](crate#rows-that-belong-together).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `ratings` is empty,
/// any rating exceeds `10`, `weights` is invalid or mismatched, or `confidence_level` is outside
/// `(0, 1)`. Returns [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) with the score in
/// [`Error::value`] if all respondents are in one group, as [`nps_from_counts`] does.
/// Returns `OutOfRange` if the requested confidence level produces an unrepresentable quantile.
pub fn nps_from_scores(
    ratings: &[u8],
    weights: Option<&[f64]>,
    confidence_level: f64,
) -> Result<NpsSummary, Error> {
    if ratings.is_empty() {
        return Err(EMPTY_INPUT);
    }
    if ratings.iter().any(|&r| r > 10) {
        return Err(Error::invalid(
            "tracking: NPS ratings must be integers in 0..=10",
        ));
    }
    let z = normal_z(confidence_level)?;
    let unit_weights;
    let w_slice: &[f64] = match weights {
        Some(w) => {
            if w.len() != ratings.len() {
                return Err(LENGTH_MISMATCH);
            }
            w
        }
        None => {
            unit_weights = vec![1.0; ratings.len()];
            &unit_weights
        }
    };
    let w_slice = &leveled_where_counted(w_slice, w_slice)[..];
    let kish = kish_scaled_stats(w_slice)?;
    let unit = power_of_two_below(kish.max_w);
    // Exact sums give the same shares in every order, and a group with all the weight a share of one.
    let [mut all, mut promoters, mut passives, mut detractors] = [(); 4].map(|()| ExactSum::new());
    for (&r, &w) in ratings.iter().zip(w_slice) {
        let group = match r {
            9.. => &mut promoters,
            7..=8 => &mut passives,
            _ => &mut detractors,
        };
        group.add(w / unit);
        all.add(w / unit);
    }
    let share = |group: &ExactSum| {
        group.share_of(
            &all,
            "tracking: survey weight totals overflowed finite binary64",
        )
    };
    let (p_p, p_m, p_d) = (share(&promoters)?, share(&passives)?, share(&detractors)?);
    let nps = (p_p - p_d).clamp(-1.0, 1.0);
    let var = answer_variance(p_p, p_d, nps)? / kish.effective_sample_size;
    let se = var.sqrt();
    let ci_lower = (nps - z * se).clamp(-1.0, 1.0);
    let ci_upper = (nps + z * se).clamp(-1.0, 1.0);

    Ok(NpsSummary {
        promoter_share: p_p,
        passive_share: p_m,
        detractor_share: p_d,
        nps,
        nps_points: 100.0 * nps,
        effective_sample_size: kish.effective_sample_size,
        standard_error: se,
        standard_error_points: 100.0 * se,
        ci_lower,
        ci_upper,
        ci_lower_points: 100.0 * ci_lower,
        ci_upper_points: 100.0 * ci_upper,
        confidence_level,
    })
}

/// Compares Net Promoter Score between two waves (`wave2.nps - wave1.nps`, of scores on the `[-1,
/// 1]` scale; multiply by `100.0` for NPS points), supporting optional longitudinal panel overlap.
///
/// The difference variance is evaluated in cancellation-free form as
/// `(se1 - se2)^2 + 2 * (1 - overlap_fraction * overlap_correlation) * se1 * se2`, with `overlap_fraction` as
/// defined for [`compare_waves_proportion`], from the products of the weights. `overlap_correlation` is the
/// correlation in `[-1, 1]` between the two answers of the people who are in both waves, each counted as 1 for a
/// promoter, 0 for a passive and -1 for a detractor.
///
/// The p-value uses the normal distribution. Without any change it was below 0.05 in 8 of 100 simulated
/// pairs of waves with 10 answers, in 6 with 30, and in 10 with 100 answers against 10: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if either summary has an
/// `nps` outside `[-1, 1]`, a `standard_error` outside `[0, 1]` or an `effective_sample_size` that
/// is not positive, or if one of these is not finite, overlap parameters are out of range, or
/// `confidence_level` is outside `(0, 1)`. Returns
/// [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if either wave has no error because
/// everybody was in one group, or if the changes of a full panel [show no
/// spread](compare_waves_mean#a-full-panel). Returns
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the confidence level is too extreme
/// for binary64 quantiles, or the Wald z statistic (for example with a subnormal standard error) or
/// the resulting bounds overflow.
pub fn compare_nps_waves(
    wave1: &NpsSummary,
    wave2: &NpsSummary,
    overlap_fraction: f64,
    overlap_correlation: f64,
    confidence_level: f64,
) -> Result<WaveComparison, Error> {
    if !wave1.nps.is_finite()
        || !(-1.0..=1.0).contains(&wave1.nps)
        || !wave2.nps.is_finite()
        || !(-1.0..=1.0).contains(&wave2.nps)
        || !wave1.standard_error.is_finite()
        || !(0.0..=1.0).contains(&wave1.standard_error)
        || !wave2.standard_error.is_finite()
        || !(0.0..=1.0).contains(&wave2.standard_error)
    {
        return Err(Error::invalid(
            "tracking: NpsSummary values must have nps in [-1, 1] and standard_error in [0, 1]",
        ));
    }
    let answers = [wave1, wave2].map(|w| w.effective_sample_size);
    if answers.iter().any(|n| !n.is_finite() || *n <= 0.0) {
        return Err(Error::invalid(
            "tracking: NpsSummary effective_sample_size must be finite and positive",
        ));
    }
    validate_overlap(overlap_fraction, overlap_correlation)?;
    // The error times the square root of the number of answers is the spread of one answer.
    let no_spread = |wave: &NpsSummary| {
        let spread = wave.standard_error * wave.effective_sample_size.sqrt();
        wave.standard_error == 0.0 || spread * spread <= KNOWN
    };
    if no_spread(wave1) || no_spread(wave2) {
        return Err(NO_SPREAD_IN_CHANGE);
    }
    // The variance of one answer is a difference of shares, which are at most 1.
    let waves = [wave1, wave2].map(|w| WaveError {
        error: w.standard_error,
        moved: 1.0 / (2.0 * w.effective_sample_size * w.standard_error),
    });
    let se = change_se(waves, overlap_fraction, overlap_correlation)?;
    finish_wave_comparison(wave1.nps, wave2.nps, se, confidence_level)
}

/// Maximum labeled or unlabeled sample size admitted by [`ppi_mean`].
pub const MAX_PPI_OBSERVATIONS: usize = 5_000_000;

/// Output of Prediction-Powered Inference (`PPI`) for a population mean.
///
/// Implements Algorithm 1 (mean estimation) from Angelopoulos et al. (2023), which coincides
/// with the model-assisted survey-sampling difference estimator (Section 1.4, p. 4). Uses
/// `1 / n` and `1 / N` plug-in empirical variance divisors as specified in
/// Algorithm 1 and Appendix Proposition E.2/E.4.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PpiMeanResult {
    /// Number of independently labeled/audited observations `n`.
    pub labeled_n: usize,
    /// Number of unlabeled prediction-only observations `N`.
    pub unlabeled_n: usize,
    /// Mean prediction across the unlabeled sample (`mean(f_unlabeled)`).
    pub imputed_mean: f64,
    /// Empirical rectifier `mean(f_labeled - y_labeled)` (Algorithm 1).
    pub rectifier: f64,
    /// Additive audit bias correction `-rectifier = mean(y_labeled - f_labeled)`.
    pub audit_correction: f64,
    /// Prediction-powered point estimate (`imputed_mean - rectifier`).
    pub estimate: f64,
    /// Classical sample mean on the labeled sample alone (`mean(y_labeled)`).
    pub classical_mean: f64,
    /// Plug-in empirical variance (`1 / N` divisor) of the unlabeled predictions.
    pub imputed_variance: f64,
    /// Plug-in empirical variance (`1 / n` divisor) of `f_labeled - y_labeled`.
    pub rectifier_variance: f64,
    /// Fraction of total PPI sampling variance attributable to the labeled rectifier term
    /// `(rectifier_variance / n) / total_var`, or `None` when `standard_error` is.
    pub rectifier_variance_share: Option<f64>,
    /// Fraction of total PPI sampling variance attributable to the unlabeled imputed-mean term
    /// `(imputed_variance / N) / total_var`, or `None` when `standard_error` is.
    pub imputed_variance_share: Option<f64>,
    /// Normal-approximation standard error `sqrt(rectifier_variance / n + imputed_variance / N)`. `None` when every
    /// checked row has the same prediction error, also none: such rows do not show how much the errors vary. Errors
    /// whose range is a billionth of the largest prediction or outcome of the checked rows, or less, count as the same.
    pub standard_error: Option<f64>,
    /// Two-sided standard normal quantile `z_{1 - alpha / 2}` where `alpha = 1 - confidence_level`.
    pub z_critical: f64,
    /// Confidence interval half-width (`z_critical * standard_error`), absent with [`Self::standard_error`].
    pub half_width: Option<f64>,
    /// Nominal two-sided confidence level `1 - alpha` in `(0, 1)`.
    pub confidence_level: f64,
    /// Lower confidence bound (`estimate - half_width`), absent with [`Self::standard_error`].
    pub ci_lower: Option<f64>,
    /// Upper confidence bound (`estimate + half_width`), absent with [`Self::standard_error`].
    pub ci_upper: Option<f64>,
}

fn mean_and_empirical_var(values: &[f64]) -> Result<(f64, f64), Error> {
    // Values that are equal or differ by rounding alone have one level and no variance.
    let values = &leveled_decimals(values)[..];
    if let Some(&first) = values.first()
        && values.iter().all(|&v| v == first)
    {
        return Ok((first, 0.0));
    }
    let n = values.len() as f64;
    let refined_mean =
        crate::exact_sum::exact_mean(values, "tracking: PPI sample mean overflowed binary64")?;

    let mut max_dev = 0.0_f64;
    for &v in values {
        let d = (v - refined_mean).abs();
        if !d.is_finite() {
            return Err(Error::out_of_range(
                "tracking: PPI centered residual overflowed binary64",
            ));
        }
        if d > max_dev {
            max_dev = d;
        }
    }
    if max_dev == 0.0 {
        return Ok((refined_mean, 0.0));
    }
    let ss_scaled = crate::exact_sum::centered_squares(
        values.iter().map(|v| (v - refined_mean) / max_dev),
        "tracking: PPI empirical variance overflowed binary64",
    )?;
    let var = max_dev * ((ss_scaled / n) * max_dev);
    if !var.is_finite() {
        return Err(Error::out_of_range(
            "tracking: PPI empirical variance overflowed binary64",
        ));
    }
    if var == 0.0 || !var.is_normal() {
        return Err(Error::below_normal(
            "tracking: PPI empirical variance underflowed normal binary64 on non-constant sample",
            var,
        ));
    }
    Ok((refined_mean, var))
}

/// Named inputs for [`ppi_mean`].
///
/// Naming the three sample slices guards against swapping labeled predictions, labeled outcomes,
/// and unlabeled predictions at the call site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PpiMeanInput<'a> {
    /// Model predictions `f(X_i)` on the gold-labeled calibration sample (length `n >= 2`).
    pub labeled_predictions: &'a [f64],
    /// Observed gold-standard outcomes `Y_i` aligned with `labeled_predictions` (length `n`).
    pub labeled_outcomes: &'a [f64],
    /// Model predictions `f(X̃_j)` on the unlabeled deployment sample (length `N >= 2`).
    pub unlabeled_predictions: &'a [f64],
    /// Two-sided confidence level as a fraction in `(0, 1)` (for example, `0.95` for 95%).
    pub confidence_level: f64,
}

/// Computes the Prediction-Powered Inference (`PPI`) mean estimate and normal confidence
/// interval from an independently audited labeled sample and an unlabeled prediction sample.
///
/// Implements Algorithm 1 from Angelopoulos et al. (2023), where the predictor `f` was fit on
/// separate training data (or locked upstream) and then scored on independent labeled
/// `(f_labeled, y_labeled)` and unlabeled `f_unlabeled` samples from the target distribution
/// (without selective audit bias):
///
/// - Point estimate: `theta_hat = mean(f_unlabeled) - mean(f_labeled - y_labeled)` (which
///   coincides with the survey-sampling difference estimator cited in Section 1.4, p. 4),
/// - Plug-in empirical variances using `1 / N` and `1 / n` divisors per Algorithm 1 (p. 7),
/// - Standard error: `sqrt(sigma_hat_{f-Y}^2 / n + sigma_hat_f^2 / N)`, and
/// - Normal confidence interval: `theta_hat +/- z_{1 - alpha / 2} * se`, where
///   `alpha = 1 - confidence_level`.
///
/// # How far to trust the interval
///
/// The checked rows decide it. With 3, 10 and 30 of them and normal errors, the 95% interval missed the
/// true mean in 24, 9 and 6 of 100 simulated samples: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample). For yes and no it takes
/// more rows, because most of them are predicted right. A model that always says no, when 10% say yes,
/// gave no interval in 35 of 100 samples of 10 checked rows, and an interval that missed in 15 of 100 samples of 30.
/// A sample without an interval does not count as a miss. For spending, where a few amounts are very large, the
/// interval missed in 14 of 100 samples of 10 checked rows and 100 others. Every row counts as independent: see
/// [Rows that belong together](crate#rows-that-belong-together).
///
/// # Units
///
/// - `labeled_predictions`, `labeled_outcomes`, and `unlabeled_predictions`: arbitrary
///   consistent response units (e.g., currency or binary `[0, 1]` indicators).
/// - `confidence_level`: dimensionless two-sided confidence level in `(0, 1)`.
/// - Returned `imputed_mean`, `audit_correction`, `estimate`, `standard_error`, `ci_lower`, and
///   `ci_upper`: same response units as `labeled_outcomes`; `rectifier_variance` and
///   `imputed_variance`: squared response units; `rectifier_variance_share` and
///   `imputed_variance_share`: dimensionless fractions in `[0, 1]`.
///
/// # Limits
///
/// `labeled_predictions.len()` and `unlabeled_predictions.len()` are each capped at
/// [`MAX_PPI_OBSERVATIONS`] (`5,000,000`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): fewer than 2 observations in
///   either labeled or unlabeled sample, mismatched lengths between `labeled_predictions` and
///   `labeled_outcomes`, any non-finite value, or `confidence_level` outside `(0, 1)`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): either sample exceeds
///   [`MAX_PPI_OBSERVATIONS`] or memory reservation for residuals fails.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate residuals, means,
///   variances, normal quantile, or interval bounds overflow `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): empirical variance of a
///   non-constant sample or positive sampling variance underflows normal `binary64`.
///
/// # Source
///
/// A. N. Angelopoulos, S. Bates, C. Fannjiang, M. I. Jordan, and T. Zrnic (2023),
/// "Prediction-Powered Inference," *Science* 382(6671), 669–674,
/// [DOI: 10.1126/science.adi6000](https://doi.org/10.1126/science.adi6000) (author manuscript
/// `https://arxiv.org/pdf/2301.09633`: Section 1.3 p. 3 (unnumbered); Section 1.4 p. 4
/// (survey-sampling difference estimator); Section 2.1 eq. (3), Proposition 1, and
/// Algorithm 1, pp. 6–7; Appendix E Props. E.2 and E.4, pp. 33–34).
///
/// # Examples
///
/// ```
/// use marketing::tracking::{PpiMeanInput, ppi_mean};
///
/// let model_on_audit = [1.0, 0.0, 0.0, 0.0];
/// let human_audit = [1.0, 1.0, 0.0, 0.0];
/// let model_on_unlabeled = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
///
/// let res = ppi_mean(&PpiMeanInput {
///     labeled_predictions: &model_on_audit,
///     labeled_outcomes: &human_audit,
///     unlabeled_predictions: &model_on_unlabeled,
///     confidence_level: 0.95,
/// })?;
/// assert!((res.imputed_mean - 0.375).abs() < 1e-12);
/// assert!((res.audit_correction - 0.25).abs() < 1e-12);
/// assert!((res.estimate - 0.625).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional slice arguments (which would allow swapping predictions and outcomes silently) are
/// rejected at compile time:
///
/// ```compile_fail
/// use marketing::tracking::ppi_mean;
///
/// let _ = ppi_mean(&[1.0, 0.0], &[1.0, 1.0], &[1.0, 0.0, 0.0], 0.95);
/// ```
pub fn ppi_mean(input: &PpiMeanInput<'_>) -> Result<PpiMeanResult, Error> {
    let PpiMeanInput {
        labeled_predictions,
        labeled_outcomes,
        unlabeled_predictions,
        confidence_level,
    } = *input;
    if labeled_predictions.len() != labeled_outcomes.len() {
        return Err(Error::invalid(
            "tracking: labeled_predictions and labeled_outcomes must have equal length",
        ));
    }
    if labeled_predictions.len() < 2 || unlabeled_predictions.len() < 2 {
        return Err(Error::invalid(
            "tracking: both labeled and unlabeled samples must contain at least 2 observations",
        ));
    }
    if labeled_predictions.len() > MAX_PPI_OBSERVATIONS
        || unlabeled_predictions.len() > MAX_PPI_OBSERVATIONS
    {
        return Err(Error::work_limit(
            "tracking: PPI sample size exceeds MAX_PPI_OBSERVATIONS",
        ));
    }
    if labeled_predictions
        .iter()
        .chain(labeled_outcomes.iter())
        .chain(unlabeled_predictions.iter())
        .any(|v| !v.is_finite())
    {
        return Err(Error::invalid(
            "tracking: all PPI predictions and outcomes must be finite",
        ));
    }
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(Error::invalid(
            "tracking: confidence_level must be a fraction in (0, 1) (for example, 0.95 for 95%, not 95)",
        ));
    }
    let z_critical = normal_z(confidence_level)?;

    let mut residuals = Vec::new();
    residuals
        .try_reserve_exact(labeled_predictions.len())
        .map_err(|_| Error::work_limit("tracking: failed to reserve memory for PPI residuals"))?;
    for (&pred, &obs) in labeled_predictions.iter().zip(labeled_outcomes.iter()) {
        let diff = pred - obs;
        if !diff.is_finite() {
            return Err(Error::out_of_range(
                "tracking: labeled prediction-outcome residual overflowed binary64",
            ));
        }
        residuals.push(if diff == 0.0 { 0.0 } else { diff });
    }
    // The pairs as they came say whether their errors vary, beside the largest number that an error comes from.
    let (low, high) = (residuals.iter())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &e| {
            (low.min(e), high.max(e))
        });
    let largest = (labeled_predictions.iter().chain(labeled_outcomes))
        .fold(0.0_f64, |max, v| max.max(v.abs()));
    let varies = !is_no_spread(high - low, largest);
    if let Some(level) = one_difference(labeled_predictions, labeled_outcomes) {
        residuals.fill(level);
    }

    let (imputed_mean, imputed_variance) = mean_and_empirical_var(unlabeled_predictions)?;
    let (rectifier, rectifier_variance) = mean_and_empirical_var(&residuals)?;
    let classical_mean = crate::exact_sum::exact_mean(
        labeled_outcomes,
        "tracking: PPI classical mean overflowed binary64",
    )?;

    let audit_correction = if rectifier == 0.0 { 0.0 } else { -rectifier };
    let estimate = crate::exact_sum::exact_mean_diff(
        unlabeled_predictions,
        &residuals,
        "tracking: PPI estimate overflowed binary64",
    )?;

    let n_f = labeled_predictions.len() as f64;
    let big_n_f = unlabeled_predictions.len() as f64;
    let rect_term = rectifier_variance / n_f;
    let imp_term = imputed_variance / big_n_f;
    let total_var = rect_term + imp_term;
    if !total_var.is_finite() {
        return Err(Error::out_of_range(
            "tracking: PPI sampling variance overflowed binary64",
        ));
    }
    if (rectifier_variance > 0.0 || imputed_variance > 0.0)
        && (total_var == 0.0 || !total_var.is_normal())
    {
        return Err(Error::below_normal(
            "tracking: PPI sampling variance underflowed normal binary64",
            total_var,
        ));
    }
    let varies = varies && rectifier_variance > 0.0;
    let known = |x: f64| varies.then_some(x);
    let norm0 = |x: f64| if x == 0.0 { 0.0 } else { x };
    // Shares of a variance that the checked rows do not show are not given either.
    let (rectifier_variance_share, imputed_variance_share) = if varies {
        (
            Some(norm0((rect_term / total_var).clamp(0.0, 1.0))),
            Some(norm0((imp_term / total_var).clamp(0.0, 1.0))),
        )
    } else {
        (None, None)
    };
    let standard_error = norm0(total_var.sqrt());
    let half_width = norm0(z_critical * standard_error);
    if !half_width.is_finite() {
        return Err(Error::out_of_range(
            "tracking: PPI interval half-width overflowed binary64",
        ));
    }
    let ci_lower = norm0(estimate - half_width);
    let ci_upper = norm0(estimate + half_width);
    if !ci_lower.is_finite() || !ci_upper.is_finite() {
        return Err(Error::out_of_range(
            "tracking: PPI confidence interval bounds overflowed binary64",
        ));
    }

    Ok(PpiMeanResult {
        labeled_n: labeled_predictions.len(),
        unlabeled_n: unlabeled_predictions.len(),
        imputed_mean,
        rectifier,
        audit_correction,
        estimate,
        classical_mean,
        imputed_variance,
        rectifier_variance,
        rectifier_variance_share,
        imputed_variance_share,
        standard_error: known(standard_error),
        z_critical,
        half_width: known(half_width),
        confidence_level,
        ci_lower: known(ci_lower),
        ci_upper: known(ci_upper),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn kish_scale_invariance_and_zero_weight_exclusion() {
        let w = [1.0, 2.0, 3.0, 4.0];
        let a = kish_summary(&w).unwrap();
        let w_scaled: Vec<f64> = w.iter().map(|v| v * 1e120).collect();
        let b = kish_summary(&w_scaled).unwrap();
        assert!((a.effective_sample_size - b.effective_sample_size).abs() < 1e-12);
        assert!((a.design_effect - b.design_effect).abs() < 1e-12);

        let w_zero = [0.0, 1.0, 2.0, 3.0, 4.0, 0.0];
        let c = kish_summary(&w_zero).unwrap();
        assert_eq!(c.n_positive, 4);
        assert_eq!(c.n_raw, 6);
        assert!((a.effective_sample_size - c.effective_sample_size).abs() < 1e-12);
        assert!((a.design_effect - c.design_effect).abs() < 1e-12);
    }

    #[test]
    fn refusal_guards() {
        assert_eq!(
            kish_summary(&[]).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            kish_summary(&[0.0, 0.0]).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            kish_summary(&[1.0, -0.5]).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            nps_from_scores(&[11], None, 0.95).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            cochran_armitage_trend(&[
                TrendWave {
                    score: 1.0,
                    successes: 10.0,
                    total: 20.0
                },
                TrendWave {
                    score: 2.0,
                    successes: 12.0,
                    total: 20.0
                },
            ])
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
    }
}
