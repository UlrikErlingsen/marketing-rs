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
//!   (`0 < overlap_fraction <= 1`), with this crate's overlap variance formula.
//! - **Multi-wave linear trend testing** ([`cochran_armitage_trend`]): Cochran (1954, not opened) and
//!   Armitage (1955, not opened) linear trend statistic across three or more ordered waves, decomposing
//!   Pearson's `chi^2` into 1-df linear trend and `(K - 2)`-df departure from linearity.
//! - **Net Promoter Score (NPS) inference** ([`nps_from_counts`], [`nps_from_scores`],
//!   [`compare_nps_waves`]): trinomial variance (`p_P + p_D - (p_P - p_D)^2`) scaled by the Kish
//!   effective sample size `n_eff` with two-wave comparison support.
//!
//! # Sources and conventions
//!
//! - L. Kish (1965, not opened), *Survey Sampling*, John Wiley & Sons, New York, cited as the usual
//!   reference for the unequal-weighting design effect. The formulas are this crate's: design
//!   effect `deff = n * sum(w_i^2) / (sum(w_i))^2`, effective sample size
//!   `n_eff = (sum(w_i))^2 / sum(w_i^2)`, and the overlapping-sample difference variance stated in
//!   [`compare_waves_proportion`] and [`compare_waves_mean`].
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
use statrs::distribution::{ChiSquared, ContinuousCDF, Normal, StudentsT};

const INVALID_CONFIDENCE: Error =
    Error::invalid("tracking: confidence_level must be finite and in (0, 1)");
const EMPTY_INPUT: Error = Error::invalid("tracking: input slices must not be empty");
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

fn normal_z(confidence_level: f64) -> Result<f64, Error> {
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(INVALID_CONFIDENCE);
    }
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
    weight_cv: f64,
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
    let weight_cv = (design_effect - 1.0).max(0.0).sqrt();

    Ok(ScaledKish {
        n_positive,
        max_w,
        min_pos,
        sum_scaled,
        effective_sample_size,
        design_effect,
        weight_cv,
    })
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
    /// Population coefficient of variation of positive weights (`sqrt(deff - 1)`).
    pub weight_cv: f64,
    /// Smallest strictly positive weight.
    pub min_positive_weight: f64,
    /// Largest weight.
    pub max_weight: f64,
}

/// Computes Kish unequal-weighting diagnostics (`n_eff` and `deff`) for a slice of
/// nonnegative survey weights.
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
    let scaled = kish_scaled_stats(weights)?;
    let sum_weights = scaled.sum_scaled * scaled.max_w;
    if !sum_weights.is_finite() {
        return Err(Error::out_of_range(
            "tracking: survey weight totals overflowed finite binary64",
        ));
    }

    Ok(KishSummary {
        n_raw: weights.len(),
        n_positive: scaled.n_positive,
        sum_weights,
        effective_sample_size: scaled.effective_sample_size,
        design_effect: scaled.design_effect,
        weight_cv: scaled.weight_cv,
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
    /// Unbiased reliability-weighted sample standard deviation
    /// `sqrt(sum(w_i (x_i - mean)^2) / (sum(w_i) - sum(w_i^2) / sum(w_i)))`.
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
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `values` is empty or
/// contains nonfinite numbers, `weights` is invalid or mismatched, or `confidence_level` is
/// outside `(0, 1)`. Returns [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if
/// `effective_sample_size <= 1.0` (variance cannot be estimated from a single effective observation),
/// and [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if dispersion, confidence bounds,
/// or extreme quantiles overflow binary64.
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
    let z_crit = normal_z(confidence_level)?;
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
    let kish = kish_scaled_stats(w_slice)?;
    if kish.n_positive < 2 || kish.effective_sample_size <= 1.0 {
        return Err(Error::not_identified(
            "tracking: weighted_mean requires at least two positive-weight observations with n_eff > 1",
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
    let scale = if scale == 0.0 { 1.0 } else { scale };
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
    if !(denom_rel > 0.0 && denom_rel.is_finite()) {
        return Err(Error::not_identified(
            "tracking: effective sample size too close to 1 to estimate variance",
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
    let t_crit = if df >= 1e4 {
        // This crate's four-term asymptotic expansion around z_crit (background reference: Hill 1970,
        // Algorithm 396, not opened) avoids incomplete-beta precision loss in StudentsT::inverse_cdf and ln_gamma cancellation
        // at large degrees of freedom.
        let z2 = z_crit * z_crit;
        let z3 = z2 * z_crit;
        let z5 = z3 * z2;
        let z7 = z5 * z2;
        let z9 = z7 * z2;
        let g1 = (z3 + z_crit) / 4.0;
        let g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z_crit) / 96.0;
        let g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z_crit) / 384.0;
        let g4 = (79.0 * z9 + 776.0 * z7 + 1482.0 * z5 - 1920.0 * z3 - 945.0 * z_crit) / 92_160.0;
        let inv_df = 1.0 / df;
        z_crit + inv_df * (g1 + inv_df * (g2 + inv_df * (g3 + inv_df * g4)))
    } else if confidence_level < 1e-8 {
        // First-order Taylor expansion of Student-t quantile at 1/2: c / (2 * f_t(0)).
        let log_inv_2f0 = 0.5 * (std::f64::consts::PI * df).ln()
            + statrs::function::gamma::ln_gamma(0.5 * df)
            - statrs::function::gamma::ln_gamma(0.5 * (df + 1.0))
            - std::f64::consts::LN_2;
        confidence_level * log_inv_2f0.exp()
    } else {
        let t_dist =
            StudentsT::new(0.0, 1.0, df).map_err(|_| Error::precision("student-t init failed"))?;
        t_dist.inverse_cdf(0.5 + 0.5 * confidence_level)
    };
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
    /// Two-sided Wald `z`-statistic `difference / standard_error` (`0.0` when both are `0.0`).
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

// Var(change) = (s1 - s2)^2 + 2(1 - f*rho)s1*s2. Keep the two
// components in standard-error units, including for a full panel.
fn change_se(s1: f64, s2: f64, f: f64, rho: f64) -> f64 {
    let cross = (2.0 * (-f).mul_add(rho, 1.0)).sqrt() * s1.sqrt() * s2.sqrt();
    (s1 - s2).hypot(cross)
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
        return Err(Error::out_of_range(
            "tracking: wave difference overflowed finite binary64",
        ));
    }
    let (z_stat, p_val) = if se == 0.0 {
        if diff == 0.0 {
            (0.0, 1.0)
        } else {
            return Err(Error::not_identified(
                "tracking: Wald test is not identified when difference standard error is zero and difference is nonzero",
            ));
        }
    } else {
        let z = diff / se;
        if !z.is_finite() {
            return Err(Error::out_of_range(
                "tracking: wave Wald z-statistic overflowed finite binary64",
            ));
        }
        (z, two_sided_normal_p(z))
    };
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
/// `overlap_fraction` is the symmetric effective overlap factor
/// `n_overlap / sqrt(n_eff_1 * n_eff_2)` in `[0, 1]` (equal to `n_overlap / n_eff` when both waves
/// share the same effective base), and `overlap_correlation` is the within-panel wave-to-wave
/// correlation in `[-1, 1]` among matched respondents.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if proportions are outside
/// `[0, 1]`, effective sample sizes are not positive, overlap arguments are out of range, or
/// `confidence_level` is outside `(0, 1)`. Returns
/// [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if `standard_error == 0.0` while
/// `wave2_p != wave1_p`, and [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if extreme
/// quantiles or derived bounds overflow finite binary64.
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
    let se1 = (wave1_p * (1.0 - wave1_p) / wave1_n_eff).sqrt();
    let se2 = (wave2_p * (1.0 - wave2_p) / wave2_n_eff).sqrt();
    let se = change_se(se1, se2, overlap_fraction, overlap_correlation);
    finish_wave_comparison(wave1_p, wave2_p, se, confidence_level)
}

/// Compares two wave means `(wave2_mean - wave1_mean)` given standard deviations, effective
/// sample sizes, and optional panel overlap, with this crate's variance formula below.
///
/// With `se1 = wave1_sd / sqrt(wave1_n_eff)` and `se2 = wave2_sd / sqrt(wave2_n_eff)`, the
/// difference variance is `(se1 - se2)^2 + 2 * (1 - overlap_fraction * overlap_correlation) * se1 * se2`,
/// where `overlap_fraction = n_overlap / sqrt(n_eff_1 * n_eff_2)` in `[0, 1]` and
/// `overlap_correlation` is the within-panel wave-to-wave correlation in `[-1, 1]`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if means are nonfinite,
/// standard deviations are negative or nonfinite, effective sample sizes are not positive,
/// overlap arguments are out of range, or `confidence_level` is outside `(0, 1)`. Returns
/// [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if `standard_error == 0.0` while
/// `wave2_mean != wave1_mean`, and [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the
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
    let se = change_se(se1, se2, overlap_fraction, overlap_correlation);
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
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if fewer than three waves are
///   provided, any score/count is nonfinite, `total <= 0`, or `successes` is outside `[0, total]`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if all wave scores are
///   identical or if the pooled proportion is `0.0` or `1.0` (zero variance).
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
    if waves.iter().all(|w| w.score == waves[0].score) {
        return Err(Error::not_identified(
            "tracking: wave scores have zero variance",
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
            "tracking: wave scores have zero variance",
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

/// Computes Net Promoter Score and a trinomial standard error and normal interval from
/// promoter, passive, and detractor counts (integer or Kish-effective).
///
/// The trinomial variance of `NPS = p_P - p_D` is `(p_P + p_D - (p_P - p_D)^2) / n_total`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any count is nonfinite
/// or negative, total count is zero, or `confidence_level` is outside `(0, 1)`.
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
    let var = ((p_p + p_d - nps * nps).max(0.0)) / total;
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
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `ratings` is empty,
/// any rating exceeds `10`, `weights` is invalid or mismatched, or `confidence_level` is outside
/// `(0, 1)`.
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
    let kish = kish_scaled_stats(w_slice)?;
    let max_w = kish.max_w;
    let sum_u = kish.sum_scaled;
    let mut u_p = 0.0;
    let mut u_m = 0.0;
    let mut u_d = 0.0;
    for (&r, &w) in ratings.iter().zip(w_slice) {
        let u = w / max_w;
        if r >= 9 {
            u_p += u;
        } else if r >= 7 {
            u_m += u;
        } else {
            u_d += u;
        }
    }
    let p_p = (u_p / sum_u).clamp(0.0, 1.0);
    let p_m = (u_m / sum_u).clamp(0.0, 1.0);
    let p_d = (u_d / sum_u).clamp(0.0, 1.0);
    let nps = (p_p - p_d).clamp(-1.0, 1.0);
    let var = ((p_p + p_d - nps * nps).max(0.0)) / kish.effective_sample_size;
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

/// Compares Net Promoter Score between two waves (`wave2.nps - wave1.nps`, on the `[-1, 1]` scale;
/// multiply by `100.0` for NPS points), supporting optional longitudinal panel overlap.
///
/// The difference variance is evaluated in cancellation-free form as
/// `(se1 - se2)^2 + 2 * (1 - overlap_fraction * overlap_correlation) * se1 * se2`, where
/// `overlap_fraction = n_overlap / sqrt(n_eff_1 * n_eff_2)` in `[0, 1]` and
/// `overlap_correlation` is the within-panel wave-to-wave correlation in `[-1, 1]`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if either summary contains
/// nonfinite values, `nps` outside `[-1, 1]`, `standard_error` outside `[0, 1]`, overlap
/// parameters are out of range, or `confidence_level` is outside `(0, 1)`. Returns
/// [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if `standard_error == 0.0` while
/// `wave2.nps != wave1.nps`, and [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the
/// confidence level is too extreme for binary64 quantiles, or the Wald z statistic (for example
/// with a subnormal standard error) or the resulting bounds overflow.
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
    validate_overlap(overlap_fraction, overlap_correlation)?;
    let se1 = wave1.standard_error;
    let se2 = wave2.standard_error;
    let se = change_se(se1, se2, overlap_fraction, overlap_correlation);
    finish_wave_comparison(wave1.nps, wave2.nps, se, confidence_level)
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
