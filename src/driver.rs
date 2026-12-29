//! Key driver analysis, multicollinearity diagnostics, relative importance decompositions,
//! and Importance-Performance Analysis.
//!
//! This module implements four complementary tools for evaluating how a set of drivers
//! `X = [x_1, ..., x_p]` explains a continuous outcome `y`:
//!
//! - [`driver_regression`]: Centered and standardized ordinary least-squares (OLS) regression
//!   returning raw and standardized slope coefficients, standard errors, two-sided Student-t
//!   statistics and p-values, `R^2`, adjusted `R^2`, zero-order, partial, and semipartial
//!   (part) correlations, and Variance Inflation Factors (`VIF_j = (R_{XX}^{-1})_{jj}`).
//! - [`johnson_relative_weights`] and [`johnson_relative_weights_from_correlations`]:
//!   Johnson's (2000, not opened) relative weight decomposition via the symmetric square root of the
//!   predictor correlation matrix `R_{XX}`. Raw relative weights `epsilon_j` are nonnegative
//!   and sum to the full-model `R^2` in real arithmetic.
//! - [`shapley_r_squared`] and [`shapley_r_squared_from_correlations`]: All-subsets LMG / Shapley
//!   `R^2` decomposition (Lindeman, Merenda, and Gold 1980, pp. 119-120; Grömping 2006) averaging each
//!   predictor's sequential `R^2` increment across all `p!` predictor orderings. Raw weights
//!   are nonnegative and sum to the full-model `R^2` in real arithmetic.
//! - [`importance_performance`]: Martilla and James (1977, not opened) Importance-Performance Analysis
//!   classifying drivers into four action quadrants (`ConcentrateHere`, `KeepUpGoodWork`,
//!   `LowPriority`, `PossibleOverkill`) relative to explicit or mean thresholds.
//!
//! # Sources and conventions
//!
//! - Relative weights:
//!   - J. W. Johnson (2000, not opened), "A Heuristic Method for Estimating the Relative Weight of
//!     Predictor Variables in Multiple Regression", *Multivariate Behavioral Research* 35(1),
//!     1-19. <https://doi.org/10.1207/S15327906MBR3501_1>.
//! - LMG / Shapley `R^2` decomposition:
//!   - R. H. Lindeman, P. F. Merenda, and R. Z. Gold (1980), *Introduction to Bivariate and
//!     Multivariate Analysis*, Scott, Foresman, Glenview, IL. The average over all orderings of the
//!     predictors is on pp. 119-120, with a worked example of three predictors on pp. 125-127. The
//!     book advises at most five or six predictors (p. 120).
//!   - U. Grömping (2006), "Relative Importance for Linear Regression in R: The Package
//!     relaimpo", *Journal of Statistical Software* 17(1), 1-27.
//!     <https://doi.org/10.18637/jss.v017.i01>.
//! - Importance-Performance Analysis:
//!   - J. A. Martilla and J. C. James (1977, not opened), "Importance-Performance Analysis",
//!     *Journal of Marketing* 41(1), 77-79. <https://doi.org/10.1177/002224297704100112>.
//!
//! # Numerical conventions
//!
//! - Raw-data entry points ([`driver_regression`], [`johnson_relative_weights`],
//!   [`shapley_r_squared`]) require `n >= p + 2` observations (at least 1 residual degree of
//!   freedom) and positive sample variance for every predictor and for `y`. Columns are
//!   centered using a shifted two-pass compensated sum and normalized to unit Euclidean length
//!   before forming `R_{XX}` and `r_{Xy}`, avoiding catastrophic cancellation on shifted or
//!   badly scaled predictors.
//! - Predictor correlation matrices `R_{XX}` are validated with the crate's checked Cholesky
//!   solver, which enforces positive definiteness, order at most [`MAX_PREDICTORS`] (64), and
//!   scaled 1-norm condition number at most `1e10`.
//! - [`driver_regression`] solves the standardized least-squares problem by Householder QR
//!   factorization of the unit-norm centered predictor matrix so that residual variance and
//!   VIF remain accurate when `R^2` is near 1. All per-driver result vectors have length `p`
//!   aligned with the columns of `X`; intercept inference is reported in dedicated scalar
//!   fields.
//! - The rules for [predictor precision](crate::panel#predictor-precision)
//!   determine whether an entire predictor is constant. The entry points that take
//!   correlations do not see the predictors and cannot apply them.
//! - Near the condition limit of `1e10`, rounding can cost about two parts
//!   per million in a fitted slope, even with well measured inputs.
//! - On a nearly perfect fit, check the affine equation on the stored observations.
//!   The checks use two prime moduli. A false zero requires a nonzero numerator
//!   divisible by both primes (product above `2^123`). See [perfect fits](driver_regression#a-perfect-fit).
//! - Exact Shapley / LMG decomposition evaluates all `2^p` predictor subsets and enforces
//!   `p <= MAX_SHAPLEY_PREDICTORS` (17).
//! - When `R^2 == 0.0`, normalized relative weights and normalized Shapley weights are all
//!   `0.0` rather than `NaN`.
//! - In [`importance_performance`], a driver is classified as high importance when
//!   `importance >= importance_threshold` and high performance when
//!   `performance >= performance_threshold`.
//!
//! ```
//! use marketing::driver::{
//!     IpaQuadrant, IpaThresholds, driver_regression, importance_performance,
//!     johnson_relative_weights, shapley_r_squared,
//! };
//!
//! let x = [
//!     [1.0, 2.0, 5.0],
//!     [2.0, 1.0, 4.0],
//!     [3.0, 4.0, 3.0],
//!     [4.0, 3.0, 6.0],
//!     [5.0, 6.0, 2.0],
//!     [6.0, 5.0, 5.0],
//!     [7.0, 8.0, 1.0],
//!     [8.0, 7.0, 4.0],
//! ];
//! let y = [4.5, 4.0, 8.2, 8.8, 12.1, 13.0, 16.4, 16.9];
//!
//! let reg = driver_regression(&x, &y)?;
//! let rw = johnson_relative_weights(&x, &y)?;
//! let lmg = shapley_r_squared(&x, &y)?;
//!
//! assert!((rw.raw_weights.iter().sum::<f64>() - reg.r_squared).abs() < 1e-11);
//! assert!((lmg.raw_weights.iter().sum::<f64>() - reg.r_squared).abs() < 1e-11);
//!
//! let perf = [3.2, 4.5, 4.1];
//! let ipa = importance_performance(&rw.normalized_weights, &perf, &IpaThresholds::means())?;
//! assert_eq!(ipa.drivers.len(), 3);
//! assert!(matches!(
//!     ipa.drivers[0].quadrant,
//!     IpaQuadrant::ConcentrateHere
//!         | IpaQuadrant::KeepUpGoodWork
//!         | IpaQuadrant::LowPriority
//!         | IpaQuadrant::PossibleOverkill
//! ));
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

use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::cholesky;
use crate::close_fit::{
    Columns, NEARLY_PERFECT, Numbers, centered, close_fit, differ_by_at_most, on_paper,
};
use crate::products::Products;
use crate::whole::shares_out;
use statrs::distribution::{ContinuousCDF, StudentsT};

/// Maximum number of predictors admitted by [`driver_regression`] and
/// [`johnson_relative_weights`].
///
/// Matches the maximum order of the crate's checked Cholesky solver.
pub const MAX_PREDICTORS: usize = cholesky::MAX_ORDER;

/// Maximum number of predictors admitted by [`shapley_r_squared`] and
/// [`shapley_r_squared_from_correlations`].
///
/// All-subsets LMG / Shapley decomposition evaluates all `2^p` predictor subsets (`131,072` at `p = 17`).
pub const MAX_SHAPLEY_PREDICTORS: usize = 17;

const CORR_DIAG_TOL: f64 = 1e-9;
const CORR_SYM_TOL: f64 = 1e-9;
const CORR_BOUND_TOL: f64 = 1e-12;
const R2_UPPER_TOL: f64 = 1e-11;

/// Output of standardized OLS key driver regression ([`driver_regression`]).
///
/// Every vector field has length `n_predictors`, indexed by predictor column `0..n_predictors`.
/// Intercept inference is stored in [`intercept`](Self::intercept),
/// [`intercept_std_error`](Self::intercept_std_error),
/// [`intercept_t_stat`](Self::intercept_t_stat), and
/// [`intercept_p_value`](Self::intercept_p_value).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DriverRegression {
    /// Raw OLS intercept `beta_0`.
    pub intercept: f64,
    /// Classical OLS standard error of the intercept.
    pub intercept_std_error: f64,
    /// Two-sided Student-t statistic `intercept / intercept_std_error`. Next to a standard error of
    /// zero, the t-statistic of an estimate that is not zero is infinite, and that of zero is zero.
    /// An infinite one is saved as `f64::MAX`, because JSON has no infinity, and read back as infinite.
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub intercept_t_stat: f64,
    /// Two-sided Student-t p-value for the intercept with `df` degrees of freedom.
    pub intercept_p_value: f64,
    /// Raw OLS slope coefficients `beta_j` for each predictor `j`.
    pub coefficients: Vec<f64>,
    /// Classical OLS standard errors for each slope `beta_j`.
    pub std_errors: Vec<f64>,
    /// Student-t statistics `coefficients[j] / std_errors[j]`.
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub t_stats: Vec<f64>,
    /// Two-sided Student-t p-values with `df` degrees of freedom for each slope.
    pub p_values: Vec<f64>,
    /// Standardized regression coefficients `beta_j * s_j / s_y`.
    pub standardized_betas: Vec<f64>,
    /// Coefficient of determination `R^2` in `[0.0, 1.0]`.
    pub r_squared: f64,
    /// Adjusted coefficient of determination `1 - (1 - R^2) * (n - 1) / (n - p - 1)`.
    pub adjusted_r_squared: f64,
    /// Residual standard error `sqrt(RSS / df)`.
    pub residual_std_error: f64,
    /// Pearson zero-order correlations `r_{x_j, y}` between each predictor and `y`.
    pub zero_order_correlations: Vec<f64>,
    /// Partial correlations `r_{y, x_j | X_{-j}}` controlling for all other predictors, or 0 when
    /// those fit `y` exactly.
    pub partial_correlations: Vec<f64>,
    /// Semipartial (part) correlations `r_{y, (x_j | X_{-j})}`; `sr_j^2 = R^2 - R^2_{-j}`.
    pub semipartial_correlations: Vec<f64>,
    /// Variance Inflation Factors `VIF_j = (R_{XX}^{-1})_{jj} >= 1.0`.
    pub vif: Vec<f64>,
    /// Number of observations `n`.
    pub n_obs: usize,
    /// Number of predictors `p`.
    pub n_predictors: usize,
    /// Residual degrees of freedom `n - p - 1`.
    pub df: usize,
}

/// Output of Johnson's (2000, not opened) relative weight analysis ([`johnson_relative_weights`] and
/// [`johnson_relative_weights_from_correlations`]).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RelativeWeights {
    /// Raw relative weights `epsilon_j >= 0`, with rounding in the sum.
    pub raw_weights: Vec<f64>,
    /// Normalized relative weights `epsilon_j / r_squared`, subject to rounding when
    /// `r_squared > 0.0`, or all `0.0` when `r_squared == 0.0`.
    pub normalized_weights: Vec<f64>,
    /// Full-model `R^2`. The reported raw weights can sum to a slightly different value.
    pub r_squared: f64,
    /// Standardized regression weights on the orthogonalized predictors
    /// `beta_star = Lambda^{-1} r_{Xy}`, with `||beta_star||_2^2 = r_squared` up to rounding.
    pub orthogonal_weights: Vec<f64>,
}

/// Output of all-subsets LMG / Shapley `R^2` decomposition ([`shapley_r_squared`] and
/// [`shapley_r_squared_from_correlations`], Lindeman, Merenda, and Gold 1980; Grömping 2006).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ShapleyDecomposition {
    /// Raw LMG / Shapley `R^2` contributions `lmg_j >= 0`, with rounding in the sum.
    pub raw_weights: Vec<f64>,
    /// Normalized LMG / Shapley shares `lmg_j / r_squared`, subject to rounding when
    /// `r_squared > 0.0`, or all `0.0` when `r_squared == 0.0`.
    pub normalized_weights: Vec<f64>,
    /// Full-model `R^2`. Summing the rounded contributions can leave a residual.
    pub r_squared: f64,
}

/// Quadrant classification in Importance-Performance Analysis (Martilla and James 1977, not opened).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IpaQuadrant {
    /// High importance (`importance >= importance_threshold`) and low performance
    /// (`performance < performance_threshold`).
    ConcentrateHere,
    /// High importance (`importance >= importance_threshold`) and high performance
    /// (`performance >= performance_threshold`).
    KeepUpGoodWork,
    /// Low importance (`importance < importance_threshold`) and low performance
    /// (`performance < performance_threshold`).
    LowPriority,
    /// Low importance (`importance < importance_threshold`) and high performance
    /// (`performance >= performance_threshold`).
    PossibleOverkill,
}

/// Threshold configuration for [`importance_performance`].
///
/// Any `None` field instructs [`importance_performance`] to use the arithmetic mean of the
/// corresponding input slice.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IpaThresholds {
    /// Explicit importance cutoff, or `None` to use the mean importance across drivers.
    pub importance: Option<f64>,
    /// Explicit performance cutoff, or `None` to use the mean performance across drivers.
    pub performance: Option<f64>,
}

impl IpaThresholds {
    /// Use the arithmetic mean of importances and the arithmetic mean of performances as cutoffs.
    pub const fn means() -> Self {
        Self {
            importance: None,
            performance: None,
        }
    }

    /// Use explicit finite cutoffs for importance and performance.
    pub const fn explicit(importance: f64, performance: f64) -> Self {
        Self {
            importance: Some(importance),
            performance: Some(performance),
        }
    }
}

/// Quadrant classification for a single driver in [`ImportancePerformanceAnalysis`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IpaDriver {
    /// Zero-based index of the driver in the input slices.
    pub index: usize,
    /// Importance score supplied for this driver.
    pub importance: f64,
    /// Performance score supplied for this driver.
    pub performance: f64,
    /// Assigned importance-performance quadrant.
    pub quadrant: IpaQuadrant,
}

/// Output of Importance-Performance Analysis ([`importance_performance`], Martilla and James 1977, not opened).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ImportancePerformanceAnalysis {
    /// Cutoff separating low and high importance.
    pub importance_threshold: f64,
    /// Cutoff separating low and high performance.
    pub performance_threshold: f64,
    /// Drivers in input order with their assigned quadrants.
    pub drivers: Vec<IpaDriver>,
}

// ---------------------------------------------------------------------------
// Compensated summation, centering, standardization, and linear algebra helpers
// ---------------------------------------------------------------------------

/// Neumaier compensated sum accumulator.
#[derive(Debug, Clone, Copy, Default)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    fn finish(self) -> f64 {
        self.sum + self.comp
    }
}

fn compensated_dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = NeumaierSum::default();
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc.add(x * y);
    }
    acc.finish()
}

fn vec_norm(v: &[f64]) -> f64 {
    let max_abs = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let mut acc = NeumaierSum::default();
    for &x in v {
        let s = x / max_abs;
        acc.add(s * s);
    }
    max_abs * acc.finish().sqrt()
}

/// Computes the shifted two-pass compensated mean and centered vector for a finite slice.
fn center_column(values: &[f64]) -> Result<(f64, Vec<f64>), Error> {
    let n = values.len();
    let n_f = n as f64;
    let mut min_v = values[0];
    let mut max_v = values[0];
    for &v in &values[1..] {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }

    let span = max_v - min_v;
    if span == 0.0 {
        return Ok((values[0], vec![0.0; n]));
    }

    if span.is_subnormal() {
        return Err(Error::below_normal_unvalued(
            "column span is too small to center in binary64",
        ));
    }
    if span.is_finite() && span <= f64::MAX / (2.0 * n_f) {
        let anchor = values[0];
        let mut deltas = Vec::with_capacity(n);
        let mut sum1 = NeumaierSum::default();
        for &v in values {
            let d = v - anchor;
            deltas.push(d);
            sum1.add(d);
        }
        let s1 = sum1.finish();
        if !s1.is_finite() {
            return Err(Error::out_of_range("column sum exceeds finite range"));
        }
        let mean_rel = s1 / n_f;
        let mut sum2 = NeumaierSum::default();
        for d in &mut deltas {
            *d -= mean_rel;
            sum2.add(*d);
        }
        let corr = sum2.finish() / n_f;
        for d in &mut deltas {
            *d -= corr;
        }
        let mean = anchor + (mean_rel + corr);
        if !mean.is_finite() {
            return Err(Error::out_of_range("column mean exceeds finite range"));
        }
        Ok((mean, deltas))
    } else {
        // Values have large span near f64::MAX; scale before averaging so sums never overflow.
        let scale = min_v.abs().max(max_v.abs());
        let mut sum1 = NeumaierSum::default();
        for &v in values {
            sum1.add(v / scale);
        }
        let mean = (sum1.finish() / n_f) * scale;
        if !mean.is_finite() {
            return Err(Error::out_of_range("column mean exceeds finite range"));
        }
        let mut centered = Vec::with_capacity(n);
        for &v in values {
            let c = v - mean;
            if !c.is_finite() {
                return Err(Error::out_of_range(
                    "centered column entry exceeds finite range",
                ));
            }
            centered.push(c);
        }
        Ok((mean, centered))
    }
}

/// The threshold of scores that are held against their mean. It is the mean, or the smallest score that reaches the
/// exact mean where the rounded one would part the scores elsewhere.
fn mean_threshold(scores: &[f64]) -> Result<f64, Error> {
    const OVERFLOW: &str = "Distance from the mean overflowed binary64.";
    let mean = safe_mean(scores)?;
    // Typed scores and their sum are whole numbers of steps, which leaves no rounding.
    let steps = on_paper(scores);
    // The rounded mean decides for the scores that are not next to it.
    let near = 1e-12 * scores.iter().fold(0.0, |largest, v| v.abs().max(largest));
    // The lowest score so far that reaches the mean, and the highest that does not.
    let (mut lowest, mut highest) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&score, &step) in scores.iter().zip(steps.iter()) {
        let reaches = if score >= lowest || score <= highest {
            continue;
        } else if (score - mean).abs() > near {
            score > mean
        } else {
            crate::exact_sum::exact_mean_diff(&[step], &steps, OVERFLOW)? >= 0.0
        };
        if reaches {
            lowest = score;
        } else {
            highest = score;
        }
    }
    Ok(if highest < mean {
        lowest.min(mean)
    } else {
        lowest
    })
}

/// Computes an overflow-safe arithmetic mean for a non-empty slice of finite values.
fn safe_mean(values: &[f64]) -> Result<f64, Error> {
    let n_f = values.len() as f64;
    let mut min_v = values[0];
    let mut max_v = values[0];
    for &v in &values[1..] {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let span = max_v - min_v;
    if span == 0.0 {
        return Ok(values[0]);
    }
    if span.is_subnormal() {
        return Err(Error::below_normal_unvalued(
            "column span is too small to center in binary64",
        ));
    }
    if span.is_finite() && span <= f64::MAX / (2.0 * n_f) {
        let anchor = values[0];
        let mut sum1 = NeumaierSum::default();
        for &v in values {
            sum1.add(v - anchor);
        }
        let mean_rel = sum1.finish() / n_f;
        let mut sum2 = NeumaierSum::default();
        for &v in values {
            sum2.add((v - anchor) - mean_rel);
        }
        let mean = anchor + (mean_rel + sum2.finish() / n_f);
        if mean.is_finite() {
            return Ok(mean);
        }
    }
    let scale = min_v.abs().max(max_v.abs());
    let mut sum = NeumaierSum::default();
    for &v in values {
        sum.add(v / scale);
    }
    let mean = (sum.finish() / n_f) * scale;
    if !mean.is_finite() {
        return Err(Error::out_of_range("threshold mean exceeds finite range"));
    }
    Ok(mean)
}

#[inline]
fn scaled_ratio(factor: f64, num: f64, den: f64) -> f64 {
    let ratio = num / den;
    if ratio != 0.0 && ratio.is_finite() {
        factor * ratio
    } else {
        (factor * num) / den
    }
}

/// Validated, centered, and unit-norm standardized data `(X, y)`.
struct StandardizedSystem {
    n_obs: usize,
    n_predictors: usize,
    x_means: Vec<f64>,
    y_mean: f64,
    /// Euclidean norms `||u_j||_2 = sqrt(n - 1) * s_j` of centered predictor columns.
    x_norms: Vec<f64>,
    /// Euclidean norm `||u_y||_2 = sqrt(n - 1) * s_y` of centered outcome.
    y_norm: f64,
    /// Unit-norm centered predictor columns `q_j = u_j / ||u_j||_2` (column-major: `p` vectors of length `n`).
    q_cols: Vec<Vec<f64>>,
    /// Unit-norm centered outcome `q_y = u_y / ||u_y||_2` (length `n`).
    q_y: Vec<f64>,
    /// Row-major `p × p` sample predictor correlation matrix `R_{XX}`.
    r_xx: Vec<f64>,
    /// Sample predictor-outcome correlation vector `r_{Xy}` (length `p`).
    r_xy: Vec<f64>,
}

fn refuse_constant_predictors<R: AsRef<[f64]>>(x: &[R], p: usize) -> Result<(), Error> {
    if (0..p).any(|j| crate::close_fit::constant(x.iter().map(|row| row.as_ref()[j]))) {
        return Err(Error::not_identified(
            "A predictor is constant within rounding.",
        ));
    }
    Ok(())
}

/// Whether the outcome is unrelated to every predictor but for rounding, so that there is no `R^2` to share out.
fn is_unrelated<R: AsRef<[f64]>>(x: &[R], y: &[f64], p: usize) -> bool {
    let columns = (0..p).map(|j| x.iter().map(move |row| row.as_ref()[j]));
    crate::close_fit::no_effect(columns, y, crate::close_fit::rounding)
}

/// The correlations of the predictors with each other and with the outcome, for columns that vary. The numbers count as
/// on paper when a column is typed, and their products are added up with about 32 digits: a small effect of two
/// predictors that move together is a small difference between such sums.
fn correlations<R: AsRef<[f64]>>(x: &[R], y: &[f64], p: usize) -> (Vec<f64>, Vec<f64>) {
    let column = |j: usize| -> Vec<f64> { x.iter().map(|row| row.as_ref()[j]).collect() };
    let columns: Vec<_> = (0..p)
        .map(column)
        .chain([y.to_vec()])
        .map(|column| {
            let paper = on_paper(&column);
            let typed = matches!(paper, std::borrow::Cow::Owned(_));
            let numbers = paper.into_owned();
            let (_, mean, unit) = centered(numbers.iter().copied());
            (numbers, mean, unit, typed)
        })
        .collect();
    let mut products = Products::new(p + 1);
    let mut row = vec![dd::ZERO; p + 1];
    for i in 0..y.len() {
        for (v, (numbers, mean, unit, _)) in row.iter_mut().zip(&columns) {
            *v = dd::sub(Dd::from_f64(numbers[i] / unit), *mean);
        }
        products.add_double(1.0, &row);
    }
    let mut sums = products.matrix();
    // A small cross product can be the only effect. Recover its exact
    // numerator in the same whole steps as the test for no effect.
    // In these units each column spans at most four, so its centered
    // sum of squares is at most 4n. The absolute product sum has the
    // same bound. At 1e-20 n the O(u² n) product error leaves about
    // twelve significant digits before forming the shares.
    let (outcome, _, y_unit, y_typed) = &columns[p];
    if *y_typed {
        for (j, (numbers, _, unit, typed)) in columns[..p].iter().enumerate() {
            let cross = &mut sums[j * (p + 1) + p];
            if *typed && cross.hi.abs() <= 1e-20 * y.len() as f64 {
                *cross = dd::div(
                    crate::close_fit::typed_cross(numbers, outcome),
                    Dd::from_f64(unit * y_unit),
                );
            }
        }
    }
    let size: Vec<Dd> = (0..=p).map(|j| dd::sqrt(sums[j * (p + 2)])).collect();
    let r = |i: usize, j: usize| {
        let share = dd::div(dd::div(sums[i * (p + 1) + j], size[i]), size[j]);
        if i == j {
            1.0
        } else {
            share.hi.clamp(-1.0, 1.0)
        }
    };
    let r_xx = (0..p * p).map(|at| r(at / p, at % p)).collect();
    (r_xx, (0..p).map(|j| r(j, p)).collect())
}

fn prepare_data<R: AsRef<[f64]>>(
    x: &[R],
    y: &[f64],
    max_predictors: usize,
) -> Result<StandardizedSystem, Error> {
    let n = x.len();
    if n == 0 || y.len() != n {
        return Err(Error::invalid(
            "x and y must be non-empty and have the same number of observations",
        ));
    }
    let p = x[0].as_ref().len();
    if p == 0 {
        return Err(Error::invalid("x must have at least one predictor column"));
    }
    if p > max_predictors {
        return Err(Error::work_limit(
            "predictor count exceeds the maximum supported by this function",
        ));
    }
    for row in x {
        let r = row.as_ref();
        if r.len() != p {
            return Err(Error::invalid("all rows of x must have equal length"));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("all entries of x must be finite"));
        }
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("all entries of y must be finite"));
    }
    if n <= p + 1 {
        return Err(Error::invalid(
            "key driver analysis requires at least n_predictors + 2 observations",
        ));
    }

    // An outcome that varies by rounding alone has no variance to explain.
    let (y_mean, u_y) = center_column(&crate::close_fit::leveled(y))?;
    let y_norm = vec_norm(&u_y);
    if !y_norm.is_finite() {
        return Err(Error::out_of_range("outcome norm exceeds finite range"));
    }
    if y_norm == 0.0 {
        return Err(Error::invalid(
            "outcome y is the same in every observation up to rounding",
        ));
    }
    let q_y: Vec<f64> = u_y.iter().map(|&v| v / y_norm).collect();

    let mut x_means = Vec::with_capacity(p);
    let mut x_norms = Vec::with_capacity(p);
    let mut q_cols = Vec::with_capacity(p);
    let mut col_buf = vec![0.0_f64; n];

    for j in 0..p {
        for (i, row) in x.iter().enumerate() {
            col_buf[i] = row.as_ref()[j];
        }
        let (mean_j, u_j) = center_column(&col_buf)?;
        let norm_j = vec_norm(&u_j);
        if !norm_j.is_finite() {
            return Err(Error::out_of_range("predictor norm exceeds finite range"));
        }
        if norm_j == 0.0 {
            return Err(Error::invalid(
                "every predictor column must have positive variance",
            ));
        }
        let q_j: Vec<f64> = u_j.iter().map(|&v| v / norm_j).collect();
        x_means.push(mean_j);
        x_norms.push(norm_j);
        q_cols.push(q_j);
    }

    let (r_xx, r_xy) = correlations(x, y, p);

    Ok(StandardizedSystem {
        n_obs: n,
        n_predictors: p,
        x_means,
        y_mean,
        x_norms,
        y_norm,
        q_cols,
        q_y,
        r_xx,
        r_xy,
    })
}

fn check_spd_correlation(p: usize, r_xx: &[f64]) -> Result<cholesky::Solver, Error> {
    match cholesky::solver(p, r_xx) {
        Ok(s) => Ok(s),
        Err(e)
            if e == cholesky::NOT_POSITIVE_DIAGONAL
                || e == cholesky::NOT_POSITIVE_DEFINITE
                || e == cholesky::BELOW_FLOOR =>
        {
            Err(Error::not_identified(
                "predictor correlation matrix is singular or not positive definite",
            ))
        }
        Err(e) if e == cholesky::TOO_ILL_CONDITIONED => Err(Error::precision(
            "predictor correlation matrix is too ill-conditioned for the accuracy limit",
        )),
        Err(e) => Err(e),
    }
}

struct ValidatedCorrelations {
    p: usize,
    r_xx: Vec<f64>,
    r_xy: Vec<f64>,
    chol: cholesky::Solver,
}

/// Validates a user-supplied correlation matrix `R_{XX}` and correlation vector `r_{Xy}`.
fn validate_correlations<R: AsRef<[f64]>>(
    r_xx: &[R],
    r_xy: &[f64],
    max_predictors: usize,
) -> Result<ValidatedCorrelations, Error> {
    let p = r_xy.len();
    if p == 0 {
        return Err(Error::invalid(
            "correlation inputs must have at least one predictor",
        ));
    }
    if p > max_predictors {
        return Err(Error::work_limit(
            "predictor count exceeds the maximum supported by this function",
        ));
    }
    if r_xx.len() != p {
        return Err(Error::invalid(
            "r_xx row count must match the length of r_xy",
        ));
    }
    for row in r_xx {
        let r = row.as_ref();
        if r.len() != p {
            return Err(Error::invalid("r_xx must be a square p x p matrix"));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("all entries of r_xx must be finite"));
        }
    }
    if r_xy.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("all entries of r_xy must be finite"));
    }

    let mut flat = vec![0.0_f64; p * p];
    let mut r_xy_clean = Vec::with_capacity(p);
    for (j, &ry) in r_xy.iter().enumerate() {
        if ry.abs() > 1.0 + CORR_BOUND_TOL {
            return Err(Error::invalid("entries of r_xy must lie in [-1, 1]"));
        }
        r_xy_clean.push(ry.clamp(-1.0, 1.0));

        let diag = r_xx[j].as_ref()[j];
        if !differ_by_at_most(diag, 1.0, CORR_DIAG_TOL) {
            return Err(Error::invalid(
                "diagonal entries of correlation matrix r_xx must equal 1",
            ));
        }
        flat[j * p + j] = 1.0;

        for k in (j + 1)..p {
            let a_jk = r_xx[j].as_ref()[k];
            let a_kj = r_xx[k].as_ref()[j];
            if !differ_by_at_most(a_jk, a_kj, CORR_SYM_TOL) {
                return Err(Error::invalid("correlation matrix r_xx must be symmetric"));
            }
            if a_jk.abs() > 1.0 + CORR_BOUND_TOL || a_kj.abs() > 1.0 + CORR_BOUND_TOL {
                return Err(Error::invalid(
                    "off-diagonal entries of correlation matrix r_xx must lie in [-1, 1]",
                ));
            }
            let sym = 0.5 * (a_jk + a_kj);
            let clamped = sym.clamp(-1.0, 1.0);
            flat[j * p + k] = clamped;
            flat[k * p + j] = clamped;
        }
    }

    let chol = check_spd_correlation(p, &flat)?;
    let mut z = vec![0.0_f64; p];
    chol.solve_lower_into(&r_xy_clean, &mut z)?;
    let r2_raw = compensated_dot(&z, &z);
    if !r2_raw.is_finite() {
        return Err(Error::out_of_range("computed R^2 exceeds finite range"));
    }
    if r2_raw > 1.0 + R2_UPPER_TOL {
        return Err(Error::invalid(
            "r_xy is inconsistent with r_xx: implied R^2 exceeds 1",
        ));
    }
    Ok(ValidatedCorrelations {
        p,
        r_xx: flat,
        r_xy: r_xy_clean,
        chol,
    })
}

/// Cyclic Jacobi eigendecomposition of a symmetric positive-definite `p × p` matrix `sym`
/// (row-major).
///
/// Returns `(eigenvalues, eigenvectors)` sorted in descending eigenvalue order. Every
/// eigenvalue is verified strictly positive and finite.
fn jacobi_spd_eigen(sym: &[f64], p: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
    let mut a = sym.to_vec();
    let mut v = vec![0.0_f64; p * p];
    for i in 0..p {
        v[i * p + i] = 1.0;
    }

    let scale = vec_norm(&a);
    if !scale.is_finite() || scale == 0.0 {
        return Err(Error::precision(
            "correlation matrix norm is not valid for eigendecomposition",
        ));
    }
    let conv_tol = 1e-15 * scale;
    let skip_tol = 1e-30 * scale;
    let max_sweeps = 100usize;
    let mut converged = false;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for i in 0..p {
            for j in (i + 1)..p {
                let mag = a[i * p + j].abs();
                if mag > max_off {
                    max_off = mag;
                }
            }
        }
        if max_off <= conv_tol {
            converged = true;
            break;
        }

        for i in 0..p {
            for j in (i + 1)..p {
                let aij = a[i * p + j];
                if aij.abs() <= skip_tol {
                    continue;
                }
                let diff = a[j * p + j] - a[i * p + i];
                let t = if aij.abs() < 1e-100 * diff.abs() {
                    aij / diff
                } else {
                    let tau = diff / (2.0 * aij);
                    if tau >= 0.0 {
                        1.0 / (tau + tau.hypot(1.0))
                    } else {
                        -1.0 / (-tau + tau.hypot(1.0))
                    }
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let rho = s / (1.0 + c);
                let h = t * aij;

                a[i * p + i] -= h;
                a[j * p + j] += h;
                a[i * p + j] = 0.0;
                a[j * p + i] = 0.0;

                for r in 0..p {
                    if r == i || r == j {
                        continue;
                    }
                    let ari = a[r * p + i];
                    let arj = a[r * p + j];
                    let new_ri = ari - s * (arj + rho * ari);
                    let new_rj = arj + s * (ari - rho * arj);
                    a[r * p + i] = new_ri;
                    a[i * p + r] = new_ri;
                    a[r * p + j] = new_rj;
                    a[j * p + r] = new_rj;
                }

                for r in 0..p {
                    let vri = v[r * p + i];
                    let vrj = v[r * p + j];
                    v[r * p + i] = vri - s * (vrj + rho * vri);
                    v[r * p + j] = vrj + s * (vri - rho * vrj);
                }
            }
        }
    }

    if !converged {
        return Err(Error::search_failed(
            "Jacobi eigendecomposition did not converge",
        ));
    }

    let mut raw_evals = Vec::with_capacity(p);
    for i in 0..p {
        let ev = a[i * p + i];
        if !ev.is_finite() {
            return Err(Error::out_of_range("eigenvalue exceeds finite range"));
        }
        if ev <= 0.0 {
            return Err(Error::not_identified(
                "predictor correlation matrix is singular or not positive definite",
            ));
        }
        raw_evals.push(ev);
    }

    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by(|&a_idx, &b_idx| {
        raw_evals[b_idx]
            .total_cmp(&raw_evals[a_idx])
            .then_with(|| a_idx.cmp(&b_idx))
    });

    let max_ev = raw_evals[order[0]];
    let min_ev = raw_evals[order[p - 1]];
    if min_ev <= 0.0 || max_ev / min_ev > cholesky::MAX_CONDITION {
        return Err(Error::precision(
            "predictor correlation matrix is too ill-conditioned for relative weights",
        ));
    }

    let mut eigenvalues = Vec::with_capacity(p);
    let mut eigenvectors = Vec::with_capacity(p);
    for col in order {
        eigenvalues.push(raw_evals[col]);
        let vec_col: Vec<f64> = (0..p).map(|r| v[r * p + col]).collect();
        eigenvectors.push(vec_col);
    }

    Ok((eigenvalues, eigenvectors))
}

/// Two-sided Student-t p-value `2 * P(T_{df} > |t|)`.
fn two_sided_t_p_value(t_stat: f64, df: usize) -> Result<f64, Error> {
    if t_stat == 0.0 {
        return Ok(1.0);
    }
    if t_stat.is_infinite() {
        return Ok(0.0);
    }
    if !t_stat.is_finite() {
        return Err(Error::out_of_range("t-statistic is not finite"));
    }
    let dist = StudentsT::new(0.0, 1.0, df as f64)
        .map_err(|_| Error::invalid("residual degrees of freedom must be positive"))?;
    let p = (2.0 * dist.sf(t_stat.abs())).clamp(0.0, 1.0);
    if !p.is_finite() {
        return Err(Error::out_of_range("Student-t p-value is not finite"));
    }
    Ok(p)
}

fn t_stat_and_p_value(estimate: f64, se: f64, df: usize) -> Result<(f64, f64), Error> {
    let t = if se > 0.0 {
        estimate / se
    } else if estimate == 0.0 {
        0.0
    } else if estimate > 0.0 {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };
    let p = two_sided_t_p_value(t, df)?;
    Ok((t, p))
}

// ---------------------------------------------------------------------------
// 1. Standardized OLS Key Driver Regression & Multicollinearity Diagnostics
// ---------------------------------------------------------------------------

fn project_design(sys: &StandardizedSystem) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let n = sys.n_obs;
    let p = sys.n_predictors;
    // Householder QR of the unit-norm centered predictor matrix Q (n × p, row-major).
    // Since Q^T Q = R_{XX}, R_qr^T R_qr = R_{XX} without squaring the condition number.
    let mut r_mat = vec![0.0_f64; n * p];
    for j in 0..p {
        for i in 0..n {
            r_mat[i * p + j] = sys.q_cols[j][i];
        }
    }
    let mut qt_y = sys.q_y.clone();

    for k in 0..p {
        let mut col_slice = Vec::with_capacity(n - k);
        for row in k..n {
            col_slice.push(r_mat[row * p + k]);
        }
        let sigma = vec_norm(&col_slice);
        if !sigma.is_finite() {
            return Err(Error::out_of_range("QR column norm exceeds finite range"));
        }
        if sigma == 0.0 {
            return Err(Error::not_identified(
                "predictor matrix is collinear or rank-deficient",
            ));
        }
        let sign = if col_slice[0] >= 0.0 { 1.0 } else { -1.0 };
        col_slice[0] += sign * sigma;
        let v_norm = vec_norm(&col_slice);
        if v_norm == 0.0 || !v_norm.is_finite() {
            return Err(Error::not_identified(
                "predictor matrix is collinear or rank-deficient",
            ));
        }
        for entry in &mut col_slice {
            *entry /= v_norm;
        }

        r_mat[k * p + k] = -sign * sigma;
        for row in (k + 1)..n {
            r_mat[row * p + k] = 0.0;
        }
        for col in (k + 1)..p {
            let mut dot = NeumaierSum::default();
            for (idx, &vi) in col_slice.iter().enumerate() {
                dot.add(vi * r_mat[(k + idx) * p + col]);
            }
            let d2 = 2.0 * dot.finish();
            for (idx, &vi) in col_slice.iter().enumerate() {
                r_mat[(k + idx) * p + col] -= d2 * vi;
            }
        }
        let mut dot_y = NeumaierSum::default();
        for (idx, &vi) in col_slice.iter().enumerate() {
            dot_y.add(vi * qt_y[k + idx]);
        }
        let dy2 = 2.0 * dot_y.finish();
        for (idx, &vi) in col_slice.iter().enumerate() {
            qt_y[k + idx] -= dy2 * vi;
        }
    }

    Ok((r_mat, qt_y))
}

// At high condition, forming the correlation matrix can lose the
// small singular direction. Use the original design for total explained
// variance when the condition number amplifies unit roundoff past 1e-10.
fn projected_r_squared(
    sys: &StandardizedSystem,
    chol: &cholesky::Solver,
) -> Result<Option<f64>, Error> {
    if chol.condition() * f64::EPSILON <= 1e-10 {
        return Ok(None);
    }
    let (_, qty) = project_design(sys)?;
    Ok(Some(
        compensated_dot(&qty[..sys.n_predictors], &qty[..sys.n_predictors]).clamp(0.0, 1.0),
    ))
}

/// Fit a standardized OLS key driver regression with multicollinearity and correlation
/// diagnostics.
///
/// Models `y = intercept + sum_{j=0}^{p-1} coefficients[j] * x_j + eps` on centered and
/// unit-norm standardized columns to avoid cancellation on shifted or badly scaled predictors.
///
/// The errors must have the same spread everywhere. When they grow with a driver, its standard error can be too
/// small.
///
/// The p-values speak for one driver each. With five drivers that have no effect, at least one was
/// below 0.05 in 21 of 100 simulated samples of 30 rows: see [Many tests at once](crate#many-tests-at-once).
///
/// With 10 rows of spending, where a few amounts are very large, and one driver of the same kind without any effect,
/// its p-value was below 0.05 in 7 of 100 simulated samples: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample). Every row counts as independent: see
/// [Rows that belong together](crate#rows-that-belong-together).
///
/// # A perfect fit
///
/// A residual norm within about `1e-6` of the size of the fitted terms triggers
/// a second calculation with about 32 digits. A perfect fit has zero standard
/// errors. The slope and intercept tests then give t = 0 and p = 1 for a zero
/// coefficient, signed infinite t and p = 0 otherwise. The numbers count as
/// they are stored, so decimals that lie on a line on paper leave tiny errors of rounding in place of zeros.
/// Both, and the p-values that go with them, come from the formula. They are no evidence of a relation, because a
/// few rows can lie on a line [by chance](crate#how-far-to-trust-a-small-sample), and an intercept with a p-value of
/// 1 is not proven to be zero.
///
/// The resolution in centered units is `1e-26` times the sum of the norms of the
/// fitted terms and residual. For a slope multiply this by the square root of
/// the corresponding inverse Gram diagonal. The intercept includes the effect of
/// those slope uncertainties at the column minima. If the check finds a nonzero
/// below resolution, the fit returns `InsufficientPrecision`.
///
/// A share of explained variation (R²) below about `1e-16` can appear as zero.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a nonconstant column
///   has subnormal span and cannot be centered reliably in the original units.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `x` or `y` is empty,
///   their observation counts differ, `x` is ragged or has 0 columns, any entry is non-finite,
///   `n <= p + 1`, `y` is constant, or any predictor column is constant.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `p > MAX_PREDICTORS` (64).
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if the predictor
///   correlation matrix `R_{XX}` is singular or collinear, or a predictor varies only by rounding.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if `R_{XX}`
///   exceeds the Cholesky accuracy condition limit (`1e10`) or a nearly perfect fit
///   cannot resolve a nonzero residual or coefficient.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate statistics or
///   estimates overflow finite binary64 range.
pub fn driver_regression<R: AsRef<[f64]>>(x: &[R], y: &[f64]) -> Result<DriverRegression, Error> {
    let sys = prepare_data(x, y, MAX_PREDICTORS)?;
    let n = sys.n_obs;
    let p = sys.n_predictors;
    refuse_constant_predictors(x, p)?;
    let df = n - p - 1;

    // Enforce the crate's SPD and scaled-condition accuracy check on R_{XX}.
    let chol = check_spd_correlation(p, &sys.r_xx)?;

    let (r_mat, qt_y) = project_design(&sys)?;

    // Back-substitution on upper-triangular R_qr (top p × p block of r_mat) for beta_std.
    let mut standardized_betas = vec![0.0_f64; p];
    for k in (0..p).rev() {
        let diag = r_mat[k * p + k];
        if diag == 0.0 || !diag.is_finite() {
            return Err(Error::not_identified(
                "predictor matrix is collinear or rank-deficient",
            ));
        }
        let mut sum = NeumaierSum::default();
        for j in (k + 1)..p {
            sum.add(r_mat[k * p + j] * standardized_betas[j]);
        }
        let val = (qt_y[k] - sum.finish()) / diag;
        if !val.is_finite() {
            return Err(Error::out_of_range(
                "standardized regression coefficient exceeds finite range",
            ));
        }
        standardized_betas[k] = val;
    }

    // Compute upper-triangular inverse R_qr^{-1} (p × p, row-major) so that
    // R_{XX}^{-1} = R_qr^{-1} (R_qr^{-1})^T and VIF_j = sum_{c=j}^{p-1} (R_qr^{-1})_{j,c}^2.
    let mut r_inv = vec![0.0_f64; p * p];
    for c in 0..p {
        r_inv[c * p + c] = 1.0 / r_mat[c * p + c];
        if !r_inv[c * p + c].is_finite() {
            return Err(Error::out_of_range(
                "inverse QR diagonal exceeds finite range",
            ));
        }
        for i in (0..c).rev() {
            let mut sum = NeumaierSum::default();
            for m in (i + 1)..=c {
                sum.add(r_mat[i * p + m] * r_inv[m * p + c]);
            }
            let val = -sum.finish() / r_mat[i * p + i];
            if !val.is_finite() {
                return Err(Error::out_of_range("inverse QR entry exceeds finite range"));
            }
            r_inv[i * p + c] = val;
        }
    }

    let mut vif = Vec::with_capacity(p);
    for j in 0..p {
        let mut ss = NeumaierSum::default();
        for c in j..p {
            let v = r_inv[j * p + c];
            ss.add(v * v);
        }
        let vif_j = ss.finish();
        if !vif_j.is_finite() {
            return Err(Error::out_of_range("VIF exceeds finite range"));
        }
        vif.push(vif_j.max(1.0));
    }

    // Orthogonal residual ratio RSS / SST = ||(Q^T q_y)_{p..n}||_2^2.
    let mut resid_norm_ratio = vec_norm(&qt_y[p..n]);
    let parts = 1.0 + standardized_betas.iter().map(|b| b.abs()).sum::<f64>();
    let mut close = None;
    let mut anchors = Vec::new();
    if resid_norm_ratio <= NEARLY_PERFECT * parts {
        // The size of an intercept correction must not depend on row order.
        anchors.resize(p + 1, f64::INFINITY);
        for (row, &outcome) in x.iter().zip(y) {
            for (a, &v) in anchors.iter_mut().zip(row.as_ref()) {
                *a = a.min(v);
            }
            anchors[p] = anchors[p].min(outcome);
        }
        let value = |t: usize, j: usize| if j < p { x[t].as_ref()[j] } else { y[t] };
        let columns = Columns {
            removed: 0.,
            n_obs: n,
            n_predictors: p,
            step: |j: usize, t: usize| {
                let norm = sys.x_norms.get(j).copied().unwrap_or(sys.y_norm);
                dd::div(dd::two_diff(value(t, j), anchors[j]), Dd::from_f64(norm))
            },
            centered: |j: usize, t: usize| sys.q_cols[j][t],
            gram: &sys.r_xx,
            solver: &chol,
        };
        close = Some(close_fit(
            &columns,
            &standardized_betas,
            Some((&value, Numbers::AsStored)),
        )?);
    }
    if let Some(fit) = &close {
        standardized_betas.clone_from(&fit.slopes);
        resid_norm_ratio = fit.rss.sqrt();
    }
    let rss_ratio = (resid_norm_ratio * resid_norm_ratio).clamp(0.0, 1.0);
    let r_squared = (1.0 - rss_ratio).clamp(0.0, 1.0);
    let adjusted_r_squared = 1.0 - rss_ratio * ((n - 1) as f64) / (df as f64);

    // Residual standard error: sqrt(RSS / df) = y_norm * resid_norm_ratio / sqrt(df).
    let df_sqrt = (df as f64).sqrt();
    let residual_std_error = sys.y_norm * (resid_norm_ratio / df_sqrt);
    if !residual_std_error.is_finite() {
        return Err(Error::out_of_range(
            "residual standard error exceeds finite range",
        ));
    }

    // Raw slopes, standard errors, scale-invariant t-stats and p-values, semipartial & partial correlations.
    let mut coefficients = Vec::with_capacity(p);
    let mut std_errors = Vec::with_capacity(p);
    let mut t_stats = Vec::with_capacity(p);
    let mut p_values = Vec::with_capacity(p);
    let mut semipartial_correlations = Vec::with_capacity(p);
    let mut partial_correlations = Vec::with_capacity(p);

    for j in 0..p {
        let beta_j = scaled_ratio(standardized_betas[j], sys.y_norm, sys.x_norms[j]);
        if resid_norm_ratio == 0. && standardized_betas[j] != 0. && beta_j == 0. {
            return Err(Error::out_of_range(
                "A perfect-fit slope is too small for binary64.",
            ));
        }
        if !beta_j.is_finite() {
            return Err(Error::out_of_range(
                "OLS slope coefficient exceeds finite range",
            ));
        }
        let vif_sqrt = vif[j].sqrt();
        let se_j = scaled_ratio(vif_sqrt, residual_std_error, sys.x_norms[j]);
        if !se_j.is_finite() {
            return Err(Error::out_of_range(
                "OLS slope standard error exceeds finite range",
            ));
        }
        // Compute t-statistics in dimensionless standardized space so extreme X/y scale
        // ratios cannot underflow beta_j or se_j to subnormal/zero before dividing.
        let (t_j, p_j) = t_stat_and_p_value(
            standardized_betas[j] * df_sqrt,
            resid_norm_ratio * vif_sqrt,
            df,
        )?;

        // Semipartial correlation: sr_j = beta_std_j / sqrt(VIF_j).
        let sr_j = (standardized_betas[j] / vif_sqrt).clamp(-1.0, 1.0);
        // Partial correlation: pr_j = sr_j / sqrt(rss_ratio + sr_j^2).
        let denom = resid_norm_ratio.hypot(sr_j);
        let pr_j = if denom == 0.0 {
            0.0
        } else {
            (sr_j / denom).clamp(-1.0, 1.0)
        };

        coefficients.push(beta_j);
        std_errors.push(se_j);
        t_stats.push(t_j);
        p_values.push(p_j);
        semipartial_correlations.push(sr_j);
        partial_correlations.push(pr_j);
    }

    // Scaled predictor means w_j = x_mean_j / ||u_j||_2:
    //   beta_0 = y_mean - y_norm * sum_j (beta_std_j * w_j)
    //   Var(beta_0) = sigma^2 * (1 / n + ||R_qr^{-T} w||_2^2).
    // Computing the intercept via w avoids subnormal underflow in beta_j when ||u_y|| << ||u_j||.
    let mut w = Vec::with_capacity(p);
    for j in 0..p {
        let wj = sys.x_means[j] / sys.x_norms[j];
        if !wj.is_finite() {
            return Err(Error::out_of_range(
                "scaled predictor mean exceeds finite range",
            ));
        }
        w.push(wj);
    }
    let beta_dot_w = compensated_dot(&standardized_betas, &w);
    let mut intercept = sys.y_mean - sys.y_norm * beta_dot_w;
    let mut scaled_intercept = sys.y_mean / sys.y_norm - beta_dot_w;
    if let Some(fit) = &close {
        let precise = fit.intercept(|j| {
            let norm = sys.x_norms.get(j).copied().unwrap_or(sys.y_norm);
            dd::div(Dd::from_f64(anchors[j]), Dd::from_f64(norm))
        })?;
        if precise.is_finite() {
            scaled_intercept = precise;
            intercept = precise * sys.y_norm;
        }
    }
    if !intercept.is_finite() {
        return Err(Error::out_of_range("OLS intercept exceeds finite range"));
    }

    // Solve R_qr^T z = w by forward substitution (since R_qr is upper triangular, R_qr^T is lower).
    let mut z = vec![0.0_f64; p];
    for i in 0..p {
        let mut sum = NeumaierSum::default();
        for k in 0..i {
            sum.add(r_mat[k * p + i] * z[k]);
        }
        let zi = (w[i] - sum.finish()) / r_mat[i * p + i];
        if !zi.is_finite() {
            return Err(Error::out_of_range(
                "intercept variance term exceeds finite range",
            ));
        }
        z[i] = zi;
    }
    let z_norm = vec_norm(&z);
    let intercept_scale = (1.0 / (n as f64)).sqrt().hypot(z_norm);
    let intercept_std_error = residual_std_error * intercept_scale;
    if !intercept_std_error.is_finite() {
        return Err(Error::out_of_range(
            "intercept standard error exceeds finite range",
        ));
    }
    let scaled_num = scaled_intercept * df_sqrt;
    let scaled_den = resid_norm_ratio * intercept_scale;
    let (intercept_t_stat, intercept_p_value) = if scaled_num.is_finite() && scaled_den.is_finite()
    {
        t_stat_and_p_value(scaled_num, scaled_den, df)?
    } else {
        t_stat_and_p_value(intercept, intercept_std_error, df)?
    };

    Ok(DriverRegression {
        intercept,
        intercept_std_error,
        intercept_t_stat,
        intercept_p_value,
        coefficients,
        std_errors,
        t_stats,
        p_values,
        standardized_betas,
        r_squared,
        adjusted_r_squared,
        residual_std_error,
        zero_order_correlations: sys.r_xy,
        partial_correlations,
        semipartial_correlations,
        vif,
        n_obs: n,
        n_predictors: p,
        df,
    })
}

// ---------------------------------------------------------------------------
// 2. Johnson's Relative Weights (Johnson 2000, not opened)
// ---------------------------------------------------------------------------

fn johnson_from_validated(
    p: usize,
    r_xx: &[f64],
    r_xy: &[f64],
    strict_r2_check: bool,
) -> Result<RelativeWeights, Error> {
    let (eigenvalues, eigenvectors) = jacobi_spd_eigen(r_xx, p)?;

    let sqrt_d: Vec<f64> = eigenvalues.iter().map(|&d| d.sqrt()).collect();
    let inv_sqrt_d: Vec<f64> = sqrt_d.iter().map(|&s| 1.0 / s).collect();

    // Symmetric square root Lambda = Q D^{1/2} Q^T and inverse Lambda^{-1} = Q D^{-1/2} Q^T.
    let mut lambda = vec![0.0_f64; p * p];
    let mut lambda_inv = vec![0.0_f64; p * p];
    for j in 0..p {
        for k in j..p {
            let mut sum_l = NeumaierSum::default();
            let mut sum_li = NeumaierSum::default();
            for m in 0..p {
                let prod = eigenvectors[m][j] * eigenvectors[m][k];
                sum_l.add(prod * sqrt_d[m]);
                sum_li.add(prod * inv_sqrt_d[m]);
            }
            let l_jk = sum_l.finish();
            let li_jk = sum_li.finish();
            lambda[j * p + k] = l_jk;
            lambda[k * p + j] = l_jk;
            lambda_inv[j * p + k] = li_jk;
            lambda_inv[k * p + j] = li_jk;
        }
    }

    // Orthogonal standardized weights: beta_star = Lambda^{-1} r_{Xy}.
    let mut orthogonal_weights = Vec::with_capacity(p);
    for k in 0..p {
        let row = &lambda_inv[k * p..(k + 1) * p];
        let bk = compensated_dot(row, r_xy);
        if !bk.is_finite() {
            return Err(Error::out_of_range(
                "orthogonalized regression weight exceeds finite range",
            ));
        }
        orthogonal_weights.push(bk);
    }

    // Raw relative weights: epsilon_j = sum_k Lambda_{jk}^2 * beta_star_k^2.
    let mut raw_weights = Vec::with_capacity(p);
    let mut sum_eps = NeumaierSum::default();
    for j in 0..p {
        let mut acc = NeumaierSum::default();
        for (k, &bk) in orthogonal_weights.iter().enumerate() {
            let l_jk = lambda[j * p + k];
            acc.add((l_jk * l_jk) * (bk * bk));
        }
        let eps_j = acc.finish().max(0.0);
        if !eps_j.is_finite() {
            return Err(Error::out_of_range("relative weight exceeds finite range"));
        }
        raw_weights.push(eps_j);
        sum_eps.add(eps_j);
    }

    let mut sum_raw = sum_eps.finish();
    if strict_r2_check && sum_raw > 1.0 + R2_UPPER_TOL {
        return Err(Error::invalid(
            "r_xy is inconsistent with r_xx: implied R^2 exceeds 1",
        ));
    }
    if sum_raw > 1.0 {
        let inv_sum = 1.0 / sum_raw;
        let inv_sqrt_sum = inv_sum.sqrt();
        for w in &mut raw_weights {
            *w *= inv_sum;
        }
        for b in &mut orthogonal_weights {
            *b *= inv_sqrt_sum;
        }
        sum_raw = 1.0;
    }
    let r_squared = sum_raw.clamp(0.0, 1.0);
    let mut normalized_weights = raw_weights.clone();
    shares_out(&mut normalized_weights);

    Ok(RelativeWeights {
        raw_weights,
        normalized_weights,
        r_squared,
        orthogonal_weights,
    })
}

/// Compute Johnson's (2000, not opened) relative weights directly from a predictor matrix `x` and outcome `y`.
///
/// Forms the sample correlation matrix `R_{XX}` and correlation vector `r_{Xy}` using shifted
/// two-pass centering and delegates to this crate's symmetric-eigendecomposition computation of
/// the relative weights.
///
/// When the estimated correlation condition number times `f64::EPSILON` exceeds
/// `1e-10`, this implementation recomputes total R² by Householder QR on the standardized
/// observations. For a positive correlation-based total it rescales the weights to the
/// QR total. Their shares still come from the correlation matrix. This correction gives
/// no extra accuracy guarantee for individual shares.
///
/// An outcome that is unrelated to every predictor [but for rounding](crate::panel#effects-of-zero) has
/// zero weights and zero R².
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a nonconstant column
///   has subnormal span and cannot be centered reliably in the original units.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `x` or `y` is empty,
///   mismatched, ragged, non-finite, has `n <= p + 1`, or has any constant column or constant `y`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `p > MAX_PREDICTORS` (64).
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if `R_{XX}` is singular or
///   not positive definite, or a predictor varies only by rounding (see
///   [predictor precision](crate::panel#predictor-precision)).
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if `R_{XX}`
///   is too ill-conditioned for the accuracy limit (`1e10`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate statistics,
///   eigenvalues, or weights overflow finite binary64 range.
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed) if symmetric Jacobi
///   eigendecomposition fails to converge.
pub fn johnson_relative_weights<R: AsRef<[f64]>>(
    x: &[R],
    y: &[f64],
) -> Result<RelativeWeights, Error> {
    let mut sys = prepare_data(x, y, MAX_PREDICTORS)?;
    refuse_constant_predictors(x, sys.n_predictors)?;
    let chol = check_spd_correlation(sys.n_predictors, &sys.r_xx)?;
    if is_unrelated(x, y, sys.n_predictors) {
        sys.r_xy.fill(0.0);
    }
    let mut result = johnson_from_validated(sys.n_predictors, &sys.r_xx, &sys.r_xy, false)?;
    if let Some(total) = projected_r_squared(&sys, &chol)? {
        // Preserve the relative contributions and the identity sum(w) = R².
        if result.r_squared > 0.0 {
            let factor = (total / result.r_squared).sqrt();
            for w in &mut result.orthogonal_weights {
                *w *= factor;
            }
            for (w, share) in result
                .raw_weights
                .iter_mut()
                .zip(&result.normalized_weights)
            {
                *w = total * share;
            }
            result.r_squared = total;
        }
    }
    Ok(result)
}

/// Compute Johnson's (2000, not opened) relative weights from a predictor correlation matrix `r_xx` (`p × p`)
/// and predictor-outcome correlation vector `r_xy` (length `p`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `r_xy` is empty, `r_xx` is
///   not square `p × p`, any entry is non-finite or outside `[-1, 1]`, the diagonal of `r_xx` is
///   not `1.0`, `r_xx` is asymmetric, or `(r_xx, r_xy)` implies `R^2 > 1`, each by more than a
///   tolerance of at most `1e-9`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `p > MAX_PREDICTORS` (64).
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if `r_xx` is singular or
///   not positive definite.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if `r_xx`
///   is too ill-conditioned for the accuracy limit (`1e10`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate statistics,
///   eigenvalues, or weights overflow finite binary64 range.
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed) if symmetric Jacobi
///   eigendecomposition fails to converge.
pub fn johnson_relative_weights_from_correlations<R: AsRef<[f64]>>(
    r_xx: &[R],
    r_xy: &[f64],
) -> Result<RelativeWeights, Error> {
    let valid = validate_correlations(r_xx, r_xy, MAX_PREDICTORS)?;
    johnson_from_validated(valid.p, &valid.r_xx, &valid.r_xy, true)
}

// ---------------------------------------------------------------------------
// 3. All-subsets LMG / Shapley R^2 Decomposition (Lindeman, Merenda & Gold 1980; Grömping 2006)
// ---------------------------------------------------------------------------

/// Computes exact subset `R^2(S) = r_S^T R_{SS}^{-1} r_S = ||L_S^{-1} r_S||_2^2` via
/// zero-allocation Cholesky on the principal submatrix selected by bitmask `mask`.
fn subset_r_squared(
    p: usize,
    r_xx: &[f64],
    r_xy: &[f64],
    mask: usize,
    strict_r2_check: bool,
) -> Result<f64, Error> {
    let mut indices = [0usize; MAX_SHAPLEY_PREDICTORS];
    let mut k = 0usize;
    let mut m = mask;
    while m != 0 {
        let bit = m.trailing_zeros() as usize;
        indices[k] = bit;
        k += 1;
        m &= m - 1;
    }

    if k == 0 {
        return Ok(0.0);
    }
    if k == 1 {
        let ry = r_xy[indices[0]];
        return Ok((ry * ry).clamp(0.0, 1.0));
    }

    let mut l = [0.0_f64; MAX_SHAPLEY_PREDICTORS * MAX_SHAPLEY_PREDICTORS];
    for j in 0..k {
        let gj = indices[j];
        let mut pivot = r_xx[gj * p + gj];
        for c in 0..j {
            let ljc = l[j * k + c];
            pivot -= ljc * ljc;
        }
        if !pivot.is_finite() || pivot <= 0.0 {
            return Err(Error::not_identified(
                "predictor correlation submatrix is not positive definite",
            ));
        }
        let root = pivot.sqrt();
        l[j * k + j] = root;
        for i in (j + 1)..k {
            let gi = indices[i];
            let mut sum = r_xx[gi * p + gj];
            for c in 0..j {
                sum -= l[i * k + c] * l[j * k + c];
            }
            l[i * k + j] = sum / root;
        }
    }

    // Forward solve L y = r_S and accumulate ||y||_2^2.
    let mut y = [0.0_f64; MAX_SHAPLEY_PREDICTORS];
    let mut ss = NeumaierSum::default();
    for i in 0..k {
        let mut sum = r_xy[indices[i]];
        for c in 0..i {
            sum -= l[i * k + c] * y[c];
        }
        let yi = sum / l[i * k + i];
        if !yi.is_finite() {
            return Err(Error::out_of_range("subset R^2 solve is not finite"));
        }
        y[i] = yi;
        ss.add(yi * yi);
    }

    let r2 = ss.finish();
    if !r2.is_finite() {
        return Err(Error::out_of_range("subset R^2 exceeds finite range"));
    }
    if strict_r2_check && r2 > 1.0 + R2_UPPER_TOL {
        return Err(Error::invalid(
            "r_xy is inconsistent with r_xx: implied subset R^2 exceeds 1",
        ));
    }
    Ok(r2.clamp(0.0, 1.0))
}

/// Exact binomial coefficients `C(n, k)` for `0 <= k <= n <= MAX_SHAPLEY_PREDICTORS`.
fn binomial_row(n: usize) -> [f64; MAX_SHAPLEY_PREDICTORS + 1] {
    let mut row = [0.0_f64; MAX_SHAPLEY_PREDICTORS + 1];
    row[0] = 1.0;
    for i in 1..=n {
        for k in (1..=i).rev() {
            row[k] += row[k - 1];
        }
    }
    row
}

fn shapley_from_validated(
    p: usize,
    r_xx: &[f64],
    r_xy: &[f64],
    chol: &cholesky::Solver,
    strict_r2_check: bool,
    projected: Option<f64>,
) -> Result<ShapleyDecomposition, Error> {
    let n_subsets = 1usize << p;
    let full_mask = n_subsets - 1;
    let mut r2 = vec![0.0_f64; n_subsets];

    for (mask, slot) in r2.iter_mut().enumerate().take(full_mask).skip(1) {
        *slot = subset_r_squared(p, r_xx, r_xy, mask, strict_r2_check)?;
    }

    // Full subset R^2 using the validated Cholesky solver.
    let mut z = vec![0.0_f64; p];
    chol.solve_lower_into(r_xy, &mut z)?;
    let full_r2_raw = compensated_dot(&z, &z);
    if !full_r2_raw.is_finite() {
        return Err(Error::out_of_range("full-model R^2 exceeds finite range"));
    }
    if strict_r2_check && full_r2_raw > 1.0 + R2_UPPER_TOL {
        return Err(Error::invalid(
            "r_xy is inconsistent with r_xx: implied R^2 exceeds 1",
        ));
    }
    let full_r2 = projected.unwrap_or_else(|| full_r2_raw.clamp(0.0, 1.0));
    r2[full_mask] = full_r2;

    // Exact Shapley / LMG averaging grouped by subset cardinality s = |S| in 0..p:
    //   LMG_j = (1 / p) * sum_{s=0}^{p-1} (1 / C(p - 1, s))
    //             * sum_{S notni j, |S| = s} [R^2(S union {j}) - R^2(S)].
    let binom = binomial_row(p - 1);
    let p_f = p as f64;
    let mut raw_weights = Vec::with_capacity(p);
    let mut total = NeumaierSum::default();

    for j in 0..p {
        let bit = 1usize << j;
        let mut by_size = [NeumaierSum::default(); MAX_SHAPLEY_PREDICTORS];
        for (mask, &r2_s) in r2.iter().enumerate() {
            if (mask & bit) != 0 {
                continue;
            }
            let s = mask.count_ones() as usize;
            let delta = (r2[mask | bit] - r2_s).max(0.0);
            by_size[s].add(delta);
        }
        let mut outer = NeumaierSum::default();
        for s in 0..p {
            let weight = 1.0 / (p_f * binom[s]);
            outer.add(by_size[s].finish() * weight);
        }
        let lmg_j = outer.finish().max(0.0);
        raw_weights.push(lmg_j);
        total.add(lmg_j);
    }

    let sum_lmg = total.finish();
    if sum_lmg > full_r2 && sum_lmg > 0.0 {
        let scale = full_r2 / sum_lmg;
        for w in &mut raw_weights {
            *w *= scale;
        }
    }
    let mut normalized_weights = raw_weights.clone();
    shares_out(&mut normalized_weights);

    Ok(ShapleyDecomposition {
        raw_weights,
        normalized_weights,
        r_squared: full_r2,
    })
}

/// Compute the all-subsets LMG / Shapley `R^2` decomposition (Lindeman, Merenda, and Gold 1980;
/// Grömping 2006) directly from predictor matrix `x` and outcome `y`.
///
/// Evaluates all `2^p` subsets (`p <= MAX_SHAPLEY_PREDICTORS = 17`) and computes each
/// predictor's average sequential `R^2` contribution over all `p!` orderings.
///
/// When the estimated correlation condition number times `f64::EPSILON` exceeds
/// `1e-10`, this implementation uses Householder QR on the standardized observations
/// for the full model's R². Proper subsets still use the correlations. The entry point
/// that takes only correlations cannot make this correction.
///
/// An outcome that is unrelated to every predictor [but for rounding](crate::panel#effects-of-zero) has
/// zero weights and zero R².
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a nonconstant column
///   has subnormal span and cannot be centered reliably in the original units.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `x` or `y` is empty,
///   mismatched, ragged, non-finite, has `n <= p + 1`, or has any constant column or constant `y`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `p > MAX_SHAPLEY_PREDICTORS` (17).
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if `R_{XX}` is singular or
///   not positive definite, or a predictor varies only by rounding (see
///   [predictor precision](crate::panel#predictor-precision)).
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if `R_{XX}`
///   is too ill-conditioned for the accuracy limit (`1e10`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate statistics or
///   subset `R^2` solves overflow finite binary64 range.
pub fn shapley_r_squared<R: AsRef<[f64]>>(
    x: &[R],
    y: &[f64],
) -> Result<ShapleyDecomposition, Error> {
    let mut sys = prepare_data(x, y, MAX_SHAPLEY_PREDICTORS)?;
    refuse_constant_predictors(x, sys.n_predictors)?;
    let chol = check_spd_correlation(sys.n_predictors, &sys.r_xx)?;
    let projected = if is_unrelated(x, y, sys.n_predictors) {
        sys.r_xy.fill(0.0);
        None
    } else {
        projected_r_squared(&sys, &chol)?
    };
    shapley_from_validated(
        sys.n_predictors,
        &sys.r_xx,
        &sys.r_xy,
        &chol,
        false,
        projected,
    )
}

/// Compute the all-subsets LMG / Shapley `R^2` decomposition (Lindeman, Merenda, and Gold 1980;
/// Grömping 2006) from predictor correlation matrix `r_xx` (`p × p`) and predictor-outcome
/// correlation vector `r_xy` (length `p`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `r_xy` is empty, `r_xx` is
///   not square `p × p`, any entry is non-finite or outside `[-1, 1]`, the diagonal of `r_xx` is
///   not `1.0`, `r_xx` is asymmetric, or `(r_xx, r_xy)` implies `R^2 > 1`, each by more than a
///   tolerance of at most `1e-9`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `p > MAX_SHAPLEY_PREDICTORS` (17).
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if `r_xx` is singular or
///   not positive definite.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if `r_xx`
///   is too ill-conditioned for the accuracy limit (`1e10`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate statistics or
///   subset `R^2` solves overflow finite binary64 range.
pub fn shapley_r_squared_from_correlations<R: AsRef<[f64]>>(
    r_xx: &[R],
    r_xy: &[f64],
) -> Result<ShapleyDecomposition, Error> {
    let valid = validate_correlations(r_xx, r_xy, MAX_SHAPLEY_PREDICTORS)?;
    shapley_from_validated(valid.p, &valid.r_xx, &valid.r_xy, &valid.chol, true, None)
}

// ---------------------------------------------------------------------------
// 4. Importance-Performance Analysis (Martilla and James 1977, not opened)
// ---------------------------------------------------------------------------

/// Classify drivers into four Importance-Performance Analysis quadrants by this crate's rules
/// below (background reference: Martilla and James 1977, not opened).
///
/// For each driver `j`, compares `importances[j]` against `importance_threshold` (using
/// `thresholds.importance` or the computed arithmetic mean of `importances` when `None`) and
/// `performances[j]` against `performance_threshold` (using `thresholds.performance` or the
/// computed arithmetic mean of `performances` when `None`). A score that equals the exact mean
/// reaches it, also when the rounded mean lies a last digit above. The threshold is then that score.
/// Scores typed with one number of decimals have the mean they have on paper.
///
/// - `importance >= importance_threshold` and `performance < performance_threshold` ->
///   [`IpaQuadrant::ConcentrateHere`]
/// - `importance >= importance_threshold` and `performance >= performance_threshold` ->
///   [`IpaQuadrant::KeepUpGoodWork`]
/// - `importance < importance_threshold` and `performance < performance_threshold` ->
///   [`IpaQuadrant::LowPriority`]
/// - `importance < importance_threshold` and `performance >= performance_threshold` ->
///   [`IpaQuadrant::PossibleOverkill`]
///
/// Scores are compared [as stored](crate#numbers-as-stored) with the thresholds. Round calculated scores to a
/// number of decimals first.
///
/// A quadrant is a place on the map, not a finding. The scores come without errors, and another list of drivers can
/// move the mean cutoffs. Six drivers that were alike in truth, with independent errors of the same size in both
/// scores, landed in each quadrant equally often. Smaller errors did not change that.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `importances` is empty,
///   `importances.len() != performances.len()`, any importance or performance score is not
///   finite, or any supplied threshold is not finite.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a score column whose threshold
///   defaults to its mean has a nonzero span smaller than `f64::MIN_POSITIVE`. An explicit
///   threshold skips the mean and this check for that column.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if computing a mean threshold
///   overflows finite binary64 range.
pub fn importance_performance(
    importances: &[f64],
    performances: &[f64],
    thresholds: &IpaThresholds,
) -> Result<ImportancePerformanceAnalysis, Error> {
    if importances.is_empty() || importances.len() != performances.len() {
        return Err(Error::invalid(
            "importances and performances must be non-empty and have equal length",
        ));
    }
    if importances.iter().any(|v| !v.is_finite()) || performances.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid(
            "all importance and performance scores must be finite",
        ));
    }

    let importance_threshold = match thresholds.importance {
        Some(t) => {
            if !t.is_finite() {
                return Err(Error::invalid("importance threshold must be finite"));
            }
            t
        }
        None => mean_threshold(importances)?,
    };

    let performance_threshold = match thresholds.performance {
        Some(t) => {
            if !t.is_finite() {
                return Err(Error::invalid("performance threshold must be finite"));
            }
            t
        }
        None => mean_threshold(performances)?,
    };

    let mut drivers = Vec::with_capacity(importances.len());
    for (index, (&importance, &performance)) in
        importances.iter().zip(performances.iter()).enumerate()
    {
        let quadrant = match (
            importance >= importance_threshold,
            performance >= performance_threshold,
        ) {
            (true, false) => IpaQuadrant::ConcentrateHere,
            (true, true) => IpaQuadrant::KeepUpGoodWork,
            (false, false) => IpaQuadrant::LowPriority,
            (false, true) => IpaQuadrant::PossibleOverkill,
        };
        drivers.push(IpaDriver {
            index,
            importance,
            performance,
            quadrant,
        });
    }

    Ok(ImportancePerformanceAnalysis {
        importance_threshold,
        performance_threshold,
        drivers,
    })
}
