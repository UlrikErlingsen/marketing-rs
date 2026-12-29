//! Psychometrics, survey scale reliability, factorability diagnostics, and exploratory factor
//! analysis (EFA).
//!
//! This module provides pure-Rust psychometric diagnostics and factor analysis for
//! respondent-by-item survey rating matrices (`n` respondents by `p` items, `2 <= p <= MAX_ITEMS` for factor analysis, up to 128 for scale reliability):
//!
//! - [`scale_reliability`]: Raw and standardized Cronbach's alpha, corrected item-total
//!   correlations (`r_{j, total-j}`), alpha-if-item-deleted (`alpha_{-j}`), and McDonald's
//!   omega total (`omega_t`, both covariance-scale and standardized) from a 1-factor Principal
//!   Axis Factoring extraction.
//! - [`factor_adequacy`]: Overall and per-item Kaiser-Meyer-Olkin (KMO) measure of sampling
//!   adequacy from the partial correlation matrix, together with Bartlett's test of sphericity
//!   (`chi^2`, `df = p(p - 1) / 2`, and upper-tail chi-square p-value).
//! - [`exploratory_factor_analysis`]: Exploratory factor analysis on the sample correlation
//!   matrix supporting [`ExtractionMethod::PrincipalComponents`] and iterated
//!   [`ExtractionMethod::PrincipalAxisFactoring`] (initialized from squared multiple correlations
//!   with explicit Heywood case detection), optional Kaiser normal [`Rotation::Varimax`]
//!   orthogonal rotation, and Thomson regression factor score weights `W = R^{-1} L`.
//! - [`factor_scores`] (also exposed as [`EfaResult::factor_scores`]): Computes Thomson
//!   regression factor scores `F = Z R^{-1} L` for in-sample or out-of-sample respondents.
//!
//! # Sources and conventions
//!
//! - Cronbach's alpha and internal consistency:
//!   - L. J. Cronbach (1951), "Coefficient alpha and the internal structure of tests",
//!     *Psychometrika* 16(3), 297-334. <https://doi.org/10.1007/BF02310555>.
//! - McDonald's omega total:
//!   - R. P. McDonald (1999), *Test Theory: A Unified Treatment*, Lawrence Erlbaum Associates,
//!     Mahwah, NJ. Coefficient omega of a homogeneous test is Eq. (6.20b) in Chapter 6: the squared
//!     sum of the loadings, divided by itself plus the sum of the unique variances. The book fits the
//!     item covariances by unweighted least squares. This crate extracts one factor from the
//!     correlations and rescales it by the item standard deviations.
//! - Bartlett's test of sphericity:
//!   - M. S. Bartlett (1950, not opened), "Tests of significance in factor analysis", *British Journal of
//!     Psychology (Statistical Section)* 3(2), 77-85.
//!     <https://doi.org/10.1111/j.2044-8317.1950.tb00285.x>.
//!   - M. S. Bartlett (1954, not opened), "A note on the multiplying factors for various chi-square
//!     approximations", *Journal of the Royal Statistical Society, Series B* 16(2), 296-298.
//!     <https://doi.org/10.1111/j.2517-6161.1954.tb00174.x>.
//! - Kaiser-Meyer-Olkin (KMO) measure of sampling adequacy:
//!   - H. F. Kaiser (1970, not opened), "A second generation Little Jiffy", *Psychometrika* 35(4), 401-415.
//!     <https://doi.org/10.1007/BF02291817>.
//!   - H. F. Kaiser and J. Rice (1974, not opened), "Little Jiffy, Mark IV", *Educational and Psychological
//!     Measurement* 34(1), 111-117. <https://doi.org/10.1177/001316447403400115>.
//! - Normal Varimax orthogonal rotation:
//!   - H. F. Kaiser (1958), "The varimax criterion for analytic rotation in factor analysis",
//!     *Psychometrika* 23(3), 187-200. <https://doi.org/10.1007/BF02289233>.
//! - Principal axis factoring and regression factor scores:
//!   - G. H. Thomson (1951, not opened), *The Factorial Analysis of Human Ability*, 5th ed., University of
//!     London Press, London.
//!   - H. H. Harman (1967), *Modern Factor Analysis*, 2nd ed., revised, University of Chicago Press,
//!     Chicago. Principal factors from the correlation matrix with communalities on its diagonal:
//!     Section 8.3, pp. 139-143. Regression estimates of uncorrelated factors, `A' R^{-1} Z`:
//!     Eq. (16.21), p. 352.
//!
//! # Conventions
//!
//! - All item variances, covariances, standard deviations, and correlations use sample
//!   denominator `n - 1` (`ddof = 1`).
//! - Symmetric eigendecomposition uses cyclic Jacobi rotations with Rutishauser updates,
//!   sorted in descending algebraic eigenvalue order. Each eigenvector and factor loading column
//!   has one sign: entries within one millionth of the largest count as equally large, and the first
//!   of them is positive. A mirrored column says the same.
//! - Under [`Rotation::Varimax`], Kaiser (1958) row normalization divides each non-zero loading
//!   row by `sqrt(h_j^2)` before planar Givens rotations, de-normalizes back via `L = L_unrot T`,
//!   sorts columns in descending order of variance explained (`sum_j L[j][k]^2`), and multiplies
//!   each column of `L` and the matching column of `T` by
//!   the sign that the same rule gives the `L` column, so that
//!   `L = L_unrot T` still holds up to rounding. A column of `T` can therefore have a negative
//!   largest entry. Factors within one millionth of the largest variance among them count as equal. Their order is
//!   that of the item that decides the sign. When that is the same item too, they stay as the rotation left them,
//!   and rounding can choose.
//! - Where eigenvalues are equal, the data do not fix the axes, and another order of the rows can give others.
//! - Principal Axis Factoring runs from three starts: the squared multiple correlations and two starts beside them, up to
//!   `5e-8` away. When these do not end at the same communalities, rounding would choose between two answers, and
//!   [`exploratory_factor_analysis`] refuses. This happens with few answers on a short scale, where correlations tie.
//! - In [`scale_reliability`], McDonald's omega total extracts 1-factor loadings `lambda` from
//!   the sample correlation matrix `R` via iterated Principal Axis Factoring (initializing
//!   communalities to squared multiple correlations when `R` can be inverted accurately, or to the maximum
//!   absolute off-diagonal correlation per item otherwise). Standardized omega is `(sum_j lambda_j)^2 / ((sum_j
//!   lambda_j)^2 + sum_j (1 - lambda_j^2))`, and covariance-scale omega rescales loadings by item standard
//!   deviations `s_j lambda_j` with unique variances `s_j^2 (1 - lambda_j^2)`. If the 1-factor extraction
//!   encounters a Heywood case (`h_j^2` of one, within `1e-6`), a negative leading eigenvalue, or fails to
//!   converge, both omega fields are `None` while the Cronbach diagnostics are still returned. They are also
//!   `None` when rounding would choose between two answers: one of two starts beside this one, up to `5e-8`
//!   away, ends at another omega or at none. With fewer than three items that have a loading, many pairs of
//!   loadings fit equally well. The search starts the two items equal and they stay equal in size, so the omega
//!   of a two-item scale is the one for loadings of equal size.
//! - In [`factor_adequacy`], if an item has zero correlation with every other item so that both
//!   `sum_{j != i} r_{ij}^2` and `sum_{j != i} q_{ij}^2` are zero, its per-item MSA is reported
//!   as `0.0` (and overall KMO is `0.0` when `R = I`).
//! - A sample correlation that is within `1e-12` of zero, or that the rounding of the ratings as they were typed
//!   explains, counts as zero.
//! - All positive-definite correlation matrix inversions and log-determinants use the crate's
//!   checked Cholesky solver (maximum order [`MAX_ITEMS`] = 64, maximum scaled condition number
//!   `1e10`).
//!
//! ```
//! use marketing::measure::{
//!     EfaConfig, ExtractionMethod, Rotation, exploratory_factor_analysis, factor_adequacy,
//!     factor_scores, scale_reliability,
//! };
//!
//! // Synthetic 2-factor survey ratings (16 respondents x 6 items).
//! let data = [
//!     [3.30, 4.40, 4.13, 3.21, 2.48, 3.52],
//!     [6.19, 4.33, 6.02, 2.17, 1.81, 1.35],
//!     [3.81, 3.96, 3.72, 2.60, 2.62, 3.86],
//!     [3.25, 3.42, 3.66, 4.82, 5.43, 4.20],
//!     [1.88, 1.51, 2.39, 2.88, 2.27, 2.79],
//!     [3.40, 5.80, 3.09, 5.70, 5.07, 4.66],
//!     [3.84, 3.80, 3.54, 4.05, 3.93, 3.88],
//!     [2.19, 2.03, 2.82, 3.41, 2.53, 2.44],
//!     [5.13, 4.18, 4.32, 2.75, 3.12, 3.90],
//!     [4.03, 2.74, 2.90, 3.82, 3.85, 4.47],
//!     [0.35, 2.68, 1.21, 3.21, 1.78, 2.53],
//!     [3.99, 3.45, 4.19, 3.89, 2.00, 1.78],
//!     [2.17, 1.99, 2.83, 2.43, 1.74, 3.05],
//!     [4.01, 3.17, 2.19, 2.71, 3.82, 3.44],
//!     [3.26, 4.26, 3.72, 4.31, 4.49, 4.63],
//!     [5.59, 3.98, 4.51, 2.99, 1.90, 2.78],
//! ];
//!
//! let rel = scale_reliability(&data)?;
//! assert!(rel.cronbach_alpha.is_finite());
//! assert_eq!(rel.corrected_item_total_correlations.len(), 6);
//!
//! let adeq = factor_adequacy(&data)?;
//! assert!(adeq.kmo > 0.5 && adeq.kmo <= 1.0);
//! assert_eq!(adeq.bartlett_df, 15);
//!
//! let cfg = EfaConfig::new(2, ExtractionMethod::PrincipalAxisFactoring, Rotation::Varimax);
//! let efa = exploratory_factor_analysis(&data, &cfg)?;
//! assert_eq!(efa.loadings.len(), 6);
//! assert_eq!(efa.loadings[0].len(), 2);
//!
//! let scores = factor_scores(&efa, &data)?;
//! assert_eq!(scores.len(), 16);
//! assert_eq!(scores[0].len(), 2);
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

use crate::bgbb::dd::{self, Dd};
use crate::close_fit;
use crate::exact_sum::{ExactSum, exact_mean, mean_rest, power_of_two_below, storage_rounding};
use crate::products::{self, Products, RowSum, row_sum};
use crate::{Error, cholesky};

/// Maximum number of survey items for factor analysis, matching the crate's Cholesky solver
/// order limit (`64`).
pub const MAX_ITEMS: usize = cholesky::MAX_ORDER;
const MAX_RELIABILITY_ITEMS: usize = 128;

/// Maximum iteration cap accepted by [`EfaConfig::max_iter`] before refusing with
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit).
pub const MAX_EFA_ITERATIONS: usize = 10_000;

/// Default convergence tolerance for iterated Principal Axis Factoring and Varimax rotation.
pub const DEFAULT_TOLERANCE: f64 = 1e-12;

/// Default maximum iterations for iterated Principal Axis Factoring and Varimax sweeps.
pub const DEFAULT_MAX_ITER: usize = 5000;

/// Scale reliability and item analysis diagnostics returned by [`scale_reliability`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScaleReliability {
    /// Raw Cronbach's alpha (Cronbach 1951):
    /// `(p / (p - 1)) * (1 - sum_j s_j^2 / s_total^2)`.
    pub cronbach_alpha: f64,
    /// Standardized Cronbach's alpha computed from the mean inter-item correlation `r_bar`:
    /// `(p * r_bar) / (1 + (p - 1) * r_bar)`.
    pub standardized_alpha: f64,
    /// McDonald's omega total (`omega_t`, McDonald 1999, Eq. (6.20b)) on the item covariance scale, from a
    /// 1-factor Principal Axis Factoring extraction rescaled by item standard deviations, or
    /// `None` if the 1-factor extraction encounters a Heywood case, a negative leading
    /// eigenvalue, or fails to converge, or if rounding would choose between two
    /// answers. The omega of a two-item scale is the one for loadings of equal size.
    pub omega_total: Option<f64>,
    /// Standardized McDonald's omega total computed directly from the 1-factor Principal Axis
    /// Factoring loadings on the correlation matrix, or `None` under the same conditions as
    /// [`Self::omega_total`].
    pub omega_total_standardized: Option<f64>,
    /// Corrected item-total Pearson correlation `r_{j, total-j}` for each item `j = 0..p`.
    pub corrected_item_total_correlations: Vec<f64>,
    /// Raw Cronbach's alpha with item `j` deleted (`alpha_{-j}`), or `None` when `p == 2`
    /// (fewer than two items remain).
    pub alpha_if_item_deleted: Vec<Option<f64>>,
    /// Sample variance (`ddof = 1`) of each item `j = 0..p`.
    pub item_variances: Vec<f64>,
    /// Sample variance (`ddof = 1`) of the unweighted composite sum score.
    pub total_variance: f64,
    /// Mean off-diagonal inter-item Pearson correlation (`r_bar`).
    pub mean_inter_item_correlation: f64,
    /// Number of respondents (`n`).
    pub n_obs: usize,
    /// Number of items (`p`).
    pub n_items: usize,
}

/// Factorability and sampling adequacy diagnostics returned by [`factor_adequacy`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FactorAdequacy {
    /// Overall Kaiser-Meyer-Olkin (KMO) measure of sampling adequacy in `[0.0, 1.0]`
    /// (Kaiser 1970, not opened; Kaiser & Rice 1974, not opened).
    pub kmo: f64,
    /// Per-item Measure of Sampling Adequacy (`MSA_j` in `[0.0, 1.0]`) for each item `j = 0..p`.
    pub item_msa: Vec<f64>,
    /// Bartlett's test of sphericity chi-square statistic, computed in this crate as
    /// `-(n - 1 - (2p + 5) / 6) * ln det(R)` (background references: Bartlett 1950, 1954, not
    /// opened).
    pub bartlett_chi_square: f64,
    /// Degrees of freedom `p * (p - 1) / 2` for Bartlett's test.
    pub bartlett_df: usize,
    /// Upper-tail chi-square p-value `P(chi2_df >= bartlett_chi_square)` for Bartlett's test.
    pub bartlett_p_value: f64,
    /// Natural log-determinant `ln det(R)` of the sample correlation matrix.
    pub log_det_correlation: f64,
    /// Number of respondents (`n`).
    pub n_obs: usize,
    /// Number of items (`p`).
    pub n_items: usize,
}

/// Factor extraction method for [`exploratory_factor_analysis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ExtractionMethod {
    /// Principal Components extraction: initial loadings `V_m Lambda_m^{1/2}` from the
    /// sample correlation matrix `R`.
    PrincipalComponents,
    /// Iterated Principal Axis Factoring (PAF): initializes communalities from squared multiple
    /// correlations `h_j^2 = 1 - 1 / (R^{-1})_{jj}` and iteratively extracts `m` factors from
    /// the reduced correlation matrix `R - diag(1 - h^2)` until convergence.
    PrincipalAxisFactoring,
}

/// Factor rotation method for [`exploratory_factor_analysis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Rotation {
    /// No rotation (retain unrotated factor loadings).
    None,
    /// Kaiser (1958) normal Varimax orthogonal rotation.
    Varimax,
}

/// Configuration for [`exploratory_factor_analysis`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EfaConfig {
    /// Number of factors to extract (`1 <= n_factors <= p` for Principal Components;
    /// `1 <= n_factors < p` for Principal Axis Factoring).
    pub n_factors: usize,
    /// Factor extraction method.
    pub extraction: ExtractionMethod,
    /// Factor rotation method.
    pub rotation: Rotation,
    /// Convergence tolerance for iterated PAF and Varimax sweeps (`> 0.0`).
    pub tolerance: f64,
    /// Maximum iterations for iterated PAF and Varimax sweeps (`1..=MAX_EFA_ITERATIONS`).
    pub max_iter: usize,
}

impl EfaConfig {
    /// Constructs an EFA configuration with default tolerance (`1e-12`) and max iterations (`5000`).
    pub const fn new(n_factors: usize, extraction: ExtractionMethod, rotation: Rotation) -> Self {
        Self {
            n_factors,
            extraction,
            rotation,
            tolerance: DEFAULT_TOLERANCE,
            max_iter: DEFAULT_MAX_ITER,
        }
    }
}

impl Default for EfaConfig {
    /// Default EFA configuration: 1 factor, Principal Axis Factoring, Varimax rotation,
    /// tolerance `1e-12`, max iterations `5000`.
    fn default() -> Self {
        Self::new(
            1,
            ExtractionMethod::PrincipalAxisFactoring,
            Rotation::Varimax,
        )
    }
}

/// Fitted exploratory factor analysis result returned by [`exploratory_factor_analysis`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EfaResult {
    /// Factor loading matrix (`p x m`), where `loadings[j][k]` is item `j`'s loading on factor `k`.
    pub loadings: Vec<Vec<f64>>,
    /// Item communalities `h_j^2 = sum_k loadings[j][k]^2` (`p`).
    pub communalities: Vec<f64>,
    /// Item uniquenesses `psi_j = 1.0 - h_j^2` (`p`).
    pub uniquenesses: Vec<f64>,
    /// All `p` eigenvalues of the sample correlation matrix `R` in descending order.
    pub eigenvalues: Vec<f64>,
    /// Variance explained (sum of squared loadings) by each retained factor (`m`).
    pub variance_explained: Vec<f64>,
    /// Proportion of total standardized variance (`variance_explained[k] / p`) per factor (`m`).
    pub proportion_variance: Vec<f64>,
    /// Cumulative proportion of total standardized variance across retained factors (`m`).
    pub cumulative_variance: Vec<f64>,
    /// Orthogonal rotation matrix `T` (`m x m`; identity under [`Rotation::None`]) mapping the
    /// unrotated loadings to [`Self::loadings`] (`L = L_unrot * T`).
    pub rotation_matrix: Vec<Vec<f64>>,
    /// Thomson regression factor score weight matrix `W = R^{-1} L` (`p x m`).
    pub factor_score_weights: Vec<Vec<f64>>,
    /// Sample item means used to standardize respondent ratings when computing factor scores.
    pub item_means: Vec<f64>,
    /// Sample item standard deviations (`ddof = 1`) used to standardize respondent ratings when
    /// computing factor scores.
    pub item_std_devs: Vec<f64>,
    /// Number of PAF iterations executed (`0` for [`ExtractionMethod::PrincipalComponents`]).
    pub paf_iterations: usize,
    /// Number of Varimax sweeps executed (`0` for [`Rotation::None`] or `n_factors == 1`).
    pub rotation_iterations: usize,
    /// Extraction method used.
    pub extraction: ExtractionMethod,
    /// Rotation method used.
    pub rotation: Rotation,
    /// Number of respondents in the estimation sample (`n`).
    pub n_obs: usize,
    /// Number of items (`p`).
    pub n_items: usize,
    /// Number of extracted factors (`m`).
    pub n_factors: usize,
}

impl EfaResult {
    /// Compute Thomson regression factor scores `F = Z R^{-1} L` for respondent item ratings
    /// `data`, standardized with this model's fitted item means and standard deviations.
    ///
    /// Delegates to [`factor_scores`].
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`factor_scores`].
    pub fn factor_scores<R: AsRef<[f64]>>(&self, data: &[R]) -> Result<Vec<Vec<f64>>, Error> {
        factor_scores(self, data)
    }
}

/// Compute scale reliability diagnostics for a respondent-by-item rating matrix `data` (`n x p`):
/// raw and standardized Cronbach's alpha (Cronbach 1951), corrected item-total correlations,
/// alpha-if-item-deleted, and McDonald's omega total (McDonald 1999, Eq. (6.20b)).
///
/// The raw and standardized scores keep rounding remainders in their sums of squares.
/// The same rule applies after dropping an item. This matters when alpha is near zero.
///
/// Requires `n >= 2` respondents, `2 <= p <= 128` items, finite entries, and positive
/// sample variance for every item, for the composite total score, and for every item-deleted
/// rest score. Above 64 items the two optional omega estimates are unavailable.
///
/// Whether a total, a rest score or the standardized total varies is decided with exact sums of the ratings as they are
/// stored. Decimals are stored rounded, so that the exact sums of `1.1 + 8.9` and `1.4 + 8.6` differ by
/// about `1e-15`, and a rating that was calculated first carries more rounding. Scores count as constant when
/// they differ by no more than `1e-12` of the ratings in them.
/// Whole numbers, and fractions such as 0.375, are stored as they are, and any difference between
/// their sums counts.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `n < 2`, `p < 2`, rows have
///   unequal lengths, any entry is not finite, or any item has zero variance. An item
///   that [only rounding](crate::panel#predictor-precision) moves has none.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `p > 128`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if the raw or standardized
///   composite total score has zero variance, or if any item-deleted rest score has zero
///   variance, as with ratings that share out a fixed total.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if any returned item variance or
///   the composite total variance is positive yet underflows below `f64::MIN_POSITIVE`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate sums, variances, or
///   reliability statistics overflow finite binary64 range.
pub fn scale_reliability<R: AsRef<[f64]>>(data: &[R]) -> Result<ScaleReliability, Error> {
    let (n, p) = validate_item_matrix(
        data,
        MAX_RELIABILITY_ITEMS,
        2,
        "scale reliability requires at least 2 respondents",
    )?;
    let stats = compute_sample_stats(data, n, p)?;
    let denom = (n - 1) as f64;
    let sqrt_denom = denom.sqrt();
    let p_f = p as f64;

    let max_sd = stats.std_devs.iter().copied().fold(0.0_f64, f64::max);

    // Raw item variances (checked finite and normal) and max_sd-normalized item variances for
    // scale-free dimensionless reliability ratios.
    let mut item_variances = Vec::with_capacity(p);
    let mut sum_scaled_item_vars = RowSum::default();
    for &sd in &stats.std_devs {
        let var = sd * sd;
        if !var.is_finite() {
            return Err(Error::out_of_range("item variance exceeds finite range"));
        }
        if var < f64::MIN_POSITIVE {
            return Err(Error::below_normal_unvalued(
                "item variance underflowed below normal binary64 range",
            ));
        }
        item_variances.push(var);
        let s = sd / max_sd;
        sum_scaled_item_vars.add(s * s);
    }

    let sum_scaled_item_vars = sum_scaled_item_vars.total();
    // Centered composite total score per respondent: t_i = sum_j c_{ij}.
    let mut centered_total = vec![0.0_f64; n];
    for (i, t_slot) in centered_total.iter_mut().enumerate() {
        let s = row_sum(stats.centered[i].iter().copied());
        if !s.is_finite() {
            return Err(Error::out_of_range(
                "composite total score exceeds finite range",
            ));
        }
        *t_slot = s;
    }

    let mut total_sd = vec_norm(&centered_total) / sqrt_denom;
    if !total_sd.is_finite() {
        return Err(Error::out_of_range(
            "composite total standard deviation exceeds finite range",
        ));
    }
    let sum_sd = row_sum(stats.std_devs.iter().copied());
    if total_sd <= LOSES_DIGITS * sum_sd {
        centered_total = exact_scores(data, None)?;
        total_sd = vec_norm(&centered_total) / sqrt_denom;
    }
    if is_constant(data, None) {
        return Err(Error::not_identified(
            "composite total score has zero variance up to rounding; Cronbach's alpha is undefined",
        ));
    }
    let total_variance = total_sd * total_sd;
    if !total_variance.is_finite() {
        return Err(Error::out_of_range(
            "composite total variance exceeds finite range",
        ));
    }
    if total_variance < f64::MIN_POSITIVE {
        return Err(Error::below_normal_unvalued(
            "composite total variance underflowed below normal binary64 range",
        ));
    }

    let total_sd_scaled = total_sd / max_sd;
    let total_var_scaled = total_sd_scaled * total_sd_scaled;
    // The sum of p items varies at most p times as much as the items together, which makes alpha at most 1.
    let cronbach_alpha =
        ((p_f / (p_f - 1.0)) * (1.0 - sum_scaled_item_vars / total_var_scaled)).min(1.0);
    if !cronbach_alpha.is_finite() {
        return Err(Error::out_of_range("Cronbach's alpha exceeds finite range"));
    }

    // Standardized composite total standard deviation to guard against near-exact cancellation
    // (for example, X_1 = -2 X_0 where r_{01} rounds slightly above -1.0).
    let mut z_total = vec![0.0_f64; n];
    for (i, zt_slot) in z_total.iter_mut().enumerate() {
        *zt_slot = row_sum(stats.z[i].iter().copied());
    }
    let std_total_sd = vec_norm(&z_total) / sqrt_denom;

    // Mean off-diagonal correlation r_bar and standardized Cronbach's alpha.
    let mut off_sum = RowSum::default();
    for a in 0..p {
        for b in (a + 1)..p {
            off_sum.add(stats.corr[a * p + b]);
        }
    }
    let off_sum = off_sum.total();
    let n_pairs = (p * (p - 1) / 2) as f64;
    let mean_inter_item_correlation = off_sum / n_pairs;
    let mut std_denom = 1.0 + (p_f - 1.0) * mean_inter_item_correlation;
    if std_denom <= NEARLY_CONSTANT || std_total_sd <= NEARLY_CONSTANT {
        std_denom = exact_standardized_variance(data, &stats.std_devs)? / p_f;
    }
    if !std_denom.is_finite() || std_denom <= 0.0 {
        return Err(Error::not_identified(
            "standardized composite score has zero variance; standardized alpha is undefined",
        ));
    }
    let standardized_alpha = ((p_f * mean_inter_item_correlation) / std_denom).min(1.0);
    if !standardized_alpha.is_finite() {
        return Err(Error::out_of_range(
            "standardized Cronbach's alpha exceeds finite range",
        ));
    }

    // Corrected item-total correlations and alpha-if-item-deleted.
    let mut corrected_item_total_correlations = Vec::with_capacity(p);
    let mut alpha_if_item_deleted = Vec::with_capacity(p);
    let mut rest_buf = vec![0.0_f64; n];

    for j in 0..p {
        let mut max_sd_without_j = 0.0_f64;
        for (k, &sd_k) in stats.std_devs.iter().enumerate() {
            if k != j && sd_k > max_sd_without_j {
                max_sd_without_j = sd_k;
            }
        }
        for (i, rest_slot) in rest_buf.iter_mut().enumerate() {
            let u = centered_total[i] - stats.centered[i][j];
            if !u.is_finite() {
                return Err(Error::out_of_range(
                    "item-deleted rest score exceeds finite range",
                ));
            }
            *rest_slot = u;
        }
        let mut rest_sd = vec_norm(&rest_buf) / sqrt_denom;
        if !rest_sd.is_finite() {
            return Err(Error::out_of_range(
                "item-deleted rest standard deviation exceeds finite range",
            ));
        }
        let pm1 = (p - 1) as f64;
        if rest_sd <= LOSES_DIGITS * sum_sd {
            rest_buf = exact_scores(data, Some(j))?;
            rest_sd = vec_norm(&rest_buf) / sqrt_denom;
        }
        if is_constant(data, Some(j)) {
            return Err(Error::not_identified(
                "item-deleted rest score has zero variance up to rounding; corrected item-total correlation is undefined",
            ));
        }

        // Compute correlation in scaled coordinates to prevent intermediate overflow.
        let item_sd = stats.std_devs[j];
        let mut r_sum = RowSum::default();
        for (i, &u) in rest_buf.iter().enumerate() {
            r_sum.add((stats.centered[i][j] / item_sd) * (u / rest_sd));
        }
        let r_sum = r_sum.total();
        let r_it = (r_sum / denom).clamp(-1.0, 1.0);
        if !r_it.is_finite() {
            return Err(Error::out_of_range(
                "corrected item-total correlation exceeds finite range",
            ));
        }
        corrected_item_total_correlations.push(r_it);

        if p == 2 {
            alpha_if_item_deleted.push(None);
        } else {
            let mut sum_scaled_without_j = RowSum::default();
            for (k, &sd_k) in stats.std_devs.iter().enumerate() {
                if k != j {
                    let s = sd_k / max_sd_without_j;
                    sum_scaled_without_j.add(s * s);
                }
            }
            let sum_scaled_without_j = sum_scaled_without_j.total();
            let rest_sd_scaled = rest_sd / max_sd_without_j;
            let rest_var_scaled = rest_sd_scaled * rest_sd_scaled;
            let a_del =
                ((pm1 / (pm1 - 1.0)) * (1.0 - sum_scaled_without_j / rest_var_scaled)).min(1.0);
            if !a_del.is_finite() {
                return Err(Error::out_of_range(
                    "alpha-if-item-deleted exceeds finite range",
                ));
            }
            alpha_if_item_deleted.push(Some(a_del));
        }
    }

    // The optional one-factor extraction is cubic per iteration. Keep
    // its original order limit while allowing wider reliability tables.
    let (omega_total, omega_total_standardized) = if p <= MAX_ITEMS {
        compute_omega_total(&stats, max_sd, p)
    } else {
        (None, None)
    };

    Ok(ScaleReliability {
        cronbach_alpha,
        standardized_alpha,
        omega_total,
        omega_total_standardized,
        corrected_item_total_correlations,
        alpha_if_item_deleted,
        item_variances,
        total_variance,
        mean_inter_item_correlation,
        n_obs: n,
        n_items: p,
    })
}

/// Compute Kaiser-Meyer-Olkin (KMO) sampling adequacy (Kaiser 1970, not opened; Kaiser & Rice 1974, not opened) and
/// Bartlett's test of sphericity (Bartlett 1950, 1954, not opened) for a respondent-by-item rating matrix
/// `data` (`n x p`).
///
/// Requires `2 <= p <= MAX_ITEMS`, `n > p` respondents, finite entries, positive variance for
/// every item, and a positive-definite, well-conditioned sample correlation matrix `R`.
///
/// Bartlett's p-value relies on many respondents and on answers that are not far apart. For five
/// unrelated items it was below 0.05 in 13 of 100 simulated samples of 6 respondents who answered from
/// 1 to 5, and in 6 of 100 samples of 10 respondents. For unrelated amounts, where a few are very large, it was still
/// 13 of 100 with 100 respondents, and also for five items that 5% say yes to: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample).
///
/// Every respondent has one row: see [Rows that belong together](crate#rows-that-belong-together).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `p < 2`, `n <= p`, rows have
///   unequal lengths, any entry is not finite, or any item has zero variance. An item
///   that [only rounding](crate::panel#predictor-precision) moves has none.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `p > MAX_ITEMS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if the sample correlation
///   matrix `R` is singular or not positive definite.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if an item's sample standard
///   deviation falls in the subnormal range (`0 < sd < f64::MIN_POSITIVE`).
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if `R` is too
///   ill-conditioned for accurate inversion (scaled condition number above `1e10`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate statistics overflow
///   finite binary64 range.
/// - [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if the chi-square tail
///   evaluation fails to converge.
pub fn factor_adequacy<R: AsRef<[f64]>>(data: &[R]) -> Result<FactorAdequacy, Error> {
    let (n, p) = validate_item_matrix(
        data,
        MAX_ITEMS,
        3,
        "factor adequacy requires at least 3 respondents",
    )?;
    if n <= p {
        return Err(Error::invalid(
            "factor adequacy requires strictly more respondents than items (n > p)",
        ));
    }

    let stats = compute_sample_stats(data, n, p)?;
    let solver = factor_correlation(p, &stats.corr_double)?;
    let r_inv = solver.inverse();

    // Exact log-determinant ln det(R) = 2 * sum_j ln(L_jj) <= 0 for a correlation matrix.
    let raw_log_det = 2.0 * solver.half_log_det();
    if !raw_log_det.is_finite() {
        return Err(Error::out_of_range(
            "log-determinant of correlation matrix exceeds finite range",
        ));
    }
    let log_det_correlation = raw_log_det.min(0.0);

    // Per-item MSA and overall KMO from R and partial correlations
    // q_{ij} = -R^{-1}_{ij} / sqrt(R^{-1}_{ii} * R^{-1}_{jj}).
    let mut item_msa = Vec::with_capacity(p);
    let mut total_r2 = 0.0_f64;
    let mut total_q2 = 0.0_f64;

    for i in 0..p {
        let diag_i = r_inv[i * p + i];
        let mut r2_i = 0.0_f64;
        let mut q2_i = 0.0_f64;
        for j in 0..p {
            if i == j {
                continue;
            }
            let rij = stats.corr[i * p + j];
            let r2 = rij * rij;
            let diag_j = r_inv[j * p + j];
            let denom_ij = diag_i * diag_j;
            let inv_ij = r_inv[i * p + j];
            let q2 = if denom_ij > 0.0 && denom_ij.is_finite() {
                (inv_ij * inv_ij) / denom_ij
            } else {
                let s = inv_ij / (diag_i.sqrt() * diag_j.sqrt());
                s * s
            };
            r2_i += r2;
            q2_i += q2;
        }
        if !r2_i.is_finite() || !q2_i.is_finite() {
            return Err(Error::out_of_range(
                "KMO squared correlation sum exceeds finite range",
            ));
        }
        let denom_i = r2_i + q2_i;
        let msa_i = if denom_i > 0.0 {
            (r2_i / denom_i).clamp(0.0, 1.0)
        } else {
            0.0
        };
        item_msa.push(msa_i);
        total_r2 += r2_i;
        total_q2 += q2_i;
    }

    let total_denom = total_r2 + total_q2;
    let kmo = if total_denom > 0.0 {
        (total_r2 / total_denom).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Bartlett's test of sphericity: chi^2 = -(n - 1 - (2p + 5)/6) * ln det(R), df = p(p-1)/2.
    let bartlett_df = p * (p - 1) / 2;
    let bartlett_scale = (n - 1) as f64 - ((2 * p + 5) as f64) / 6.0;
    let bartlett_chi_square = (-bartlett_scale * log_det_correlation).max(0.0);
    if !bartlett_chi_square.is_finite() {
        return Err(Error::out_of_range(
            "Bartlett chi-square statistic exceeds finite range",
        ));
    }
    let bartlett_p_value = chi_square_survival(bartlett_chi_square, bartlett_df)?;

    Ok(FactorAdequacy {
        kmo,
        item_msa,
        bartlett_chi_square,
        bartlett_df,
        bartlett_p_value,
        log_det_correlation,
        n_obs: n,
        n_items: p,
    })
}

/// Perform exploratory factor analysis on a respondent-by-item rating matrix `data` (`n x p`),
/// supporting Principal Components or iterated Principal Axis Factoring extraction and optional
/// Kaiser (1958) normal Varimax orthogonal rotation. The rotation starts from the unrotated factors
/// only: with three or more, another start can reach a slightly higher criterion.
///
/// Requires `2 <= p <= MAX_ITEMS`, `n > p` respondents, finite entries, positive variance for
/// every item, and a positive-definite, well-conditioned sample correlation matrix `R`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `p < 2`, `n <= p`, rows have
///   unequal lengths, any entry is not finite, any item has zero variance (also when
///   [only rounding](crate::panel#predictor-precision) moves it), `config.n_factors` is
///   `0`, exceeds `p` (or `>= p` under [`ExtractionMethod::PrincipalAxisFactoring`]),
///   `config.tolerance` is not finite or `<= 0.0`, or `config.max_iter == 0`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `p > MAX_ITEMS` or
///   `config.max_iter > MAX_EFA_ITERATIONS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if `R` is singular or not
///   positive definite, if PAF encounters a Heywood case (`h_j^2` of one, within `1e-6`), if
///   PAF ends at other communalities from a start close beside this one, or if the reduced correlation matrix has fewer
///   than `config.n_factors` positive eigenvalues where it ends (`1e-9` of the largest counts as zero).
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if an item's sample standard
///   deviation falls in the subnormal range (`0 < sd < f64::MIN_POSITIVE`).
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if `R` is too
///   ill-conditioned for accurate inversion (scaled condition number above `1e10`).
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed) if symmetric Jacobi
///   eigendecomposition, iterated PAF, or Varimax rotation fails to converge.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate statistics,
///   loadings, or factor score weights overflow finite binary64 range.
pub fn exploratory_factor_analysis<R: AsRef<[f64]>>(
    data: &[R],
    config: &EfaConfig,
) -> Result<EfaResult, Error> {
    if !config.tolerance.is_finite() || config.tolerance <= 0.0 {
        return Err(Error::invalid(
            "EFA convergence tolerance must be finite and positive",
        ));
    }
    if config.max_iter == 0 {
        return Err(Error::invalid("EFA max_iter must be at least 1"));
    }
    if config.max_iter > MAX_EFA_ITERATIONS {
        return Err(Error::work_limit("EFA max_iter exceeds MAX_EFA_ITERATIONS"));
    }

    let (n, p) = validate_item_matrix(
        data,
        MAX_ITEMS,
        3,
        "exploratory factor analysis requires at least 3 respondents",
    )?;
    if n <= p {
        return Err(Error::invalid(
            "exploratory factor analysis requires strictly more respondents than items (n > p)",
        ));
    }
    let m = config.n_factors;
    if m == 0 || m > p {
        return Err(Error::invalid(
            "n_factors must satisfy 1 <= n_factors <= n_items",
        ));
    }
    if config.extraction == ExtractionMethod::PrincipalAxisFactoring && m >= p {
        return Err(Error::invalid(
            "principal axis factoring requires n_factors < n_items",
        ));
    }

    let stats = compute_sample_stats(data, n, p)?;
    let solver = factor_correlation(p, &stats.corr_double)?;
    let (eigenvalues, corr_evecs) = jacobi_symmetric_eigen(&stats.corr, p)?;

    let (unrotated, paf_iterations) = match config.extraction {
        ExtractionMethod::PrincipalComponents => {
            let mut loadings = vec![vec![0.0_f64; m]; p];
            for k in 0..m {
                if eigenvalues[k] <= 0.0 {
                    return Err(Error::not_identified(
                        "correlation matrix has non-positive eigenvalue",
                    ));
                }
                let scale = eigenvalues[k].sqrt();
                for (loading_row, &ev) in loadings.iter_mut().zip(&corr_evecs[k]) {
                    let val = ev * scale;
                    if !val.is_finite() {
                        return Err(Error::out_of_range("factor loading exceeds finite range"));
                    }
                    loading_row[k] = val;
                }
            }
            (loadings, 0usize)
        }
        ExtractionMethod::PrincipalAxisFactoring => {
            let r_inv = solver.inverse();
            let start: Vec<f64> = (0..p)
                .map(|j| (1.0 - 1.0 / r_inv[j * p + j]).clamp(0.0, 1.0))
                .collect();
            let found = principal_axes(&stats.corr, start.clone(), p, config)?;
            // Two stops within the tolerance can lie one step apart.
            let near = 1e-6 + 2.0 * config.tolerance;
            for side in SIDES {
                let beside = principal_axes(&stats.corr, start_beside(&start, side), p, config);
                match beside {
                    Err(e) if e.kind() == crate::ErrorKind::SearchFailed => return Err(e),
                    Ok(other)
                        if (found.h2.iter().zip(&other.h2)).all(|(a, b)| (a - b).abs() <= near) => {
                    }
                    _ => {
                        return Err(Error::not_identified(
                            "principal axis factoring ends at other loadings from a start close beside this one, so rounding could choose between them",
                        ));
                    }
                }
            }
            (found.loadings, found.iterations)
        }
    };
    let (loadings, rotation_matrix, rotation_iterations) = match config.rotation {
        Rotation::None => {
            let mut eye = vec![vec![0.0_f64; m]; m];
            for (k, row) in eye.iter_mut().enumerate() {
                row[k] = 1.0;
            }
            (unrotated, eye, 0usize)
        }
        Rotation::Varimax => {
            let v = varimax_rotate(&unrotated, config.tolerance, config.max_iter)?;
            (v.loadings, v.rotation_matrix, v.sweeps)
        }
    };

    let mut communalities = Vec::with_capacity(p);
    let mut uniquenesses = Vec::with_capacity(p);
    for row in &loadings {
        let h2: f64 = row.iter().map(|&v| v * v).sum();
        if !h2.is_finite() {
            return Err(Error::out_of_range("communality exceeds finite range"));
        }
        let h2_clamped = if config.extraction == ExtractionMethod::PrincipalComponents {
            h2.min(1.0)
        } else {
            h2
        };
        communalities.push(h2_clamped);
        uniquenesses.push((1.0 - h2_clamped).max(0.0));
    }

    let p_f = p as f64;
    let mut variance_explained = Vec::with_capacity(m);
    let mut proportion_variance = Vec::with_capacity(m);
    let mut cumulative_variance = Vec::with_capacity(m);
    let mut cum = 0.0_f64;
    for k in 0..m {
        let mut ss = 0.0_f64;
        for row in &loadings {
            ss += row[k] * row[k];
        }
        // No factor explains more than all standardized items, each with a variance of 1.
        let ss = ss.min(p_f);
        if !ss.is_finite() {
            return Err(Error::out_of_range(
                "factor variance explained exceeds finite range",
            ));
        }
        let prop = ss / p_f;
        cum = (cum + prop).min(1.0);
        variance_explained.push(ss);
        proportion_variance.push(prop);
        cumulative_variance.push(cum);
    }

    // Thomson regression factor score weights: W = R^{-1} L (`p x m`).
    let mut factor_score_weights = vec![vec![0.0_f64; m]; p];
    let mut col_buf = vec![0.0_f64; p];
    for k in 0..m {
        for j in 0..p {
            col_buf[j] = loadings[j][k];
        }
        let w_col = solver.solve(&col_buf)?;
        for j in 0..p {
            factor_score_weights[j][k] = w_col[j];
        }
    }

    Ok(EfaResult {
        loadings,
        communalities,
        uniquenesses,
        eigenvalues,
        variance_explained,
        proportion_variance,
        cumulative_variance,
        rotation_matrix,
        factor_score_weights,
        item_means: stats.means,
        item_std_devs: stats.std_devs,
        paf_iterations,
        rotation_iterations,
        extraction: config.extraction,
        rotation: config.rotation,
        n_obs: n,
        n_items: p,
        n_factors: m,
    })
}

/// Compute regression (Thomson) factor scores in this crate's form `F = Z R^{-1} L` (`n x m`;
/// Harman 1967, Eq. (16.21), p. 352, for uncorrelated factors; background: Thomson 1951, not opened)
/// for respondent item ratings `data` (`n x p`), where `Z` standardizes each item using the
/// fitted `efa.item_means` and `efa.item_std_devs`.
///
/// Works for both the original estimation sample and new out-of-sample respondents (`n >= 1`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `data` is empty, has unequal
///   row lengths, has column count different from `efa.n_items`, contains non-finite values, or
///   if `efa` has inconsistent or non-finite metadata/weights (e.g. from invalid deserialization).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if standardized ratings or factor
///   scores overflow finite binary64 range.
pub fn factor_scores<R: AsRef<[f64]>>(efa: &EfaResult, data: &[R]) -> Result<Vec<Vec<f64>>, Error> {
    let p = efa.n_items;
    let m = efa.n_factors;
    if !(2..=MAX_ITEMS).contains(&p) || m == 0 || m > p {
        return Err(Error::invalid(
            "EfaResult has invalid item or factor dimensions",
        ));
    }
    if efa.item_means.len() != p
        || efa.item_std_devs.len() != p
        || efa.factor_score_weights.len() != p
        || efa.loadings.len() != p
    {
        return Err(Error::invalid(
            "EfaResult metadata lengths are inconsistent with n_items",
        ));
    }
    if efa.item_means.iter().any(|v| !v.is_finite())
        || efa
            .item_std_devs
            .iter()
            .any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(Error::invalid(
            "EfaResult item means must be finite and item standard deviations must be positive",
        ));
    }
    for row in &efa.loadings {
        if row.len() != m || row.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "EfaResult loadings must have shape n_items x n_factors with finite entries",
            ));
        }
    }
    for row in &efa.factor_score_weights {
        if row.len() != m || row.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "EfaResult factor_score_weights must have shape n_items x n_factors with finite entries",
            ));
        }
    }

    if data.is_empty() {
        return Err(Error::invalid(
            "data must contain at least 1 respondent to compute factor scores",
        ));
    }
    let n = data.len();
    for row in data {
        let r = row.as_ref();
        if r.len() != p {
            return Err(Error::invalid(
                "every respondent row must have length equal to efa.n_items",
            ));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("all rating matrix entries must be finite"));
        }
    }

    let mut scores = vec![vec![0.0_f64; m]; n];
    let mut z_row = vec![0.0_f64; p];
    for (i, row) in data.iter().enumerate() {
        let r = row.as_ref();
        for j in 0..p {
            let z = (r[j] - efa.item_means[j]) / efa.item_std_devs[j];
            if !z.is_finite() {
                return Err(Error::out_of_range(
                    "standardized item rating exceeds finite range",
                ));
            }
            z_row[j] = z;
        }
        for k in 0..m {
            let mut s = 0.0_f64;
            for (&z, w_row) in z_row.iter().zip(&efa.factor_score_weights) {
                s += z * w_row[k];
            }
            if !s.is_finite() {
                return Err(Error::out_of_range("factor score exceeds finite range"));
            }
            scores[i][k] = s;
        }
    }

    Ok(scores)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

struct SampleStats {
    means: Vec<f64>,
    std_devs: Vec<f64>,
    centered: Vec<Vec<f64>>,
    z: Vec<Vec<f64>>,
    /// The correlations with about 32 digits, and rounded.
    corr_double: Vec<Dd>,
    corr: Vec<f64>,
}

fn validate_item_matrix<R: AsRef<[f64]>>(
    data: &[R],
    max_items: usize,
    min_rows: usize,
    row_msg: &'static str,
) -> Result<(usize, usize), Error> {
    if data.len() < min_rows {
        return Err(Error::invalid(row_msg));
    }
    let p = data[0].as_ref().len();
    if p < 2 {
        return Err(Error::invalid(
            "item matrix must have at least 2 items (p >= 2)",
        ));
    }
    if p > max_items {
        return Err(Error::work_limit(
            "number of items exceeds the limit for this calculation",
        ));
    }
    for row in data {
        let r = row.as_ref();
        if r.len() != p {
            return Err(Error::invalid("all matrix rows must have equal length"));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("all matrix entries must be finite"));
        }
    }
    Ok((data.len(), p))
}

/// Standardized scores that vary by less than this share of the items are added up again with exact sums.
const NEARLY_CONSTANT: f64 = 1e-6;

/// The same for the scores themselves. A score that keeps this share of the items has lost two of its sixteen digits.
const LOSES_DIGITS: f64 = 1e-2;

/// The ratings of a respondent, without those of item `skip`.
fn ratings_of<R: AsRef<[f64]>>(row: &R, skip: Option<usize>) -> impl Iterator<Item = f64> {
    let ratings = row.as_ref().iter().enumerate();
    ratings
        .filter(move |(j, _)| Some(*j) != skip)
        .map(|(_, &v)| v)
}

/// A value of each item that its ratings are measured against.
fn middle_ratings<R: AsRef<[f64]>>(data: &[R]) -> Vec<f64> {
    let middle = |j: usize| {
        let mut item: Vec<f64> = data.iter().map(|row| row.as_ref()[j]).collect();
        let half = item.len() / 2;
        *item.select_nth_unstable_by(half, f64::total_cmp).1
    };
    (0..data[0].as_ref().len()).map(middle).collect()
}

/// How far rounding can have moved a rating next to the middle one of its item. The same number has not
/// moved, however large it is.
fn moved_from(middle: f64, rating: f64) -> f64 {
    if rating == middle {
        0.0
    } else {
        close_fit::rounding(rating) + close_fit::rounding(middle)
    }
}

/// Whether the sums of the ratings differ by no more than the rounding of each rating explains, and
/// also when only ratings that differ from the middle one of their item count.
///
/// Each sum lies in an interval of that width, and the sums are the same number when all intervals
/// share a point. The ends of the intervals are exact.
fn is_constant<R: AsRef<[f64]>>(data: &[R], skip: Option<usize>) -> bool {
    sums_agree(data, skip, |_, v| close_fit::rounding(v)) && {
        let middle = middle_ratings(data);
        sums_agree(data, skip, |j, v| moved_from(middle[j], v))
    }
}

fn sums_agree<R: AsRef<[f64]>>(
    data: &[R],
    skip: Option<usize>,
    rounding: impl Fn(usize, f64) -> f64,
) -> bool {
    let end = |row: &R, side: f64| {
        let mut sum = ExactSum::new();
        let ratings = row.as_ref().iter().enumerate();
        for (j, &v) in ratings.filter(|(j, _)| Some(*j) != skip) {
            sum.add(v);
            sum.add(side * rounding(j, v));
        }
        sum
    };
    let is_above = |a: &ExactSum, b: &ExactSum| {
        let mut difference = a.clone();
        difference.sub_assign(b);
        difference.is_positive()
    };
    let (mut low, mut high) = (end(&data[0], -1.0), end(&data[0], 1.0));
    data[1..].iter().all(|row| {
        let (from, to) = (end(row, -1.0), end(row, 1.0));
        if is_above(&from, &low) {
            low = from;
        }
        if is_above(&high, &to) {
            high = to;
        }
        !is_above(&low, &high)
    })
}

/// The sums of the ratings less their mean. The differences between the sums are exact.
fn exact_scores<R: AsRef<[f64]>>(data: &[R], skip: Option<usize>) -> Result<Vec<f64>, Error> {
    let overflow = "composite total score exceeds finite range";
    let steps = data
        .iter()
        .map(|row| {
            let mut sum = ExactSum::new();
            ratings_of(row, skip).for_each(|v| sum.add(v));
            ratings_of(&data[0], skip).for_each(|v| sum.add(-v));
            sum.sum(overflow)
        })
        .collect::<Result<Vec<f64>, Error>>()?;
    let mean = exact_mean(&steps, overflow)?;
    let rest = mean_rest(&steps, mean, overflow)?;
    Ok(steps.iter().map(|step| step - mean - rest).collect())
}

/// The variance of the sum of the standardized items, with about 32 digits. It is zero when the
/// rounding of each rating explains how the sums differ.
fn exact_standardized_variance<R: AsRef<[f64]>>(
    data: &[R],
    std_devs: &[f64],
) -> Result<f64, Error> {
    let n = Dd::from_f64(data.len() as f64);
    let degrees = Dd::from_f64((data.len() - 1) as f64);
    let mut sums = vec![dd::ZERO; data.len()];
    // How far the rounding of the ratings and the arithmetic can have moved each sum next to the others.
    let mut moved = vec![0.0_f64; data.len()];
    for (j, &sd) in std_devs.iter().enumerate() {
        let unit = power_of_two_below(sd);
        let first = data[0].as_ref()[j];
        let steps: Vec<Dd> = (data.iter())
            .map(|row| dd::two_diff(row.as_ref()[j] / unit, first / unit))
            .collect();
        let mean = dd::div(steps.iter().fold(dd::ZERO, |sum, &d| dd::add(sum, d)), n);
        let centered: Vec<Dd> = steps.iter().map(|&d| dd::sub(d, mean)).collect();
        let squares = centered
            .iter()
            .fold(dd::ZERO, |sum, &c| dd::add(sum, dd::mul(c, c)));
        let spread = dd::sqrt(dd::div(squares, degrees));
        let rounding = |row: &R| close_fit::rounding(row.as_ref()[j]) / unit;
        let largest = data.iter().map(rounding).fold(0.0_f64, f64::max);
        let scores: Vec<Dd> = centered.iter().map(|&c| dd::div(c, spread)).collect();
        let mut sorted: Vec<f64> = scores.iter().map(|z| z.hi).collect();
        sorted.sort_unstable_by(f64::total_cmp);
        let middle = sorted[sorted.len() / 2];
        for (i, (row, &z)) in data.iter().zip(&scores).enumerate() {
            sums[i] = dd::add(sums[i], z);
            // The rating itself, and the spread it is divided by. That moves the scores by a share of
            // their size, so only their distance from each other counts, and the mean moves all alike.
            let shares = rounding(row) + 1.5 * largest * (z.hi - middle).abs();
            moved[i] += shares / spread.hi + dd::NOTHING_LEFT * z.hi.abs();
        }
    }
    if sums.iter().any(|sum| !sum.hi.is_finite()) {
        return Err(Error::out_of_range(
            "standardized composite score exceeds finite range",
        ));
    }
    // The sums are the same number when one lies within the rounding of each of them.
    let ends = |side: f64| {
        sums.iter()
            .zip(&moved)
            .map(move |(sum, m)| sum.hi + side * m)
    };
    if ends(-1.0).fold(f64::NEG_INFINITY, f64::max) <= ends(1.0).fold(f64::INFINITY, f64::min) {
        return Ok(0.0);
    }
    let squares = sums
        .iter()
        .fold(dd::ZERO, |sum, &v| dd::add(sum, dd::mul(v, v)));
    Ok(dd::div(squares, degrees).hi)
}

fn vec_norm(v: &[f64]) -> f64 {
    crate::products::norm(v)
}

fn compute_sample_stats<R: AsRef<[f64]>>(
    data: &[R],
    n: usize,
    p: usize,
) -> Result<SampleStats, Error> {
    let n_f = n as f64;
    let denom = Dd::from_f64((n - 1) as f64);

    let mut means = vec![0.0_f64; p];
    let mut std_devs = vec![0.0_f64; p];
    let mut centered = vec![vec![0.0_f64; p]; n];
    let mut z = vec![vec![0.0_f64; p]; n];
    // The power of two at the largest distance of each item from its mean.
    let mut scales = vec![0.0_f64; p];

    for j in 0..p {
        let first = data[0].as_ref()[j];
        if close_fit::constant(data.iter().map(|row| row.as_ref()[j])) {
            return Err(Error::invalid(
                "every item must have positive variance across respondents",
            ));
        }

        let mut sum = dd::ZERO;
        for row in data {
            sum = dd::add_f64(sum, row.as_ref()[j] - first);
        }
        if !sum.hi.is_finite() {
            return Err(Error::out_of_range("item sum exceeds finite range"));
        }
        let offset = sum.hi / n_f;
        means[j] = first + offset;
        let mut largest = 0.0_f64;

        for (i, row) in data.iter().enumerate() {
            let c = (row.as_ref()[j] - first) - offset;
            if !c.is_finite() {
                return Err(Error::out_of_range(
                    "centered item value exceeds finite range",
                ));
            }
            centered[i][j] = c;
            largest = largest.max(c.abs());
        }
        scales[j] = power_of_two_below(largest.max(f64::MIN_POSITIVE));
    }

    let mut products = Products::new(p);
    let mut scaled = vec![0.0_f64; p];
    for row in &centered {
        for ((s, c), scale) in scaled.iter_mut().zip(row).zip(&scales) {
            *s = c / scale;
        }
        products.add(1.0, &scaled);
    }
    let products = products.matrix();

    for j in 0..p {
        let sd = dd::sqrt(dd::div(products[j * p + j], denom)).hi * scales[j];
        if !sd.is_finite() {
            return Err(Error::out_of_range(
                "item standard deviation exceeds finite range",
            ));
        }
        if sd == 0.0 {
            return Err(Error::invalid(
                "every item must have positive variance across respondents",
            ));
        }
        if sd < f64::MIN_POSITIVE {
            return Err(Error::below_normal_unvalued(
                "item standard deviation underflowed below normal binary64 range",
            ));
        }
        std_devs[j] = sd;

        for i in 0..n {
            z[i][j] = centered[i][j] / sd;
        }
    }

    // How far the rounding of the ratings can move a correlation with each item.
    let moved = |j: usize| {
        let largest = data.iter().map(|row| storage_rounding(row.as_ref()[j]));
        2.0 * largest.fold(0.0_f64, f64::max) / std_devs[j]
    };
    let moved: Vec<f64> = (0..p).map(moved).collect();
    let mut corr_double = vec![dd::ONE; p * p];
    for a in 0..p {
        for b in (a + 1)..p {
            let size = dd::sqrt(dd::mul(products[a * p + a], products[b * p + b]));
            let mut r = dd::div(products[a * p + b], size);
            if !r.hi.is_finite() {
                return Err(Error::out_of_range(
                    "correlation matrix entry exceeds finite range",
                ));
            }
            // What rounding left of zero has no sign and no size to factor or to divide by.
            if r.hi.abs() <= close_fit::SHARE + moved[a] + moved[b] {
                r = dd::ZERO;
            } else if r.hi.abs() >= 1.0 {
                r = Dd::from_f64(1.0_f64.copysign(r.hi));
            }
            corr_double[a * p + b] = r;
            corr_double[b * p + a] = r;
        }
    }

    Ok(SampleStats {
        means,
        std_devs,
        centered,
        z,
        corr: products::rounded(&corr_double),
        corr_double,
    })
}

fn factor_correlation(p: usize, corr: &[Dd]) -> Result<cholesky::Solver, Error> {
    match cholesky::precise_solver(p, corr) {
        Ok(s) => Ok(s),
        Err(e)
            if e == cholesky::NOT_POSITIVE_DIAGONAL
                || e == cholesky::NOT_POSITIVE_DEFINITE
                || e == cholesky::BELOW_FLOOR =>
        {
            Err(Error::not_identified(
                "correlation matrix is singular or not positive definite",
            ))
        }
        Err(e) if e == cholesky::TOO_ILL_CONDITIONED => Err(Error::precision(
            "correlation matrix is too ill-conditioned for accurate inversion",
        )),
        Err(e) => Err(e),
    }
}

/// Where iterated Principal Axis Factoring ended.
struct PrincipalAxes {
    loadings: Vec<Vec<f64>>,
    h2: Vec<f64>,
    iterations: usize,
}

/// Iterated Principal Axis Factoring from the communalities `h2`.
fn principal_axes(
    corr: &[f64],
    mut h2: Vec<f64>,
    p: usize,
    config: &EfaConfig,
) -> Result<PrincipalAxes, Error> {
    let m = config.n_factors;
    let mut r_red = corr.to_vec();
    let mut loadings = vec![vec![0.0_f64; m]; p];
    let mut converged = false;
    let mut iters = 0usize;
    let mut least = 0.0;

    for iter in 1..=config.max_iter {
        for j in 0..p {
            r_red[j * p + j] = h2[j];
        }
        let (red_evals, red_evecs) = jacobi_symmetric_eigen(&r_red, p)?;
        // On the way an eigenvalue can be zero on paper, and its last digit has no say. A factor is needed at the end.
        let nothing = NO_FACTOR * red_evals[0].max(0.0);
        if red_evals[m - 1] < -nothing {
            return Err(Error::not_identified(NO_EIGENVALUE));
        }
        least = red_evals[m - 1] - nothing;
        for k in 0..m {
            let scale = red_evals[k].max(0.0).sqrt();
            for (loading_row, &ev) in loadings.iter_mut().zip(&red_evecs[k]) {
                let val = ev * scale;
                if !val.is_finite() {
                    return Err(Error::out_of_range("factor loading exceeds finite range"));
                }
                loading_row[k] = val;
            }
        }

        let mut max_diff = 0.0_f64;
        for j in 0..p {
            let h2_new: f64 = loadings[j].iter().map(|&v| v * v).sum();
            if !h2_new.is_finite() {
                return Err(Error::out_of_range("communality exceeds finite range"));
            }
            if h2_new >= HEYWOOD {
                return Err(Error::not_identified(
                    "principal axis factoring encountered a Heywood case (communality >= 1.0)",
                ));
            }
            let diff = (h2_new - h2[j]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            h2[j] = h2_new;
        }

        iters = iter;
        if max_diff <= config.tolerance {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(Error::search_failed(
            "principal axis factoring did not converge within max_iter",
        ));
    }
    if least <= 0.0 {
        return Err(Error::not_identified(NO_EIGENVALUE));
    }
    Ok(PrincipalAxes {
        loadings,
        h2,
        iterations: iters,
    })
}

/// A search that goes to a communality of one stops this close to it at the latest.
const HEYWOOD: f64 = 1.0 - 1e-6;

/// A factor that explains no more than this share of the first one is made of rounding.
const NO_FACTOR: f64 = 1e-9;
const NO_EIGENVALUE: &str =
    "reduced correlation matrix has non-positive eigenvalue for requested factor count";

/// How far the starts beside a start lie from it.
const SIDES: [f64; 2] = [5e-8, -5e-8];

/// A start on the border has the two answers on its two sides. The border often runs where two groups of items have
/// the same communality, and the sines of whole numbers never add up to the same in two groups.
fn start_beside(start: &[f64], side: f64) -> Vec<f64> {
    let step = |j: usize| side * ((j + 1) as f64).sin();
    let start = start.iter().enumerate();
    start.map(|(j, h)| (h + step(j)).clamp(0.0, 1.0)).collect()
}

/// 1-factor Principal Axis Factoring on `corr` for McDonald's omega total (both covariance-scale
/// and standardized). Returns `(None, None)` when [`one_factor`] finds no loadings, and when a start close beside
/// this one does not end at the same omega, so that rounding could choose the loadings.
fn compute_omega_total(stats: &SampleStats, max_sd: f64, p: usize) -> (Option<f64>, Option<f64>) {
    let (corr, std_devs) = (&stats.corr[..], &stats.std_devs[..]);
    // Initialize communalities from SMC if R is well-conditioned PD, else max |r_{ij}|.
    let start: Vec<f64> = if let Ok(solver) = factor_correlation(p, &stats.corr_double) {
        let r_inv = solver.inverse();
        (0..p)
            .map(|j| (1.0 - 1.0 / r_inv[j * p + j]).clamp(0.0, 1.0))
            .collect()
    } else {
        let others = |j: usize| (0..p).filter(move |&k| k != j);
        (0..p)
            .map(|j| others(j).fold(0.0, |m, k| corr[j * p + k].abs().max(m)))
            .collect()
    };
    let omega = |start: Vec<f64>| {
        let (lambda, h2) = one_factor(corr, start, p)?;
        // Covariance-scale omega is computed in max_sd-normalized units so dimensionless reliability
        // ratios cannot overflow or underflow across extreme item scales.
        let total = |scale: &dyn Fn(usize) -> f64| {
            let sum: f64 = (0..p).map(|j| scale(j) * lambda[j]).sum();
            let unique: f64 = (0..p).map(|j| scale(j) * scale(j) * (1.0 - h2[j])).sum();
            let common = sum * sum;
            let all = common + unique;
            (all > 0.0 && all.is_finite()).then(|| (common / all).clamp(0.0, 1.0))
        };
        Some((total(&|j| std_devs[j] / max_sd)?, total(&|_| 1.0)?))
    };
    let [one, other] = SIDES.map(|side| omega(start_beside(&start, side)));
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-6;
    match (omega(start), one, other) {
        (Some(a), Some(b), Some(c)) if [b, c].iter().all(|o| near(a.0, o.0) && near(a.1, o.1)) => {
            (Some(a.0), Some(a.1))
        }
        _ => (None, None),
    }
}

/// The loadings and communalities of one factor by Principal Axis Factoring from the communalities `h2`. `None` on
/// Heywood cases, negative leading eigenvalue, eigensolver failure, or non-convergence.
fn one_factor(corr: &[f64], mut h2: Vec<f64>, p: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    const MAX_OMEGA_ITER: usize = 5000;
    const OMEGA_TOL: f64 = 1e-12;

    let mut r_red = corr.to_vec();
    let mut lambda = vec![0.0_f64; p];
    for _ in 0..MAX_OMEGA_ITER {
        for j in 0..p {
            r_red[j * p + j] = h2[j];
        }
        let (evals, evecs) = jacobi_symmetric_eigen(&r_red, p).ok()?;
        let ev0 = evals[0];
        if ev0 < 0.0 {
            return None;
        }
        let scale = ev0.sqrt();
        let mut max_diff = 0.0_f64;
        for j in 0..p {
            let lj = evecs[0][j] * scale;
            let h2_new = lj * lj;
            if !h2_new.is_finite() || h2_new >= HEYWOOD {
                return None;
            }
            lambda[j] = lj;
            max_diff = max_diff.max((h2_new - h2[j]).abs());
            h2[j] = h2_new;
        }
        if max_diff <= OMEGA_TOL {
            return Some((lambda, h2));
        }
    }
    None
}

/// Cyclic Jacobi eigendecomposition of a general symmetric `p x p` matrix `sym` (row-major).
///
/// Unlike positive-semidefinite PCA, eigenvalues are NOT clamped to zero because reduced
/// correlation matrices in Principal Axis Factoring can have negative eigenvalues.
/// Returns `(eigenvalues, eigenvectors)` sorted in descending algebraic eigenvalue order,
/// where each eigenvector has unit norm and the sign of [`close_fit::leading_place`].
pub(crate) fn jacobi_symmetric_eigen(
    sym: &[f64],
    p: usize,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
    let mut a = sym.to_vec();
    let mut v = vec![0.0_f64; p * p];
    for i in 0..p {
        v[i * p + i] = 1.0;
    }

    let scale = vec_norm(&a);
    if !scale.is_finite() {
        return Err(Error::out_of_range(
            "symmetric matrix norm exceeds finite range",
        ));
    }
    let conv_tol = 1e-15 * scale;
    let skip_tol = 1e-30 * scale;
    let max_sweeps = 100usize;
    let mut converged = scale == 0.0;

    if !converged {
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
        raw_evals.push(ev);
    }

    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by(|&a_idx, &b_idx| {
        raw_evals[b_idx]
            .total_cmp(&raw_evals[a_idx])
            .then_with(|| a_idx.cmp(&b_idx))
    });

    let mut eigenvalues = Vec::with_capacity(p);
    let mut eigenvectors = Vec::with_capacity(p);
    for col in order {
        eigenvalues.push(raw_evals[col]);
        let mut vec_col: Vec<f64> = (0..p).map(|r| v[r * p + col]).collect();
        if vec_col[close_fit::leading_place(vec_col.iter().copied())] < 0.0 {
            for val in &mut vec_col {
                *val = -*val;
            }
        }
        eigenvectors.push(vec_col);
    }

    Ok((eigenvalues, eigenvectors))
}

struct VarimaxOutput {
    loadings: Vec<Vec<f64>>,
    rotation_matrix: Vec<Vec<f64>>,
    sweeps: usize,
}

/// Kaiser (1958) normal Varimax orthogonal rotation of a `p x m` loading matrix.
///
/// Returns rotated loadings, orthogonal rotation matrix, and sweep count with columns ordered by
/// descending variance explained, equal ones by their leading item, and the sign of [`close_fit::leading_place`].
fn varimax_rotate(
    unrotated: &[Vec<f64>],
    tolerance: f64,
    max_iter: usize,
) -> Result<VarimaxOutput, Error> {
    let (p, m) = (unrotated.len(), unrotated[0].len());
    if m == 1 {
        return Ok(VarimaxOutput {
            loadings: unrotated.to_vec(),
            rotation_matrix: vec![vec![1.0]],
            sweeps: 0,
        });
    }

    // Kaiser row normalization: b_{ik} = a_{ik} / sqrt(h_i^2).
    // Rows whose norm is at floating-point noise level relative to the largest loading row are
    // left at zero so orthogonal zero-loading items are not amplified to unit weight.
    let row_norms: Vec<f64> = unrotated.iter().map(|row| vec_norm(row)).collect();
    let max_row_norm = row_norms.iter().copied().fold(0.0_f64, f64::max);
    let norm_floor = 1e-12 * max_row_norm;
    let mut b = vec![vec![0.0_f64; m]; p];
    for (i, &h) in row_norms.iter().enumerate() {
        if h > norm_floor {
            for k in 0..m {
                b[i][k] = unrotated[i][k] / h;
            }
        }
    }

    let mut t = vec![vec![0.0_f64; m]; m];
    for (k, row) in t.iter_mut().enumerate() {
        row[k] = 1.0;
    }

    let p_f = p as f64;
    let mut converged = false;
    let mut sweeps = 0usize;

    for sweep in 1..=max_iter {
        let mut max_abs_phi = 0.0_f64;
        for r in 0..m {
            for s in (r + 1)..m {
                let mut sum_u = 0.0_f64;
                let mut sum_v = 0.0_f64;
                let mut sum_u2_m_v2 = 0.0_f64;
                let mut sum_2uv = 0.0_f64;
                let mut plane_energy = 0.0_f64;
                for row in &b {
                    let xr = row[r];
                    let xs = row[s];
                    let u = xr * xr - xs * xs;
                    let v = 2.0 * xr * xs;
                    sum_u += u;
                    sum_v += v;
                    sum_u2_m_v2 += u * u - v * v;
                    sum_2uv += 2.0 * u * v;
                    plane_energy += u * u + v * v;
                }
                let x = sum_2uv - (2.0 * sum_u * sum_v) / p_f;
                let y = sum_u2_m_v2 - (sum_u * sum_u - sum_v * sum_v) / p_f;
                let mag = x.hypot(y);
                // hypot(X, Y) is the rotation-invariant amplitude of the planar Varimax
                // objective; skip genuinely flat planes instead of chasing roundoff noise.
                if mag <= 1e-14 * plane_energy.max(1.0) {
                    continue;
                }
                // Maximize Y cos(4 phi) + X sin(4 phi) => 4 phi = atan2(X, Y).
                let phi = 0.25 * x.atan2(y);
                let abs_phi = phi.abs();
                if abs_phi > max_abs_phi {
                    max_abs_phi = abs_phi;
                }
                if abs_phi == 0.0 {
                    continue;
                }
                let cos_p = phi.cos();
                let sin_p = phi.sin();
                for row in &mut b {
                    let br = row[r];
                    let bs = row[s];
                    row[r] = br * cos_p + bs * sin_p;
                    row[s] = -br * sin_p + bs * cos_p;
                }
                for row in &mut t {
                    let tr = row[r];
                    let ts = row[s];
                    row[r] = tr * cos_p + ts * sin_p;
                    row[s] = -tr * sin_p + ts * cos_p;
                }
            }
        }
        sweeps = sweep;
        if max_abs_phi <= tolerance {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(Error::search_failed(
            "Varimax rotation did not converge within max_iter",
        ));
    }

    // Form rotated loadings L = L_unrot * T (identically equal to diag(h) * B).
    let mut raw_rot = vec![vec![0.0_f64; m]; p];
    for i in 0..p {
        for k in 0..m {
            let mut s = 0.0_f64;
            for (&u, t_row) in unrotated[i].iter().zip(&t) {
                s += u * t_row[k];
            }
            if !s.is_finite() {
                return Err(Error::out_of_range("rotated loading exceeds finite range"));
            }
            raw_rot[i][k] = s;
        }
    }

    // Order columns by descending variance explained.
    let mut col_ss = vec![0.0_f64; m];
    for (k, ss_slot) in col_ss.iter_mut().enumerate() {
        let mut ss = 0.0_f64;
        for row in &raw_rot {
            ss += row[k] * row[k];
        }
        *ss_slot = ss;
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| col_ss[b].total_cmp(&col_ss[a]));
    // Rounding cannot order factors that explain the same variance, so their leading items do.
    let leading = |k: usize| close_fit::leading_place(raw_rot.iter().map(|row| row[k]));
    let mut left = &mut order[..];
    while let Some(&first) = left.first() {
        let least = close_fit::EQUALLY_LARGE * col_ss[first];
        let equal = left
            .iter()
            .take_while(|&&k| col_ss[k] >= least)
            .count()
            .max(1);
        let (group, rest) = left.split_at_mut(equal);
        group.sort_by_key(|&k| (leading(k), k));
        left = rest;
    }

    let mut loadings = vec![vec![0.0_f64; m]; p];
    let mut rot_mat = vec![vec![0.0_f64; m]; m];
    for (new_k, &old_k) in order.iter().enumerate() {
        let sign = if raw_rot[leading(old_k)][old_k] < 0.0 {
            -1.0
        } else {
            1.0
        };
        for i in 0..p {
            loadings[i][new_k] = sign * raw_rot[i][old_k];
        }
        for i in 0..m {
            rot_mat[i][new_k] = sign * t[i][old_k];
        }
    }

    Ok(VarimaxOutput {
        loadings,
        rotation_matrix: rot_mat,
        sweeps,
    })
}

// ---------------------------------------------------------------------------
// Pure-Rust chi-square upper-tail survival function Q(df / 2, x / 2)
// ---------------------------------------------------------------------------

fn ln_gamma_half_int(df: usize) -> f64 {
    if (df & 1) == 0 {
        let m = df / 2;
        let mut sum = 0.0;
        for j in 1..m {
            sum += (j as f64).ln();
        }
        sum
    } else {
        let m = (df - 1) / 2;
        let mut sum = 0.5 * std::f64::consts::PI.ln();
        for j in 0..m {
            sum += (j as f64 + 0.5).ln();
        }
        sum
    }
}

fn chi_square_survival(statistic: f64, df: usize) -> Result<f64, Error> {
    if df == 0 {
        return Err(Error::invalid(
            "Chi-square degrees of freedom must be positive.",
        ));
    }
    if !statistic.is_finite() || statistic < 0.0 {
        return Err(Error::invalid(
            "Chi-square statistic must be finite and non-negative.",
        ));
    }
    if statistic == 0.0 {
        return Ok(1.0);
    }

    let a = (df as f64) * 0.5;
    let x = statistic * 0.5;
    let log_prefactor = -x + a * x.ln() - ln_gamma_half_int(df);

    const MAX_ITER: usize = 10_000;
    const REL_TOL: f64 = 1e-15;

    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut converged = false;
        for n in 1..=MAX_ITER {
            term *= x / (a + n as f64);
            sum += term;
            if term <= sum * REL_TOL {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(Error::not_convergent(
                "Chi-square incomplete gamma series did not converge.",
            ));
        }
        let p = (log_prefactor + sum.ln()).exp();
        Ok((1.0 - p).clamp(0.0, 1.0))
    } else {
        const TINY: f64 = 1e-30;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        let mut converged = false;
        for j in 1..=MAX_ITER {
            let jf = j as f64;
            let an = -jf * (jf - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= REL_TOL {
                converged = true;
                break;
            }
        }
        if !converged || !h.is_finite() || h <= 0.0 {
            return Err(Error::not_convergent(
                "Chi-square incomplete gamma continued fraction did not converge.",
            ));
        }
        let q = (log_prefactor + h.ln()).exp();
        Ok(q.clamp(0.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi_square_survival_exact_and_large_df() {
        for &h in &[0.0, 0.5, 2.0, 5.991464547107979, 20.0, 100.0] {
            let got = chi_square_survival(h, 2).unwrap();
            let exact = (-0.5 * h).exp();
            let rel = if exact > 0.0 {
                (got - exact).abs() / exact
            } else {
                got.abs()
            };
            assert!(rel < 1e-14, "df=2 h={h}: got={got}, exact={exact}");
        }
        let p1 = chi_square_survival(3.841458820694124, 1).unwrap();
        assert!((p1 - 0.05).abs() < 1e-14, "df=1 p={p1}");
        // Large df (e.g. p = 64 -> df = 2016) must converge cleanly in both branches.
        let p_low = chi_square_survival(1900.0, 2016).unwrap();
        let p_high = chi_square_survival(2150.0, 2016).unwrap();
        assert!(p_low > 0.9 && p_low < 1.0);
        assert!(p_high > 0.0 && p_high < 0.05);
    }

    #[test]
    fn jacobi_preserves_negative_eigenvalues() {
        // Symmetric indefinite matrix [[0.2, 0.8], [0.8, 0.2]] has eigenvalues 1.0 and -0.6.
        let m = [0.2, 0.8, 0.8, 0.2];
        let (evals, evecs) = jacobi_symmetric_eigen(&m, 2).unwrap();
        assert!((evals[0] - 1.0).abs() < 1e-14);
        assert!((evals[1] - (-0.6)).abs() < 1e-14);
        let s = std::f64::consts::FRAC_1_SQRT_2;
        assert!((evecs[0][0] - s).abs() < 1e-14);
        assert!((evecs[0][1] - s).abs() < 1e-14);
    }

    #[test]
    fn varimax_recovers_45_degree_rotated_simple_structure() {
        // Pure 2-factor simple structure rotated by 45 degrees.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let c = 0.8_f64;
        let unrotated = vec![
            vec![c * s, c * s],
            vec![c * s, c * s],
            vec![c * s, -c * s],
            vec![c * s, -c * s],
        ];
        let out = varimax_rotate(&unrotated, 1e-12, 1000).unwrap();
        let (rot, t) = (&out.loadings, &out.rotation_matrix);
        // Should snap cleanly back to [c, 0] / [0, c] (up to column order/sign).
        for row in rot {
            let hi = row[0].abs().max(row[1].abs());
            let lo = row[0].abs().min(row[1].abs());
            assert!((hi - c).abs() < 1e-12, "hi={hi}");
            assert!(lo < 1e-12, "lo={lo}");
        }
        // Rotation matrix T must be orthogonal.
        for a in 0..2 {
            for b in 0..2 {
                let dot = t[0][a] * t[0][b] + t[1][a] * t[1][b];
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn varimax_skips_flat_eightfold_symmetric_plane_and_zero_noise_rows() {
        // 8-fold symmetric 2-factor plane: V(phi) is identically constant in exact arithmetic.
        // Perturb slightly with realistic 1e-16 roundoff; Varimax must terminate in 1 sweep.
        let mut sym = Vec::with_capacity(8);
        for k in 0..8 {
            let theta = (k as f64) * std::f64::consts::FRAC_PI_4 + 0.13;
            sym.push(vec![0.8 * theta.cos(), 0.8 * theta.sin()]);
        }
        let out = varimax_rotate(&sym, 1e-12, 1000).unwrap();
        assert_eq!(
            out.sweeps, 1,
            "flat 8-fold plane should not chase roundoff noise"
        );
        for a in 0..2 {
            for b in 0..2 {
                let dot = out.rotation_matrix[0][a] * out.rotation_matrix[0][b]
                    + out.rotation_matrix[1][a] * out.rotation_matrix[1][b];
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-13);
            }
        }

        // Adding a roundoff-noise 5th row (~5e-17) to a 4-item rotated simple-structure loading
        // matrix must not disturb the rotation of items 0..4.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let c = 0.8_f64;
        let with_noise_row = vec![
            vec![c * s, c * s],
            vec![c * s, c * s],
            vec![c * s, -c * s],
            vec![c * s, -c * s],
            vec![3e-17, -4e-17],
        ];
        let out_n = varimax_rotate(&with_noise_row, 1e-12, 1000).unwrap();
        for row in &out_n.loadings[..4] {
            let hi = row[0].abs().max(row[1].abs());
            let lo = row[0].abs().min(row[1].abs());
            assert!((hi - c).abs() < 1e-12, "hi={hi}");
            assert!(lo < 1e-12, "lo={lo}");
        }
        assert!(out_n.loadings[4][0].abs() < 1e-15);
        assert!(out_n.loadings[4][1].abs() < 1e-15);
    }
}
