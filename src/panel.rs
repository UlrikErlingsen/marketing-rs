//! One-way panel data regression estimators and the Hausman specification test.
//!
//! This module implements three linear estimators for one-way panel data
//! `(entity_id, y_{it}, x_{it})` supporting both balanced and unbalanced panels, together with
//! classical and entity-clustered standard errors and the Hausman specification test:
//!
//! - [`pooled_ols`]: Pooled ordinary least squares with a common intercept,
//!   `y_{it} = alpha + x_{it}' beta + eps_{it}`.
//! - [`fixed_effects`]: One-way entity within (fixed effects) estimator,
//!   `y_{it} - ybar_i = (x_{it} - xbar_i)' beta + u_{it}`, with residual degrees of freedom
//!   `N - n - k`, refusal of time-invariant predictors, estimated entity effects `alpha_i`,
//!   and within `R^2`.
//! - [`random_effects`]: Swamy-Arora (1972, not opened) feasible generalized least squares (FGLS) random
//!   effects estimator, `y_{it} - theta_i ybar_i = (1 - theta_i) alpha + (x_{it} - theta_i xbar_i)' beta + e_{it}`,
//!   using this crate's variance-component estimate, which on balanced panels reduces to the
//!   Swamy-Arora form that Croissant and Millo (2008) state.
//! - [`hausman_test`] and [`hausman_test_panel`]: The Hausman (1978) specification test comparing
//!   the fixed-effects and random-effects slope estimators on common time-varying predictors,
//!   `H = (b_fe - b_re)' (V_fe - V_re)^(-1) (b_fe - b_re)`, with a numerical upper-tail
//!   chi-square p-value `Q(df / 2, H / 2)` and an explicit refusal when `V_fe - V_re` is not
//!   positive definite.
//!
//! Every estimator returns both classical covariance / standard errors / t-statistics and
//! entity-clustered HC0 sandwich covariance / standard errors / t-statistics
//! (Arellano 1987, eq. (4), p. 432 for the within-groups estimator, and the same HC0
//! cluster-sandwich form for pooled OLS and random effects as in Croissant and Millo, 2008).
//!
//! # Sources and conventions
//!
//! - Hausman, J. A. (1978; read in the author's working paper No. 185 of the Department of Economics,
//!   Massachusetts Institute of Technology, revised August 1976), "Specification Tests in Econometrics," *Econometrica* 46(6),
//!   1251-1271, <https://doi.org/10.2307/1913827>.
//! - Croissant, Y. and Millo, G. (2008), "Panel Data Econometrics in R: The plm Package,"
//!   *Journal of Statistical Software* 27(2), 1-43, <https://doi.org/10.18637/jss.v027.i02>.
//! - Baltagi, B. H. (2021, not opened), *Econometric Analysis of Panel Data*, 6th ed., Springer,
//!   <https://doi.org/10.1007/978-3-030-53953-5>.
//! - Swamy, P. A. V. B. and Arora, S. S. (1972, not opened), "The Exact Finite Sample Properties of the
//!   Estimators of Coefficients in the Error Components Regression Models," *Econometrica*
//!   40(2), 261-275, <https://doi.org/10.2307/1909405>.
//! - Baltagi, B. H. and Chang, Y.-J. (1994, not opened), "Incomplete panels: A comparative study of
//!   alternative estimators for the unbalanced one-way error component regression model,"
//!   *Journal of Econometrics* 62(2), 67-89, <https://doi.org/10.1016/0304-4076(94)90017-5>.
//! - Arellano, M. (1987), "Computing Robust Standard Errors for Within-groups Estimators,"
//!   *Oxford Bulletin of Economics and Statistics* 49(4), 431-434,
//!   <https://doi.org/10.1111/j.1468-0084.1987.mp49004006.x> (eq. (4), p. 432).
//!
//! Conventions of this module:
//! - Entity identifiers are arbitrary `usize` values. Output vectors indexed by entity
//!   (`entity_ids`, `entity_effects`, `thetas`) are ordered by ascending `entity_id`,
//!   independent of the input row order.
//! - For very small outcomes, estimates and standard errors are computed in
//!   scaled units. In the original units a variance can round to zero even
//!   when its square root is representable. Use [`hausman_test_panel`] to
//!   compute the statistic before rounding these variances.
//! - For [`pooled_ols`] and [`random_effects`], `coefficients` has length `k + 1`, with the
//!   intercept at index `0` and slopes at indices `1..=k`; covariance matrices are row-major
//!   `(k + 1) x (k + 1)`. For [`fixed_effects`], `coefficients` has length `k` (slopes only)
//!   and covariance matrices are row-major `k x k`.
//! - The entity-clustered covariance uses the unadjusted HC0 cluster sandwich
//!   `B (sum_i s_i s_i') B` without small-sample degrees-of-freedom scaling (Arellano, 1987,
//!   eq. (4), p. 432 for fixed effects, and the same Arellano 1987 form for pooled OLS and random
//!   effects matching `method = "arellano", type = "HC0"` in Croissant and Millo, 2008).
//! - In [`random_effects`], negative variance-component estimates `sigma_u^2` are truncated
//!   to zero, yielding `theta_i = 0` and reducing FGLS to
//!   pooled OLS. The classical random-effects covariance uses the GLS residual variance
//!   `RSS* / (N - k - 1)` (Croissant and Millo, 2008).
//! - All symmetric positive definite linear systems are solved by the crate's checked
//!   Cholesky solver, which enforces a maximum scaled condition number of `1e10` and a maximum
//!   matrix order of 64 (so `k <= 63` predictors excluding the intercept).
//!
//! ```
//! use marketing::panel::{
//!     PanelData, PanelObservation, fixed_effects, hausman_test, pooled_ols, random_effects,
//! };
//!
//! let rows = vec![
//!     PanelObservation::new(1, 3.1, vec![1.0]),
//!     PanelObservation::new(1, 5.2, vec![2.0]),
//!     PanelObservation::new(1, 7.0, vec![3.0]),
//!     PanelObservation::new(2, 6.2, vec![1.0]),
//!     PanelObservation::new(2, 8.1, vec![2.0]),
//!     PanelObservation::new(2, 10.3, vec![3.0]),
//!     PanelObservation::new(3, 4.9, vec![1.5]),
//!     PanelObservation::new(3, 7.1, vec![2.5]),
//!     PanelObservation::new(3, 8.9, vec![3.5]),
//! ];
//! let panel = PanelData::new(rows)?;
//! let ols = pooled_ols(&panel)?;
//! let fe = fixed_effects(&panel)?;
//! let re = random_effects(&panel)?;
//! let h = hausman_test(&fe, &re)?;
//! assert_eq!(ols.df, 7);
//! assert_eq!(fe.df, 5);
//! assert_eq!(re.df, 7);
//! assert!((fe.coefficients[0] - 2.0).abs() < 0.15);
//! assert!(h.statistic >= 0.0 && h.p_value >= 0.0 && h.p_value <= 1.0);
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
use crate::cholesky;
use std::collections::BTreeMap;

/// Maximum number of predictors (excluding the intercept) admitted by this module.
///
/// The internal Cholesky solver accepts symmetric positive definite matrices up to order 64,
/// so models with an intercept plus `k` slopes admit at most `63` predictors.
pub const MAX_PREDICTORS: usize = cholesky::MAX_ORDER - 1;

/// A single observation `(entity_id, y, x)` in a one-way panel dataset.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PanelObservation {
    /// Identifier of the cross-sectional entity (individual, brand, store, customer, etc.).
    pub entity_id: usize,
    /// Dependent variable `y_{it}`.
    pub y: f64,
    /// Predictor vector `x_{it}` of length `k` (excluding any intercept column).
    pub x: Vec<f64>,
}

impl PanelObservation {
    /// Creates a panel observation for `entity_id` with outcome `y` and predictors `x`.
    pub fn new(entity_id: usize, y: f64, x: Vec<f64>) -> Self {
        Self { entity_id, y, x }
    }
}

/// Validated one-way panel dataset supporting both balanced and unbalanced panels.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PanelData {
    observations: Vec<PanelObservation>,
    entity_ids: Vec<usize>,
    entity_counts: Vec<usize>,
    n_predictors: usize,
    balanced: bool,
}

// Estimate in larger units when squaring residuals would lose precision.
// All slopes, levels and standard errors scale linearly. Only published
// second moments can then round to zero.
fn scaled_outcomes(data: &PanelData) -> Option<(PanelData, f64)> {
    let unit = data
        .observations
        .iter()
        .map(|o| o.y.abs())
        .fold(0.0_f64, f64::max);
    if unit == 0.0 || unit > 1e-100 {
        return None;
    }
    let mut scaled = data.clone();
    for row in &mut scaled.observations {
        row.y /= unit;
    }
    Some((scaled, unit))
}

fn restore_units(unit: f64, linear: &mut [&mut [f64]], quadratic: &mut [&mut [f64]]) {
    for values in linear {
        for v in values.iter_mut() {
            *v *= unit;
        }
    }
    for values in quadratic {
        for v in values.iter_mut() {
            *v = (*v * unit) * unit;
        }
    }
}

impl PanelData {
    /// Validates and constructs a [`PanelData`] from a vector of observations.
    ///
    /// Refuses when:
    /// - `observations` is empty;
    /// - the predictor count `k` is `0`, exceeds [`MAX_PREDICTORS`], or differs across rows;
    /// - any `y` or `x` entry is not finite;
    /// - fewer than 2 distinct entities are present;
    /// - total observations `N <= k + 1` (insufficient degrees of freedom even for pooled OLS).
    ///
    /// These input errors return `InvalidInput`.
    pub fn new(observations: Vec<PanelObservation>) -> Result<Self, Error> {
        let (entity_ids, entity_counts, n_predictors, balanced) =
            validate_observations(&observations)?;
        Ok(Self {
            observations,
            entity_ids,
            entity_counts,
            n_predictors,
            balanced,
        })
    }

    /// Validates and constructs a [`PanelData`] from `(entity_id, y, x)` tuples.
    /// Returns the same errors as [`PanelData::new`].
    pub fn from_tuples(rows: &[(usize, f64, Vec<f64>)]) -> Result<Self, Error> {
        let observations = rows
            .iter()
            .map(|(entity_id, y, x)| PanelObservation::new(*entity_id, *y, x.clone()))
            .collect();
        Self::new(observations)
    }

    /// The stored panel observations.
    pub fn observations(&self) -> &[PanelObservation] {
        &self.observations
    }

    /// Total number of observations `N = sum_i T_i`.
    pub fn n_obs(&self) -> usize {
        self.observations.len()
    }

    /// Number of distinct cross-sectional entities `n`.
    pub fn n_entities(&self) -> usize {
        self.entity_ids.len()
    }

    /// Number of predictors `k` (excluding the intercept).
    pub fn n_predictors(&self) -> usize {
        self.n_predictors
    }

    /// Distinct entity identifiers in ascending order.
    pub fn entity_ids(&self) -> &[usize] {
        &self.entity_ids
    }

    /// Number of observations `T_i` for each entity, aligned with [`Self::entity_ids`].
    pub fn entity_counts(&self) -> &[usize] {
        &self.entity_counts
    }

    /// Whether every entity has the same number of observations (`T_i = T` for all `i`).
    pub fn is_balanced(&self) -> bool {
        self.balanced
    }
}

/// Estimation output for [`pooled_ols`].
///
/// Parameter vectors (`coefficients`, `standard_errors`, `clustered_standard_errors`,
/// `t_stats`, `clustered_t_stats`) have length `k + 1`, with the intercept at index `0` and
/// slopes at indices `1..=k`. Covariance matrices are row-major `(k + 1) x (k + 1)`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PooledOlsEstimate {
    /// Estimated parameters `[alpha, beta_1, ..., beta_k]`.
    pub coefficients: Vec<f64>,
    /// Classical OLS standard errors for `[alpha, beta_1, ..., beta_k]`.
    pub standard_errors: Vec<f64>,
    /// Entity-clustered HC0 sandwich standard errors (Arellano 1987 form, as in Croissant and
    /// Millo 2008) for `[alpha, beta_1, ..., beta_k]`.
    pub clustered_standard_errors: Vec<f64>,
    /// Classical t-statistics `coefficients[j] / standard_errors[j]`.
    pub t_stats: Vec<f64>,
    /// Entity-clustered t-statistics `coefficients[j] / clustered_standard_errors[j]`.
    pub clustered_t_stats: Vec<f64>,
    /// Classical covariance matrix `sigma^2 (Z' Z)^(-1)` in row-major `(k + 1) x (k + 1)` order.
    pub covariance: Vec<f64>,
    /// Entity-clustered HC0 sandwich covariance matrix (Arellano 1987 form, as in Croissant and
    /// Millo 2008) in row-major `(k + 1) x (k + 1)` order.
    pub clustered_covariance: Vec<f64>,
    /// Coefficient of determination `R^2 = 1 - RSS / TSS`.
    pub r_squared: f64,
    /// Residual variance estimate `sigma^2 = RSS / (N - k - 1)`.
    pub residual_variance: f64,
    /// Residual degrees of freedom `N - k - 1`.
    pub df: usize,
    /// Total number of observations `N`.
    pub n_obs: usize,
    /// Number of distinct entities `n`.
    pub n_entities: usize,
    /// Number of slope predictors `k` (excluding the intercept).
    pub n_predictors: usize,
}

impl PooledOlsEstimate {
    /// Estimated common intercept `alpha`, or `f64::NAN` if [`Self::coefficients`] is empty.
    pub fn intercept(&self) -> f64 {
        self.coefficients.first().copied().unwrap_or(f64::NAN)
    }

    /// Estimated slope coefficients `[beta_1, ..., beta_k]`, or empty if [`Self::coefficients`]
    /// has fewer than two entries.
    pub fn slopes(&self) -> &[f64] {
        self.coefficients.get(1..).unwrap_or(&[])
    }

    /// Extracts the `k x k` slope sub-block of the classical covariance matrix in row-major order,
    /// or returns an empty vector if [`Self::covariance`] length does not match `(n_predictors + 1)^2`.
    pub fn slope_covariance(&self) -> Vec<f64> {
        extract_slope_block(&self.covariance, self.n_predictors)
    }

    /// Extracts the `k x k` slope sub-block of the clustered covariance matrix in row-major order,
    /// or returns an empty vector if [`Self::clustered_covariance`] length does not match `(n_predictors + 1)^2`.
    pub fn slope_clustered_covariance(&self) -> Vec<f64> {
        extract_slope_block(&self.clustered_covariance, self.n_predictors)
    }
}

/// Estimation output for [`fixed_effects`] (one-way entity within estimator).
///
/// Parameter vectors (`coefficients`, `standard_errors`, `clustered_standard_errors`,
/// `t_stats`, `clustered_t_stats`) have length `k` (slopes only). Covariance matrices are
/// row-major `k x k`. Entity fixed effects are stored in [`Self::entity_effects`], aligned
/// with [`Self::entity_ids`] in ascending entity-ID order.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FixedEffectsEstimate {
    /// Estimated within slope coefficients `[beta_1, ..., beta_k]`.
    pub coefficients: Vec<f64>,
    /// Classical within standard errors for `[beta_1, ..., beta_k]`.
    pub standard_errors: Vec<f64>,
    /// Entity-clustered Arellano (1987, eq. (4), p. 432) standard errors (`HC0`) for
    /// `[beta_1, ..., beta_k]`.
    pub clustered_standard_errors: Vec<f64>,
    /// Classical t-statistics `coefficients[j] / standard_errors[j]`.
    pub t_stats: Vec<f64>,
    /// Entity-clustered t-statistics `coefficients[j] / clustered_standard_errors[j]`.
    pub clustered_t_stats: Vec<f64>,
    /// Classical covariance matrix `sigma_e^2 (X_tilde' X_tilde)^(-1)` in row-major `k x k` order.
    pub covariance: Vec<f64>,
    /// Entity-clustered Arellano (1987, eq. (4), p. 432) covariance matrix in row-major `k x k`
    /// order.
    pub clustered_covariance: Vec<f64>,
    /// Distinct entity identifiers in ascending order.
    pub entity_ids: Vec<usize>,
    /// Estimated entity fixed effects `alpha_i = ybar_i - xbar_i' beta`, aligned with `entity_ids`.
    pub entity_effects: Vec<f64>,
    /// Within `R^2 = 1 - RSS_within / TSS_within`.
    pub r_squared: f64,
    /// Idiosyncratic error variance estimate `sigma_e^2 = RSS_within / (N - n - k)`.
    pub residual_variance: f64,
    /// Within residual degrees of freedom `N - n - k`.
    pub df: usize,
    /// Total number of observations `N`.
    pub n_obs: usize,
    /// Number of distinct entities `n`.
    pub n_entities: usize,
    /// Number of slope predictors `k`.
    pub n_predictors: usize,
}

/// Estimation output for [`random_effects`] (Swamy-Arora feasible GLS).
///
/// Parameter vectors (`coefficients`, `standard_errors`, `clustered_standard_errors`,
/// `t_stats`, `clustered_t_stats`) have length `k + 1`, with the intercept at index `0` and
/// slopes at indices `1..=k`. Covariance matrices are row-major `(k + 1) x (k + 1)`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RandomEffectsEstimate {
    /// Estimated GLS parameters `[alpha, beta_1, ..., beta_k]`.
    pub coefficients: Vec<f64>,
    /// Classical GLS standard errors for `[alpha, beta_1, ..., beta_k]`.
    pub standard_errors: Vec<f64>,
    /// Entity-clustered HC0 sandwich standard errors (Arellano 1987 form, as in Croissant and
    /// Millo 2008) on the quasi-demeaned GLS system.
    pub clustered_standard_errors: Vec<f64>,
    /// Classical GLS t-statistics `coefficients[j] / standard_errors[j]`.
    pub t_stats: Vec<f64>,
    /// Entity-clustered t-statistics `coefficients[j] / clustered_standard_errors[j]`.
    pub clustered_t_stats: Vec<f64>,
    /// Classical GLS covariance matrix `sigma_gls^2 (Z*' Z*)^(-1)` in row-major `(k + 1) x (k + 1)` order.
    pub covariance: Vec<f64>,
    /// Entity-clustered HC0 sandwich covariance matrix (Arellano 1987 form, as in Croissant and
    /// Millo 2008) in row-major `(k + 1) x (k + 1)` order.
    pub clustered_covariance: Vec<f64>,
    /// Estimated entity random-effect standard deviation `sigma_u` (non-negative).
    pub sigma_u: f64,
    /// Estimated idiosyncratic error standard deviation `sigma_e` (from the within step).
    pub sigma_e: f64,
    /// Distinct entity identifiers in ascending order.
    pub entity_ids: Vec<usize>,
    /// Per-entity GLS quasi-demeaning weight `theta_i = 1 - sigma_e / sqrt(sigma_e^2 + T_i sigma_u^2)`,
    /// aligned with `entity_ids`.
    pub thetas: Vec<f64>,
    /// Common `theta` when the panel is balanced (`Some(theta)`), or `None` when unbalanced.
    pub common_theta: Option<f64>,
    /// GLS coefficient of determination `R^2 = 1 - RSS* / TSS*`.
    pub r_squared: f64,
    /// GLS residual variance estimate `sigma_gls^2 = RSS* / (N - k - 1)`.
    pub residual_variance: f64,
    /// GLS residual degrees of freedom `N - k - 1`.
    pub df: usize,
    /// Total number of observations `N`.
    pub n_obs: usize,
    /// Number of distinct entities `n`.
    pub n_entities: usize,
    /// Number of slope predictors `k` (excluding the intercept).
    pub n_predictors: usize,
}

impl RandomEffectsEstimate {
    /// Estimated intercept `alpha`, or `f64::NAN` if [`Self::coefficients`] is empty.
    pub fn intercept(&self) -> f64 {
        self.coefficients.first().copied().unwrap_or(f64::NAN)
    }

    /// Estimated slope coefficients `[beta_1, ..., beta_k]`, or empty if [`Self::coefficients`]
    /// has fewer than two entries.
    pub fn slopes(&self) -> &[f64] {
        self.coefficients.get(1..).unwrap_or(&[])
    }

    /// Extracts the `k x k` slope sub-block of the classical GLS covariance matrix in row-major order,
    /// or returns an empty vector if [`Self::covariance`] length does not match `(n_predictors + 1)^2`.
    pub fn slope_covariance(&self) -> Vec<f64> {
        extract_slope_block(&self.covariance, self.n_predictors)
    }

    /// Extracts the `k x k` slope sub-block of the clustered covariance matrix in row-major order,
    /// or returns an empty vector if [`Self::clustered_covariance`] length does not match `(n_predictors + 1)^2`.
    pub fn slope_clustered_covariance(&self) -> Vec<f64> {
        extract_slope_block(&self.clustered_covariance, self.n_predictors)
    }
}

/// Output of the Hausman (1978) specification test comparing fixed and random effects.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HausmanTest {
    /// Chi-square test statistic `H = (b_fe - b_re)' (V_fe - V_re)^(-1) (b_fe - b_re)`.
    pub statistic: f64,
    /// Degrees of freedom (number of compared time-varying slopes `k`).
    pub df: usize,
    /// Upper-tail chi-square p-value `P(chi2_df >= H) = Q(df / 2, H / 2)`.
    pub p_value: f64,
    /// Coefficient difference vector `b_fe - b_re` of length `k`.
    pub diff: Vec<f64>,
    /// Covariance difference matrix `V_fe - V_re` in row-major `k x k` order.
    pub diff_covariance: Vec<f64>,
}

/// Fits a pooled OLS regression with an intercept: `y_{it} = alpha + x_{it}' beta + eps_{it}`.
///
/// Uses mean-centered normal equations for improved numerical conditioning when predictors have
/// large constant offsets, then maps the coefficients and `(Z' Z)^(-1)` back to the uncentered
/// `[1, x]` basis. Returns both classical and entity-clustered HC0 sandwich (Arellano 1987 form,
/// as in Croissant and Millo 2008) standard errors and covariances.
///
/// # Errors
///
/// Returns an error if:
/// - the panel data are invalid or `N <= k + 1` (`ErrorKind::InvalidInput`);
/// - the design matrix is singular or collinear (`ErrorKind::NotIdentified`);
/// - the design matrix is too ill-conditioned for the Cholesky solver
///   (`ErrorKind::InsufficientPrecision`);
/// - an intermediate sum, coefficient, residual variance, or covariance entry overflows
///   binary64 (`ErrorKind::OutOfRange`).
pub fn pooled_ols(data: &PanelData) -> Result<PooledOlsEstimate, Error> {
    if let Some((scaled, unit)) = scaled_outcomes(data) {
        let mut r = pooled_ols(&scaled)?;
        restore_units(
            unit,
            &mut [
                &mut r.coefficients,
                &mut r.standard_errors,
                &mut r.clustered_standard_errors,
            ],
            &mut [
                &mut r.covariance,
                &mut r.clustered_covariance,
                std::slice::from_mut(&mut r.residual_variance),
            ],
        );
        return Ok(r);
    }
    let groups = build_entity_groups(data)?;
    let n_obs = data.observations.len();
    let n_entities = groups.len();
    let k = data.n_predictors;
    let p = k + 1;
    if n_obs <= p {
        return Err(Error::invalid(
            "Pooled OLS requires more observations than parameters (N > k + 1).",
        ));
    }
    let df = n_obs - p;

    // Overall means for centered normal equations (Frisch-Waugh-Lovell).
    let n_f = n_obs as f64;
    let mut y_mean = 0.0;
    let mut x_mean = vec![0.0; k];
    for group in &groups {
        for &idx in &group.row_indices {
            let obs = &data.observations[idx];
            y_mean += obs.y;
            for (xm, &xj) in x_mean.iter_mut().zip(&obs.x) {
                *xm += xj;
            }
        }
    }
    y_mean /= n_f;
    for m in &mut x_mean {
        *m /= n_f;
    }
    if !y_mean.is_finite() || x_mean.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "Pooled OLS sample means are not finite.",
        ));
    }

    // Centered cross-products Z_c' Z_c and Z_c' y_c where z_c = [1, x - x_mean], plus TSS.
    // Forming the full (k + 1) x (k + 1) centered normal matrix avoids both large-offset
    // ill-conditioning and any tiny residual non-orthogonality from floating-point mean rounding.
    let mut ztz_c = vec![0.0; p * p];
    let mut zty_c = vec![0.0; p];
    let mut tss = 0.0;
    let mut zc = vec![0.0; p];
    zc[0] = 1.0;
    for group in &groups {
        for &idx in &group.row_indices {
            let obs = &data.observations[idx];
            let yc = obs.y - y_mean;
            tss += yc * yc;
            for j in 0..k {
                zc[j + 1] = obs.x[j] - x_mean[j];
            }
            for r in 0..p {
                zty_c[r] += zc[r] * yc;
                for c in 0..=r {
                    ztz_c[r * p + c] += zc[r] * zc[c];
                }
            }
        }
    }
    mirror_lower_to_upper(p, &mut ztz_c);
    if !tss.is_finite()
        || ztz_c.iter().any(|v| !v.is_finite())
        || zty_c.iter().any(|v| !v.is_finite())
    {
        return Err(Error::out_of_range(
            "Pooled OLS normal equations overflowed binary64.",
        ));
    }

    let solver = solve_design_matrix(
        p,
        &ztz_c,
        "The pooled OLS design matrix is singular or collinear.",
        "The pooled OLS design matrix is too ill-conditioned for an accurate solution.",
    )?;
    let coef_c = solver.solve(&zty_c)?;
    let bread_c = solver.inverse();

    let mut intercept = y_mean + coef_c[0];
    for j in 0..k {
        intercept -= x_mean[j] * coef_c[j + 1];
    }
    let mut coefficients = Vec::with_capacity(p);
    coefficients.push(intercept);
    coefficients.extend_from_slice(&coef_c[1..]);
    if coefficients.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "A pooled OLS coefficient is not finite.",
        ));
    }

    let bread = transform_centered_covariance(k, bread_c, &x_mean)?;

    // Residuals, RSS, and entity cluster scores in the centered basis z_c = [1, x - x_mean].
    let mut rss = 0.0;
    let mut meat_c = vec![0.0; p * p];
    let mut score_c = vec![0.0; p];
    for group in &groups {
        score_c.fill(0.0);
        for &idx in &group.row_indices {
            let obs = &data.observations[idx];
            let yc = obs.y - y_mean;
            let mut yhat_c = coef_c[0];
            for j in 0..k {
                let d = obs.x[j] - x_mean[j];
                zc[j + 1] = d;
                yhat_c += d * coef_c[j + 1];
            }
            let resid = yc - yhat_c;
            rss += resid * resid;
            score_c[0] += resid;
            for j in 0..k {
                score_c[j + 1] += zc[j + 1] * resid;
            }
        }
        add_outer_product_lower(p, &score_c, &mut meat_c);
    }
    mirror_lower_to_upper(p, &mut meat_c);

    let residual_variance = rss / (df as f64);
    if !rss.is_finite() || !residual_variance.is_finite() {
        return Err(Error::out_of_range(
            "Pooled OLS residual variance is not finite.",
        ));
    }
    let covariance = scale_matrix(&bread, residual_variance)?;
    let cov_cl_centered = sandwich_product(p, bread_c, &meat_c)?;
    let clustered_covariance = transform_centered_covariance(k, &cov_cl_centered, &x_mean)?;
    let (standard_errors, t_stats) = se_and_t_stats(&coefficients, &covariance, p)?;
    let (clustered_standard_errors, clustered_t_stats) =
        se_and_t_stats(&coefficients, &clustered_covariance, p)?;
    let r_squared = if tss > 0.0 { 1.0 - rss / tss } else { 0.0 };

    Ok(PooledOlsEstimate {
        coefficients,
        standard_errors,
        clustered_standard_errors,
        t_stats,
        clustered_t_stats,
        covariance,
        clustered_covariance,
        r_squared,
        residual_variance,
        df,
        n_obs,
        n_entities,
        n_predictors: k,
    })
}

/// Fits a one-way entity fixed-effects (within) panel regression:
/// `y_{it} - ybar_i = (x_{it} - xbar_i)' beta + u_{it}`.
///
/// Adjusts degrees of freedom to `N - n - k` for the `n` absorbed entity intercepts, refuses
/// time-invariant predictors cleanly, recovers entity fixed effects `alpha_i = ybar_i - xbar_i' beta`,
/// and computes both classical and entity-clustered Arellano (1987) standard errors and covariances.
///
/// # Errors
///
/// Returns an error if:
/// - the panel data are invalid or `N <= n + k` (`ErrorKind::InvalidInput`);
/// - any predictor is time-invariant within entities or the demeaned design matrix is singular
///   or collinear (`ErrorKind::NotIdentified`);
/// - the demeaned design matrix is too ill-conditioned (`ErrorKind::InsufficientPrecision`);
/// - an intermediate sum, coefficient, entity effect, residual variance, or covariance entry
///   overflows binary64 (`ErrorKind::OutOfRange`).
pub fn fixed_effects(data: &PanelData) -> Result<FixedEffectsEstimate, Error> {
    if let Some((scaled, unit)) = scaled_outcomes(data) {
        let mut r = fixed_effects(&scaled)?;
        restore_units(
            unit,
            &mut [
                &mut r.coefficients,
                &mut r.standard_errors,
                &mut r.clustered_standard_errors,
                &mut r.entity_effects,
            ],
            &mut [
                &mut r.covariance,
                &mut r.clustered_covariance,
                std::slice::from_mut(&mut r.residual_variance),
            ],
        );
        return Ok(r);
    }
    let groups = build_entity_groups(data)?;
    let n_obs = data.observations.len();
    let n_entities = groups.len();
    let k = data.n_predictors;
    if n_obs <= n_entities + k {
        return Err(Error::invalid(
            "Fixed effects requires N > n_entities + k (positive within degrees of freedom).",
        ));
    }
    let df = n_obs - n_entities - k;

    // Detect predictors that are identically constant within every entity before mean subtraction.
    for j in 0..k {
        if is_time_invariant_exact(data, &groups, j) {
            return Err(Error::not_identified(
                "A predictor is time-invariant within entities and cannot be estimated by fixed effects.",
            ));
        }
    }

    // Build within cross-products X_tilde' X_tilde, X_tilde' y_tilde, and within TSS.
    let mut xtx = vec![0.0; k * k];
    let mut xty = vec![0.0; k];
    let mut sum_sq_raw = vec![0.0; k];
    let mut tss_within = 0.0;
    let mut xt = vec![0.0; k];
    for group in &groups {
        for &idx in &group.row_indices {
            let obs = &data.observations[idx];
            let yt = obs.y - group.y_mean;
            tss_within += yt * yt;
            for j in 0..k {
                sum_sq_raw[j] += obs.x[j] * obs.x[j];
                xt[j] = obs.x[j] - group.x_mean[j];
            }
            for r in 0..k {
                xty[r] += xt[r] * yt;
                for c in 0..=r {
                    xtx[r * k + c] += xt[r] * xt[c];
                }
            }
        }
    }
    mirror_lower_to_upper(k, &mut xtx);
    if !tss_within.is_finite()
        || xtx.iter().any(|v| !v.is_finite())
        || xty.iter().any(|v| !v.is_finite())
        || sum_sq_raw.iter().any(|v| !v.is_finite())
    {
        return Err(Error::out_of_range(
            "Fixed-effects within normal equations overflowed binary64.",
        ));
    }

    // Guard against time-invariant predictors that show tiny floating-point dust after demeaning.
    let roundoff_floor = 64.0 * (n_obs as f64) * f64::EPSILON * f64::EPSILON;
    for j in 0..k {
        if xtx[j * k + j] <= roundoff_floor * sum_sq_raw[j] {
            return Err(Error::not_identified(
                "A predictor has no within-entity variation and cannot be estimated by fixed effects.",
            ));
        }
    }

    let solver = solve_design_matrix(
        k,
        &xtx,
        "The fixed-effects within design matrix is singular or collinear.",
        "The fixed-effects within design matrix is too ill-conditioned for an accurate solution.",
    )?;
    let coefficients = solver.solve(&xty)?;
    let bread = solver.inverse();

    // Within residuals, RSS_within, and Arellano (1987) cluster scores s_i = sum_t x_tilde_{it} u_tilde_{it}.
    let mut rss = 0.0;
    let mut meat = vec![0.0; k * k];
    let mut score = vec![0.0; k];
    let mut entity_ids = Vec::with_capacity(n_entities);
    let mut entity_effects = Vec::with_capacity(n_entities);

    for group in &groups {
        score.fill(0.0);
        for &idx in &group.row_indices {
            let obs = &data.observations[idx];
            let yt = obs.y - group.y_mean;
            let mut yhat_t = 0.0;
            for j in 0..k {
                let x_tilde = obs.x[j] - group.x_mean[j];
                xt[j] = x_tilde;
                yhat_t += x_tilde * coefficients[j];
            }
            let resid = yt - yhat_t;
            rss += resid * resid;
            for j in 0..k {
                score[j] += xt[j] * resid;
            }
        }
        add_outer_product_lower(k, &score, &mut meat);

        let mut alpha_i = group.y_mean;
        for (&xm, &coef) in group.x_mean.iter().zip(&coefficients) {
            alpha_i -= xm * coef;
        }
        if !alpha_i.is_finite() {
            return Err(Error::out_of_range(
                "An estimated entity fixed effect is not finite.",
            ));
        }
        entity_ids.push(group.entity_id);
        entity_effects.push(alpha_i);
    }
    mirror_lower_to_upper(k, &mut meat);

    let residual_variance = rss / (df as f64);
    if !rss.is_finite() || !residual_variance.is_finite() {
        return Err(Error::out_of_range(
            "Fixed-effects residual variance is not finite.",
        ));
    }
    let covariance = scale_matrix(bread, residual_variance)?;
    let clustered_covariance = sandwich_product(k, bread, &meat)?;
    let (standard_errors, t_stats) = se_and_t_stats(&coefficients, &covariance, k)?;
    let (clustered_standard_errors, clustered_t_stats) =
        se_and_t_stats(&coefficients, &clustered_covariance, k)?;
    let r_squared = if tss_within > 0.0 {
        1.0 - rss / tss_within
    } else {
        0.0
    };

    Ok(FixedEffectsEstimate {
        coefficients,
        standard_errors,
        clustered_standard_errors,
        t_stats,
        clustered_t_stats,
        covariance,
        clustered_covariance,
        entity_ids,
        entity_effects,
        r_squared,
        residual_variance,
        df,
        n_obs,
        n_entities,
        n_predictors: k,
    })
}

/// Fits a one-way Swamy-Arora (1972, not opened) random-effects feasible GLS panel regression:
/// `y_{it} - theta_i ybar_i = (1 - theta_i) alpha + (x_{it} - theta_i xbar_i)' beta + e_{it}`.
///
/// Variance components are estimated as follows:
/// 1. Idiosyncratic error variance `sigma_e^2` from the within regression over time-varying
///    predictors (`RSS_within / (N - n - k_w)`).
/// 2. Entity random-effect variance `sigma_u^2` from the weighted between regression
///    (`P y` on `P Z`, weighting entity `i` by `T_i`, over the `k_b` predictors whose entity
///    means vary across entities). The estimate is
///    `sigma_u^2 = max(0, (q_2 - (n - k_b - 1) sigma_e^2) / c)`, where
///    `c = N - tr((Z_b' P Z_b)^(-1) sum_i T_i^2 zbar_{b,i} zbar_{b,i}')`. On balanced panels
///    (`T_i = T`), this reduces algebraically to
///    `max(0, RSS_between / (n - k_b - 1) - sigma_e^2 / T)`.
/// 3. Per-entity quasi-demeaning weights
///    `theta_i = 1 - sigma_e / sqrt(sigma_e^2 + T_i sigma_u^2)` and
///    `1 - theta_i = sigma_e / sqrt(sigma_e^2 + T_i sigma_u^2)` computed in overflow-safe,
///    cancellation-free form, followed by OLS on the quasi-demeaned system.
///
/// Returns both classical GLS and entity-clustered HC0 sandwich (Arellano 1987 form, as in
/// Croissant and Millo 2008) standard errors and covariances.
///
/// # Errors
///
/// Returns an error if:
/// - the panel data are invalid, `N <= k + 1`, within degrees of freedom `N - n - k_w <= 0`,
///   or between degrees of freedom `n - k_b - 1 <= 0` (`ErrorKind::InvalidInput`);
/// - the within, between, or GLS design matrix is singular or collinear, or
///   `sigma_e == 0` while `sigma_u > 0` so `theta_i = 1` absorbs the intercept
///   (`ErrorKind::NotIdentified`);
/// - a design matrix is too ill-conditioned or the Swamy-Arora variance-component denominator
///   `c` is not positive (`ErrorKind::InsufficientPrecision`);
/// - an intermediate sum, variance component, coefficient, residual variance, or covariance
///   entry overflows binary64 (`ErrorKind::OutOfRange`).
pub fn random_effects(data: &PanelData) -> Result<RandomEffectsEstimate, Error> {
    if let Some((scaled, unit)) = scaled_outcomes(data) {
        let mut r = random_effects(&scaled)?;
        restore_units(
            unit,
            &mut [
                &mut r.coefficients,
                &mut r.standard_errors,
                &mut r.clustered_standard_errors,
                std::slice::from_mut(&mut r.sigma_u),
                std::slice::from_mut(&mut r.sigma_e),
            ],
            &mut [
                &mut r.covariance,
                &mut r.clustered_covariance,
                std::slice::from_mut(&mut r.residual_variance),
            ],
        );
        return Ok(r);
    }
    let groups = build_entity_groups(data)?;
    let n_obs = data.observations.len();
    let n_entities = groups.len();
    let k = data.n_predictors;
    let p = k + 1;

    if n_obs <= p {
        return Err(Error::invalid(
            "Random effects requires more observations than parameters (N > k + 1).",
        ));
    }

    let first_y = data.observations[0].y;
    let y_is_constant = data.observations.iter().all(|obs| obs.y == first_y);
    let roundoff_floor = 64.0 * (n_obs as f64) * f64::EPSILON * f64::EPSILON;

    // Step 1: Within idiosyncratic variance sigma_e^2 on time-varying predictors.
    let varying_cols: Vec<usize> = (0..k)
        .filter(|&j| !is_time_invariant_exact(data, &groups, j))
        .collect();
    let k_w = varying_cols.len();
    if n_obs <= n_entities + k_w {
        return Err(Error::invalid(
            "Random effects requires positive within degrees of freedom (N > n_entities + k_within).",
        ));
    }
    let df_within = n_obs - n_entities - k_w;

    let rss_within = if k_w == 0 {
        if y_is_constant {
            0.0
        } else {
            let mut rss = 0.0;
            for group in &groups {
                for &idx in &group.row_indices {
                    let yt = data.observations[idx].y - group.y_mean;
                    rss += yt * yt;
                }
            }
            rss
        }
    } else {
        let mut xtx_w = vec![0.0; k_w * k_w];
        let mut xty_w = vec![0.0; k_w];
        let mut sum_sq_w = vec![0.0; k_w];
        let mut xt = vec![0.0; k_w];
        for group in &groups {
            for &idx in &group.row_indices {
                let obs = &data.observations[idx];
                let yt = obs.y - group.y_mean;
                for (a, &j) in varying_cols.iter().enumerate() {
                    sum_sq_w[a] += obs.x[j] * obs.x[j];
                    xt[a] = obs.x[j] - group.x_mean[j];
                }
                for r in 0..k_w {
                    xty_w[r] += xt[r] * yt;
                    for c in 0..=r {
                        xtx_w[r * k_w + c] += xt[r] * xt[c];
                    }
                }
            }
        }
        mirror_lower_to_upper(k_w, &mut xtx_w);

        if xtx_w.iter().any(|v| !v.is_finite())
            || xty_w.iter().any(|v| !v.is_finite())
            || sum_sq_w.iter().any(|v| !v.is_finite())
        {
            return Err(Error::out_of_range(
                "The within step of random effects overflowed binary64.",
            ));
        }

        for a in 0..k_w {
            if xtx_w[a * k_w + a] <= roundoff_floor * sum_sq_w[a] {
                return Err(Error::not_identified(
                    "The within step of random effects encountered a numerically time-invariant predictor.",
                ));
            }
        }

        let solver_w = solve_design_matrix(
            k_w,
            &xtx_w,
            "The within design matrix for random effects is singular or collinear.",
            "The within design matrix for random effects is too ill-conditioned.",
        )?;
        if y_is_constant {
            0.0
        } else {
            let beta_w = solver_w.solve(&xty_w)?;

            let mut rss = 0.0;
            for group in &groups {
                for &idx in &group.row_indices {
                    let obs = &data.observations[idx];
                    let yt = obs.y - group.y_mean;
                    let mut yhat_t = 0.0;
                    for (a, &j) in varying_cols.iter().enumerate() {
                        yhat_t += (obs.x[j] - group.x_mean[j]) * beta_w[a];
                    }
                    let resid = yt - yhat_t;
                    rss += resid * resid;
                }
            }
            rss
        }
    };
    let sigma_e2 = rss_within / (df_within as f64);
    if !rss_within.is_finite() || !sigma_e2.is_finite() {
        return Err(Error::out_of_range(
            "The within idiosyncratic variance estimate overflowed binary64.",
        ));
    }
    let sigma_e = sigma_e2.sqrt();

    // Step 2: Weighted between regression.
    // Z_b' P Z_b = sum_i T_i zbar_{b,i} zbar_{b,i}', Z_b' P y = sum_i T_i zbar_{b,i} ybar_i,
    // and M2 = sum_i T_i^2 zbar_{b,i} zbar_{b,i}'.
    // Filter out between-invariant predictors (such as a common time trend on a balanced panel),
    // mirroring Step 1 for time-invariant predictors, and compute residuals directly in
    // weighted-mean-centered coordinates to avoid catastrophic cancellation on large offsets.
    let n_f = n_obs as f64;
    let mut ybar_wmean = 0.0;
    let mut xbar_wmean = vec![0.0; k];
    for group in &groups {
        let t_i = group.row_indices.len() as f64;
        ybar_wmean += t_i * group.y_mean;
        for (xb, &xm) in xbar_wmean.iter_mut().zip(&group.x_mean) {
            *xb += t_i * xm;
        }
    }
    ybar_wmean /= n_f;
    for m in &mut xbar_wmean {
        *m /= n_f;
    }
    if !ybar_wmean.is_finite() || xbar_wmean.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "Random-effects weighted between means are not finite.",
        ));
    }

    let mut between_varying_cols = Vec::with_capacity(k);
    for (j, &xbar_j) in xbar_wmean.iter().enumerate().take(k) {
        if is_between_invariant_exact(&groups, j) {
            continue;
        }
        let mut b_ss = 0.0;
        let mut raw_ss = 0.0;
        for group in &groups {
            let t_i = group.row_indices.len() as f64;
            let d = group.x_mean[j] - xbar_j;
            b_ss += t_i * d * d;
            raw_ss += t_i * group.x_mean[j] * group.x_mean[j];
        }
        if !b_ss.is_finite() || !raw_ss.is_finite() {
            return Err(Error::out_of_range(
                "The between step of random effects overflowed binary64.",
            ));
        }
        if b_ss > roundoff_floor * raw_ss {
            between_varying_cols.push(j);
        }
    }
    let k_b = between_varying_cols.len();
    if n_entities <= k_b + 1 {
        return Err(Error::invalid(
            "Swamy-Arora random effects requires more entities than between parameters (n_entities > k_between + 1).",
        ));
    }

    let (q2, tr_term) = if k_b == 0 {
        let mut q2_acc = 0.0;
        let mut tr_acc = 0.0;
        for group in &groups {
            let t_i = group.row_indices.len() as f64;
            let yc = group.y_mean - ybar_wmean;
            q2_acc += t_i * yc * yc;
            tr_acc += (t_i * t_i) / n_f;
        }
        (if y_is_constant { 0.0 } else { q2_acc }, tr_acc)
    } else {
        let mut b_xtx = vec![0.0; k_b * k_b];
        let mut b_xty = vec![0.0; k_b];
        let mut xc = vec![0.0; k_b];
        for group in &groups {
            let t_i = group.row_indices.len() as f64;
            let yc = group.y_mean - ybar_wmean;
            for (a, &j) in between_varying_cols.iter().enumerate() {
                xc[a] = group.x_mean[j] - xbar_wmean[j];
            }
            for r in 0..k_b {
                b_xty[r] += t_i * xc[r] * yc;
                for c in 0..=r {
                    b_xtx[r * k_b + c] += t_i * xc[r] * xc[c];
                }
            }
        }
        mirror_lower_to_upper(k_b, &mut b_xtx);
        if b_xtx.iter().any(|v| !v.is_finite()) || b_xty.iter().any(|v| !v.is_finite()) {
            return Err(Error::out_of_range(
                "The between normal equations of random effects overflowed binary64.",
            ));
        }

        let solver_b = solve_design_matrix(
            k_b,
            &b_xtx,
            "The between design matrix for Swamy-Arora random effects is singular or collinear.",
            "The between design matrix for Swamy-Arora random effects is too ill-conditioned.",
        )?;
        let beta_b = solver_b.solve(&b_xty)?;
        let b_xtx_inv = solver_b.inverse();

        // Weighted between RSS directly in centered coordinates:
        //   resid_i = (ybar_i - ybar_wmean) - (xbar_{b,i} - xbar_{b,wmean})' beta_b
        // and exact trace tr((Z_b' P Z_b)^(-1) sum_i T_i^2 zbar_{b,i} zbar_{b,i}').
        let mut q2_acc = 0.0;
        let mut tr_acc = 0.0;
        for group in &groups {
            let t_i = group.row_indices.len() as f64;
            let mut pred_c = 0.0;
            for (a, &j) in between_varying_cols.iter().enumerate() {
                let d = group.x_mean[j] - xbar_wmean[j];
                xc[a] = d;
                pred_c += d * beta_b[a];
            }
            let resid = (group.y_mean - ybar_wmean) - pred_c;
            q2_acc += t_i * resid * resid;

            // t_i^2 * z_c' (Z_c' P Z_c)^(-1) z_c = t_i^2 * (1/N + xc' (X_c' P X_c)^(-1) xc)
            let mut quad_xc = 0.0;
            for r in 0..k_b {
                let mut row_dot = 0.0;
                for c in 0..k_b {
                    row_dot += b_xtx_inv[r * k_b + c] * xc[c];
                }
                quad_xc += xc[r] * row_dot;
            }
            tr_acc += (t_i * t_i) * (1.0 / n_f + quad_xc);
        }
        (if y_is_constant { 0.0 } else { q2_acc }, tr_acc)
    };

    if !q2.is_finite() || !tr_term.is_finite() {
        return Err(Error::out_of_range(
            "The between variance-component step of random effects overflowed binary64.",
        ));
    }

    let c_denom = n_f - tr_term;
    if !c_denom.is_finite() || c_denom <= 0.0 {
        return Err(Error::precision(
            "The Swamy-Arora variance-component denominator is not positive.",
        ));
    }
    let df_between = (n_entities - k_b - 1) as f64;
    let sigma_u2_raw = (q2 - df_between * sigma_e2) / c_denom;
    if !sigma_u2_raw.is_finite() {
        return Err(Error::out_of_range(
            "The Swamy-Arora random-effect variance estimate is not finite.",
        ));
    }
    let sigma_u2 = if sigma_u2_raw > 0.0 {
        sigma_u2_raw
    } else {
        0.0
    };
    let sigma_u = sigma_u2.sqrt();

    if sigma_e2 == 0.0 && sigma_u2 > 0.0 {
        return Err(Error::not_identified(
            "Idiosyncratic error variance is zero while random-effect variance is positive; GLS theta = 1 absorbs the intercept.",
        ));
    }

    // Step 3: Per-entity quasi-demeaning weights theta_i and (1 - theta_i) in overflow-safe,
    // cancellation-free form: using sigma_e * root_b avoids squaring into sigma_e2 * b, and
    // storing 1 - theta_i = sigma_e / root_b preserves full precision when sigma_u >> sigma_e.
    let mut entity_ids = Vec::with_capacity(n_entities);
    let mut thetas = Vec::with_capacity(n_entities);
    let mut one_minus_thetas = Vec::with_capacity(n_entities);
    for group in &groups {
        let t_i = group.row_indices.len() as f64;
        let (theta_i, one_minus_theta) = if sigma_u2 == 0.0 {
            (0.0, 1.0)
        } else {
            let b = sigma_e2 + t_i * sigma_u2;
            if !b.is_finite() {
                return Err(Error::out_of_range(
                    "The Swamy-Arora variance combination sigma_e^2 + T_i sigma_u^2 overflowed binary64.",
                ));
            }
            let root_b = b.sqrt();
            let denom = b + sigma_e * root_b;
            if !denom.is_finite() || denom <= 0.0 {
                return Err(Error::out_of_range(
                    "The Swamy-Arora theta denominator is not finite.",
                ));
            }
            ((t_i * sigma_u2) / denom, sigma_e / root_b)
        };
        entity_ids.push(group.entity_id);
        thetas.push(theta_i);
        one_minus_thetas.push(one_minus_theta);
    }
    let common_theta = if data.balanced { Some(thetas[0]) } else { None };

    // Step 4: Quasi-demeaned GLS regression:
    // y*_{it} = (y_{it} - ybar_i) + (1 - theta_i) ybar_i
    // z*_{it} = [1 - theta_i, (x_{it} - xbar_i) + (1 - theta_i) xbar_i]
    // Shift predictors by weighted mean mu_x so the transformed intercept column (1 - theta_i)
    // is orthogonal to the shifted slope columns:
    //   mu_x = (sum_i T_i (1 - theta_i)^2 xbar_i) / (sum_i T_i (1 - theta_i)^2).
    let mut w_sum = 0.0;
    let mut mu_x = vec![0.0; k];
    for (g_idx, group) in groups.iter().enumerate() {
        let t_i = group.row_indices.len() as f64;
        let one_minus_theta = one_minus_thetas[g_idx];
        let w_i = t_i * one_minus_theta * one_minus_theta;
        w_sum += w_i;
        for (mx, &xm) in mu_x.iter_mut().zip(&group.x_mean) {
            *mx += w_i * xm;
        }
    }
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Err(Error::not_identified(
            "The GLS transformed intercept column vanishes; random effects cannot identify an intercept.",
        ));
    }
    for m in &mut mu_x {
        *m /= w_sum;
    }
    if mu_x.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "The GLS weighted predictor shift is not finite.",
        ));
    }

    // Form full (k + 1) x (k + 1) shifted normal matrix Z_c*' Z_c* so conditioning is preserved
    // without dropping tiny floating-point off-diagonal rounding terms.
    let mut ztz_gls = vec![0.0; p * p];
    let mut zty_gls = vec![0.0; p];
    let mut y_star_sum = 0.0;
    let mut zc = vec![0.0; p];

    for (g_idx, group) in groups.iter().enumerate() {
        let one_minus_theta = one_minus_thetas[g_idx];
        zc[0] = one_minus_theta;
        for &idx in &group.row_indices {
            let obs = &data.observations[idx];
            let y_star = (obs.y - group.y_mean) + one_minus_theta * group.y_mean;
            y_star_sum += y_star;
            for j in 0..k {
                zc[j + 1] =
                    (obs.x[j] - group.x_mean[j]) + one_minus_theta * (group.x_mean[j] - mu_x[j]);
            }
            for r in 0..p {
                zty_gls[r] += zc[r] * y_star;
                for c in 0..=r {
                    ztz_gls[r * p + c] += zc[r] * zc[c];
                }
            }
        }
    }
    mirror_lower_to_upper(p, &mut ztz_gls);
    if !y_star_sum.is_finite()
        || ztz_gls.iter().any(|v| !v.is_finite())
        || zty_gls.iter().any(|v| !v.is_finite())
    {
        return Err(Error::out_of_range(
            "Random-effects GLS normal equations overflowed binary64.",
        ));
    }

    let solver_gls = solve_design_matrix(
        p,
        &ztz_gls,
        "The random-effects GLS design matrix is singular or collinear.",
        "The random-effects GLS design matrix is too ill-conditioned for an accurate solution.",
    )?;
    let coef_c = solver_gls.solve(&zty_gls)?;
    let bread_c = solver_gls.inverse();
    let bread = transform_centered_covariance(k, bread_c, &mu_x)?;

    let (coefficients, rss_star, tss_star, meat_c) = if y_is_constant {
        let mut coeffs = vec![0.0; p];
        coeffs[0] = first_y;
        (coeffs, 0.0, 0.0, vec![0.0; p * p])
    } else {
        let mut intercept = coef_c[0];
        for j in 0..k {
            intercept -= mu_x[j] * coef_c[j + 1];
        }
        let mut coeffs = Vec::with_capacity(p);
        coeffs.push(intercept);
        coeffs.extend_from_slice(&coef_c[1..]);
        if coeffs.iter().any(|v| !v.is_finite()) {
            return Err(Error::out_of_range(
                "A random-effects GLS coefficient is not finite.",
            ));
        }

        // GLS residuals, RSS*, TSS*, and entity-clustered Arellano scores in the shifted basis.
        let y_star_mean = y_star_sum / n_f;
        let mut rss_s = 0.0;
        let mut tss_s = 0.0;
        let mut meat = vec![0.0; p * p];
        let mut score_c = vec![0.0; p];

        for (g_idx, group) in groups.iter().enumerate() {
            let one_minus_theta = one_minus_thetas[g_idx];
            score_c.fill(0.0);
            for &idx in &group.row_indices {
                let obs = &data.observations[idx];
                let y_star = (obs.y - group.y_mean) + one_minus_theta * group.y_mean;
                let dy_star = y_star - y_star_mean;
                tss_s += dy_star * dy_star;

                let mut yhat_star = one_minus_theta * coef_c[0];
                for j in 0..k {
                    let x_shift = (obs.x[j] - group.x_mean[j])
                        + one_minus_theta * (group.x_mean[j] - mu_x[j]);
                    zc[j + 1] = x_shift;
                    yhat_star += x_shift * coef_c[j + 1];
                }
                let resid = y_star - yhat_star;
                rss_s += resid * resid;

                score_c[0] += one_minus_theta * resid;
                for j in 0..k {
                    score_c[j + 1] += zc[j + 1] * resid;
                }
            }
            add_outer_product_lower(p, &score_c, &mut meat);
        }
        mirror_lower_to_upper(p, &mut meat);
        (coeffs, rss_s, tss_s, meat)
    };

    let df = n_obs - p;
    let residual_variance = rss_star / (df as f64);
    if !rss_star.is_finite() || !tss_star.is_finite() || !residual_variance.is_finite() {
        return Err(Error::out_of_range(
            "Random-effects GLS residual variance is not finite.",
        ));
    }
    let covariance = scale_matrix(&bread, residual_variance)?;
    let cov_cl_centered = sandwich_product(p, bread_c, &meat_c)?;
    let clustered_covariance = transform_centered_covariance(k, &cov_cl_centered, &mu_x)?;
    let (standard_errors, t_stats) = se_and_t_stats(&coefficients, &covariance, p)?;
    let (clustered_standard_errors, clustered_t_stats) =
        se_and_t_stats(&coefficients, &clustered_covariance, p)?;
    let r_squared = if tss_star > 0.0 {
        1.0 - rss_star / tss_star
    } else {
        0.0
    };

    Ok(RandomEffectsEstimate {
        coefficients,
        standard_errors,
        clustered_standard_errors,
        t_stats,
        clustered_t_stats,
        covariance,
        clustered_covariance,
        sigma_u,
        sigma_e,
        entity_ids,
        thetas,
        common_theta,
        r_squared,
        residual_variance,
        df,
        n_obs,
        n_entities,
        n_predictors: k,
    })
}

/// Computes the Hausman (1978) specification test comparing fixed-effects and random-effects
/// slope estimates on the `k` common time-varying predictors:
/// `H = (b_fe - b_re)' (V_fe - V_re)^(-1) (b_fe - b_re) ~ chi2(k)`.
///
/// Uses each estimator's own residual variance in `V_fe` and `V_re` (matching R `plm::phtest`),
/// so in finite samples `V_fe - V_re` can be non-positive-definite, in which case this function
/// refuses rather than returning a negative statistic.
///
/// The upper-tail p-value `P(chi2_k >= H)` is evaluated in pure Rust via the regularized upper
/// incomplete gamma function `Q(k / 2, H / 2)`.
///
/// # Errors
///
/// Returns an error if:
/// - `fe` and `re` do not match in `n_predictors`, `n_obs`, or `n_entities`, or have
///   inconsistent, non-finite, or negative-variance diagonal entries (`ErrorKind::InvalidInput`);
/// - the covariance difference `V_fe - V_re` is not positive definite or is singular
///   (`ErrorKind::NotIdentified`), rather than silently returning a negative chi-square value;
/// - `V_fe - V_re` is too ill-conditioned for a reliable inversion
///   (`ErrorKind::InsufficientPrecision`);
/// - an intermediate difference, linear solve, or the test statistic overflows binary64
///   (`ErrorKind::OutOfRange`).
/// - `NotConvergent` if the chi-square tail calculation exhausts its iterations.
pub fn hausman_test(
    fe: &FixedEffectsEstimate,
    re: &RandomEffectsEstimate,
) -> Result<HausmanTest, Error> {
    let k = fe.n_predictors;
    if k == 0 || k > MAX_PREDICTORS {
        return Err(Error::invalid(
            "Hausman test requires between 1 and 63 predictors.",
        ));
    }
    if re.n_predictors != k || fe.n_obs != re.n_obs || fe.n_entities != re.n_entities {
        return Err(Error::invalid(
            "Fixed-effects and random-effects estimates must come from panels with matching dimensions.",
        ));
    }
    let p = k + 1;
    if fe.coefficients.len() != k
        || fe.covariance.len() != k * k
        || re.coefficients.len() != p
        || re.covariance.len() != p * p
    {
        return Err(Error::invalid(
            "Fixed-effects or random-effects estimate has inconsistent coefficient or covariance dimensions.",
        ));
    }
    if fe.coefficients.iter().any(|v| !v.is_finite())
        || fe.covariance.iter().any(|v| !v.is_finite())
        || re.coefficients.iter().any(|v| !v.is_finite())
        || re.covariance.iter().any(|v| !v.is_finite())
    {
        return Err(Error::invalid(
            "Fixed-effects and random-effects coefficients and covariances must be finite.",
        ));
    }
    for j in 0..k {
        if fe.covariance[j * k + j] < 0.0 {
            return Err(Error::invalid(
                "Fixed-effects covariance diagonal variances must be nonnegative.",
            ));
        }
    }
    for j in 0..p {
        if re.covariance[j * p + j] < 0.0 {
            return Err(Error::invalid(
                "Random-effects covariance diagonal variances must be nonnegative.",
            ));
        }
    }

    let mut diff = Vec::with_capacity(k);
    for j in 0..k {
        let d = fe.coefficients[j] - re.coefficients[j + 1];
        if !d.is_finite() {
            return Err(Error::out_of_range(
                "A Hausman coefficient difference is not finite.",
            ));
        }
        diff.push(d);
    }

    let v_re = re.slope_covariance();
    let mut v_diff = vec![0.0; k * k];
    for r in 0..k {
        for c in 0..=r {
            // Symmetrize explicitly so the lower triangle and mirrored upper triangle agree bit for bit.
            let fe_rc = 0.5 * (fe.covariance[r * k + c] + fe.covariance[c * k + r]);
            let re_rc = 0.5 * (v_re[r * k + c] + v_re[c * k + r]);
            let d = fe_rc - re_rc;
            if !d.is_finite() {
                return Err(Error::out_of_range(
                    "A Hausman covariance difference entry is not finite.",
                ));
            }
            v_diff[r * k + c] = d;
            v_diff[c * k + r] = d;
        }
    }

    let solver = match cholesky::solver(k, &v_diff) {
        Ok(s) => s,
        Err(e)
            if e == cholesky::NOT_POSITIVE_DIAGONAL
                || e == cholesky::NOT_POSITIVE_DEFINITE
                || e == cholesky::BELOW_FLOOR =>
        {
            return Err(Error::not_identified(
                "The Hausman covariance difference (V_fe - V_re) is not positive definite.",
            ));
        }
        Err(e) if e == cholesky::TOO_ILL_CONDITIONED => {
            return Err(Error::precision(
                "The Hausman covariance difference (V_fe - V_re) is too ill-conditioned for a reliable chi-square test.",
            ));
        }
        Err(e) => return Err(e),
    };

    let w = solver.solve(&diff)?;
    let mut statistic = 0.0;
    for j in 0..k {
        statistic += diff[j] * w[j];
    }
    if !statistic.is_finite() {
        return Err(Error::out_of_range(
            "The Hausman test statistic is not finite.",
        ));
    }
    if statistic < 0.0 {
        return Err(Error::not_identified(
            "The Hausman covariance difference (V_fe - V_re) is not positive definite.",
        ));
    }

    let p_value = chi_square_survival(statistic, k)?;
    Ok(HausmanTest {
        statistic,
        df: k,
        p_value,
        diff,
        diff_covariance: v_diff,
    })
}

/// Convenience wrapper that fits both [`fixed_effects`] and [`random_effects`] on `data` and
/// runs [`hausman_test`].
///
/// # Errors
///
/// Returns any error produced by [`fixed_effects`], [`random_effects`], or [`hausman_test`].
pub fn hausman_test_panel(data: &PanelData) -> Result<HausmanTest, Error> {
    if let Some((scaled, unit)) = scaled_outcomes(data) {
        let mut h = hausman_test_panel(&scaled)?;
        restore_units(unit, &mut [&mut h.diff], &mut [&mut h.diff_covariance]);
        return Ok(h);
    }
    let fe = fixed_effects(data)?;
    let re = random_effects(data)?;
    hausman_test(&fe, &re)
}

// ---------------------------------------------------------------------------
// Internal validation, entity grouping, and linear algebra helpers
// ---------------------------------------------------------------------------

struct EntityGroup {
    entity_id: usize,
    row_indices: Vec<usize>,
    y_mean: f64,
    x_mean: Vec<f64>,
}

fn validate_observations(
    observations: &[PanelObservation],
) -> Result<(Vec<usize>, Vec<usize>, usize, bool), Error> {
    if observations.is_empty() {
        return Err(Error::invalid("Panel data must not be empty."));
    }
    let k = observations[0].x.len();
    if k == 0 {
        return Err(Error::invalid(
            "Panel data must have at least one predictor (k >= 1).",
        ));
    }
    if k > MAX_PREDICTORS {
        return Err(Error::invalid(
            "Panel data may have at most 63 predictors (excluding the intercept).",
        ));
    }

    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for obs in observations {
        if !obs.y.is_finite() {
            return Err(Error::invalid("All outcome values y must be finite."));
        }
        if obs.x.len() != k {
            return Err(Error::invalid(
                "All observations must have the same number of predictors.",
            ));
        }
        if obs.x.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("All predictor values x must be finite."));
        }
        *counts.entry(obs.entity_id).or_insert(0) += 1;
    }

    let n_entities = counts.len();
    if n_entities < 2 {
        return Err(Error::invalid(
            "Panel data must contain at least 2 distinct entities.",
        ));
    }
    if observations.len() <= k + 1 {
        return Err(Error::invalid(
            "Panel data must have more observations than parameters (N > k + 1).",
        ));
    }

    let entity_ids: Vec<usize> = counts.keys().copied().collect();
    let entity_counts: Vec<usize> = counts.values().copied().collect();
    let first_count = entity_counts[0];
    let balanced = entity_counts.iter().all(|&c| c == first_count);

    Ok((entity_ids, entity_counts, k, balanced))
}

fn build_entity_groups(data: &PanelData) -> Result<Vec<EntityGroup>, Error> {
    // Re-validate so deserialized PanelData cannot violate internal invariants.
    let (entity_ids, entity_counts, k, balanced) = validate_observations(&data.observations)?;
    if data.n_predictors != k
        || data.entity_ids != entity_ids
        || data.entity_counts != entity_counts
        || data.balanced != balanced
    {
        return Err(Error::invalid(
            "PanelData metadata is inconsistent with its observations.",
        ));
    }

    let mut by_entity: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, obs) in data.observations.iter().enumerate() {
        by_entity.entry(obs.entity_id).or_default().push(idx);
    }

    let mut groups = Vec::with_capacity(by_entity.len());
    for (entity_id, row_indices) in by_entity {
        let t_f = row_indices.len() as f64;
        let mut y_mean = 0.0;
        let mut x_mean = vec![0.0; k];
        for &idx in &row_indices {
            let obs = &data.observations[idx];
            y_mean += obs.y;
            for (xm, &xj) in x_mean.iter_mut().zip(&obs.x) {
                *xm += xj;
            }
        }
        y_mean /= t_f;
        for m in &mut x_mean {
            *m /= t_f;
        }
        if !y_mean.is_finite() || x_mean.iter().any(|v| !v.is_finite()) {
            return Err(Error::out_of_range("An entity mean overflowed binary64."));
        }
        groups.push(EntityGroup {
            entity_id,
            row_indices,
            y_mean,
            x_mean,
        });
    }
    Ok(groups)
}

fn is_time_invariant_exact(data: &PanelData, groups: &[EntityGroup], col: usize) -> bool {
    for group in groups {
        let first = data.observations[group.row_indices[0]].x[col];
        for &idx in &group.row_indices[1..] {
            if data.observations[idx].x[col] != first {
                return false;
            }
        }
    }
    true
}

fn is_between_invariant_exact(groups: &[EntityGroup], col: usize) -> bool {
    let first = groups[0].x_mean[col];
    groups[1..].iter().all(|g| g.x_mean[col] == first)
}

fn solve_design_matrix(
    n: usize,
    a: &[f64],
    singular_msg: &'static str,
    ill_cond_msg: &'static str,
) -> Result<cholesky::Solver, Error> {
    match cholesky::solver(n, a) {
        Ok(s) => Ok(s),
        Err(e)
            if e == cholesky::NOT_POSITIVE_DIAGONAL
                || e == cholesky::NOT_POSITIVE_DEFINITE
                || e == cholesky::BELOW_FLOOR =>
        {
            Err(Error::not_identified(singular_msg))
        }
        Err(e) if e == cholesky::TOO_ILL_CONDITIONED => Err(Error::precision(ill_cond_msg)),
        Err(e) => Err(e),
    }
}

fn mirror_lower_to_upper(n: usize, a: &mut [f64]) {
    for r in 0..n {
        for c in 0..r {
            a[c * n + r] = a[r * n + c];
        }
    }
}

fn add_outer_product_lower(n: usize, v: &[f64], out: &mut [f64]) {
    for r in 0..n {
        let vr = v[r];
        for c in 0..=r {
            out[r * n + c] += vr * v[c];
        }
    }
}

fn scale_matrix(a: &[f64], scalar: f64) -> Result<Vec<f64>, Error> {
    let mut out = Vec::with_capacity(a.len());
    for &v in a {
        let prod = v * scalar;
        if !prod.is_finite() {
            return Err(Error::out_of_range(
                "A covariance matrix entry is not finite.",
            ));
        }
        out.push(prod);
    }
    Ok(out)
}

/// Maps a `(k + 1) x (k + 1)` covariance matrix `V_c` from the shifted basis `(x - shift)`
/// back to the unshifted basis `x` via `T V_c T'` where `T = [[1, -shift'], [0, I_k]]`.
fn transform_centered_covariance(
    k: usize,
    cov_c: &[f64],
    shift: &[f64],
) -> Result<Vec<f64>, Error> {
    let p = k + 1;
    let v00 = cov_c[0];

    let mut v11_mu = vec![0.0; k];
    for r in 0..k {
        let mut s = 0.0;
        for c in 0..k {
            s += cov_c[(r + 1) * p + (c + 1)] * shift[c];
        }
        v11_mu[r] = s;
    }

    let mut mu_v01 = 0.0;
    let mut mu_v11_mu = 0.0;
    for j in 0..k {
        mu_v01 += shift[j] * cov_c[(j + 1) * p];
        mu_v11_mu += shift[j] * v11_mu[j];
    }

    let mut out = vec![0.0; p * p];
    out[0] = v00 - 2.0 * mu_v01 + mu_v11_mu;
    for j in 0..k {
        let off = cov_c[(j + 1) * p] - v11_mu[j];
        out[(j + 1) * p] = off;
        out[j + 1] = off;
    }
    for r in 0..k {
        for c in 0..k {
            out[(r + 1) * p + (c + 1)] = cov_c[(r + 1) * p + (c + 1)];
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "A transformed covariance matrix entry is not finite.",
        ));
    }
    Ok(out)
}

/// Computes the symmetric sandwich `B * M * B` for symmetric `n x n` matrices `B` and `M`.
fn sandwich_product(n: usize, bread: &[f64], meat: &[f64]) -> Result<Vec<f64>, Error> {
    let mut bm = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            let mut sum = 0.0;
            for l in 0..n {
                sum += bread[r * n + l] * meat[l * n + c];
            }
            bm[r * n + c] = sum;
        }
    }
    let mut out = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..=r {
            let mut sum = 0.0;
            for l in 0..n {
                sum += bm[r * n + l] * bread[l * n + c];
            }
            if !sum.is_finite() {
                return Err(Error::out_of_range(
                    "An entity-clustered covariance entry is not finite.",
                ));
            }
            out[r * n + c] = sum;
            out[c * n + r] = sum;
        }
    }
    Ok(out)
}

fn se_and_t_stats(
    coefficients: &[f64],
    covariance: &[f64],
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let mut se = Vec::with_capacity(n);
    let mut t_stats = Vec::with_capacity(n);
    for j in 0..n {
        let var = covariance[j * n + j];
        if !var.is_finite() {
            return Err(Error::out_of_range("A variance estimate is not finite."));
        }
        let s = if var > 0.0 { var.sqrt() } else { 0.0 };
        let t = if s > 0.0 {
            coefficients[j] / s
        } else if coefficients[j] == 0.0 {
            0.0
        } else if coefficients[j] > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
        se.push(s);
        t_stats.push(t);
    }
    Ok((se, t_stats))
}

fn extract_slope_block(cov: &[f64], k: usize) -> Vec<f64> {
    let Some(p) = k.checked_add(1) else {
        return Vec::new();
    };
    let Some(expected) = p.checked_mul(p) else {
        return Vec::new();
    };
    if cov.len() != expected {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(k * k);
    for r in 0..k {
        for c in 0..k {
            out.push(cov[(r + 1) * p + (c + 1)]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust chi-square upper-tail survival function Q(df / 2, x / 2)
// ---------------------------------------------------------------------------

/// Computes `ln(Gamma(df / 2))` for a positive integer `df` using direct summation.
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

/// Evaluates the regularized upper incomplete gamma function `Q(df / 2, statistic / 2)`,
/// which equals the chi-square upper-tail probability `P(chi2_df >= statistic)`.
///
/// Uses the positive-term power series for `P(a, x)` when `x < a + 1` (then `Q = 1 - P`)
/// and Legendre's continued fraction via modified Lentz's algorithm for `Q(a, x)` directly
/// when `x >= a + 1`.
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

    const MAX_ITER: usize = 2000;
    const REL_TOL: f64 = 1e-15;

    if x < a + 1.0 {
        // Power series for P(a, x): sum_{n=0}^inf x^n / (a (a+1) ... (a+n)).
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
        // Legendre continued fraction for Q(a, x) via modified Lentz's algorithm.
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
    fn chi_square_survival_exact_cases() {
        // df = 2: Q(1, x/2) = exp(-x/2) exactly.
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
        // df = 1: Q(1/2, h/2) = erfc(sqrt(h/2)); at h = 3.841458820694124, p = 0.05.
        let p1 = chi_square_survival(3.841458820694124, 1).unwrap();
        assert!((p1 - 0.05).abs() < 1e-14, "df=1 p={p1}");
        // df = 4: Q(2, x) = (1 + x) * exp(-x).
        for &h in &[0.1, 3.0, 9.487729036781154, 40.0] {
            let x = 0.5 * h;
            let got = chi_square_survival(h, 4).unwrap();
            let exact = (1.0 + x) * (-x).exp();
            let rel = (got - exact).abs() / exact;
            assert!(rel < 1e-14, "df=4 h={h}: got={got}, exact={exact}");
        }
    }
}
