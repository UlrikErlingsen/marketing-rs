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
//!   the transformation of Croissant and Millo (2008, equation (6)), with this crate's variance-component
//!   estimate, whose derivation from Swamy and Arora is not checked against their article.
//! - [`hausman_test`] and [`hausman_test_panel`]: The Hausman (1978) specification test comparing
//!   the fixed-effects and random-effects slope estimators on common time-varying predictors,
//!   `H = (b_fe - b_re)' (V_fe - V_re)^(-1) (b_fe - b_re)`, where both covariances use the residual variance of
//!   fixed effects, with a numerical upper-tail chi-square p-value `Q(df / 2, H / 2)`.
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
//! - A perfect fit requires one plane through the stored rows. Fixed effects allow a
//!   separate level per entity. A clustered error is zero when each entity contributes
//!   zero to that coefficient after solving the normal equations. These checks use
//!   two prime moduli. A false zero requires a nonzero numerator divisible by both,
//!   whose product exceeds `2^123`. Variation is measured after removing levels,
//!   so a large common offset alone does not disqualify a predictor.
//! - Near the condition limit of `1e10`, rounding can cost about two parts
//!   per million in a fitted slope, even with well measured inputs.
//! - The fit uses about 32 digits for residuals. If a verified nonzero residual norm
//!   or fitted term is within `1e-26` of the largest sum of absolute terms in a row,
//!   the fit can return `InsufficientPrecision`. For an intercept the levels also count.
//!   A nonzero clustered error too small to keep a positive variance
//!   also gives this error. Tiny clustered errors on near-perfect decimal
//!   lines can lose all relative accuracy, even at about `1e-15` of the
//!   classical error.
//! - With zero standard error the t-statistic is zero for a zero coefficient and
//!   signed infinity otherwise. Infinite values round-trip through JSON as signed `f64::MAX`.
//!   Such an error comes from the formula and is no evidence of a relation: a few rows can fit
//!   perfectly [by chance](crate#how-far-to-trust-a-small-sample).
//!   Decimals such as 13.80 count as they are stored, so rows that fit perfectly on paper leave tiny
//!   errors of rounding in place of zeros. Those are no evidence either.
//! - All symmetric positive definite linear systems are solved by the crate's checked
//!   Cholesky solver, which enforces a maximum scaled condition number of `1e10` and a maximum
//!   matrix order of 64 (so `k <= 63` predictors excluding the intercept).
//!
//! # Few entities
//!
//! What counts is how many entities stand on each side of a comparison, not how many rows. The
//! clustered error has no correction for few entities. Take a predictor without any effect that starts in 2 of 20
//! stores, next to one for the weeks after the start in every store. Its t-statistic was beyond the limit of
//! Student's t at 5% in 26 of 100 simulated panels, and in 6 with 10 stores: see
//! [Rows that belong together](crate#rows-that-belong-together). The classical error takes every row for
//! an independent one, and its t-statistic was beyond the limit for its own `df` in 35 of 100 for either. When a
//! predictor moves in every entity, few entities are too few as well: with 10 of them over four periods, the
//! clustered t-statistic was beyond the limit in 8 of 100 simulated panels, for each of the three fits.
//!
//! With a single store on one side, no error here shows how much stores differ.
//! [`experiment::difference_in_differences`](crate::experiment::difference_in_differences) refuses that
//! case with `ClusterCr1`; the functions of this module cannot see which predictor is a treatment.
//!
//! The Hausman test relies on many entities as well. Where both estimators are right, its p-value was below 0.05 in
//! about 8% of simulated panels of 10 entities over five periods, and in about 6% with 30 and 5% with 80 entities. A
//! campaign that all entities ran in the same periods did not change these shares.
//!
//! # What the data must be like
//!
//! - Periods must not have shocks that all entities share, such as a holiday. They tie the entities together, and
//!   clusters by entity do not see it, so that every error here can be too small. Give a predictor for each such period,
//!   and compare with entities that had no campaign in the same periods.
//! - In [`pooled_ols`] and [`random_effects`] a predictor must not follow the level of the entity. If large stores also
//!   spend more, both credit the spending with the size of the store. Use [`fixed_effects`] then;
//!   [`hausman_test_panel`] can show the difference.
//!
//! # Predictor precision
//!
//! Round a calculated predictor to its intended decimals before fitting,
//! especially after subtraction or conversion from single precision.
//! Rounding alone does not make a predictor vary:
//!
//! - A column with a value that is not a whole number is constant when all
//!   its values lie within `1e-12` of the largest one in magnitude. A fixed
//!   discount calculated as one price less another is an example. A column
//!   of whole numbers up to `2^53` is constant only when all are equal.
//! - A column is constant within groups when that holds in every group; whether it is one of whole
//!   numbers is asked of the full column. If it has a value that is not a whole number, a largest
//!   range within a group of at most `1e-11` of the range of the full column counts as constant
//!   too.
//! - Group means agree when four last places on each side of the stored values
//!   explain their differences. Whole numbers and values with 12 trailing zero
//!   bits are taken as exact there. If the column has a value that is not a
//!   whole number, means within `1e-11` of the range of the full column agree
//!   too.
//!
//! The first point holds wherever the crate divides by the spread of a column, estimates a slope,
//! weight, loading or similarity for it. It holds for outcomes as well as
//! predictors, and for a part of a column: an arm, a cluster, an entity or a cell. The part is judged by
//! its own rows. Such a column or part gets the answer or the refusal of equal numbers:
//!
//! - predictors in the regressions of this module, `driver`, `pricing`, `reach`, `logistic` and
//!   `discrete_choice`;
//! - items, attributes, features and ratings in `measure`, `positioning`, `conjoint`,
//!   `clustering` and the adjusted cosine of `recommend`;
//! - outcomes in the regressions of this module, also within each entity, in `driver` with its two
//!   decompositions and in the demand fits of `pricing`, and the shares of each origin or brand in `reach`;
//! - values, weights and residuals in `tracking`, and losses in `recommend::ips_ranking_evaluation`;
//! - spends, sales and anchors in the calibrations of `allocation` and `customer_equity`, and
//!   price steps in `pricing::gabor_granger`;
//! - series in `bass`, `ets`, `changepoint` and `forecast_accuracy`;
//! - both series in `geo_experiment::time_based_regression`, control series in `synthetic_did`, spends in
//!   `experiment::incremental_roas` and wave scores in `tracking::cochran_armitage_trend`.
//!
//! The tests of [`experiment`](crate::experiment#when-an-error-is-zero) use this rule for calculated
//! outcomes and covariates and compare typed decimals exactly. They and `tracking` leave numbers that are all
//! above `2^53` as stored: these have no decimals that could be rounded.
//!
//! Ranks, groups, counts and limits follow the numbers [as stored](crate#numbers-as-stored).
//!
//! ## Effects of zero
//!
//! In a balanced design an outcome can vary and still be unrelated to every predictor. A share of the
//! explained variance and the direction of a slope would then divide one rounding by another. There is no effect when
//! rounding explains two things: the cross product of the centered outcome with every predictor, and the one with the
//! fitted values. Two predictors that move together can each show next to nothing while their difference explains
//! the outcome. The shares, the direction and `R^2` are then zero.
//!
//! Whole numbers up to `2^53`, and columns of numbers typed with the same few decimals, count as they are on paper: any
//! effect counts there. In another column rounding can have moved each value that is not stored exactly:
//!
//! - `driver::johnson_relative_weights`, `driver::shapley_r_squared` and `positioning::fit_preference_vectors`
//!   allow for `5e-13` of the value, times the distance from the mean of the value it is multiplied by.
//! - `conjoint::fit_conjoint` allows for half of the last digit of each rating. Round calculated ratings first, because
//!   a calculation leaves more.
//! - The cosines of `recommend::item_similarity_matrix` are zero when rounding explains the dot product of two items. An
//!   adjusted cosine allows for the last digit of each rating, typed ones too, and of the mean rating of its user.
//!
//! The versions in `driver` that take correlations do not see the data and answer from the numbers given.
//!
//! Fixed effects needs variation within at least one entity. Random
//! effects can estimate a store attribute that stays fixed within each
//! store and differs between stores. Its between step omits predictors
//! whose store means agree.
//!
//! # Example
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

mod verify;
use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::cholesky;
use crate::close_fit::{constant, constant_within, group_tolerance, level, radius};
use crate::exact_sum::{ExactSum, exact_mean, power_of_two_below};
use crate::products::{Products, RowSum, rounded, row_sum};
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
    let largest = data
        .observations
        .iter()
        .map(|o| o.y.abs())
        .fold(0.0_f64, f64::max);
    if largest == 0.0 || largest > 1e-100 {
        return None;
    }
    // A power of two rounds nothing, so that an exact fit stays exact.
    let unit = power_of_two_below(largest);
    let mut scaled = data.clone();
    for row in &mut scaled.observations {
        row.y /= unit;
    }
    Some((scaled, unit))
}

/// The panel with outcomes that vary by rounding alone set to one value, or `None` when there are none.
/// The outcomes of all rows count, and with `entities` also those of each entity by itself.
fn leveled_outcomes(data: &PanelData, entities: &[EntityGroup]) -> Option<PanelData> {
    let y = |&row: &usize| data.observations[row].y;
    let all: Vec<f64> = data.observations.iter().map(|o| o.y).collect();
    let mut leveled: Option<PanelData> = None;
    let mut set = |rows: &mut dyn Iterator<Item = usize>, value: f64| {
        let leveled = leveled.get_or_insert_with(|| data.clone());
        rows.for_each(|row| leveled.observations[row].y = value);
    };
    if let Some(value) = level(&all) {
        if all.iter().any(|&v| v != value) {
            set(&mut (0..all.len()), value);
        }
        return leveled;
    }
    let within = |i: usize| entities[i].row_indices.iter().map(y);
    let is_constant = constant_within(entities.len(), within, all.iter().copied());
    for (i, entity) in entities.iter().enumerate() {
        let own: Vec<f64> = within(i).collect();
        let value = match level(&own) {
            None if is_constant => exact_mean(&own, "Entity mean overflowed binary64.").ok(),
            value => value,
        };
        if let Some(value) = value.filter(|&value| own.iter().any(|&v| v != value)) {
            set(&mut entity.row_indices.iter().copied(), value);
        }
    }
    leveled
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
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub t_stats: Vec<f64>,
    /// Entity-clustered t-statistics `coefficients[j] / clustered_standard_errors[j]`.
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub clustered_t_stats: Vec<f64>,
    /// Classical covariance matrix `sigma^2 (Z' Z)^(-1)` in row-major `(k + 1) x (k + 1)` order.
    pub covariance: Vec<f64>,
    /// Entity-clustered HC0 sandwich covariance matrix (Arellano 1987 form, as in Croissant and
    /// Millo 2008) in row-major `(k + 1) x (k + 1)` order.
    pub clustered_covariance: Vec<f64>,
    /// Coefficient of determination `R^2 = 1 - RSS / TSS`, or 0 when `TSS` is zero.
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
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub t_stats: Vec<f64>,
    /// Entity-clustered t-statistics `coefficients[j] / clustered_standard_errors[j]`.
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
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
    /// Within `R^2 = 1 - RSS_within / TSS_within`, or 0 when `TSS_within` is zero.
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
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub t_stats: Vec<f64>,
    /// Entity-clustered t-statistics `coefficients[j] / clustered_standard_errors[j]`.
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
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
    /// or 0 when both are zero, aligned with `entity_ids`.
    pub thetas: Vec<f64>,
    /// Common `theta` when the panel is balanced (`Some(theta)`), or `None` when unbalanced.
    pub common_theta: Option<f64>,
    /// GLS coefficient of determination `R^2 = 1 - RSS* / TSS*`, or 0 when `TSS*` is zero. It describes the
    /// quasi-demeaned outcomes, which differ from fit to fit, so it cannot be compared between fits.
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
    /// Chi-square test statistic `H = (b_fe - b_re)' (V_fe - V_re)^(-1) (b_fe - b_re)` over the compared slopes.
    pub statistic: f64,
    /// Degrees of freedom: the number of compared slopes. That is `k`, less in [`hausman_test_panel`] the predictors
    /// with the same mean in every entity.
    pub df: usize,
    /// Upper-tail chi-square p-value `P(chi2_df >= H) = Q(df / 2, H / 2)`.
    pub p_value: f64,
    /// Coefficient difference vector `b_fe - b_re` of length `k`.
    pub diff: Vec<f64>,
    /// Covariance difference matrix `V_fe - V_re` in row-major `k x k` order, both with the residual variance of
    /// fixed effects.
    pub diff_covariance: Vec<f64>,
}

/// Fits a pooled OLS regression with an intercept: `y_{it} = alpha + x_{it}' beta + eps_{it}`.
///
/// Sums of squares and the sums for the clustered covariance keep rounding remainders over the panel.
///
/// Uses mean-centered normal equations for improved numerical conditioning when predictors have
/// large constant offsets, then maps the coefficients and `(Z' Z)^(-1)` back to the uncentered
/// `[1, x]` basis. Returns both classical and entity-clustered HC0 sandwich (Arellano 1987 form,
/// as in Croissant and Millo 2008) standard errors and covariances.
///
/// The [module](self#what-the-data-must-be-like) says what the data must be like: no shocks that all entities share,
/// and no spending that follows the level of the entity.
///
/// The clustered error can be too small when there are few entities: see [Few
/// entities](self#few-entities).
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
    if let Some(leveled) = leveled_outcomes(data, &[]) {
        return pooled_ols(&leveled);
    }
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

    if (0..k).any(|j| constant(data.observations.iter().map(|o| o.x[j]))) {
        return Err(Error::not_identified(
            "A pooled predictor is constant within rounding.",
        ));
    }
    // Distances from the overall means for centered normal equations (Frisch-Waugh-Lovell).
    let all_rows: Vec<usize> = (0..n_obs).collect();
    let distances = Distances::of(data, &[&all_rows])?;
    let all = &distances.entities[0];

    // Centered cross-products Z_c' Z_c where z_c = [1, x - x_mean], plus TSS.
    // Forming the full (k + 1) x (k + 1) centered normal matrix avoids both large-offset
    // ill-conditioning and any tiny residual non-orthogonality from floating-point mean rounding.
    let mut row = vec![dd::ZERO; p];
    let mut products = Products::new(p);
    let mut tss = RowSum::default();
    let mut zc = vec![dd::ONE; p];
    for &idx in &all_rows {
        distances.within(all, idx, &mut row);
        tss.add(row[k].hi * row[k].hi);
        zc[1..].copy_from_slice(&row[..k]);
        products.add_double(1.0, &zc);
    }
    let ztz_c = products.matrix();
    let tss = tss.total();
    if !tss.is_finite() || !are_finite(&ztz_c) {
        return Err(Error::out_of_range(
            "Pooled OLS normal equations overflowed binary64.",
        ));
    }

    let design = Design::new(
        p,
        &ztz_c,
        "The pooled OLS design matrix is singular or collinear.",
        "The pooled OLS design matrix is too ill-conditioned for an accurate solution.",
    )?;

    let all_cols: Vec<usize> = (0..k).collect();
    let mut residuals = vec![0.0; n_obs];
    let (coef_c, mut rss, size) = least_squares(p, Some(&design), |coef, asked| {
        let mut left = Left::default();
        for &idx in &all_rows {
            distances.within(all, idx, &mut row);
            let (r, parts) = residual(&row, &all_cols, &coef[1..]);
            let r = dd::sub(r, coef[0]);
            left.add(1.0, r.hi, parts);
            residuals[idx] = r.hi;
            asked[0] = dd::add(asked[0], r);
            add_scaled(&mut asked[1..], &row, r);
        }
        left
    })?;
    let mut coefficients = with_level(data, &distances.grand, &coef_c, &mut rss, size, &design)?;
    if coefficients.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "A pooled OLS coefficient is not finite.",
        ));
    }

    let mean_x = &distances.grand[..k];
    let bread = design.bread(mean_x)?;

    // Entity cluster scores in the centered basis z_c = [1, x - x_mean].
    let mut clustered = Clustered::new(&design, mean_x);
    let mut score_c = vec![dd::ZERO; p];
    // Nothing is left of a perfect fit but the rounding of its residuals.
    for group in groups.iter().filter(|_| rss > 0.0) {
        score_c.fill(dd::ZERO);
        for &idx in &group.row_indices {
            distances.within(all, idx, &mut row);
            let r = Dd::from_f64(residuals[idx]);
            score_c[0] = dd::add(score_c[0], r);
            add_scaled(&mut score_c[1..], &row, r);
        }
        clustered.add(&score_c)?;
    }

    let residual_variance = rss / (df as f64);
    if !rss.is_finite() || !residual_variance.is_finite() {
        return Err(Error::out_of_range(
            "Pooled OLS residual variance is not finite.",
        ));
    }
    let covariance = scale_matrix(&bread, residual_variance)?;
    let mut clustered_covariance = clustered.finish(p)?;
    verify::clustered(
        data,
        &groups,
        verify::Model::Pooled,
        &mut coefficients,
        &covariance,
        &mut clustered_covariance,
    )?;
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
/// Sums of squares and the sums for the clustered covariance keep rounding remainders over the panel.
///
/// Adjusts degrees of freedom to `N - n - k` for the `n` absorbed entity intercepts, refuses
/// time-invariant predictors cleanly, recovers entity fixed effects `alpha_i = ybar_i - xbar_i' beta`,
/// and computes both classical and entity-clustered Arellano (1987) standard errors and covariances.
///
/// The [module](self#what-the-data-must-be-like) says what the data must be like: no shocks that all entities share.
///
/// The clustered error can be too small when there are few entities: see [Few
/// entities](self#few-entities).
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
    Ok(fixed_effects_and_slopes(data)?.0)
}

/// The fit of outcomes in units that need no scaling.
fn fixed_effects_and_slopes(data: &PanelData) -> Result<(FixedEffectsEstimate, Slopes), Error> {
    let groups = build_entity_groups(data)?;
    if let Some(leveled) = leveled_outcomes(data, &groups) {
        return fixed_effects_and_slopes(&leveled);
    }
    let n_obs = data.observations.len();
    let n_entities = groups.len();
    let k = data.n_predictors;
    if n_obs <= n_entities + k {
        return Err(Error::invalid(
            "Fixed effects requires N > n_entities + k (positive within degrees of freedom).",
        ));
    }
    let df = n_obs - n_entities - k;

    // Detect predictors that are constant within rounding in every entity before mean subtraction.
    for j in 0..k {
        if time_invariant(data, &groups, j) {
            return Err(Error::not_identified(
                "A predictor is time-invariant within entities and cannot be estimated by fixed effects.",
            ));
        }
    }

    // Build within cross-products X_tilde' X_tilde and within TSS.
    let rows: Vec<&[usize]> = groups.iter().map(|g| &g.row_indices[..]).collect();
    let distances = Distances::of(data, &rows)?;
    let mut row = vec![dd::ZERO; k + 1];
    let mut products = Products::new(k);
    let mut tss_within = RowSum::default();
    for (group, entity) in groups.iter().zip(&distances.entities) {
        for &idx in &group.row_indices {
            distances.within(entity, idx, &mut row);
            tss_within.add(row[k].hi * row[k].hi);
            products.add_double(1.0, &row[..k]);
        }
    }
    let xtx = products.matrix();
    let tss_within = tss_within.total();
    if !tss_within.is_finite() || !are_finite(&xtx) {
        return Err(Error::out_of_range(
            "Fixed-effects within normal equations overflowed binary64.",
        ));
    }

    let design = Design::new(
        k,
        &xtx,
        "The fixed-effects within design matrix is singular or collinear.",
        "The fixed-effects within design matrix is too ill-conditioned for an accurate solution.",
    )?;
    let bread = design.bread(&[])?;

    // Within residuals and RSS_within.
    let all_cols: Vec<usize> = (0..k).collect();
    let mut residuals = vec![0.0; n_obs];
    let (mut slopes, mut rss, size) = least_squares(k, Some(&design), |slopes, asked| {
        let mut left = Left::default();
        for (group, entity) in groups.iter().zip(&distances.entities) {
            for &idx in &group.row_indices {
                distances.within(entity, idx, &mut row);
                let (r, parts) = residual(&row, &all_cols, slopes);
                left.add(1.0, r.hi, parts);
                residuals[idx] = r.hi;
                add_scaled(asked, &row, r);
            }
        }
        left
    })?;
    check_residual(&mut rss, size, || {
        let zero = verify::within(data, &groups, &all_cols)?;
        if zero[k] {
            for (j, b) in slopes.iter_mut().enumerate() {
                if zero[j] {
                    *b = dd::ZERO;
                } else if b.hi.abs() * design.size(j) <= 1e-26 * size {
                    return Err(crate::close_fit::unresolved());
                }
            }
        }
        Ok(zero[k])
    })?;
    let mut coefficients: Vec<f64> = slopes.iter().map(|b| b.hi).collect();

    // Arellano (1987) cluster scores s_i = sum_t x_tilde_{it} u_tilde_{it}.
    let mut clustered = Clustered::new(&design, &[]);
    let mut score = vec![dd::ZERO; k];
    let mut entity_ids = Vec::with_capacity(n_entities);
    let mut entity_effects = Vec::with_capacity(n_entities);
    for (group, entity) in groups.iter().zip(&distances.entities) {
        // Nothing is left of a perfect fit but the rounding of its residuals.
        if rss > 0.0 {
            score.fill(dd::ZERO);
            for &idx in &group.row_indices {
                distances.within(entity, idx, &mut row);
                add_scaled(&mut score, &row, Dd::from_f64(residuals[idx]));
            }
            clustered.add(&score)?;
        }

        let level =
            |j: usize| dd::add_f64(entity.mean[j], column(&data.observations[entity.first], j));
        let alpha_i = slopes.iter().enumerate().fold(level(k), |left, (j, &b)| {
            dd::sub(left, dd::mul(level(j), b))
        });
        if !alpha_i.hi.is_finite() {
            return Err(Error::out_of_range(
                "An estimated entity fixed effect is not finite.",
            ));
        }
        entity_ids.push(group.entity_id);
        entity_effects.push(alpha_i.hi);
    }

    let residual_variance = rss / (df as f64);
    if !rss.is_finite() || !residual_variance.is_finite() {
        return Err(Error::out_of_range(
            "Fixed-effects residual variance is not finite.",
        ));
    }
    let covariance = scale_matrix(&bread, residual_variance)?;
    let mut clustered_covariance = clustered.finish(k)?;
    verify::clustered(
        data,
        &groups,
        verify::Model::Fixed,
        &mut coefficients,
        &covariance,
        &mut clustered_covariance,
    )?;
    let (standard_errors, t_stats) = se_and_t_stats(&coefficients, &covariance, k)?;
    let (clustered_standard_errors, clustered_t_stats) =
        se_and_t_stats(&coefficients, &clustered_covariance, k)?;
    let r_squared = if tss_within > 0.0 {
        1.0 - rss / tss_within
    } else {
        0.0
    };

    let precise = Slopes::new(&design, 0, &slopes, &coefficients)?;
    let estimate = FixedEffectsEstimate {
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
    };
    Ok((estimate, precise))
}

/// Fits a one-way Swamy-Arora (1972, not opened) random-effects feasible GLS panel regression:
/// `y_{it} - theta_i ybar_i = (1 - theta_i) alpha + (x_{it} - theta_i xbar_i)' beta + e_{it}`.
///
/// Sums of squares and the sums for the clustered covariance keep rounding remainders over the panel.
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
///    cancellation-free form (`theta_i = 0` when both are zero), followed by OLS on the
///    quasi-demeaned system.
///
/// Returns both classical GLS and entity-clustered HC0 sandwich (Arellano 1987 form, as in
/// Croissant and Millo 2008) standard errors and covariances.
///
/// The [module](self#what-the-data-must-be-like) says what the data must be like: no shocks that all entities share,
/// and no spending that follows the level of the entity.
///
/// The clustered error can be too small when there are few entities: see [Few
/// entities](self#few-entities).
///
/// # Errors
///
/// Returns an error if:
/// - the panel data are invalid, `N <= k + 1`, within degrees of freedom `N - n - k_w <= 0`,
///   or between degrees of freedom `n - k_b - 1 <= 0` (`ErrorKind::InvalidInput`);
/// - the within, between, or GLS design matrix is singular or collinear, or
///   `sigma_e == 0` while `sigma_u > 0` so `theta_i = 1` absorbs the intercept, as where every
///   entity's outcomes follow the predictors exactly from a level of its own, and the entity means
///   do not follow them exactly too (`ErrorKind::NotIdentified`). When they do, as where one line
///   fits every row exactly, `sigma_u` is zero as well and the answer is that of pooled OLS;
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
    Ok(random_effects_and_slopes(data)?.0)
}

/// The fit of outcomes in units that need no scaling.
fn random_effects_and_slopes(data: &PanelData) -> Result<(RandomEffectsEstimate, Slopes), Error> {
    let groups = build_entity_groups(data)?;
    if let Some(leveled) = leveled_outcomes(data, &groups) {
        return random_effects_and_slopes(&leveled);
    }
    let n_obs = data.observations.len();
    let n_entities = groups.len();
    let k = data.n_predictors;
    let p = k + 1;

    if n_obs <= p {
        return Err(Error::invalid(
            "Random effects requires more observations than parameters (N > k + 1).",
        ));
    }

    // An outcome that a formula gives leaves residuals of zero, and what rounding would leave
    // instead decides every weight below. The residuals are therefore formed with about 32 digits.
    let rows: Vec<&[usize]> = groups.iter().map(|g| &g.row_indices[..]).collect();
    let distances = Distances::of(data, &rows)?;
    let mut row = vec![dd::ZERO; p];

    // Step 1: Within idiosyncratic variance sigma_e^2 on time-varying predictors.
    let mut varying_cols = Vec::new();
    for j in 0..k {
        if !time_invariant(data, &groups, j) {
            varying_cols.push(j);
        } else if constant(data.observations.iter().map(|o| o.x[j]))
            || common_mean(data, &groups, j)
        {
            return Err(Error::not_identified(
                "A random-effects predictor is constant within rounding.",
            ));
        }
    }
    let k_w = varying_cols.len();
    if n_obs <= n_entities + k_w {
        return Err(Error::invalid(
            "Random effects requires positive within degrees of freedom (N > n_entities + k_within).",
        ));
    }
    let df_within = n_obs - n_entities - k_w;

    let mut products = Products::new(k);
    for (group, entity) in groups.iter().zip(&distances.entities) {
        for &idx in &group.row_indices {
            distances.within(entity, idx, &mut row);
            products.add_double(1.0, &row[..k]);
        }
    }
    let within_gram = products.matrix();
    if !are_finite(&within_gram) {
        return Err(Error::out_of_range(
            "The within step of random effects overflowed binary64.",
        ));
    }
    let gram_w: Vec<Dd> = varying_cols
        .iter()
        .flat_map(|&r| varying_cols.iter().map(move |&c| r * k + c))
        .map(|at| within_gram[at])
        .collect();
    let design_w = if k_w == 0 {
        None
    } else {
        Some(Design::new(
            k_w,
            &gram_w,
            "The within design matrix for random effects is singular or collinear.",
            "The within design matrix for random effects is too ill-conditioned.",
        )?)
    };
    let (_, mut rss_within, size) = least_squares(k_w, design_w.as_ref(), |slopes, asked| {
        let mut left = Left::default();
        for (group, entity) in groups.iter().zip(&distances.entities) {
            for &idx in &group.row_indices {
                distances.within(entity, idx, &mut row);
                let (r, parts) = residual(&row, &varying_cols, slopes);
                left.add(1.0, r.hi, parts);
                for (sum, &j) in asked.iter_mut().zip(&varying_cols) {
                    *sum = dd::add(*sum, dd::mul(row[j], r));
                }
            }
        }
        left
    })?;
    check_residual(&mut rss_within, size, || {
        Ok(verify::within(data, &groups, &varying_cols)?[k_w])
    })?;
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
    let mut between_varying_cols = Vec::with_capacity(k);
    for j in 0..k {
        if !common_mean(data, &groups, j) {
            between_varying_cols.push(j);
        }
    }
    let k_b = between_varying_cols.len();
    if n_entities <= k_b + 1 {
        return Err(Error::invalid(
            "Swamy-Arora random effects requires more entities than between parameters (n_entities > k_between + 1).",
        ));
    }

    let between = |entity: &EntityDistances| -> Vec<Dd> {
        let columns = between_varying_cols.iter();
        columns.map(|&j| entity.between[j]).collect()
    };
    let mut products = Products::new(k_b);
    for entity in &distances.entities {
        products.add_double(entity.rows, &between(entity));
    }
    let gram_b = products.matrix();
    if !are_finite(&gram_b) {
        return Err(Error::out_of_range(
            "The between normal equations of random effects overflowed binary64.",
        ));
    }
    let design_b = if k_b == 0 {
        None
    } else {
        Some(Design::new(
            k_b,
            &gram_b,
            "The between design matrix for Swamy-Arora random effects is singular or collinear.",
            "The between design matrix for Swamy-Arora random effects is too ill-conditioned.",
        )?)
    };
    // Weighted between RSS directly in centered coordinates:
    //   resid_i = (ybar_i - ybar) - (xbar_{b,i} - xbar_b)' beta_b
    let (_, mut q2, size) = least_squares(k_b, design_b.as_ref(), |slopes, asked| {
        let mut left = Left::default();
        for entity in &distances.entities {
            let (r, parts) = residual(&entity.between, &between_varying_cols, slopes);
            let (_, inside) = residual(&entity.range, &between_varying_cols, slopes);
            left.add(entity.rows, r.hi, parts + inside);
            let r = dd::mul_f64(r, entity.rows);
            for (sum, &j) in asked.iter_mut().zip(&between_varying_cols) {
                *sum = dd::add(*sum, dd::mul(entity.between[j], r));
            }
        }
        left
    })?;
    check_residual(&mut q2, size, || {
        verify::between(data, &groups, &between_varying_cols, k)
    })?;
    // The exact trace tr((Z_b' P Z_b)^(-1) sum_i T_i^2 zbar_{b,i} zbar_{b,i}'), of which entity i
    // gives T_i^2 * z_c' (Z_c' P Z_c)^(-1) z_c = T_i^2 * (1/N + xc' (X_c' P X_c)^(-1) xc).
    let mut tr_term = RowSum::default();
    for entity in &distances.entities {
        let quad_xc = match &design_b {
            Some(design) => {
                let mean = between(entity);
                dot_dd(&mean, &design.solver.solve_double(&mean)?).hi
            }
            None => 0.0,
        };
        tr_term.add((entity.rows * entity.rows) * (1.0 / n_f + quad_xc));
    }

    let tr_term = tr_term.total();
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
    let mut sigma_u2 = if sigma_u2_raw > 0.0 {
        sigma_u2_raw
    } else {
        0.0
    };
    if sigma_e2 == 0.0 && sigma_u2 > 0.0 {
        // The between step leaves out a predictor whose entity means differ by rounding, and then
        // counts what it does to the outcomes. One line through every row leaves nothing to count.
        if !verify::common(data).is_ok_and(|zero| zero[p]) {
            return Err(Error::not_identified(
                "Idiosyncratic error variance is zero while random-effect variance is positive; GLS theta = 1 absorbs the intercept.",
            ));
        }
        sigma_u2 = 0.0;
    }
    let sigma_u = sigma_u2.sqrt();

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
    // The outcome and the predictors enter as distances from their weighted means of step 2, and
    // only the intercept gets the levels back. A level of a billion would otherwise leave its
    // rounding in every residual.
    // The distances from an entity's own means add up to zero, so that every sum over the rows is
    // one sum within the entities and one over the entity means. The two are formed apart: next to
    // a small 1 - theta_i, what rounding leaves of those zeros would be larger than the levels.
    // Shift predictors by weighted mean mu_x so the transformed intercept column (1 - theta_i)
    // is orthogonal to the shifted slope columns:
    //   mu_x = (sum_i T_i (1 - theta_i)^2 xbar_i) / (sum_i T_i (1 - theta_i)^2).
    let weights: Vec<f64> = distances
        .entities
        .iter()
        .zip(&one_minus_thetas)
        .map(|(entity, w)| entity.rows * w * w)
        .collect();
    let w_sum = row_sum(weights.iter().copied());
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Err(Error::not_identified(
            "The GLS transformed intercept column vanishes; random effects cannot identify an intercept.",
        ));
    }
    let mut mu_x = vec![dd::ZERO; k];
    for (entity, w) in distances.entities.iter().zip(&weights) {
        for (mx, d) in mu_x.iter_mut().zip(&entity.between) {
            *mx = dd::add(*mx, dd::mul_f64(*d, *w));
        }
    }
    let mu_x: Vec<_> = mu_x.into_iter().map(|m| m.hi / w_sum).collect();
    let mut centre = distances.grand.clone();
    for (c, &m) in centre.iter_mut().zip(&mu_x) {
        *c = dd::add_f64(*c, m);
    }
    if centre[..k].iter().any(|c| !c.hi.is_finite()) {
        return Err(Error::out_of_range(
            "The GLS weighted predictor shift is not finite.",
        ));
    }

    // Form full (k + 1) x (k + 1) shifted normal matrix Z_c*' Z_c* so conditioning is preserved
    // without dropping tiny floating-point off-diagonal rounding terms.
    let shifted: Vec<Vec<Dd>> = distances
        .entities
        .iter()
        .map(|entity| {
            let mut z = vec![dd::ONE];
            z.extend((0..k).map(|j| dd::sub_f64(entity.between[j], mu_x[j])));
            z
        })
        .collect();
    let mut products = Products::new(p);
    for (z, &w) in shifted.iter().zip(&weights) {
        products.add_double(w, z);
    }
    let mut ztz_gls = products.matrix();
    for r in 0..k {
        for c in 0..k {
            let entry = &mut ztz_gls[(r + 1) * p + c + 1];
            *entry = dd::add(*entry, within_gram[r * k + c]);
        }
    }
    if !are_finite(&ztz_gls) {
        return Err(Error::out_of_range(
            "Random-effects GLS normal equations overflowed binary64.",
        ));
    }

    let design = Design::new(
        p,
        &ztz_gls,
        "The random-effects GLS design matrix is singular or collinear.",
        "The random-effects GLS design matrix is too ill-conditioned for an accurate solution.",
    )?;
    let shift = &centre[..k];
    let bread = design.bread(shift)?;

    let all_cols: Vec<usize> = (0..k).collect();
    let mut row_residuals = vec![0.0; n_obs];
    let mut mean_residuals = vec![0.0; n_entities];
    let (coef_c, mut rss_star, size) = least_squares(p, Some(&design), |coef, asked| {
        let mut left = Left::default();
        for (i, (group, entity)) in groups.iter().zip(&distances.entities).enumerate() {
            for &idx in &group.row_indices {
                distances.within(entity, idx, &mut row);
                let (r, parts) = residual(&row, &all_cols, &coef[1..]);
                left.add(1.0, r.hi, parts);
                row_residuals[idx] = r.hi;
                add_scaled(&mut asked[1..], &row, r);
            }
            let mut z = shifted[i].clone();
            z.push(dd::sub(entity.between[k], coef[0]));
            let (mean, parts) = residual(&z[1..], &all_cols, &coef[1..]);
            let (_, inside) = residual(&entity.range, &all_cols, &coef[1..]);
            left.add(weights[i], mean.hi, parts + coef[0].hi.abs() + inside);
            mean_residuals[i] = mean.hi;
            add_scaled(asked, &z, dd::mul_f64(mean, weights[i]));
        }
        left
    })?;
    let mut coefficients = with_level(data, &centre, &coef_c, &mut rss_star, size, &design)?;
    if coefficients.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "A random-effects GLS coefficient is not finite.",
        ));
    }

    // TSS* around the mean of y*. On an unbalanced panel the level times (1 - theta_i) differs
    // between entities, and that is part of TSS*. On a balanced panel these differences are
    // exactly zero.
    let level = distances.grand[k].hi;
    let first = one_minus_thetas[0];
    let mut excess = RowSum::default();
    let mut y_star_mean = RowSum::default();
    for (entity, w) in distances.entities.iter().zip(&one_minus_thetas) {
        excess.add(entity.rows * (w - first) / n_f);
        y_star_mean.add(entity.rows * w * entity.between[k].hi / n_f);
    }
    let excess = excess.total();
    let y_star_mean = y_star_mean.total();
    let mut tss_star = RowSum::default();
    let mut clustered = Clustered::new(&design, shift);
    let mut score_c = vec![dd::ZERO; p];
    for (i, (group, entity)) in groups.iter().zip(&distances.entities).enumerate() {
        let w = one_minus_thetas[i];
        let step = (w * entity.between[k].hi - y_star_mean) + level * ((w - first) - excess);
        tss_star.add(entity.rows * step * step);
        // Entity-clustered Arellano scores in the shifted basis.
        score_c.fill(dd::ZERO);
        let mean = dd::two_prod(weights[i], mean_residuals[i]);
        add_scaled(&mut score_c, &shifted[i], mean);
        for &idx in &group.row_indices {
            distances.within(entity, idx, &mut row);
            tss_star.add(row[k].hi * row[k].hi);
            add_scaled(&mut score_c[1..], &row, Dd::from_f64(row_residuals[idx]));
        }
        // Nothing is left of a perfect fit but the rounding of its residuals.
        if rss_star > 0.0 {
            clustered.add(&score_c)?;
        }
    }

    let df = n_obs - p;
    let residual_variance = rss_star / (df as f64);
    let tss_star = tss_star.total();
    if !rss_star.is_finite() || !tss_star.is_finite() || !residual_variance.is_finite() {
        return Err(Error::out_of_range(
            "Random-effects GLS residual variance is not finite.",
        ));
    }
    let covariance = scale_matrix(&bread, residual_variance)?;
    let mut clustered_covariance = clustered.finish(p)?;
    verify::clustered(
        data,
        &groups,
        if sigma_u2 == 0. {
            verify::Model::Pooled
        } else {
            verify::Model::Random {
                within: &varying_cols,
                between: &between_varying_cols,
                weights: &weights,
            }
        },
        &mut coefficients,
        &covariance,
        &mut clustered_covariance,
    )?;
    let (standard_errors, t_stats) = se_and_t_stats(&coefficients, &covariance, p)?;
    let (clustered_standard_errors, clustered_t_stats) =
        se_and_t_stats(&coefficients, &clustered_covariance, p)?;
    let r_squared = if tss_star > 0.0 {
        1.0 - rss_star / tss_star
    } else {
        0.0
    };

    let precise = Slopes::new(&design, 1, &coef_c, &coefficients)?;
    let estimate = RandomEffectsEstimate {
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
    };
    Ok((estimate, precise))
}

/// Computes the Hausman (1978) specification test comparing fixed-effects and random-effects
/// slope estimates on the `k` common time-varying predictors:
/// `H = (b_fe - b_re)' (V_fe - V_re)^(-1) (b_fe - b_re) ~ chi2(k)`.
///
/// Both covariances use the residual variance of the fixed-effects fit: `V_re` is the covariance of `re` times
/// `fe.residual_variance / re.residual_variance`. With a variance of its own in each, as in R `plm::phtest`, the
/// difference need not be a covariance at all. The common variance follows Hausman (1978, Section 4 of the working
/// paper). [Few entities](self#few-entities) says how often the test rejects a true null hypothesis.
///
/// A predictor with the same mean in every entity, such as a campaign that all stores ran in the same weeks,
/// says nothing about the difference between the two fits, and here the test refuses. These two estimates do not show which
/// predictor that is. [`hausman_test_panel`] sees the panel, leaves it out and tests the others.
///
/// The upper-tail p-value `P(chi2_k >= H)` is evaluated in pure Rust via the regularized upper
/// incomplete gamma function `Q(k / 2, H / 2)`.
///
/// # Errors
///
/// Returns an error if:
/// - `fe` and `re` do not match in `n_predictors`, `n_obs`, or `n_entities`, or have
///   inconsistent, non-finite, or negative-variance diagonal entries, or a negative or non-finite residual
///   variance (`ErrorKind::InvalidInput`);
/// - the covariance difference `V_fe - V_re` is not positive definite, or is singular or within
///   about `1e-13` of the two covariances from it, as where a predictor has the same mean in every entity
///   (`ErrorKind::NotIdentified`), rather than silently returning a negative chi-square value;
/// - `V_fe - V_re` is too ill-conditioned for a reliable inversion, or rounding of the estimates
///   could move the statistic by more than 0.001 (or by more than 0.1 percent of a statistic above
///   1), as where the outcomes follow a formula almost exactly (`ErrorKind::InsufficientPrecision`);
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

    if [fe.residual_variance, re.residual_variance]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(Error::invalid(
            "Fixed-effects and random-effects residual variances must be finite and nonnegative.",
        ));
    }
    // Two perfect fits have no variance to share; the checks below refuse them.
    let scale = if fe.residual_variance > 0.0 && re.residual_variance > 0.0 {
        fe.residual_variance / re.residual_variance
    } else {
        1.0
    };
    // Symmetrize explicitly, so that the two halves of the difference agree bit for bit.
    let slopes = |values: &[f64], covariance: &[f64], scale: f64| Slopes {
        values: values.iter().map(|&v| Dd::from_f64(v)).collect(),
        covariance: (0..k * k)
            .map(|at| covariance[at] * scale + covariance[at % k * k + at / k] * scale)
            .map(|twice| Dd::from_f64(0.5 * twice))
            .collect(),
    };
    let all: Vec<usize> = (0..k).collect();
    hausman_test_on(
        &slopes(&fe.coefficients, &fe.covariance, 1.0),
        &slopes(&re.coefficients[1..], &re.slope_covariance(), scale),
        &all,
    )
}

/// The slopes of a fit and their covariance with about 32 digits: a test of the difference between two fits needs
/// what the rounded ones no longer have.
struct Slopes {
    values: Vec<Dd>,
    covariance: Vec<Dd>,
}

impl Slopes {
    /// The coefficients of `design` from `first` on, for a residual variance of one. A zero among the `rounded`
    /// coefficients is exact.
    fn new(design: &Design, first: usize, fitted: &[Dd], rounded: &[f64]) -> Result<Self, Error> {
        let mut covariance = Vec::new();
        for j in first..design.n {
            let mut unit = vec![dd::ZERO; design.n];
            unit[j] = dd::ONE;
            covariance.extend_from_slice(&design.solver.solve_double(&unit)?[first..]);
        }
        let pairs = fitted[first..].iter().zip(&rounded[first..]);
        Ok(Self {
            values: pairs
                .map(|(&b, &r)| if r == 0.0 { dd::ZERO } else { b })
                .collect(),
            covariance,
        })
    }
}

/// The test on the slopes of `compared`. The predictors left out have the same mean in every entity.
///
/// With `W` the cross-products of the predictors within the entities and `B` the weighted ones of the entity means, the
/// covariances are `s^2 W^(-1)` and `s^2 (W + B)^(-1)`, and the difference of the slopes lies in the range of
/// `W^(-1) B` for every outcome. Its rank is that of `B`. A predictor without differences between the means has a row and
/// a column of zeros in `B`; its slope difference follows from the others, so that they alone carry the test.
fn hausman_test_on(fe: &Slopes, re: &Slopes, compared: &[usize]) -> Result<HausmanTest, Error> {
    let k = fe.values.len();
    let less = |a: &[Dd], b: &[Dd]| -> Vec<Dd> {
        let pairs = a.iter().zip(b);
        pairs.map(|(&a, &b)| dd::sub(a, b)).collect()
    };
    let diff = less(&fe.values, &re.values);
    if !are_finite(&diff) {
        return Err(Error::out_of_range(
            "A Hausman coefficient difference is not finite.",
        ));
    }
    let v_diff = less(&fe.covariance, &re.covariance);
    if !are_finite(&v_diff) {
        return Err(Error::out_of_range(
            "A Hausman covariance difference entry is not finite.",
        ));
    }
    let (v_fe, v_re) = (rounded(&fe.covariance), rounded(&re.covariance));

    let df = compared.len();
    let tested: Vec<Dd> = (0..df * df)
        .map(|at| v_diff[compared[at / df] * k + compared[at % df]])
        .collect();
    let solver = match cholesky::precise_solver(df, &tested) {
        Ok(s) => s,
        Err(e)
            if e == cholesky::NOT_POSITIVE_DIAGONAL
                || e == cholesky::NOT_POSITIVE_DEFINITE
                || e == cholesky::BELOW_FLOOR =>
        {
            return Err(Error::not_identified(SAME_MEANS));
        }
        Err(e)
            if e == cholesky::TOO_ILL_CONDITIONED && !is_full_rank(k, compared, &v_fe, &v_re) =>
        {
            return Err(Error::not_identified(SAME_MEANS));
        }
        Err(e) if e == cholesky::TOO_ILL_CONDITIONED => {
            return Err(Error::precision(
                "The Hausman covariance difference (V_fe - V_re) is too ill-conditioned for a reliable chi-square test.",
            ));
        }
        Err(e) => return Err(e),
    };

    // A difference of covariances that is zero on paper leaves rounding of either sign.
    let undecided: f64 = (0..df * df)
        .map(|at| {
            let full = compared[at / df] * k + compared[at % df];
            solver.inverse()[at].abs() * (v_fe[full].abs() + v_re[full].abs())
        })
        .sum();
    if undecided.is_nan() || undecided > 1e13 {
        return Err(Error::not_identified(SAME_MEANS));
    }

    let gaps: Vec<Dd> = compared.iter().map(|&j| diff[j]).collect();
    let w = solver.solve_double(&gaps)?;
    let statistic = dot_dd(&gaps, &w).hi;
    let w = rounded(&w);
    if !statistic.is_finite() {
        return Err(Error::out_of_range(
            "The Hausman test statistic is not finite.",
        ));
    }
    // How far the last digits of the estimates could move the statistic. Where the outcomes follow
    // a formula almost exactly, the two slopes can differ by less than that.
    let slope_digits =
        |j: usize| 2.0 * f64::EPSILON * (fe.values[j].hi.abs() + re.values[j].hi.abs());
    let mut reach = 0.0;
    for (r, &at_r) in compared.iter().enumerate() {
        reach += 2.0 * w[r].abs() * slope_digits(at_r);
        for (c, &at_c) in compared.iter().enumerate() {
            let variance = v_fe[at_r * k + at_c].abs() + v_re[at_r * k + at_c].abs();
            reach += solver.inverse()[r * df + c].abs() * slope_digits(at_r) * slope_digits(at_c)
                + w[r].abs() * w[c].abs() * 2.0 * f64::EPSILON * variance;
        }
    }
    if reach.is_nan() || reach > 1e-3 * statistic.abs().max(1.0) {
        return Err(Error::precision(
            "The fixed-effects and random-effects slopes are too close to compare next to their size and standard errors.",
        ));
    }
    if statistic < 0.0 {
        return Err(Error::not_identified(
            "The Hausman covariance difference (V_fe - V_re) is not positive definite.",
        ));
    }

    let p_value = chi_square_survival(statistic, df)?;
    Ok(HausmanTest {
        statistic,
        df,
        p_value,
        diff: rounded(&diff),
        diff_covariance: rounded(&v_diff),
    })
}

/// Fits both [`fixed_effects`] and [`random_effects`] on `data` and runs [`hausman_test`] on the predictors whose
/// means differ between the entities.
///
/// A predictor with the same mean in every entity, such as a campaign that all stores ran in the same weeks,
/// cannot be linked to the levels of the entities, and it adds no degree of freedom:
/// [`HausmanTest::df`] is the number of the others. [`HausmanTest::diff`] still has all slopes.
///
/// # Errors
///
/// Returns any error produced by [`fixed_effects`], [`random_effects`], or [`hausman_test`], and
/// `ErrorKind::NotIdentified` when every predictor has the same mean in every entity: the panel then
/// cannot tell the two models apart.
pub fn hausman_test_panel(data: &PanelData) -> Result<HausmanTest, Error> {
    if let Some((scaled, unit)) = scaled_outcomes(data) {
        let mut h = hausman_test_panel(&scaled)?;
        restore_units(unit, &mut [&mut h.diff], &mut [&mut h.diff_covariance]);
        return Ok(h);
    }
    let (fixed, mut fe) = fixed_effects_and_slopes(data)?;
    let (_, mut re) = random_effects_and_slopes(data)?;
    for v in fe.covariance.iter_mut().chain(&mut re.covariance) {
        *v = dd::mul_f64(*v, fixed.residual_variance);
    }
    // `random_effects` refuses predictors whose entity means are combinations of each other, so the others are
    // independent, and their number is the rank of the difference.
    let groups = build_entity_groups(data)?;
    let compared: Vec<usize> = (0..data.n_predictors)
        .filter(|&j| !common_mean(data, &groups, j))
        .collect();
    if compared.is_empty() {
        return Err(Error::not_identified(
            "Every predictor has the same mean in every entity, so fixed and random effects cannot be told apart.",
        ));
    }
    hausman_test_on(&fe, &re, &compared)
}

/// Whether every direction of the difference stays above `1e-13` of the two covariances when the largest ones are
/// taken out in turn. Below that it is rounding.
fn is_full_rank(k: usize, compared: &[usize], v_fe: &[f64], v_re: &[f64]) -> bool {
    let n = compared.len();
    let size: Vec<f64> = (compared.iter())
        .map(|&j| (v_fe[j * k + j].abs() + v_re[j * k + j].abs()).sqrt())
        .collect();
    let mut left: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            (0..n)
                .map(|c| {
                    let at = compared[r] * k + compared[c];
                    (v_fe[at] - v_re[at]) / size[r] / size[c]
                })
                .collect()
        })
        .collect();
    let mut open: Vec<usize> = (0..n).collect();
    while let Some(at) = (0..open.len()).max_by(|&a, &b| {
        let of = |i: usize| left[open[i]][open[i]];
        of(a).total_cmp(&of(b))
    }) {
        let p = open.swap_remove(at);
        let pivot = left[p][p];
        if pivot.is_nan() || pivot <= 1e-13 {
            return false;
        }
        for &r in &open {
            let share = left[r][p] / pivot;
            for &c in &open {
                let taken = share * left[p][c];
                left[r][c] -= taken;
            }
        }
    }
    true
}

const SAME_MEANS: &str = "The Hausman covariance difference (V_fe - V_re) has a direction without variance, as where a predictor has the same mean in every entity; hausman_test_panel leaves such a predictor out.";

// ---------------------------------------------------------------------------
// Internal validation, entity grouping, and linear algebra helpers
// ---------------------------------------------------------------------------

/// The columns of a panel as distances from their means with about 32 digits, the predictors first
/// and the outcome last.
struct Distances<'a> {
    data: &'a PanelData,
    entities: Vec<EntityDistances>,
    /// The mean of every column over all rows.
    grand: Vec<Dd>,
}

struct EntityDistances {
    first: usize,
    rows: f64,
    /// The entity mean less the value in the entity's first row.
    mean: Vec<Dd>,
    /// Within-entity ranges for the error scale, independent of the first row.
    range: Vec<Dd>,
    /// The entity mean less the mean over all rows.
    between: Vec<Dd>,
}

fn column(obs: &PanelObservation, j: usize) -> f64 {
    obs.x.get(j).copied().unwrap_or(obs.y)
}

impl<'a> Distances<'a> {
    /// `groups` are the rows of each entity, or one group of all rows for a pooled fit.
    fn of(data: &'a PanelData, groups: &[&[usize]]) -> Result<Self, Error> {
        let columns = data.n_predictors + 1;
        let start = &data.observations[0];
        let mut sums = vec![dd::ZERO; columns];
        let mut entities = Vec::with_capacity(groups.len());
        for group in groups {
            let first = group[0];
            let rows = group.len() as f64;
            let base = &data.observations[first];
            let mut mean = vec![dd::ZERO; columns];
            let mut low: Vec<_> = (0..columns).map(|j| column(base, j)).collect();
            let mut high = low.clone();
            for &idx in &group[1..] {
                for (j, sum) in mean.iter_mut().enumerate() {
                    let v = column(&data.observations[idx], j);
                    low[j] = low[j].min(v);
                    high[j] = high[j].max(v);
                    *sum = dd::add(*sum, dd::two_diff(v, column(base, j)));
                }
            }
            let mut between = Vec::with_capacity(columns);
            for (j, mean) in mean.iter_mut().enumerate() {
                *mean = dd::div(*mean, Dd::from_f64(rows));
                let from_start = dd::add(dd::two_diff(column(base, j), column(start, j)), *mean);
                sums[j] = dd::add(sums[j], dd::mul_f64(from_start, rows));
                between.push(from_start);
            }
            entities.push(EntityDistances {
                first,
                range: high
                    .into_iter()
                    .zip(low)
                    .map(|(h, l)| dd::two_diff(h, l))
                    .collect(),
                rows,
                mean,
                between,
            });
        }
        let n = Dd::from_f64(data.observations.len() as f64);
        let mut grand = Vec::with_capacity(columns);
        for (j, sum) in sums.into_iter().enumerate() {
            let from_start = dd::div(sum, n);
            for entity in &mut entities {
                entity.between[j] = dd::sub(entity.between[j], from_start);
            }
            let mean = dd::add_f64(from_start, column(start, j));
            if !mean.hi.is_finite() {
                return Err(Error::out_of_range(
                    "The means of the panel columns are not finite.",
                ));
            }
            grand.push(mean);
        }
        Ok(Self {
            data,
            entities,
            grand,
        })
    }

    /// The values of one row less the means of its entity.
    #[inline]
    fn within(&self, entity: &EntityDistances, idx: usize, out: &mut [Dd]) {
        let (row, first) = (
            &self.data.observations[idx],
            &self.data.observations[entity.first],
        );
        for (j, (d, &mean)) in out.iter_mut().zip(&entity.mean).enumerate() {
            *d = dd::sub(dd::two_diff(column(row, j), column(first, j)), mean);
        }
    }
}

/// The outcome less the predictors `cols` times their slopes, and the size of these parts.
#[inline]
fn residual(values: &[Dd], cols: &[usize], slopes: &[Dd]) -> (Dd, f64) {
    let mut left = values[values.len() - 1];
    let mut parts = left.hi.abs();
    for (&j, &b) in cols.iter().zip(slopes) {
        let part = dd::mul(b, values[j]);
        parts += part.hi.abs();
        left = dd::sub(left, part);
    }
    (left, parts)
}

/// A small residual triggers a check of the raw observations. A positive
/// residual too small to separate from numerical error cannot support a test.
fn check_residual(
    rss: &mut f64,
    size: f64,
    perfect: impl FnOnce() -> Result<bool, Error>,
) -> Result<(), Error> {
    if rss.sqrt() <= 1e-18 * size {
        if perfect()? {
            *rss = 0.;
        } else if rss.sqrt() <= 1e-26 * size {
            return Err(crate::close_fit::unresolved());
        }
    }
    Ok(())
}

/// Restore the original intercept before applying the common plane's zero mask.
fn with_level(
    data: &PanelData,
    centre: &[Dd],
    fitted: &[Dd],
    rss: &mut f64,
    size: f64,
    design: &Design,
) -> Result<Vec<f64>, Error> {
    let n = fitted.len();
    let mut coefficients: Vec<_> = fitted.iter().map(|b| b.hi).collect();
    let mut intercept = dd::add(centre[n - 1], fitted[0]);
    let mut parts = size + intercept.hi.abs();
    for (&b, &c) in fitted[1..].iter().zip(centre) {
        let part = dd::mul(c, b);
        parts += part.hi.abs();
        intercept = dd::sub(intercept, part);
    }
    coefficients[0] = intercept.hi;
    check_residual(rss, size, || {
        let zero = verify::common(data)?;
        if zero[n] {
            for (j, b) in coefficients.iter_mut().enumerate() {
                if zero[j] {
                    *b = 0.;
                } else if (j == 0 && b.abs() <= 1e-26 * parts)
                    || (j != 0 && b.abs() * design.size(j) <= 1e-26 * size)
                {
                    return Err(crate::close_fit::unresolved());
                }
            }
        }
        Ok(zero[n])
    })?;
    Ok(coefficients)
}

/// What a fit leaves: the weighted sum of squared residuals and the largest
/// size of the parts of one.
#[derive(Default)]
struct Left {
    rss: RowSum,
    parts: f64,
}

impl Left {
    fn add(&mut self, weight: f64, residual: f64, parts: f64) {
        self.rss.add(weight * residual * residual);
        self.parts = self.parts.max(parts);
    }
}

/// Solves the normal equations of `n` coefficients and returns them with the sum of squared
/// residuals, which is zero for a perfect fit, and the largest size of the parts of a residual. `pass` returns what the given coefficients leave
/// and adds what the equations ask of these residuals. Every round corrects the coefficients by
/// the solution for the residuals, until rounding is all that is left to correct.
fn least_squares(
    n: usize,
    design: Option<&Design>,
    mut pass: impl FnMut(&[Dd], &mut [Dd]) -> Left,
) -> Result<(Vec<Dd>, f64, f64), Error> {
    let mut coefficients = vec![dd::ZERO; n];
    let mut asked = vec![dd::ZERO; n];
    let mut before = f64::INFINITY;
    loop {
        asked.fill(dd::ZERO);
        let left = pass(&coefficients, &mut asked);
        let rss = left.rss.total();
        if !rss.is_finite() || !are_finite(&asked) {
            return Err(Error::out_of_range(
                "The normal equations of a panel fit overflowed binary64.",
            ));
        }
        let Some(design) = design else {
            return Ok((coefficients, rss, left.parts));
        };
        let correction = design.solver.solve_double(&asked)?;
        // How far a coefficient moves the fitted values.
        let step = (0..n)
            .map(|j| correction[j].hi.abs() * design.size(j))
            .fold(0.0_f64, f64::max);
        if step <= 1e-17 * rss.sqrt() || step > 0.25 * before || step.is_nan() {
            return Ok((coefficients, rss, left.parts));
        }
        before = step;
        for (b, &c) in coefficients.iter_mut().zip(&correction) {
            *b = dd::add(*b, c);
        }
    }
}

/// The normal equations of a fit, with about 32 digits: predictors that move almost together leave
/// the last digits of the cross-products to decide the inverse.
struct Design {
    n: usize,
    gram: Vec<Dd>,
    solver: cholesky::Solver,
}

impl Design {
    fn new(
        n: usize,
        gram: &[Dd],
        singular_msg: &'static str,
        ill_cond_msg: &'static str,
    ) -> Result<Self, Error> {
        let solver = cholesky::precise_solver(n, gram).map_err(|e| {
            if e == cholesky::NOT_POSITIVE_DIAGONAL
                || e == cholesky::NOT_POSITIVE_DEFINITE
                || e == cholesky::BELOW_FLOOR
            {
                Error::not_identified(singular_msg)
            } else if e == cholesky::TOO_ILL_CONDITIONED {
                Error::precision(ill_cond_msg)
            } else {
                e
            }
        })?;
        Ok(Self {
            n,
            gram: gram.to_vec(),
            solver,
        })
    }

    /// The root of the sum of the squares of column `j`.
    fn size(&self, j: usize) -> f64 {
        self.gram[j * self.n + j].hi.sqrt()
    }

    /// The inverse of the cross-products in the units of the data. `shift` takes the intercept from
    /// the centre of the predictors to zero. It is empty without an intercept.
    fn bread(&self, shift: &[Dd]) -> Result<Vec<f64>, Error> {
        if shift.is_empty() {
            return Ok(self.solver.inverse().to_vec());
        }
        // Column j is what the inverse makes of the j-th coefficient.
        let n = self.n;
        let mut out = vec![0.0; n * n];
        for c in 0..n {
            let mut right = vec![dd::ZERO; n];
            right[c] = dd::ONE;
            if c == 0 {
                for (r, &s) in right[1..].iter_mut().zip(shift) {
                    *r = dd::neg(s);
                }
            }
            let mut column = self.solver.solve_double(&right)?;
            to_zero(&mut column, shift);
            for r in c..n {
                out[r * n + c] = column[r].hi;
            }
        }
        mirror_lower_to_upper(n, &mut out);
        if out.iter().any(|v| !v.is_finite()) {
            return Err(Error::out_of_range(
                "A transformed covariance matrix entry is not finite.",
            ));
        }
        Ok(out)
    }
}

/// Takes the first of the coefficients from the centre of the predictors to zero.
fn to_zero(coefficients: &mut [Dd], shift: &[Dd]) {
    if !shift.is_empty() {
        coefficients[0] = dd::sub(coefficients[0], dot_dd(shift, &coefficients[1..]));
    }
}

fn dot_dd(a: &[Dd], b: &[Dd]) -> Dd {
    let products = a.iter().zip(b).map(|(&a, &b)| dd::mul(a, b));
    products.fold(dd::ZERO, dd::add)
}

/// Adds `by` times the row to the sums.
fn add_scaled(sums: &mut [Dd], row: &[Dd], by: Dd) {
    for (sum, &v) in sums.iter_mut().zip(row) {
        *sum = dd::add(*sum, dd::mul(v, by));
    }
}

fn are_finite(values: &[Dd]) -> bool {
    values.iter().all(|v| v.hi.is_finite())
}

struct EntityGroup {
    entity_id: usize,
    row_indices: Vec<usize>,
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

    Ok(by_entity
        .into_iter()
        .map(|(entity_id, row_indices)| EntityGroup {
            entity_id,
            row_indices,
        })
        .collect())
}

fn time_invariant(data: &PanelData, groups: &[EntityGroup], j: usize) -> bool {
    let value = move |&row: &usize| data.observations[row].x[j];
    constant_within(
        groups.len(),
        |i| groups[i].row_indices.iter().map(value),
        data.observations.iter().map(|o| o.x[j]),
    )
}

fn common_mean(data: &PanelData, groups: &[EntityGroup], j: usize) -> bool {
    if means_overlap(data, groups, j, |x| {
        let r = radius(x);
        (-r, r)
    }) {
        return true;
    }
    // Intersect [mean, mean + tolerance] for every group. Adding
    // the same width to each observation avoids rounding the means.
    let tolerance = group_tolerance(data.observations.iter().map(|o| o.x[j]));
    tolerance > 0. && means_overlap(data, groups, j, |_| (0., tolerance))
}

/// Compare the endpoints by exact cross multiplication, including
/// when two groups have different numbers of observations.
fn means_overlap(
    data: &PanelData,
    groups: &[EntityGroup],
    j: usize,
    offsets: impl Fn(f64) -> (f64, f64),
) -> bool {
    let interval = |group: &EntityGroup| {
        let (mut low, mut high) = (ExactSum::new(), ExactSum::new());
        for &idx in &group.row_indices {
            let x = data.observations[idx].x[j];
            let (a, b) = offsets(x);
            low.add(x);
            low.add(a);
            high.add(x);
            high.add(b);
        }
        let n = group.row_indices.len();
        ((low, n), (high, n))
    };
    let (mut low, mut high) = interval(&groups[0]);
    for g in &groups[1..] {
        let (a, b) = interval(g);
        if a.0.mean_above(a.1, &low.0, low.1) {
            low = a;
        }
        if high.0.mean_above(high.1, &b.0, b.1) {
            high = b;
        }
        if low.0.mean_above(low.1, &high.0, high.1) {
            return false;
        }
    }
    true
}

fn mirror_lower_to_upper(n: usize, a: &mut [f64]) {
    for r in 0..n {
        for c in 0..r {
            a[c * n + r] = a[r * n + c];
        }
    }
}

fn add_outer_product_lower(n: usize, v: &[f64], out: &mut [RowSum]) {
    for r in 0..n {
        let vr = v[r];
        for c in 0..=r {
            out[r * n + c].add(vr * v[c]);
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

/// The entity-clustered covariance `B (sum_i s_i s_i') B` of a fit.
///
/// Every entity adds the outer product of `B s_i`. With nearly collinear predictors the entries of
/// `B` are huge, and only the products `B s_i` are of the size of the answer.
struct Clustered<'a> {
    design: &'a Design,
    /// What takes the intercept from the centre of the predictors to zero, or nothing without one.
    shift: &'a [Dd],
    covariance: Vec<RowSum>,
}

impl<'a> Clustered<'a> {
    fn new(design: &'a Design, shift: &'a [Dd]) -> Self {
        Self {
            design,
            shift,
            covariance: vec![RowSum::default(); design.n * design.n],
        }
    }

    fn add(&mut self, score: &[Dd]) -> Result<(), Error> {
        let mut moved = self.design.solver.solve_double(score)?;
        to_zero(&mut moved, self.shift);
        let moved: Vec<f64> = moved.iter().map(|m| m.hi).collect();
        add_outer_product_lower(moved.len(), &moved, &mut self.covariance);
        Ok(())
    }

    fn finish(self, n: usize) -> Result<Vec<f64>, Error> {
        let mut covariance: Vec<_> = self.covariance.into_iter().map(RowSum::total).collect();
        mirror_lower_to_upper(n, &mut covariance);
        if covariance.iter().any(|v| !v.is_finite()) {
            return Err(Error::out_of_range(
                "An entity-clustered covariance entry is not finite.",
            ));
        }
        Ok(covariance)
    }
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
        let t = if coefficients[j] == 0.0 {
            0.0
        } else {
            coefficients[j] / s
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
