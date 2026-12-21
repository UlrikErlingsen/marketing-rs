//! Perceptual positioning maps (PCA biplots) and joint-space preference vector mapping.
//!
//! # Sources and conventions
//!
//! - Principal component analysis and biplot displays:
//!   - K. R. Gabriel (1971, not opened), "The Biplot Graphic Display of Matrices with Application to
//!     Principal Component Analysis", *Biometrika* 58(3), 453-467.
//!     <https://doi.org/10.1093/biomet/58.3.453>.
//!   - I. T. Jolliffe (2002, not opened), *Principal Component Analysis*, 2nd ed., Springer, New York.
//!     <https://doi.org/10.1007/b98835>.
//! - External joint-space preference vector mapping (PREFMAP vector model):
//!   - J. D. Carroll (1972, not opened), "Individual Differences and Multidimensional Scaling", in
//!     R. N. Shepard, A. K. Romney, and S. B. Nerlove (eds.), *Multidimensional Scaling:
//!     Theory and Applications in the Behavioral Sciences*, Vol. 1: Theory, Seminar Press,
//!     New York.
//!
//! # Conventions
//!
//! - Given a brand-by-attribute rating matrix `X` (`n_brands >= 2`, `n_attrs >= 2`),
//!   [`perceptual_map`] mean-centers every attribute. When [`PerceptualMapConfig::standardize`]
//!   is `true`, each attribute is additionally divided by its sample standard deviation
//!   (`ddof = 1`), yielding PCA on the sample correlation matrix `S = (1 / (n - 1)) Z^T Z`.
//!   When `false`, PCA is performed on the sample covariance matrix of centered ratings.
//! - Symmetric eigendecomposition of `S` is computed in pure Rust via cyclic Jacobi rotations
//!   with Rutishauser updates, sorted in descending eigenvalue order. Each eigenvector uses the
//!   deterministic sign convention that its largest-magnitude entry (ties broken by lowest index)
//!   is positive.
//! - For the retained `m = n_components` components, [`perceptual_map`] pairs this crate's
//!   row-metric brand scores with column-metric attribute loadings rather than a single
//!   inner-product `Y = G H'` factorization:
//!   - `brand_scores` (`n_brands × m`) equals `Z V_m`, where columns of `V_m` are the retained
//!     unit eigenvectors. The distances between rows of `brand_scores` are the Euclidean
//!     distances between the brands' projections on the retained components. In real arithmetic, retaining all positive-variance components preserves all
//!     pairwise distances. Dropping components can bring some brands closer or make them coincide.
//!   - `attribute_loadings` (`n_attrs × m`) equals `V_m Lambda_m^{1/2}` (element-wise
//!     `v_k[j] * sqrt(lambda_k)`, using sample covariance denominator `n - 1`). Under
//!     standardization and for positive eigenvalues, `attribute_loadings[j][k]` estimates the correlation between attribute
//!     `j` and component `k`, which follows directly from `S v_k = lambda_k v_k` for
//!     unit-variance columns.
//!   - `pairwise_distances` (`n_brands × n_brands`) gives the Euclidean distances between brands
//!     in the retained `m`-dimensional perceptual space.
//! - [`fit_preference_vectors`] fits an ordinary least-squares (OLS) linear preference model
//!   `y_i = alpha_i + X beta_i` for each respondent or segment `i` using Householder QR
//!   factorization of the centered brand coordinate matrix, returning the intercept, slope
//!   coefficients, preference direction (see `PreferenceVector::direction`), `R^2`, and
//!   prediction helpers for
//!   hypothetical new brand positions.
//!
//! ```
//! use marketing::positioning::{PerceptualMapConfig, fit_preference_vectors, perceptual_map};
//!
//! let ratings = [
//!     [9.0, 8.5, 2.0, 2.5],
//!     [8.0, 7.5, 3.0, 3.0],
//!     [2.0, 2.5, 9.0, 8.5],
//!     [3.0, 3.5, 8.0, 7.5],
//!     [5.5, 6.0, 5.0, 5.5],
//! ];
//! let map = perceptual_map(&ratings, &PerceptualMapConfig::default())?;
//! assert_eq!(map.brand_scores.len(), 5);
//! assert_eq!(map.brand_scores[0].len(), 2);
//! assert!(map.cumulative_variance_ratio[1] > 0.95);
//!
//! let preferences = [
//!     [9.0, 8.0, 2.0, 3.0, 5.5],
//!     [2.0, 3.0, 9.0, 8.0, 5.0],
//! ];
//! let pref_map = fit_preference_vectors(&map.brand_scores, &preferences)?;
//! assert!(pref_map.vectors[0].r_squared > 0.95);
//! let preds = pref_map.predict_positions(&[[0.0, 0.0], [1.0, 0.0]])?;
//! assert_eq!(preds.len(), 2);
//! assert_eq!(preds[0].len(), 2);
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

/// Configuration for [`perceptual_map`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PerceptualMapConfig {
    /// Number of principal components to retain (`1 <= n_components <= n_attrs`).
    pub n_components: usize,
    /// When `true`, standardize attributes to unit sample variance (`ddof = 1`, correlation PCA).
    /// When `false`, only mean-center attributes (covariance PCA).
    pub standardize: bool,
}

impl Default for PerceptualMapConfig {
    /// Default perceptual map configuration: `n_components = 2`, `standardize = true`.
    fn default() -> Self {
        Self {
            n_components: 2,
            standardize: true,
        }
    }
}

impl PerceptualMapConfig {
    /// Construct a configuration with `n_components` and `standardize`.
    pub const fn new(n_components: usize, standardize: bool) -> Self {
        Self {
            n_components,
            standardize,
        }
    }
}

/// Output of a PCA perceptual map / biplot ([`perceptual_map`]).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PerceptualMap {
    /// Brand coordinates in the retained principal-component space (`n_brands × n_components`).
    pub brand_scores: Vec<Vec<f64>>,
    /// Attribute loadings `v_k * sqrt(lambda_k)` (`n_attrs × n_components`).
    pub attribute_loadings: Vec<Vec<f64>>,
    /// Retained eigenvalues in descending order (`n_components`).
    pub eigenvalues: Vec<f64>,
    /// Proportion of total variance explained by each retained component (`n_components`).
    pub explained_variance_ratio: Vec<f64>,
    /// Cumulative proportion of total variance explained (`n_components`).
    pub cumulative_variance_ratio: Vec<f64>,
    /// Symmetric matrix of pairwise Euclidean distances between brands in the retained space
    /// (`n_brands × n_brands`).
    pub pairwise_distances: Vec<Vec<f64>>,
}

/// Fitted OLS preference vector for a single respondent or segment.
///
/// Models preference ratings as `y_b = intercept + sum_k coordinates[b][k] * coefficients[k]`.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PreferenceVector {
    /// OLS intercept (`alpha_i`).
    pub intercept: f64,
    /// OLS slope coefficients (`beta_i`), one per perceptual dimension.
    pub coefficients: Vec<f64>,
    /// Preference direction: `beta_i` divided by its computed Euclidean norm. Close to unit
    /// length unless that norm is subnormal. All zeros if the norm is zero or overflows.
    pub direction: Vec<f64>,
    /// Coefficient of determination (`R^2` in `[0.0, 1.0]`; `0.0` when ratings are constant).
    pub r_squared: f64,
}

impl PreferenceVector {
    fn validate(&self) -> Result<(), Error> {
        if self.coefficients.is_empty() {
            return Err(Error::invalid("preference vector has no dimensions"));
        }
        if !self.intercept.is_finite() || self.coefficients.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "preference vector parameters and position coordinates must be finite",
            ));
        }
        Ok(())
    }

    /// Predict this respondent's preference score for a hypothetical brand at `position`.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `position.len()` differs
    ///   from `self.coefficients.len()`, if `position` or stored parameters contain non-finite
    ///   values, or if `self.coefficients` is empty.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the predicted score overflows
    ///   finite binary64 range.
    pub fn predict(&self, position: &[f64]) -> Result<f64, Error> {
        self.validate()?;
        if position.len() != self.coefficients.len() {
            return Err(Error::invalid(
                "brand position length must match preference vector dimensionality",
            ));
        }
        if position.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "preference vector parameters and position coordinates must be finite",
            ));
        }
        let mut score = self.intercept;
        for (&c, &x) in self.coefficients.iter().zip(position.iter()) {
            score += c * x;
        }
        if !score.is_finite() {
            return Err(Error::out_of_range(
                "predicted preference score exceeds finite range",
            ));
        }
        Ok(score)
    }
}

/// Joint-space preference mapping result across all respondents or segments.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PreferenceMap {
    /// Fitted preference vector for each respondent or segment.
    pub vectors: Vec<PreferenceVector>,
}

impl PreferenceMap {
    /// Predict preference scores for every respondent across hypothetical new brand `positions`.
    ///
    /// Returns a matrix of shape `n_respondents × n_positions`, where entry `[i][p]` is
    /// respondent `i`'s predicted preference for hypothetical brand `p`.
    /// Returns an empty inner vector per respondent if `positions` is empty (after validating
    /// every stored preference vector).
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any position has the
    ///   wrong dimensionality or non-finite coordinates, or if any stored preference vector is
    ///   invalid.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any predicted score
    ///   overflows finite binary64 range.
    pub fn predict_positions<R: AsRef<[f64]>>(
        &self,
        positions: &[R],
    ) -> Result<Vec<Vec<f64>>, Error> {
        for pv in &self.vectors {
            pv.validate()?;
        }
        let mut out = Vec::with_capacity(self.vectors.len());
        for pv in &self.vectors {
            let mut row = Vec::with_capacity(positions.len());
            for pos in positions {
                row.push(pv.predict(pos.as_ref())?);
            }
            out.push(row);
        }
        Ok(out)
    }
}

fn validate_matrix<R: AsRef<[f64]>>(
    data: &[R],
    min_rows: usize,
    min_cols: usize,
    label: &'static str,
) -> Result<(usize, usize), Error> {
    if data.len() < min_rows {
        return Err(Error::invalid(label));
    }
    let cols = data[0].as_ref().len();
    if cols < min_cols {
        return Err(Error::invalid(label));
    }
    for row in data {
        let r = row.as_ref();
        if r.len() != cols {
            return Err(Error::invalid("all matrix rows must have equal length"));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("all matrix entries must be finite"));
        }
    }
    Ok((data.len(), cols))
}

// Center in units of the column span, before forming any square.
// Return the location and scale needed to undo the transformation.
fn center_column(column: &mut [f64]) -> Result<(f64, f64), Error> {
    let origin = column[0];
    let span = column
        .iter()
        .map(|&x| (x - origin).abs())
        .fold(0.0, f64::max);
    if !span.is_finite() || span == 0.0 {
        return Err(Error::out_of_range(
            "column span is outside the positive finite range",
        ));
    }
    for v in column.iter_mut() {
        *v = (*v - origin) / span;
    }
    let mean = column.iter().sum::<f64>() / column.len() as f64;
    for v in column {
        *v -= mean;
    }
    Ok((mean.mul_add(span, origin), span))
}

fn vec_norm(v: &[f64]) -> f64 {
    let max_abs = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if max_abs == 0.0 {
        return 0.0;
    }
    let ss: f64 = v
        .iter()
        .map(|&x| {
            let s = x / max_abs;
            s * s
        })
        .sum();
    max_abs * ss.sqrt()
}

fn euclidean_distance(a: &[f64], b: &[f64]) -> Result<f64, Error> {
    let max_diff = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    if max_diff == 0.0 {
        return Ok(0.0);
    }
    if !max_diff.is_finite() {
        return Err(Error::out_of_range(
            "Euclidean distance exceeds finite range",
        ));
    }
    let ss: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x - y) / max_diff;
            d * d
        })
        .sum();
    let dist = max_diff * ss.sqrt();
    if !dist.is_finite() {
        return Err(Error::out_of_range(
            "Euclidean distance exceeds finite range",
        ));
    }
    Ok(dist)
}

/// Cyclic Jacobi eigendecomposition of a symmetric `p × p` matrix `sym` (row-major).
///
/// Returns `(eigenvalues, eigenvectors)` sorted in descending eigenvalue order, where
/// `eigenvectors[k]` is the unit-length eigenvector for `eigenvalues[k]` with its
/// largest-magnitude entry positive.
fn jacobi_symmetric_eigen(sym: &[f64], p: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
    let mut a = sym.to_vec();
    let mut v = vec![0.0_f64; p * p];
    for i in 0..p {
        v[i * p + i] = 1.0;
    }

    let scale = vec_norm(&a);
    if !scale.is_finite() {
        return Err(Error::out_of_range(
            "covariance or correlation matrix norm exceeds finite range",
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
        // Sample covariance/correlation matrices are positive semidefinite; clamp tiny
        // negative floating-point rounding residuals to 0.0.
        raw_evals.push(ev.max(0.0));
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
        // Deterministic sign convention: largest-magnitude entry positive (ties: lowest index).
        let mut max_idx = 0usize;
        let mut max_mag = -1.0_f64;
        for (idx, &val) in vec_col.iter().enumerate() {
            let mag = val.abs();
            if mag > max_mag + 4.0 * f64::EPSILON {
                max_mag = mag;
                max_idx = idx;
            }
        }
        if vec_col[max_idx] < 0.0 {
            for val in &mut vec_col {
                *val = -*val;
            }
        }
        eigenvectors.push(vec_col);
    }

    Ok((eigenvalues, eigenvectors))
}

/// Compute a PCA perceptual map / biplot (Gabriel 1971, not opened; Jolliffe 2002, not opened) from a
/// brand-by-attribute rating matrix.
///
/// Requires at least 2 brands (`n_brands >= 2`), at least 2 attributes (`n_attrs >= 2`),
/// and `1 <= config.n_components <= n_attrs`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `ratings` has fewer than
///   2 brands or 2 attributes, unequal row lengths, non-finite values, zero total variance,
///   any constant attribute when `config.standardize` is `true`, or `config.n_components`
///   outside `1..=n_attrs`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate statistics,
///   scores, or distances overflow finite binary64 range.
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed) if symmetric Jacobi
///   eigendecomposition fails to converge.
pub fn perceptual_map<R: AsRef<[f64]>>(
    ratings: &[R],
    config: &PerceptualMapConfig,
) -> Result<PerceptualMap, Error> {
    let (n_brands, n_attrs) = validate_matrix(
        ratings,
        2,
        2,
        "ratings matrix must have at least 2 brands and at least 2 attributes",
    )?;
    if config.n_components == 0 || config.n_components > n_attrs {
        return Err(Error::invalid(
            "n_components must satisfy 1 <= n_components <= n_attrs",
        ));
    }

    let denom = (n_brands - 1) as f64;

    // Mean-center and optionally standardize by sample standard deviation (ddof = 1).
    let mut z = vec![vec![0.0_f64; n_attrs]; n_brands];
    for j in 0..n_attrs {
        let first = ratings[0].as_ref()[j];
        if ratings.iter().all(|r| r.as_ref()[j] == first) {
            if config.standardize {
                return Err(Error::invalid(
                    "cannot standardize an attribute with zero variance across brands",
                ));
            }
            for row_z in &mut z {
                row_z[j] = 0.0;
            }
            continue;
        }
        let mut column: Vec<_> = ratings.iter().map(|r| r.as_ref()[j]).collect();
        let (_, span) = center_column(&mut column)?;
        let scale = if config.standardize {
            denom.sqrt() / vec_norm(&column)
        } else {
            span
        };
        for (row, v) in z.iter_mut().zip(column) {
            row[j] = v * scale;
        }
    }

    let mut cov = vec![0.0_f64; n_attrs * n_attrs];
    for a in 0..n_attrs {
        for b in a..n_attrs {
            let mut dot = 0.0_f64;
            for row_z in &z {
                dot += row_z[a] * row_z[b];
            }
            // A correlation matrix has an exact unit diagonal. A one-ulp
            // mismatch here can reverse the sign of a tied loading.
            let entry = if config.standardize && a == b {
                1.0
            } else {
                dot / denom
            };
            if !entry.is_finite() {
                return Err(Error::out_of_range(
                    "covariance matrix entry exceeds finite range",
                ));
            }
            cov[a * n_attrs + b] = entry;
            cov[b * n_attrs + a] = entry;
        }
    }

    let trace: f64 = (0..n_attrs).map(|j| cov[j * n_attrs + j]).sum();
    if trace <= 0.0 {
        return Err(Error::invalid(
            "ratings matrix has zero total variance across brands",
        ));
    }

    let (all_evals, all_evecs) = jacobi_symmetric_eigen(&cov, n_attrs)?;
    let total_var: f64 = all_evals.iter().sum();
    if total_var <= 0.0 || !total_var.is_finite() {
        return Err(Error::invalid(
            "ratings matrix has zero total variance across brands",
        ));
    }

    let m = config.n_components;
    let eigenvalues = all_evals[..m].to_vec();
    let mut explained_variance_ratio = Vec::with_capacity(m);
    let mut cumulative_variance_ratio = Vec::with_capacity(m);
    let mut cum = 0.0_f64;
    for &ev in &eigenvalues {
        let ratio = ev / total_var;
        cum += ratio;
        explained_variance_ratio.push(ratio);
        cumulative_variance_ratio.push(cum);
    }

    // Brand scores: Z * V_m (`n_brands × m`).
    let mut brand_scores = vec![vec![0.0_f64; m]; n_brands];
    for (scores_row, z_row) in brand_scores.iter_mut().zip(&z) {
        for (score_dst, evec_col) in scores_row.iter_mut().zip(&all_evecs[..m]) {
            let mut score = 0.0_f64;
            for (&zj, &ej) in z_row.iter().zip(evec_col) {
                score += zj * ej;
            }
            if !score.is_finite() {
                return Err(Error::out_of_range("brand score exceeds finite range"));
            }
            *score_dst = score;
        }
    }

    // Attribute loadings: V_m * Lambda_m^(1/2) (`n_attrs × m`).
    let mut attribute_loadings = vec![vec![0.0_f64; m]; n_attrs];
    for (k, (&ev, evec_col)) in eigenvalues.iter().zip(&all_evecs[..m]).enumerate() {
        let scale = ev.sqrt();
        for (loading_row, &ej) in attribute_loadings.iter_mut().zip(evec_col) {
            let loading = ej * scale;
            if !loading.is_finite() {
                return Err(Error::out_of_range(
                    "attribute loading exceeds finite range",
                ));
            }
            loading_row[k] = loading;
        }
    }

    // Pairwise Euclidean distances in the retained perceptual space (`n_brands × n_brands`).
    let mut pairwise_distances = vec![vec![0.0_f64; n_brands]; n_brands];
    for i in 0..n_brands {
        for j in (i + 1)..n_brands {
            let dist = euclidean_distance(&brand_scores[i], &brand_scores[j])?;
            pairwise_distances[i][j] = dist;
            pairwise_distances[j][i] = dist;
        }
    }

    Ok(PerceptualMap {
        brand_scores,
        attribute_loadings,
        eigenvalues,
        explained_variance_ratio,
        cumulative_variance_ratio,
        pairwise_distances,
    })
}

/// Fit linear joint-space preference vectors by OLS with this crate's model
/// `y_i = alpha_i + X beta_i` (a PREFMAP-style vector model; Carroll 1972, not opened) for each
/// respondent or segment across brands positioned at `brand_coords`.
///
/// `brand_coords` has shape `n_brands × d` (`d >= 1`, `n_brands >= d + 1`) and full column
/// rank after mean-centering. `preferences` has shape `n_respondents × n_brands`
/// (`n_respondents >= 1`), where `preferences[i][b]` is respondent `i`'s rating of brand `b`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `brand_coords` or
///   `preferences` is empty, ragged, contains non-finite values, has mismatched `n_brands`,
///   or has `n_brands < d + 1`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if centered `brand_coords`
///   is collinear or numerically rank-deficient.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate sums or OLS
///   coefficients overflow finite binary64 range.
pub fn fit_preference_vectors<R1: AsRef<[f64]>, R2: AsRef<[f64]>>(
    brand_coords: &[R1],
    preferences: &[R2],
) -> Result<PreferenceMap, Error> {
    let (n_brands, d) = validate_matrix(
        brand_coords,
        2,
        1,
        "brand_coords must have at least 2 brands and at least 1 coordinate dimension",
    )?;
    if n_brands < d + 1 {
        return Err(Error::invalid(
            "fitting preference vectors requires at least n_dims + 1 brands",
        ));
    }
    let (n_resp, pref_brands) = validate_matrix(
        preferences,
        1,
        2,
        "preferences must have at least 1 respondent and match brand count",
    )?;
    if pref_brands != n_brands {
        return Err(Error::invalid(
            "each respondent preference row must have length equal to n_brands",
        ));
    }

    for j in 0..d {
        let first = brand_coords[0].as_ref()[j];
        if brand_coords.iter().all(|row| row.as_ref()[j] == first) {
            return Err(Error::not_identified(
                "brand coordinates contain a constant dimension; preference vector is not identified",
            ));
        }
    }

    let mut x_mean = vec![0.0; d];
    let mut x_scale = vec![0.0; d];
    let mut r_mat = vec![0.0; n_brands * d];
    for j in 0..d {
        let mut column: Vec<_> = brand_coords.iter().map(|r| r.as_ref()[j]).collect();
        (x_mean[j], x_scale[j]) = center_column(&mut column)?;
        for (b, v) in column.into_iter().enumerate() {
            r_mat[b * d + j] = v;
        }
    }

    let mut reflectors: Vec<Vec<f64>> = Vec::with_capacity(d);
    for k in 0..d {
        let col_slice: Vec<f64> = (k..n_brands).map(|row| r_mat[row * d + k]).collect();
        let sigma = vec_norm(&col_slice);
        if !sigma.is_finite() {
            return Err(Error::out_of_range(
                "brand coordinate norm exceeds finite range",
            ));
        }
        if sigma == 0.0 {
            return Err(Error::not_identified(
                "brand coordinates are rank-deficient; preference vector is not identified",
            ));
        }
        let sign = if col_slice[0] >= 0.0 { 1.0 } else { -1.0 };
        let mut v = col_slice;
        v[0] += sign * sigma;
        let v_norm = vec_norm(&v);
        if v_norm == 0.0 || !v_norm.is_finite() {
            return Err(Error::not_identified(
                "brand coordinates are rank-deficient; preference vector is not identified",
            ));
        }
        for entry in &mut v {
            *entry /= v_norm;
        }

        // Apply H_k = I - 2 v v^T to columns k..d of `r_mat`.
        r_mat[k * d + k] = -sign * sigma;
        for row in (k + 1)..n_brands {
            r_mat[row * d + k] = 0.0;
        }
        for col in (k + 1)..d {
            let mut dot = 0.0_f64;
            for (idx, &vi) in v.iter().enumerate() {
                dot += vi * r_mat[(k + idx) * d + col];
            }
            for (idx, &vi) in v.iter().enumerate() {
                r_mat[(k + idx) * d + col] -= 2.0 * dot * vi;
            }
        }
        reflectors.push(v);
    }

    // Numerical rank check on diagonal of R.
    let mut max_diag = 0.0_f64;
    let mut min_diag = f64::INFINITY;
    for k in 0..d {
        let diag = r_mat[k * d + k].abs();
        if !diag.is_finite() {
            return Err(Error::out_of_range("QR factor exceeds finite range"));
        }
        if diag > max_diag {
            max_diag = diag;
        }
        if diag < min_diag {
            min_diag = diag;
        }
    }
    if max_diag == 0.0 || min_diag <= 1e-12 * max_diag {
        return Err(Error::not_identified(
            "brand coordinates are collinear or numerically rank-deficient",
        ));
    }

    let mut vectors = Vec::with_capacity(n_resp);
    for resp in preferences {
        let y = resp.as_ref();
        let first = y[0];
        if y.iter().all(|&v| v == first) {
            vectors.push(PreferenceVector {
                intercept: first,
                coefficients: vec![0.0; d],
                direction: vec![0.0; d],
                r_squared: 0.0,
            });
            continue;
        }
        let mut qty = y.to_vec();
        let (y_mean, y_scale) = center_column(&mut qty)?;
        let ss_tot: f64 = qty.iter().map(|v| v * v).sum();

        // Apply Q^T = H_{d-1} ... H_0 to centered preference ratings.
        for (k, v) in reflectors.iter().enumerate() {
            let mut dot = 0.0_f64;
            for (idx, &vi) in v.iter().enumerate() {
                dot += vi * qty[k + idx];
            }
            for (idx, &vi) in v.iter().enumerate() {
                qty[k + idx] -= 2.0 * dot * vi;
            }
        }

        // Back-substitution on upper-triangular R (top d × d block of `r_mat`).
        let mut beta = vec![0.0_f64; d];
        for k in (0..d).rev() {
            let mut rhs = qty[k];
            for col in (k + 1)..d {
                rhs -= r_mat[k * d + col] * beta[col];
            }
            let val = rhs / r_mat[k * d + k];
            if !val.is_finite() {
                return Err(Error::out_of_range(
                    "OLS preference coefficient exceeds finite range",
                ));
            }
            beta[k] = val;
        }

        let mut intercept = y_mean;
        for j in 0..d {
            beta[j] = (beta[j] * y_scale) / x_scale[j];
            if !beta[j].is_finite() {
                return Err(Error::out_of_range(
                    "preference slope overflowed in original units",
                ));
            }
            intercept = (-x_mean[j]).mul_add(beta[j], intercept);
        }
        if !intercept.is_finite() {
            return Err(Error::out_of_range(
                "OLS preference intercept exceeds finite range",
            ));
        }

        // Orthogonal transformations preserve lengths. The last n-d
        // entries of Q^T y are exactly the residual in rotated coordinates.
        let ss_res: f64 = qty[d..].iter().map(|v| v * v).sum();
        let r_squared = (1.0 - ss_res / ss_tot).clamp(0.0, 1.0);
        let beta_norm = vec_norm(&beta);
        let direction = if beta_norm == 0.0 {
            vec![0.0; d]
        } else {
            beta.iter().map(|&v| v / beta_norm).collect()
        };

        vectors.push(PreferenceVector {
            intercept,
            coefficients: beta,
            direction,
            r_squared,
        });
    }

    Ok(PreferenceMap { vectors })
}
