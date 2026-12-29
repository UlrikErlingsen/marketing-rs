// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Hierarchical and grouped forecast reconciliation (OLS, WLS, and MinT).
//!
//! Given a collection of `m` time series obeying linear aggregation constraints `y = S b`
//! where `S` is an `m x n` full-column-rank summing matrix (`m >= n >= 1`) mapping `n`
//! bottom-level series `b` to all `m` series `y`, independent base forecasts `y_hat`
//! generally fail to aggregate coherently. This module implements the minimum-trace
//! linear unbiased reconciliation projector (Wickramasuriya, Athanasopoulos, and Hyndman
//! 2019, Theorem 1, eqs. 9 and 11; Hyndman et al. 2011):
//!
//! `b_tilde = P y_hat`, `y_tilde = S b_tilde`, where `P = (S^T W^{-1} S)^{-1} S^T W^{-1}`,
//!
//! The trace is minimal when the base forecasts are unbiased and `W` is proportional to the
//! covariance of their errors. The methods below differ in what they take for `W`, and none of
//! them checks those two conditions:
//!
//! - [`ReconciliationMethod::Ols`]: `W = I_m` (Hyndman et al. 2011; Wickramasuriya et al.
//!   2019, Sec. 2.4 item 1).
//! - [`ReconciliationMethod::WlsStructural`]: `W = diag(S 1_n)` (structural scaling,
//!   Sec. 2.4 item 3).
//! - [`ReconciliationMethod::WlsVariance`]: `W = diag(w_1, ..., w_m)` with supplied
//!   positive base forecast error variances (Sec. 2.4 item 2).
//! - [`ReconciliationMethod::MinTCovariance`]: supplied symmetric positive-definite `m x m`
//!   error covariance matrix `W` (Theorem 1 eq. 9).
//! - [`ReconciliationMethod::MinTSample`]: unrestricted zero-mean sample covariance
//!   `W_1 = (1 / T) E^T E` from in-sample one-step forecast errors `E` (`T x m`, Sec. 2.4
//!   item 4).
//! - [`ReconciliationMethod::MinTShrink`]: diagonal-target correlation shrinkage
//!   `W_1^* = lambda_D diag(W_1) + (1 - lambda_D) W_1` with analytical intensity
//!   `lambda_D` clipped to `[0, 1]` following Schäfer and Strimmer (2005, Table 2 Target D,
//!   eqs. 8–10, Appendix A) and Wickramasuriya et al. (2019, Sec. 2.4 item 5).
//!
//! # Sources
//!
//! - R. J. Hyndman, R. A. Ahmed, G. Athanasopoulos, and H. L. Shang (2011), "Optimal
//!   Combination Forecasts for Hierarchical Time Series," *Computational Statistics & Data
//!   Analysis* 55(9), 2579–2589, DOI `10.1016/j.csda.2011.03.006` (author manuscript
//!   `https://robjhyndman.com/papers/Hierarchical6.pdf`, Sec. 2–3 eqs. 1–3, 8–10).
//! - S. L. Wickramasuriya, G. Athanasopoulos, and R. J. Hyndman (2019), "Optimal Forecast
//!   Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization,"
//!   *Journal of the American Statistical Association* 114(526), 804–819,
//!   DOI `10.1080/01621459.2018.1448825` (author manuscript
//!   `https://robjhyndman.com/papers/mint.pdf`, Sec. 2.1–2.4 eqs. 1–2, Lemma 1, Theorem 1
//!   eqs. 9–11 pp. 6–12).
//! - J. Schäfer and K. Strimmer (2005), "A Shrinkage Approach to Large-Scale Covariance
//!   Matrix Estimation and Implications for Functional Genomics," *Statistical Applications
//!   in Genetics and Molecular Biology* 4(1), Article 32, DOI `10.2202/1544-6115.1175`
//!   (author PDF `https://strimmerlab.github.io/publications/journals/shrinkcov2005.pdf`,
//!   Sec. 2.3–2.4 eqs. 8–10, Table 2 Target D pp. 9–13, Appendix A p. 26).
//!
//! # Examples
//!
//! ```
//! use marketing::reconciliation::{
//!     ReconciliationInput, ReconciliationMethod, reconcile_forecasts,
//! };
//!
//! // Hierarchy: Total = A + B
//! let s = [
//!     1.0, 1.0, // Total
//!     1.0, 0.0, // A
//!     0.0, 1.0, // B
//! ];
//! let base = [100.0, 40.0, 45.0];
//! let res = reconcile_forecasts(&ReconciliationInput {
//!     summing_matrix: &s,
//!     total_series: 3,
//!     bottom_series: 2,
//!     base_forecasts: &base,
//!     method: ReconciliationMethod::Ols,
//! })?;
//! assert!((res.reconciled_all[0] - (res.reconciled_all[1] + res.reconciled_all[2])).abs() < 1e-12);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::exact_sum::ExactSum;
use crate::{Error, cholesky};

/// Maximum total number of series `m` admitted by [`reconcile_forecasts`], matching the
/// crate's checked Cholesky solver ceiling (`128`).
pub const MAX_RECONCILIATION_SERIES: usize = cholesky::MAX_WIDE_ORDER;

/// Maximum residual covariance work (`n_obs * total_series * total_series`) admitted by
/// `MinTSample` and `MinTShrink` in [`reconcile_forecasts`] before refusing with
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit).
pub const MAX_RECONCILIATION_RESIDUAL_OPS: usize = 20_000_000;

/// Covariance weighting specification for [`reconcile_forecasts`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum ReconciliationMethod<'a> {
    /// Ordinary least squares reconciliation (`W = I_m`).
    Ols,
    /// Structural weighted least squares (`W = diag(S 1_n)`), requiring non-negative entries
    /// in `S` and strictly positive row sums.
    WlsStructural,
    /// Variance-scaled weighted least squares (`W = diag(variances)`), requiring `m`
    /// strictly positive finite variances.
    WlsVariance {
        /// Base forecast error variance for each of the `m` series.
        variances: &'a [f64],
    },
    /// Minimum-trace reconciliation using a caller-supplied symmetric positive-definite
    /// `m x m` row-major error covariance matrix `W`.
    MinTCovariance {
        /// Row-major `m x m` symmetric positive-definite covariance matrix.
        covariance: &'a [f64],
    },
    /// Minimum-trace reconciliation using the unrestricted zero-mean sample covariance
    /// `W_1 = (1 / n_obs) * E^T E` from an `n_obs x m` row-major matrix of in-sample
    /// one-step-ahead base forecast errors (`n_obs >= m` and `n_obs >= 2`).
    MinTSample {
        /// Row-major `n_obs x m` matrix of in-sample one-step base forecast errors.
        residuals: &'a [f64],
        /// Number of historical residual observations `T = n_obs`.
        n_obs: usize,
    },
    /// Minimum-trace reconciliation with Schäfer-Strimmer diagonal correlation shrinkage
    /// `W_1^* = lambda_D * diag(W_1) + (1 - lambda_D) * W_1` estimated from `n_obs >= 2`
    /// in-sample one-step-ahead base forecast errors.
    MinTShrink {
        /// Row-major `n_obs x m` matrix of in-sample one-step base forecast errors.
        residuals: &'a [f64],
        /// Number of historical residual observations `T = n_obs`.
        n_obs: usize,
    },
}

/// Output of [`reconcile_forecasts`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ReconciliationResult {
    /// Total number of series `m`.
    pub total_series: usize,
    /// Number of bottom-level series `n`.
    pub bottom_series: usize,
    /// Reconciled bottom-level forecasts `b_tilde = P y_hat` (length `n`).
    pub reconciled_bottom: Vec<f64>,
    /// Coherent reconciled forecasts for all series `y_tilde = S b_tilde` (length `m`).
    pub reconciled_all: Vec<f64>,
    /// Per-series reconciliation adjustments `y_tilde - y_hat` (length `m`).
    pub adjustments: Vec<f64>,
    /// Euclidean adjustment norm `||y_tilde - y_hat||_2`.
    pub base_discrepancy_norm: f64,
    /// Pre-reconciliation aggregation coherence residuals `y_hat - S b_hat` (length `m`). The bottom
    /// series `b_hat` are the last `n` rows when those are the identity matrix. Otherwise they are the
    /// unit rows of `S`, when each occurs exactly once. `None` when `S` does not say which rows are the
    /// bottom series, or when the calculation overflows. A category with one product has the same row as
    /// that product, so put the bottom series last.
    pub coherence_residuals_before: Option<Vec<f64>>,
    /// Euclidean norm `||y_hat - S b_hat||_2` before reconciliation, matching
    /// [`Self::coherence_residuals_before`].
    pub coherence_l2_before: Option<f64>,
    /// Post-reconciliation coherence residuals `y_tilde - S b_tilde` (length `m`). They are zero,
    /// because `y_tilde` is computed as `S b_tilde`.
    pub coherence_residuals_after: Vec<f64>,
    /// Euclidean norm `||y_tilde - S b_tilde||_2` after reconciliation.
    pub coherence_l2_after: f64,
    /// Row-major `n x n` reconciled bottom-level covariance factor `(S^T W^{-1} S)^{-1}`.
    /// For [`ReconciliationMethod::Ols`] and [`ReconciliationMethod::WlsStructural`] this
    /// equals the covariance up to the unknown common scale factor `k_h`.
    pub bottom_covariance: Vec<f64>,
    /// Analytical Schäfer-Strimmer correlation shrinkage intensity `lambda_D in [0, 1]`,
    /// populated only for [`ReconciliationMethod::MinTShrink`].
    pub shrinkage_intensity: Option<f64>,
}

#[derive(Clone, Copy)]
enum CovScale {
    Unit,
    Linear(f64),
    Squared(f64),
}

impl CovScale {
    fn rescale(self, v: f64, is_diag: bool) -> Result<f64, Error> {
        let out = match self {
            Self::Unit => v,
            Self::Linear(s) => v * s,
            Self::Squared(s) => (v * s) * s,
        };
        if !out.is_finite() {
            return Err(Error::out_of_range(
                "Reconciled bottom-level covariance overflowed binary64.",
            ));
        }
        if is_diag && v > 0.0 && (out == 0.0 || !out.is_normal()) {
            return Err(Error::below_normal(
                "Reconciled bottom-level covariance underflowed binary64.",
                out,
            ));
        }
        Ok(normalize_zero(out))
    }
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn check_residual_work_limit(t_obs: usize, m: usize) -> Result<(), Error> {
    let ops = t_obs
        .checked_mul(m)
        .and_then(|v| v.checked_mul(m))
        .ok_or_else(|| {
            Error::work_limit("Residual covariance work exceeds MAX_RECONCILIATION_RESIDUAL_OPS.")
        })?;
    if ops > MAX_RECONCILIATION_RESIDUAL_OPS {
        return Err(Error::work_limit(
            "Residual covariance work (n_obs * m^2) exceeds MAX_RECONCILIATION_RESIDUAL_OPS.",
        ));
    }
    Ok(())
}

/// Builds the unit-scaled zero-mean sample covariance `W_hat = (1 / T) E_hat^T E_hat`
/// where `E_hat = E / e_scale`, returning `(W_hat, e_cols, e_scale)` with `e_cols` stored
/// column-major (`m x T`, contiguous per series).
fn sample_zero_mean_covariance_and_cols(
    residuals: &[f64],
    t_obs: usize,
    m: usize,
) -> Result<(Vec<f64>, Vec<f64>, f64), Error> {
    let expected = t_obs
        .checked_mul(m)
        .ok_or_else(|| Error::out_of_range("Residual matrix dimensions overflowed usize."))?;
    if residuals.len() != expected {
        return Err(Error::invalid(
            "Residual matrix slice length must equal n_obs * total_series.",
        ));
    }
    check_residual_work_limit(t_obs, m)?;

    let mut e_scale = 0.0_f64;
    for &v in residuals {
        if !v.is_finite() {
            return Err(Error::invalid("All residual entries must be finite."));
        }
        let a = v.abs();
        if a > e_scale {
            e_scale = a;
        }
    }
    if e_scale == 0.0 {
        return Err(Error::not_identified(
            "Forecast-error covariance matrix W is not positive definite.",
        ));
    }

    // Pre-transpose and scale once (`m * T` divisions instead of `m^2 * T` strided divisions).
    let mut e_cols = Vec::new();
    e_cols
        .try_reserve_exact(expected)
        .map_err(|_| Error::work_limit("Residual transpose buffer allocation exceeded memory."))?;
    e_cols.resize(expected, 0.0_f64);
    for t in 0..t_obs {
        let row = &residuals[t * m..(t + 1) * m];
        for (i, &val) in row.iter().enumerate() {
            e_cols[i * t_obs + t] = val / e_scale;
        }
    }

    let t_f = t_obs as f64;
    let mut w = vec![0.0_f64; m * m];
    let mut acc = ExactSum::new();
    for i in 0..m {
        let col_i = &e_cols[i * t_obs..(i + 1) * t_obs];
        for j in 0..=i {
            let col_j = &e_cols[j * t_obs..(j + 1) * t_obs];
            acc.clear();
            for (&ei, &ej) in col_i.iter().zip(col_j) {
                acc.add(ei * ej);
            }
            let val = acc.div_by(t_f, "Sample forecast-error covariance overflowed binary64.")?;
            w[i * m + j] = val;
            w[j * m + i] = val;
        }
    }
    Ok((w, e_cols, e_scale))
}

/// Builds the unit-scaled zero-mean sample covariance `W_hat = (1 / T) E_hat^T E_hat`
/// where `E_hat = E / e_scale`, returning `(W_hat, e_scale)`.
fn sample_zero_mean_covariance_scaled(
    residuals: &[f64],
    t_obs: usize,
    m: usize,
) -> Result<(Vec<f64>, f64), Error> {
    let (w, _cols, e_scale) = sample_zero_mean_covariance_and_cols(residuals, t_obs, m)?;
    Ok((w, e_scale))
}

/// Computes the Schäfer-Strimmer (2005) diagonal-target correlation shrinkage covariance
/// matrix `W_1^* = lambda_D * diag(W_1) + (1 - lambda_D) * W_1` in unit-scaled form,
/// returning `(W_hat^*, e_scale, lambda_D)`.
///
/// Following Wickramasuriya et al. (2019, Sec. 2.4 item 5), base forecast errors are treated
/// as mean-zero with `W_1 = (1 / T) E^T E`, standardized columns `z_{ti} = e_{ti} / sqrt(W_{1,ii})`,
/// zero-mean empirical correlations `r_{ij} = (1 / T) sum_t z_{ti} z_{tj}`, and estimated entrywise
/// variance `Var_hat(r_{ij}) = (1 / (T * (T - 1))) sum_t (z_{ti} z_{tj} - r_{ij})^2` (Schäfer and
/// Strimmer 2005, Appendix A and eq. 10), truncated to `[0, 1]` (eq. 8).
fn mint_shrink_covariance_scaled(
    residuals: &[f64],
    t_obs: usize,
    m: usize,
) -> Result<(Vec<f64>, f64, f64), Error> {
    if t_obs < 2 {
        return Err(Error::invalid(
            "MinT shrinkage requires at least 2 historical residual observations.",
        ));
    }
    let (w1, mut z_cols, e_scale) = sample_zero_mean_covariance_and_cols(residuals, t_obs, m)?;
    let mut sd = Vec::with_capacity(m);
    for i in 0..m {
        let diag = w1[i * m + i];
        if !diag.is_finite() || diag <= 0.0 {
            return Err(Error::not_identified(
                "MinT shrinkage requires strictly positive mean-squared residual error for every series.",
            ));
        }
        let s = diag.sqrt();
        sd.push(s);
        for val in &mut z_cols[i * t_obs..(i + 1) * t_obs] {
            *val /= s;
        }
    }

    if m == 1 {
        return Ok((w1, e_scale, 1.0));
    }

    let t_f = t_obs as f64;
    let denom_var = t_f * ((t_obs - 1) as f64);

    let mut sum_var_r_acc = ExactSum::new();
    let mut sum_r_sq_acc = ExactSum::new();
    let mut ss_acc = ExactSum::new();

    for i in 0..m {
        let zi_col = &z_cols[i * t_obs..(i + 1) * t_obs];
        for j in (i + 1)..m {
            let zj_col = &z_cols[j * t_obs..(j + 1) * t_obs];
            let r_ij = w1[i * m + j] / (sd[i] * sd[j]);
            ss_acc.clear();
            for (&zi, &zj) in zi_col.iter().zip(zj_col) {
                let diff = zi * zj - r_ij;
                if !diff.is_finite() {
                    return Err(Error::out_of_range(
                        "MinT shrinkage intensity arithmetic overflowed binary64.",
                    ));
                }
                ss_acc.add(diff * diff);
            }
            let var_r = ss_acc.div_by(
                denom_var,
                "MinT shrinkage intensity arithmetic overflowed binary64.",
            )?;
            if !r_ij.is_finite() || !var_r.is_finite() {
                return Err(Error::out_of_range(
                    "MinT shrinkage intensity arithmetic overflowed binary64.",
                ));
            }
            // Symmetric off-diagonal pair (i, j) and (j, i) both contribute equally,
            // so factor of 2 cancels between numerator and denominator.
            sum_var_r_acc.add(var_r);
            sum_r_sq_acc.add(r_ij * r_ij);
        }
    }

    let sum_var_r =
        sum_var_r_acc.sum("MinT shrinkage intensity arithmetic overflowed binary64.")?;
    let sum_r_sq = sum_r_sq_acc.sum("MinT shrinkage intensity arithmetic overflowed binary64.")?;

    let lambda_d = if sum_r_sq == 0.0 {
        1.0
    } else {
        (sum_var_r / sum_r_sq).clamp(0.0, 1.0)
    };

    let mut w_shrunk = vec![0.0_f64; m * m];
    let keep = 1.0 - lambda_d;
    for i in 0..m {
        w_shrunk[i * m + i] = w1[i * m + i];
        for j in (i + 1)..m {
            let v = keep * w1[i * m + j];
            w_shrunk[i * m + j] = v;
            w_shrunk[j * m + i] = v;
        }
    }

    Ok((w_shrunk, e_scale, normalize_zero(lambda_d)))
}

/// Named inputs for [`reconcile_forecasts`].
///
/// The field names show at the call site which dimension is `total_series` and which is
/// `bottom_series`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReconciliationInput<'a> {
    /// Row-major summing matrix `S` of shape `total_series x bottom_series` (`y = S b`).
    pub summing_matrix: &'a [f64],
    /// Total number of series `m` across all levels of the hierarchy (`1 <= m <= 128`).
    pub total_series: usize,
    /// Number of bottom-level series `n` (`1 <= n <= total_series`).
    pub bottom_series: usize,
    /// Incoherent base forecasts `y_hat` of length `total_series`.
    pub base_forecasts: &'a [f64],
    /// Covariance weighting method (`Ols`, `WlsStructural`, `WlsVariance`, `MinT*`).
    pub method: ReconciliationMethod<'a>,
}

/// The row of each bottom series: the last `n` rows when they are the identity, and otherwise the unit rows when each
/// occurs exactly once. `None` when neither holds: an aggregate of one bottom series has that series' row, and then the
/// matrix does not say which of the two is the series.
fn bottom_rows(summing_matrix: &[f64], n: usize) -> Option<Vec<usize>> {
    let unit = |row: &[f64], j: usize| {
        (row.iter().enumerate()).all(|(k, &v)| v == if k == j { 1.0 } else { 0.0 })
    };
    let rows: Vec<&[f64]> = summing_matrix.chunks_exact(n).collect();
    let first = rows.len().checked_sub(n)?;
    if (0..n).all(|j| unit(rows[first + j], j)) {
        return Some((first..rows.len()).collect());
    }
    (0..n)
        .map(|j| {
            let mut same = (0..rows.len()).filter(|&i| unit(rows[i], j));
            same.next().filter(|_| same.next().is_none())
        })
        .collect()
}

/// Computes coherent reconciled forecasts for a hierarchical or grouped collection
/// of time series using OLS, WLS, or Minimum Trace (MinT) reconciliation.
///
/// The summing matrix `summing_matrix` (`S`) is supplied in row-major order with
/// `total_series` (`m`) rows and `bottom_series` (`n`) columns (`1 <= n <= m <= MAX_RECONCILIATION_SERIES`),
/// satisfying `y = S b`. `base_forecasts` has length `m`.
///
/// Solves the generalized least squares projection `b_tilde = (S^T W^{-1} S)^{-1} S^T W^{-1} y_hat`
/// and `y_tilde = S b_tilde` (Wickramasuriya, Athanasopoulos, and Hyndman 2019, Theorem 1,
/// eqs. 9 and 11) via the crate's checked Cholesky solver, enforcing positive definiteness
/// and scaled condition bounds on both `W` (when full) and `S^T W^{-1} S`.
///
/// # Units
///
/// - `summing_matrix`: dimensionless structural aggregation weights (typically `0` and `1`).
/// - `base_forecasts` and any residual matrix in `method`: forecast units (e.g., currency or
///   unit volume); variances/covariances in `method`: squared forecast units.
/// - Returned `reconciled_bottom`, `reconciled_all`, `adjustments`, and coherence residuals /
///   L2 norms: same units as `base_forecasts`; `shrinkage_intensity`: dimensionless;
///   `bottom_covariance`: squared forecast units, or a factor without units for `Ols` and
///   `WlsStructural`.
///
/// # Limits
///
/// - At most [`MAX_RECONCILIATION_SERIES`] (`128`) total series.
/// - Residual covariance work `n_obs * total_series^2` capped at
///   [`MAX_RECONCILIATION_RESIDUAL_OPS`] (`20,000,000`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): zero dimensions,
///   `bottom_series > total_series`, slice length mismatches, non-finite inputs, negative
///   entries or non-positive row sums in `S` under [`ReconciliationMethod::WlsStructural`],
///   non-positive variances under [`ReconciliationMethod::WlsVariance`], a covariance that is
///   asymmetric by more than `1e-12` of the larger entry under
///   [`ReconciliationMethod::MinTCovariance`], or insufficient residual observations (`n_obs <
///   total_series` or `n_obs < 2` for `MinTSample`; `n_obs < 2` for `MinTShrink`).
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `total_series > MAX_RECONCILIATION_SERIES`
///   or `n_obs * total_series^2 > MAX_RECONCILIATION_RESIDUAL_OPS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): zero residual variance
///   column in `MinTShrink`, non-positive-definite covariance `W`, or rank-deficient `S`.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): `W` or
///   `S^T W^{-1} S` fails the Cholesky condition-number check (`1e10`). A singular `W` or a
///   rank-deficient `S` can also end here, when rounding hides it.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): matrix products or rescaled
///   outputs overflow `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): a positive reconciled
///   bottom-level variance underflows into subnormal `binary64` or zero.
///
/// # Sources
///
/// - R. J. Hyndman, R. A. Ahmed, G. Athanasopoulos, and H. L. Shang (2011), *CSDA* 55(9),
///   2579–2589 (`https://robjhyndman.com/papers/Hierarchical6.pdf`, eqs. 1–3, 8–10).
/// - S. L. Wickramasuriya, G. Athanasopoulos, and R. J. Hyndman (2019), *JASA* 114(526),
///   804–819 (`https://robjhyndman.com/papers/mint.pdf`, Theorem 1 eqs. 9–11, Sec. 2.4).
/// - J. Schäfer and K. Strimmer (2005), *SAGMB* 4(1), Art. 32
///   (`https://strimmerlab.github.io/publications/journals/shrinkcov2005.pdf`, eqs. 8–10,
///   Table 2 Target D, Appendix A).
///
/// # Examples
///
/// ```
/// use marketing::reconciliation::{
///     ReconciliationInput, ReconciliationMethod, reconcile_forecasts,
/// };
///
/// // Two-level tree: Total = A + B
/// let s = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
/// let y_hat = [100.0, 40.0, 45.0];
/// let res = reconcile_forecasts(&ReconciliationInput {
///     summing_matrix: &s,
///     total_series: 3,
///     bottom_series: 2,
///     base_forecasts: &y_hat,
///     method: ReconciliationMethod::WlsStructural,
/// })?;
/// assert!((res.reconciled_all[0] - res.reconciled_all[1] - res.reconciled_all[2]).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::reconciliation::{ReconciliationMethod, reconcile_forecasts};
///
/// let s = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
/// let _ = reconcile_forecasts(&s, 2, 3, &[100.0, 40.0, 45.0], ReconciliationMethod::Ols);
/// ```
pub fn reconcile_forecasts(input: &ReconciliationInput<'_>) -> Result<ReconciliationResult, Error> {
    let ReconciliationInput {
        summing_matrix,
        total_series,
        bottom_series,
        base_forecasts,
        method,
    } = *input;
    if total_series == 0 || bottom_series == 0 {
        return Err(Error::invalid(
            "Both total_series and bottom_series must be at least 1.",
        ));
    }
    if bottom_series > total_series {
        return Err(Error::invalid("bottom_series cannot exceed total_series."));
    }
    if total_series > MAX_RECONCILIATION_SERIES {
        return Err(Error::work_limit(
            "total_series exceeds MAX_RECONCILIATION_SERIES (128).",
        ));
    }
    let m = total_series;
    let n = bottom_series;
    if summing_matrix.len() != m * n {
        return Err(Error::invalid(
            "Summing matrix length must equal total_series * bottom_series.",
        ));
    }
    if base_forecasts.len() != m {
        return Err(Error::invalid(
            "base_forecasts length must equal total_series.",
        ));
    }
    if summing_matrix.iter().any(|v| !v.is_finite())
        || base_forecasts.iter().any(|v| !v.is_finite())
    {
        return Err(Error::invalid(
            "All summing matrix and base forecast entries must be finite.",
        ));
    }

    // Scale base forecasts to [-1, 1] during linear solves so large forecasts (e.g. 1e200)
    // do not overflow intermediate normal equations.
    let y_scale = base_forecasts
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let y_scaled: Vec<f64> = if y_scale > 0.0 {
        base_forecasts.iter().map(|&v| v / y_scale).collect()
    } else {
        vec![0.0_f64; m]
    };

    // Compute W_hat^{-1} S (m x n) and W_hat^{-1} y_scaled (length m) using a unit-scaled W_hat.
    let mut w_inv_s = vec![0.0_f64; m * n];
    let mut w_inv_y = vec![0.0_f64; m];
    let mut shrinkage_intensity = None;
    let cov_scale = match method {
        ReconciliationMethod::Ols => {
            w_inv_s.copy_from_slice(summing_matrix);
            w_inv_y.copy_from_slice(&y_scaled);
            CovScale::Unit
        }
        ReconciliationMethod::WlsStructural => {
            let mut row_sums = Vec::with_capacity(m);
            let mut max_row = 0.0_f64;
            for i in 0..m {
                let mut acc = ExactSum::new();
                for j in 0..n {
                    let s_ij = summing_matrix[i * n + j];
                    if s_ij < 0.0 {
                        return Err(Error::invalid(
                            "Structural WLS requires non-negative summing matrix entries.",
                        ));
                    }
                    acc.add(s_ij);
                }
                let row_sum = acc.sum("Structural WLS row sum overflowed binary64.")?;
                if !row_sum.is_finite() || row_sum <= 0.0 {
                    return Err(Error::invalid(
                        "Structural WLS requires strictly positive row sums in the summing matrix.",
                    ));
                }
                if row_sum > max_row {
                    max_row = row_sum;
                }
                row_sums.push(row_sum);
            }
            for i in 0..m {
                let inv_w = max_row / row_sums[i];
                if !inv_w.is_finite() {
                    return Err(Error::out_of_range(
                        "Structural WLS inverse weight overflowed binary64.",
                    ));
                }
                for j in 0..n {
                    w_inv_s[i * n + j] = summing_matrix[i * n + j] * inv_w;
                }
                w_inv_y[i] = y_scaled[i] * inv_w;
            }
            CovScale::Linear(max_row)
        }
        ReconciliationMethod::WlsVariance { variances } => {
            if variances.len() != m {
                return Err(Error::invalid(
                    "WLS variances length must equal total_series.",
                ));
            }
            let mut v_scale = 0.0_f64;
            for &v in variances {
                if !v.is_finite() || v <= 0.0 {
                    return Err(Error::invalid(
                        "All WLS variances must be finite and strictly positive.",
                    ));
                }
                if v > v_scale {
                    v_scale = v;
                }
            }
            for i in 0..m {
                let inv_w = v_scale / variances[i];
                if !inv_w.is_finite() {
                    return Err(Error::out_of_range(
                        "WLS inverse variance ratio overflowed binary64.",
                    ));
                }
                for j in 0..n {
                    w_inv_s[i * n + j] = summing_matrix[i * n + j] * inv_w;
                }
                w_inv_y[i] = y_scaled[i] * inv_w;
            }
            CovScale::Linear(v_scale)
        }
        ReconciliationMethod::MinTCovariance { covariance } => {
            if covariance.len() != m * m {
                return Err(Error::invalid(
                    "MinT covariance length must equal total_series * total_series.",
                ));
            }
            let mut w_scale = 0.0_f64;
            for &v in covariance {
                if !v.is_finite() {
                    return Err(Error::invalid(
                        "All MinT covariance entries must be finite.",
                    ));
                }
                let a = v.abs();
                if a > w_scale {
                    w_scale = a;
                }
            }
            for i in 0..m {
                for j in (i + 1)..m {
                    let a = covariance[i * m + j];
                    let b = covariance[j * m + i];
                    if (a - b).abs() > 1e-12 * a.abs().max(b.abs()) {
                        return Err(Error::invalid("MinT covariance matrix must be symmetric."));
                    }
                }
            }
            if w_scale == 0.0 {
                return Err(Error::not_identified(
                    "Forecast-error covariance matrix W is not positive definite.",
                ));
            }
            let w_hat: Vec<f64> = covariance.iter().map(|&v| v / w_scale).collect();
            solve_full_w(
                &w_hat,
                summing_matrix,
                &y_scaled,
                m,
                n,
                &mut w_inv_s,
                &mut w_inv_y,
            )?;
            CovScale::Linear(w_scale)
        }
        ReconciliationMethod::MinTSample { residuals, n_obs } => {
            if n_obs < 2 || n_obs < m {
                return Err(Error::invalid(
                    "MinT sample covariance requires n_obs >= max(2, total_series).",
                ));
            }
            let (w1_hat, e_scale) = sample_zero_mean_covariance_scaled(residuals, n_obs, m)?;
            solve_full_w(
                &w1_hat,
                summing_matrix,
                &y_scaled,
                m,
                n,
                &mut w_inv_s,
                &mut w_inv_y,
            )?;
            CovScale::Squared(e_scale)
        }
        ReconciliationMethod::MinTShrink { residuals, n_obs } => {
            let (w_shrunk_hat, e_scale, lambda_d) =
                mint_shrink_covariance_scaled(residuals, n_obs, m)?;
            shrinkage_intensity = Some(lambda_d);
            solve_full_w(
                &w_shrunk_hat,
                summing_matrix,
                &y_scaled,
                m,
                n,
                &mut w_inv_s,
                &mut w_inv_y,
            )?;
            CovScale::Squared(e_scale)
        }
    };

    // Normal equations: G = S^T W_hat^{-1} S (n x n SPD), rhs = S^T W_hat^{-1} y_scaled (length n).
    let mut gram = vec![0.0_f64; n * n];
    for a in 0..n {
        for b in 0..=a {
            let mut acc = ExactSum::new();
            for i in 0..m {
                let prod = summing_matrix[i * n + a] * w_inv_s[i * n + b];
                if !prod.is_finite() {
                    return Err(Error::out_of_range(
                        "Normal-equation matrix S^T W^{-1} S overflowed binary64.",
                    ));
                }
                acc.add(prod);
            }
            let val = acc.sum("Normal-equation matrix S^T W^{-1} S overflowed binary64.")?;
            gram[a * n + b] = val;
            gram[b * n + a] = val;
        }
    }

    let mut rhs = vec![0.0_f64; n];
    for a in 0..n {
        let mut acc = ExactSum::new();
        for i in 0..m {
            let prod = summing_matrix[i * n + a] * w_inv_y[i];
            if !prod.is_finite() {
                return Err(Error::out_of_range(
                    "Normal-equation right-hand side S^T W^{-1} y_hat overflowed binary64.",
                ));
            }
            acc.add(prod);
        }
        rhs[a] =
            acc.sum("Normal-equation right-hand side S^T W^{-1} y_hat overflowed binary64.")?;
    }

    let g_solver = cholesky::wide_solver(n, &gram).map_err(|e| {
        if e == cholesky::NOT_POSITIVE_DEFINITE || e == cholesky::NOT_POSITIVE_DIAGONAL {
            Error::not_identified(
                "Summing matrix does not have full column rank under the chosen covariance metric.",
            )
        } else {
            e
        }
    })?;

    let mut reconciled_bottom = g_solver.solve(&rhs)?;
    for v in &mut reconciled_bottom {
        let scaled = if y_scale > 0.0 { *v * y_scale } else { 0.0 };
        if !scaled.is_finite() {
            return Err(Error::out_of_range(
                "Reconciled bottom forecast overflowed binary64.",
            ));
        }
        *v = normalize_zero(scaled);
    }

    let mut reconciled_all = vec![0.0_f64; m];
    let mut adjustments = vec![0.0_f64; m];
    let mut max_diff = 0.0_f64;
    for i in 0..m {
        let mut acc = ExactSum::new();
        for j in 0..n {
            let prod = summing_matrix[i * n + j] * reconciled_bottom[j];
            if !prod.is_finite() {
                return Err(Error::out_of_range(
                    "Reconciled forecast overflowed binary64.",
                ));
            }
            acc.add(prod);
        }
        let val = acc.sum("Reconciled forecast overflowed binary64.")?;
        reconciled_all[i] = normalize_zero(val);
        let d = val - base_forecasts[i];
        if !d.is_finite() {
            return Err(Error::out_of_range(
                "Reconciliation discrepancy overflowed binary64.",
            ));
        }
        let a = d.abs();
        if a > max_diff {
            max_diff = a;
        }
        adjustments[i] = normalize_zero(d);
    }

    let scaled_norm = |vals: &[f64]| -> Result<f64, Error> {
        let mx = vals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if mx == 0.0 {
            return Ok(0.0);
        }
        let mut sq_acc = ExactSum::new();
        for &v in vals {
            let u = v / mx;
            sq_acc.add(u * u);
        }
        let ss = sq_acc.sum("Reconciliation norm overflowed binary64.")?;
        let norm = mx * ss.max(0.0).sqrt();
        if !norm.is_finite() {
            return Err(Error::out_of_range(
                "Reconciliation norm overflowed binary64.",
            ));
        }
        Ok(normalize_zero(norm))
    };

    let base_discrepancy_norm = if max_diff == 0.0 {
        0.0
    } else {
        scaled_norm(&adjustments)?
    };

    let bottom_rows = bottom_rows(summing_matrix, n);

    let (coherence_residuals_before, coherence_l2_before) = if let Some(bottom_rows) = bottom_rows {
        let base_bottom: Vec<f64> = bottom_rows.iter().map(|&i| base_forecasts[i]).collect();
        let mut before = Vec::with_capacity(m);
        let mut finite_ok = true;
        for i in 0..m {
            let mut acc = ExactSum::new();
            for j in 0..n {
                let prod = summing_matrix[i * n + j] * base_bottom[j];
                if !prod.is_finite() {
                    finite_ok = false;
                    break;
                }
                acc.add(prod);
            }
            if !finite_ok {
                break;
            }
            match acc.sum("Coherence sum overflowed binary64.") {
                Ok(imp) => {
                    let res = base_forecasts[i] - imp;
                    if !res.is_finite() {
                        finite_ok = false;
                        break;
                    }
                    before.push(normalize_zero(res));
                }
                Err(_) => {
                    finite_ok = false;
                    break;
                }
            }
        }
        if finite_ok {
            match scaled_norm(&before) {
                Ok(norm) => (Some(before), Some(norm)),
                Err(_) => (None, None),
            }
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    // Post-reconciliation coherence residuals `y_tilde - S b_tilde`, zero because `y_tilde` is
    // this product.
    let mut coherence_residuals_after = Vec::with_capacity(m);
    for (i, &rec_v) in reconciled_all.iter().enumerate() {
        let mut acc = ExactSum::new();
        for j in 0..n {
            acc.add(summing_matrix[i * n + j] * reconciled_bottom[j]);
        }
        let imp = acc.sum("Post-reconciliation coherence check overflowed binary64.")?;
        coherence_residuals_after.push(normalize_zero(rec_v - imp));
    }
    let coherence_l2_after = scaled_norm(&coherence_residuals_after)?;

    let inv = g_solver.inverse();
    let mut bottom_covariance = Vec::with_capacity(n * n);
    for r in 0..n {
        for c in 0..n {
            let raw = inv[r * n + c];
            bottom_covariance.push(cov_scale.rescale(raw, r == c)?);
        }
    }

    Ok(ReconciliationResult {
        total_series: m,
        bottom_series: n,
        reconciled_bottom,
        reconciled_all,
        adjustments,
        base_discrepancy_norm,
        coherence_residuals_before,
        coherence_l2_before,
        coherence_residuals_after,
        coherence_l2_after,
        bottom_covariance,
        shrinkage_intensity,
    })
}

fn solve_full_w(
    w: &[f64],
    s: &[f64],
    y_hat: &[f64],
    m: usize,
    n: usize,
    w_inv_s: &mut [f64],
    w_inv_y: &mut [f64],
) -> Result<(), Error> {
    let w_solver = cholesky::wide_solver(m, w).map_err(|e| {
        if e == cholesky::NOT_POSITIVE_DEFINITE || e == cholesky::NOT_POSITIVE_DIAGONAL {
            Error::not_identified("Forecast-error covariance matrix W is not positive definite.")
        } else {
            e
        }
    })?;

    let wy = w_solver.solve(y_hat)?;
    w_inv_y.copy_from_slice(&wy);

    let mut col = vec![0.0_f64; m];
    for j in 0..n {
        for i in 0..m {
            col[i] = s[i * n + j];
        }
        let solved = w_solver.solve(&col)?;
        for i in 0..m {
            w_inv_s[i * n + j] = solved[i];
        }
    }
    Ok(())
}
