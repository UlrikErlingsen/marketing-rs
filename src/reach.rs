//! Spatial trade-area gravity models, multiplicative competitive interaction (MCI) market-share
//! models, and duplication-of-purchase brand switching analysis.
//!
//! This module implements three pure mathematical and statistical model families:
//!
//! - **Huff probabilistic spatial gravity and trade-area modeling** ([`huff_probabilities`],
//!   [`huff_trade_area`], [`huff_new_store_impact`], [`fit_huff`]): patronage probabilities over
//!   demand origins and competing stores, expected store demand and market shares, new-store
//!   entry cannibalization, and log-centering ordinary least squares (OLS) calibration of the
//!   attractiveness and distance-decay exponents.
//! - **Multiplicative Competitive Interaction (MCI) market-share modeling** ([`fit_mci`],
//!   [`predict_mci`], [`mci_elasticities`]): log-centering OLS estimation of zero-sum brand
//!   intercepts and instrument attraction elasticities across brands, periods, and marketing-mix
//!   instruments, own- and cross-share elasticity matrices, and log-sum-exp stabilized share
//!   prediction.
//! - **Duplication of Purchase and brand diversion ratios** ([`duplication_of_purchase`],
//!   [`duplication_of_purchase_from_counts`]): brand penetrations, observed conditional duplication,
//!   penetration-weighted and pairwise-average duplication coefficients, theoretical expected
//!   duplication, excess/deficit market-partition matrices, and empirical and proportional brand
//!   diversion ratios.
//!
//! All quantities are dimensionless floating-point scalars or integer counts. Currency handling,
//! geographic coordinate projection, and data-filtering rules belong in callers outside this crate.
//!
//! # Sources and conventions
//!
//! - D. L. Huff (1964, not opened), "Defining and Estimating a Trading Area", *Journal of Marketing* 28(3),
//!   34-38, <https://doi.org/10.2307/1249154>.
//! - M. Nakanishi and L. G. Cooper (1974, not opened), "Parameter Estimation for a Multiplicative Competitive
//!   Interaction Model: Least Squares Approach", *Journal of Marketing Research* 11(3), 303-311,
//!   <https://doi.org/10.2307/3151146>.
//! - G. J. Goodhardt, A. S. C. Ehrenberg, and C. Chatfield (1984), "The Dirichlet: A Comprehensive
//!   Model of Buying Behaviour", *Journal of the Royal Statistical Society: Series A (General)*
//!   147(5), 621-655, <https://doi.org/10.2307/2981696>. The Duplication of Purchase Law
//!   `b_{j|i} = D b_j`, with one `D` for all pairs of brands, is in Section 4.1, p. 635. The
//!   Dirichlet model itself is not in this crate.
//!
//! Conventions of this module:
//!
//! - In Huff functions, positive `beta` means larger distance reduces store utility (`-beta * ln d`).
//! - Observed patronage shares in [`fit_huff`] and observed brand shares in [`fit_mci`] must be
//!   strictly positive and sum to `1.0` per origin or period within [`SHARE_SUM_TOLERANCE`].
//! - In [`fit_huff`], origin-level log-centering removes `n_origins` normalizing constants, leaving
//!   residual degrees of freedom `df = n_origins * (n_stores - 1) - 2`.
//! - In [`fit_mci`], brand intercepts `a_i` are normalized on the log scale so `sum_i a_i = 0`
//!   up to rounding (equivalently, `brand_attractiveness[i] = exp(a_i)` has geometric mean `1.0`), and the
//!   two-way residual degrees of freedom is `df = (n_brands - 1) * (n_periods - 1) - n_instruments`.
//! - In [`mci_elasticities`] and [`MciFit::elasticity_matrices`], entry `[k][j][i]` is the
//!   elasticity `e_{ji,k}` of brand `j`'s market share with respect to brand `i`'s instrument `k`:
//!   `beta_k * (1 - s_i)` for `j == i` and `-beta_k * s_i` for `j != i`.
//! - In [`duplication_of_purchase`] and [`duplication_of_purchase_from_counts`], every brand must
//!   have at least one buyer (`brand_buyers[i] >= 1`) so conditional duplication
//!   `D_{ij} = n_{ij} / n_i` is well-defined. The empirical diversion ratio from brand `i` to
//!   brand `j != i` is `n_{ij} / sum_{k != i} n_{ik}` (or `0.0` if brand `i` has only sole
//!   buyers), and the theoretical proportional benchmark is `b_j / sum_{k != i} b_k`.
//!   Goodhardt, Ehrenberg, and Chatfield (1984) give the law. The two estimates of `D`, the partition
//!   matrix and the diversion ratios are definitions of this crate.
//!
//! # What the standard errors assume
//!
//! Both fits take every row for an independent one: see
//! [Rows that belong together](crate#rows-that-belong-together).
//!
//! In [`fit_huff`], a store that is more liked than its size explains is often so in every origin.
//! More origins can then add little to what the data say about `alpha`; more stores add more. In
//! [`fit_mci`], a week is often like the week before, and the errors can then be too small, also
//! with 100 weeks.
//!
//! # Numerical formulation
//!
//! - **Log-sum-exp softmax with reference pre-centering:** In [`huff_probabilities`] and
//!   [`predict_mci`], logarithms of `S_j`, `d_{ij}`, and `X_{ik}` are pre-centered before
//!   multiplying by `alpha` or `beta`, then shifted by the row maximum before exponentiation.
//!   A small share can still round to zero and a scaled log difference can overflow.
//!   Both scale changes and rounding in the input can affect computed shares.
//! - **Cannibalization.** In the Huff model, independence of irrelevant alternatives gives
//!   `P_before_{ij} - P_after_{ij} = P_before_{ij} * P_after_{i,new}` in real arithmetic.
//!   [`huff_new_store_impact`] uses the product to avoid subtracting nearby shares.
//! - **Checked Cholesky OLS and Frisch-Waugh-Lovell decomposition:** [`fit_huff`] solves the
//!   2x2 log-centered normal equations via the crate's checked Cholesky solver. [`fit_mci`]
//!   applies the doubly-centered Frisch-Waugh-Lovell decomposition so only a
//!   `K x K` symmetric positive definite system is factored, recovering the zero-sum brand
//!   intercepts and their full OLS variances `sigma^2 * ((M - 1) / (M * T) + zbar_i' B zbar_i)`.
//! - Both fits use the rules for [predictor precision](crate::panel#predictor-precision).
//!   Huff checks distances separately for each origin. MCI checks each brand
//!   over time, and the brands within each period, in the original units using
//!   the group rule. It also carries four last places of each value through the
//!   logarithm and period centering, then compares the intervals for each brand
//!   across periods.
//! - Near the condition limit of `1e10`, rounding can cost about two parts
//!   per million in a fitted slope, even with well measured inputs.
//! - Near a perfect fit, recalculate centered log ratios with about 32 digits.
//!   A residual norm within `1e-26` of the sum of the norms of the fitted terms
//!   and residual counts as zero. For MCI the scale also includes the outcome
//!   and fitted terms before removing brand means. At zero residual variance
//!   every standard error is zero, which is no evidence of a relation: a few rows can
//!   fit perfectly [by chance](crate#how-far-to-trust-a-small-sample). A slope within that resolution times the
//!   square root of its inverse Gram diagonal counts as zero. An MCI instrument
//!   retaining at most `1e-26` of its norm after removing brand means cannot
//!   identify a slope.
//! - **Co-buyer totals.** Duplication of Purchase uses checked `u128` sums of counts
//!   and pair products. If either sum overflows, the coefficient uses compensated
//!   floating-point sums of penetrations and their products.
//!
//! ```
//! use marketing::reach::{
//!     MciPeriod, duplication_of_purchase, fit_huff, fit_mci, huff_new_store_impact,
//!     huff_trade_area, predict_mci,
//! };
//!
//! // 1. Huff trade area and new-store cannibalization
//! let stores = [100.0, 250.0, 160.0];
//! let distances = [[2.0, 5.0, 4.0], [6.0, 3.0, 2.0], [4.0, 4.0, 8.0], [10.0, 2.0, 5.0]];
//! let demands = [500.0, 800.0, 350.0, 650.0];
//! let ta = huff_trade_area(&stores, &distances, &demands, 1.0, 2.0)?;
//! assert!((ta.expected_demand.iter().sum::<f64>() - ta.total_demand).abs() < 1e-11);
//!
//! let impact = huff_new_store_impact(&stores, &distances, &demands, 180.0, &[2.5, 3.5, 3.0, 4.0], 1.0, 2.0)?;
//! assert!((impact.cannibalized_demand.iter().sum::<f64>() - impact.new_store_demand).abs() < 1e-11);
//!
//! let huff_fit = fit_huff(&stores, &distances, &ta.probabilities)?;
//! assert!((huff_fit.alpha - 1.0).abs() < 1e-11);
//! assert!((huff_fit.beta - 2.0).abs() < 1e-11);
//!
//! // 2. MCI log-centering OLS and share prediction
//! let true_a = [0.3, -0.1, -0.2];
//! let true_b = [-1.5];
//! let p1_x = vec![vec![1.0], vec![1.2], vec![0.9]];
//! let p2_x = vec![vec![1.1], vec![1.0], vec![1.05]];
//! let p3_x = vec![vec![0.95], vec![1.15], vec![1.1]];
//! let periods = vec![
//!     MciPeriod::new(predict_mci(&true_a, &true_b, &p1_x)?, p1_x),
//!     MciPeriod::new(predict_mci(&true_a, &true_b, &p2_x)?, p2_x),
//!     MciPeriod::new(predict_mci(&true_a, &true_b, &p3_x)?, p3_x),
//! ];
//! let mci = fit_mci(&periods)?;
//! assert!((mci.beta[0] - (-1.5)).abs() < 1e-11);
//!
//! // 3. Duplication of Purchase
//! let purchases = [
//!     [true, true, false],
//!     [true, false, false],
//!     [false, true, true],
//!     [false, false, true],
//! ];
//! let dop = duplication_of_purchase(&purchases)?;
//! assert!(dop.duplication_coefficient >= 0.0);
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
    Columns, LOG_FLOOR, NEARLY_PERFECT, add_up_to_one, close_fit, leveled, log_ratio,
};
use crate::products::RowSum;
use crate::whole::shares_out;
use std::borrow::Cow;

/// Largest admitted number of demand origins in Huff spatial models.
pub const MAX_ORIGINS: usize = 200_000;

/// Largest admitted number of competing stores in Huff spatial models.
pub const MAX_STORES: usize = 10_000;

/// Largest admitted number of brands in MCI and Duplication of Purchase models.
pub const MAX_BRANDS: usize = 10_000;

/// Largest admitted number of buyers in [`duplication_of_purchase`].
pub const MAX_BUYERS: usize = 10_000_000;

/// Largest admitted total matrix cells (`n_origins * n_stores`, `n_brands * n_brands`, or
/// `n_periods * n_brands * n_instruments`) in a single call.
pub const MAX_CELLS: usize = 10_000_000;

/// Largest admitted number of marketing-mix instruments in [`fit_mci`] and [`predict_mci`].
///
/// The crate's checked Cholesky solver admits symmetric positive definite matrices up to order 64.
pub const MAX_MCI_INSTRUMENTS: usize = cholesky::MAX_ORDER;

/// Maximum allowed deviation from `1.0` for observed share vectors passed to [`fit_huff`],
/// [`fit_mci`], and [`mci_elasticities`].
pub const SHARE_SUM_TOLERANCE: f64 = 1e-6;

/// Output of [`huff_trade_area`]: patronage probabilities, expected store demand, and overall
/// market shares.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HuffTradeAreaResult {
    /// Origin-to-store patronage probabilities `P_{ij}` (`n_origins x n_stores`), with each row
    /// normalized to unit sum up to rounding.
    pub probabilities: Vec<Vec<f64>>,
    /// Expected demand captured by each store, `E_j = sum_i D_i * P_{ij}` (`n_stores`).
    pub expected_demand: Vec<f64>,
    /// Overall market share of each store, `E_j / total_demand` (`n_stores`), or `0.0` when
    /// `total_demand == 0.0`.
    pub market_shares: Vec<f64>,
    /// Total demand summed across all origins (`sum_i D_i`).
    pub total_demand: f64,
}

/// Output of [`huff_new_store_impact`]: trade-area comparison before and after opening one new
/// store, including estimated cannibalization from each incumbent store.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HuffNewStoreImpact {
    /// Trade-area result across the `n_stores` incumbent stores before entry.
    pub before: HuffTradeAreaResult,
    /// Trade-area result across `n_stores + 1` stores after entry (the new store is at index
    /// `n_stores`).
    pub after: HuffTradeAreaResult,
    /// Expected demand captured by the new store (`after.expected_demand[n_stores]`).
    pub new_store_demand: f64,
    /// Overall market share captured by the new store (`after.market_shares[n_stores]`).
    pub new_store_share: f64,
    /// Expected demand cannibalized from each existing store `j`,
    /// `before.expected_demand[j] - after.expected_demand[j]`, summing to `new_store_demand`.
    pub cannibalized_demand: Vec<f64>,
    /// Fraction of each existing store's pre-entry demand cannibalized by the new store
    /// (`cannibalized_demand[j] / before.expected_demand[j]`, or `0.0` when pre-entry demand is
    /// `0.0`).
    pub cannibalization_rates: Vec<f64>,
    /// Source-of-volume share of the new store's demand drawn from each existing store
    /// (`cannibalized_demand[j] / new_store_demand`, or `0.0` when `new_store_demand == 0.0`).
    pub source_of_volume: Vec<f64>,
}

/// Output of [`fit_huff`]: log-centering OLS estimates of the Huff attractiveness and distance
/// decay exponents.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HuffFit {
    /// Estimated attractiveness exponent `alpha`.
    pub alpha: f64,
    /// Estimated distance-decay exponent `beta` (positive means distance reduces utility).
    pub beta: f64,
    /// Classical OLS standard error of `alpha`.
    pub alpha_se: f64,
    /// Classical OLS standard error of `beta`.
    pub beta_se: f64,
    /// Row-major `2 x 2` classical OLS covariance matrix for `(alpha, beta)`.
    pub covariance: [f64; 4],
    /// Coefficient of determination `R^2 = 1 - RSS / TSS` in the log-centered model, or 0 when
    /// `TSS` is zero.
    pub r_squared: f64,
    /// Residual variance estimate `sigma^2 = RSS / df`.
    pub residual_variance: f64,
    /// Residual degrees of freedom `n_origins * (n_stores - 1) - 2`.
    pub df: usize,
    /// Number of demand origins used in the fit.
    pub n_origins: usize,
    /// Number of competing stores used in the fit.
    pub n_stores: usize,
}

/// One period or market observation for [`fit_mci`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MciPeriod {
    /// Observed market share for each brand (`length == n_brands`), strictly positive and summing
    /// to `1.0` within [`SHARE_SUM_TOLERANCE`].
    pub shares: Vec<f64>,
    /// Marketing-mix instrument matrix (`n_brands x n_instruments`), with every entry finite and
    /// strictly positive.
    pub instruments: Vec<Vec<f64>>,
}

impl MciPeriod {
    /// Creates an [`MciPeriod`] from brand market shares and per-brand marketing-mix instruments.
    pub fn new(shares: Vec<f64>, instruments: Vec<Vec<f64>>) -> Self {
        Self {
            shares,
            instruments,
        }
    }
}

/// Output of [`fit_mci`]: Nakanishi-Cooper (1974, not opened) log-centering OLS estimates of brand intercepts,
/// instrument attraction elasticities, standard errors, fit diagnostics, and share elasticities.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MciFit {
    /// Zero-sum log-scale brand intercepts `a_i` (`n_brands`, `sum_i a_i = 0` up to rounding).
    pub brand_intercepts: Vec<f64>,
    /// Multiplicative brand attractiveness scalars `alpha_i = exp(a_i)` (`n_brands`, geometric
    /// mean `1.0`).
    pub brand_attractiveness: Vec<f64>,
    /// Classical OLS standard errors of `brand_intercepts` (`n_brands`).
    pub brand_intercept_se: Vec<f64>,
    /// Estimated instrument attraction elasticities `beta_k` (`n_instruments`).
    pub beta: Vec<f64>,
    /// Classical OLS standard errors of `beta` (`n_instruments`).
    pub beta_se: Vec<f64>,
    /// Row-major `n_instruments x n_instruments` classical OLS covariance matrix of `beta`.
    pub beta_covariance: Vec<f64>,
    /// Coefficient of determination `R^2 = 1 - RSS / TSS` in the period-centered log-share model,
    /// or 0 when `TSS` is zero.
    pub r_squared: f64,
    /// Residual variance estimate `sigma^2 = RSS / df`.
    pub residual_variance: f64,
    /// Residual degrees of freedom `(n_brands - 1) * (n_periods - 1) - n_instruments`.
    pub df: usize,
    /// Number of brands `M`.
    pub n_brands: usize,
    /// Number of periods or markets `T`.
    pub n_periods: usize,
    /// Number of marketing-mix instruments `K`.
    pub n_instruments: usize,
    /// Sample mean observed market share of each brand across all periods (`n_brands`). They add up to 1 as closely as
    /// the observed shares of the periods do.
    pub mean_shares: Vec<f64>,
    /// Own-share elasticities `beta_k * (1 - mean_shares[i])` (`n_instruments x n_brands`).
    pub own_elasticities: Vec<Vec<f64>>,
    /// Full own- and cross-share elasticity matrices (`n_instruments x n_brands x n_brands`)
    /// evaluated at `mean_shares`, where entry `[k][j][i]` is the response of brand `j`'s share to
    /// brand `i`'s instrument `k`.
    pub elasticity_matrices: Vec<Vec<Vec<f64>>>,
}

impl MciFit {
    fn validate_fit_dimensions(&self) -> Result<(), Error> {
        if self.brand_intercepts.len() != self.n_brands || self.beta.len() != self.n_instruments {
            return Err(Error::invalid(
                "reach: MciFit fields are inconsistent with n_brands or n_instruments",
            ));
        }
        Ok(())
    }

    /// Predicts brand market shares for a new period's marketing-mix matrix (`n_brands x
    /// n_instruments`) using this fit's `brand_intercepts` and `beta`.
    ///
    /// Delegates to [`predict_mci`] after verifying that the struct's `brand_intercepts` and
    /// `beta` lengths match `n_brands` and `n_instruments`.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `self.brand_intercepts.len() != self.n_brands`,
    ///   `self.beta.len() != self.n_instruments`, any fit parameter is nonfinite, `instruments`
    ///   dimensions mismatch, or any instrument entry is nonfinite or `<= 0.0`.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if dimensions exceed [`MAX_BRANDS`],
    ///   [`MAX_MCI_INSTRUMENTS`], or [`MAX_CELLS`].
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate log-utilities
    ///   overflow finite `f64`.
    pub fn predict<R: AsRef<[f64]>>(&self, instruments: &[R]) -> Result<Vec<f64>, Error> {
        self.validate_fit_dimensions()?;
        predict_mci(&self.brand_intercepts, &self.beta, instruments)
    }

    /// Computes own- and cross-share elasticity matrices (`n_instruments x n_brands x n_brands`)
    /// evaluated at an arbitrary valid market-share vector `shares`.
    ///
    /// Delegates to [`mci_elasticities`] after verifying that the struct's `brand_intercepts` and
    /// `beta` lengths match `n_brands` and `n_instruments` and that `shares.len() == n_brands`.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `self.brand_intercepts.len() != self.n_brands`,
    ///   `self.beta.len() != self.n_instruments`, `shares.len() != self.n_brands`, any `beta` entry
    ///   is nonfinite, any share is outside `[0.0, 1.0]` or nonfinite, or `shares` does not sum to
    ///   `1.0` within [`SHARE_SUM_TOLERANCE`].
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if dimensions exceed [`MAX_BRANDS`],
    ///   [`MAX_MCI_INSTRUMENTS`], or `n_instruments * n_brands * n_brands > MAX_CELLS`.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any elasticity overflows
    ///   finite `f64`.
    pub fn elasticities_at(&self, shares: &[f64]) -> Result<Vec<Vec<Vec<f64>>>, Error> {
        self.validate_fit_dimensions()?;
        if shares.len() != self.n_brands {
            return Err(Error::invalid(
                "reach: shares length must match fit n_brands",
            ));
        }
        mci_elasticities(&self.beta, shares)
    }
}

/// Output of [`duplication_of_purchase`] and [`duplication_of_purchase_from_counts`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DuplicationResult {
    /// Total number of buyers or households in the panel `N`.
    pub n_buyers: u64,
    /// Number of brands `M`.
    pub n_brands: usize,
    /// Number of buyers purchasing each brand `n_i` (`n_brands`).
    pub brand_buyers: Vec<u64>,
    /// Symmetric pairwise co-buyer counts `n_{ij}` (`n_brands x n_brands`), with `n_{ii} == n_i`.
    pub co_buyers: Vec<Vec<u64>>,
    /// Brand penetrations `b_j = n_j / n_buyers` (`n_brands`).
    pub penetrations: Vec<f64>,
    /// Observed conditional duplication matrix `D_{ij} = P(buy j | buy i) = n_{ij} / n_i`
    /// (`n_brands x n_brands`), with `D_{ii} == 1.0`.
    pub observed_duplication: Vec<Vec<f64>>,
    /// Penetration-weighted Duplication Coefficient
    /// `D_hat = sum_{i != j} b_{ij} / sum_{i != j} b_i b_j`.
    pub duplication_coefficient: f64,
    /// Unweighted mean pairwise duplication ratio
    /// `(1 / (M * (M - 1))) * sum_{i != j} b_{ij} / (b_i b_j)`.
    pub mean_pair_duplication_coefficient: f64,
    /// Theoretical Duplication-of-Purchase expected duplication matrix (`n_brands x n_brands`),
    /// with `D_hat * b_j` off the diagonal and `1.0` on the diagonal.
    pub expected_duplication: Vec<Vec<f64>>,
    /// Excess/deficit partition matrix `D_{ij} - D_hat * b_j` off the diagonal (`0.0` on the
    /// diagonal), revealing sub-market clusters (positive) and barriers (negative).
    pub partition_matrix: Vec<Vec<f64>>,
    /// Empirical co-purchase brand diversion ratios (`n_brands x n_brands`), where entry `[i][j]`
    /// for `j != i` is `n_{ij} / sum_{k != i} n_{ik}` (and `0.0` on the diagonal or when brand `i`
    /// has zero cross-brand buyers).
    pub diversion_ratios: Vec<Vec<f64>>,
    /// Theoretical proportional (Duplication-of-Purchase) diversion ratios (`n_brands x n_brands`),
    /// where entry `[i][j]` for `j != i` is `b_j / sum_{k != i} b_k` and `[i][i] == 0.0`.
    pub theoretical_diversion_ratios: Vec<Vec<f64>>,
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, value: f64) {
    let t = *sum + value;
    if sum.abs() >= value.abs() {
        *comp += (*sum - t) + value;
    } else {
        *comp += (value - t) + *sum;
    }
    *sum = t;
}

fn neumaier_sum<I: IntoIterator<Item = f64>>(iter: I) -> f64 {
    let mut sum = 0.0;
    let mut comp = 0.0;
    for v in iter {
        neumaier_add(&mut sum, &mut comp, v);
    }
    sum + comp
}

fn softmax_utilities(utilities: &[f64]) -> Result<Vec<f64>, Error> {
    let mut max_u = f64::NEG_INFINITY;
    for &u in utilities {
        if !u.is_finite() {
            return Err(Error::out_of_range(
                "reach: log-utility overflowed finite binary64 range",
            ));
        }
        if u > max_u {
            max_u = u;
        }
    }
    let mut weights: Vec<f64> = utilities.iter().map(|&u| (u - max_u).exp()).collect();
    let total = shares_out(&mut weights);
    if !total.is_finite() || total <= 0.0 {
        return Err(Error::out_of_range(
            "reach: softmax normalizer is not finite and positive",
        ));
    }
    Ok(weights)
}

/// Form contrasts before taking logs when levels would swamp variation.
/// A constant row then gives an exact zero, however large the common level.
fn log_row(values: &[f64], out: &mut [f64]) {
    let base = values.iter().copied().fold(f64::INFINITY, f64::min);
    let narrow = values.iter().all(|&x| x - base <= 1e-4 * base);
    for (&x, v) in values.iter().zip(out) {
        *v = if narrow {
            ((x - base) / base).ln_1p()
        } else {
            x.ln()
        };
    }
}

/// A column of centered logarithms. For MCI the second centering removes
/// the brand intercepts. Keep the means for restoring those intercepts.
struct Contrasts {
    values: Vec<Dd>,
    means: Vec<Dd>,
    norm: f64,
}

/// The shares of each period. Brands with equal shares in a period get one value where rounding alone
/// parts them, and then so does a brand with the same share in every period. Shares that `fit_mci` will
/// refuse stay as they are.
fn leveled_shares(periods: &[MciPeriod], n_brands: usize) -> Vec<Vec<f64>> {
    let is_usable = |period: &MciPeriod| {
        period.shares.len() == n_brands && period.shares.iter().all(|s| s.is_finite())
    };
    if !periods.iter().all(is_usable) {
        return periods.iter().map(|period| period.shares.clone()).collect();
    }
    let rows = periods.iter().map(|period| leveled(&period.shares));
    let mut shares: Vec<Vec<f64>> = rows.map(Cow::into_owned).collect();
    for brand in 0..n_brands {
        let over_time: Vec<f64> = shares.iter().map(|row| row[brand]).collect();
        for (row, &share) in shares.iter_mut().zip(&*leveled(&over_time)) {
            row[brand] = share;
        }
    }
    shares
}

fn contrasts(
    rows: usize,
    width: usize,
    brands: bool,
    value: impl Fn(usize, usize) -> f64,
) -> Contrasts {
    let mut values = Vec::with_capacity(rows * width);
    let mut means = vec![dd::ZERO; width];
    let mut ss = RowSum::default();
    for t in 0..rows {
        let min = (0..width)
            .map(|i| value(t, i))
            .fold(f64::INFINITY, f64::min);
        let mut sum = dd::ZERO;
        for i in 0..width {
            let d = log_ratio(value(t, i), min);
            values.push(d);
            sum = dd::add(sum, d);
        }
        let mean = dd::div(sum, Dd::from_f64(width as f64));
        for (x, s) in values[t * width..].iter_mut().zip(&mut means) {
            *x = dd::sub(*x, mean);
            ss.add(x.hi * x.hi);
            if brands {
                *s = dd::add(*s, *x);
            }
        }
    }
    if brands {
        for s in &mut means {
            *s = dd::div(*s, Dd::from_f64(rows as f64));
        }
        for (x, &mean) in values.iter_mut().zip(means.iter().cycle()) {
            *x = dd::sub(*x, mean);
        }
    }
    Contrasts {
        values,
        means,
        norm: ss.total().sqrt(),
    }
}

/// The first centering gives the log of a brand weight 1 - 1/B
/// and each other log weight -1/B. Carry their input intervals through
/// that contrast. Subtracting the same brand mean from every period
/// does not change whether the intervals intersect.
fn common_brand_levels(periods: &[MciPeriod], k: usize, centered: &[Dd]) -> bool {
    let n = periods[0].shares.len();
    let mut low = vec![f64::NEG_INFINITY; n];
    let mut high = vec![f64::INFINITY; n];
    let mut widths = vec![0.; n];
    for (period, row) in periods.iter().zip(centered.chunks_exact(n)) {
        for (r, point) in widths.iter_mut().zip(&period.instruments) {
            let x = point[k];
            // The lower endpoint gives the larger absolute log change.
            *r = -(-crate::close_fit::radius(x) / x).ln_1p();
        }
        let mean = neumaier_sum(widths.iter().copied()) / n as f64;
        for i in 0..n {
            let width = mean + (1. - 2. / n as f64) * widths[i];
            low[i] = low[i].max(row[i].hi - width);
            high[i] = high[i].min(row[i].hi + width);
            if low[i] > high[i] {
                return false;
            }
        }
    }
    true
}

fn solve_normal_equations(
    n: usize,
    gram: &[f64],
    singular_msg: &'static str,
    ill_cond_msg: &'static str,
) -> Result<cholesky::Solver, Error> {
    if gram.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "reach: normal-equation Gram matrix overflowed finite binary64 range",
        ));
    }
    match cholesky::solver(n, gram) {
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

fn validate_huff_grid<R: AsRef<[f64]>>(
    attractiveness: &[f64],
    distances: &[R],
    alpha: f64,
    beta: f64,
) -> Result<(usize, usize), Error> {
    let n_stores = attractiveness.len();
    let n_origins = distances.len();
    if n_stores == 0 {
        return Err(Error::invalid("reach: attractiveness must not be empty"));
    }
    if n_origins == 0 {
        return Err(Error::invalid("reach: distances must not be empty"));
    }
    if n_stores > MAX_STORES {
        return Err(Error::work_limit("reach: store count exceeds MAX_STORES"));
    }
    if n_origins > MAX_ORIGINS {
        return Err(Error::work_limit("reach: origin count exceeds MAX_ORIGINS"));
    }
    if n_origins.saturating_mul(n_stores) > MAX_CELLS {
        return Err(Error::work_limit(
            "reach: origin-by-store cell count exceeds MAX_CELLS",
        ));
    }
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::invalid("reach: alpha and beta must be finite"));
    }
    for &s in attractiveness {
        if !s.is_finite() || s <= 0.0 {
            return Err(Error::invalid(
                "reach: store attractiveness values must be finite and strictly positive",
            ));
        }
    }
    for row in distances {
        let r = row.as_ref();
        if r.len() != n_stores {
            return Err(Error::invalid(
                "reach: each distance row must have length equal to attractiveness",
            ));
        }
        for &d in r {
            if !d.is_finite() || d <= 0.0 {
                return Err(Error::invalid(
                    "reach: all origin-to-store distances must be finite and strictly positive",
                ));
            }
        }
    }
    Ok((n_origins, n_stores))
}

fn huff_probabilities_unchecked<R: AsRef<[f64]>>(
    attractiveness: &[f64],
    distances: &[R],
    alpha: f64,
    beta: f64,
) -> Result<Vec<Vec<f64>>, Error> {
    let n_stores = attractiveness.len();
    let n_origins = distances.len();

    // Pre-center log attractiveness by its maximum to preserve scale invariance and avoid
    // spurious overflow in alpha * ln(S_j).
    let mut ln_s = Vec::with_capacity(n_stores);
    let mut ln_s_max = f64::NEG_INFINITY;
    for &s in attractiveness {
        let l = s.ln();
        if l > ln_s_max {
            ln_s_max = l;
        }
        ln_s.push(l);
    }
    let mut alpha_term = Vec::with_capacity(n_stores);
    for l in ln_s {
        let term = alpha * (l - ln_s_max);
        if !term.is_finite() {
            return Err(Error::out_of_range(
                "reach: alpha * ln(S_j) overflowed finite binary64 range",
            ));
        }
        alpha_term.push(term);
    }

    let mut probs = Vec::with_capacity(n_origins);
    let mut ln_d = vec![0.0; n_stores];
    let mut utilities = vec![0.0; n_stores];
    for row in distances {
        let r = row.as_ref();
        let mut ln_d_min = f64::INFINITY;
        for j in 0..n_stores {
            let l = r[j].ln();
            if l < ln_d_min {
                ln_d_min = l;
            }
            ln_d[j] = l;
        }
        for j in 0..n_stores {
            let u = alpha_term[j] - beta * (ln_d[j] - ln_d_min);
            if !u.is_finite() {
                return Err(Error::out_of_range(
                    "reach: Huff log-utility overflowed finite binary64 range",
                ));
            }
            utilities[j] = u;
        }
        probs.push(softmax_utilities(&utilities)?);
    }
    Ok(probs)
}

fn trade_area_from_probabilities(
    probabilities: Vec<Vec<f64>>,
    origin_demands: &[f64],
    n_stores: usize,
) -> Result<HuffTradeAreaResult, Error> {
    let n_origins = probabilities.len();
    let total_demand = neumaier_sum(origin_demands.iter().copied());
    if !total_demand.is_finite() {
        return Err(Error::out_of_range(
            "reach: total origin demand overflowed finite binary64 range",
        ));
    }

    let mut expected_demand = vec![0.0; n_stores];
    let mut comp = vec![0.0; n_stores];
    for i in 0..n_origins {
        let d_i = origin_demands[i];
        if d_i == 0.0 {
            continue;
        }
        let row = &probabilities[i];
        for j in 0..n_stores {
            neumaier_add(&mut expected_demand[j], &mut comp[j], d_i * row[j]);
        }
    }
    for j in 0..n_stores {
        expected_demand[j] += comp[j];
        if !expected_demand[j].is_finite() {
            return Err(Error::out_of_range(
                "reach: expected store demand overflowed finite binary64 range",
            ));
        }
    }

    let mut market_shares = expected_demand.clone();
    if !shares_out(&mut market_shares).is_finite() {
        return Err(Error::out_of_range(
            "reach: expected store demand overflowed finite binary64 range",
        ));
    }

    Ok(HuffTradeAreaResult {
        probabilities,
        expected_demand,
        market_shares,
        total_demand,
    })
}

fn validate_demands(origin_demands: &[f64], n_origins: usize) -> Result<(), Error> {
    if origin_demands.len() != n_origins {
        return Err(Error::invalid(
            "reach: origin_demands length must match number of distance rows",
        ));
    }
    for &d in origin_demands {
        if !d.is_finite() || d < 0.0 {
            return Err(Error::invalid(
                "reach: origin demands must be finite and nonnegative",
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. Huff probabilistic spatial gravity & trade-area model (Huff 1964, not opened)
// ---------------------------------------------------------------------------

/// Computes Huff (1964, not opened) origin-to-store patronage probabilities using log-sum-exp stabilization.
///
/// For each origin `i` and store `j`:
/// `P_{ij} = exp(alpha * ln S_j - beta * ln d_{ij}) / sum_k exp(alpha * ln S_k - beta * ln d_{ik})`.
///
/// Rows are normalized to unit sum up to rounding. The model is invariant to common
/// positive scaling of attractiveness or of distances in one row. Computed shares can
/// change with units and small shares can round to zero.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `attractiveness` or
///   `distances` is empty, row lengths differ from `attractiveness.len()`, any attractiveness or
///   distance is nonfinite or `<= 0.0`, or `alpha` or `beta` is nonfinite.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if dimensions exceed [`MAX_ORIGINS`],
///   [`MAX_STORES`], or [`MAX_CELLS`].
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate log-utilities
///   overflow finite `f64`.
pub fn huff_probabilities<R: AsRef<[f64]>>(
    attractiveness: &[f64],
    distances: &[R],
    alpha: f64,
    beta: f64,
) -> Result<Vec<Vec<f64>>, Error> {
    validate_huff_grid(attractiveness, distances, alpha, beta)?;
    huff_probabilities_unchecked(attractiveness, distances, alpha, beta)
}

/// Computes Huff (1964, not opened) patronage probabilities, expected demand per store, and overall market
/// shares.
///
/// Expected store demand is `E_j = sum_i D_i * P_{ij}`, conserving total demand up to rounding
/// (`sum_j E_j = sum_i D_i`). When `total_demand == 0.0`, all `expected_demand` and `market_shares`
/// entries are `0.0`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) on invalid spatial inputs (see
///   [`huff_probabilities`]), mismatched `origin_demands.len()`, or nonfinite or negative demand.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if dimensions exceed module limits.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if log-utilities or demand sums
///   overflow finite `f64`.
pub fn huff_trade_area<R: AsRef<[f64]>>(
    attractiveness: &[f64],
    distances: &[R],
    origin_demands: &[f64],
    alpha: f64,
    beta: f64,
) -> Result<HuffTradeAreaResult, Error> {
    let (n_origins, n_stores) = validate_huff_grid(attractiveness, distances, alpha, beta)?;
    validate_demands(origin_demands, n_origins)?;
    let probabilities = huff_probabilities_unchecked(attractiveness, distances, alpha, beta)?;
    trade_area_from_probabilities(probabilities, origin_demands, n_stores)
}

/// Evaluates the market-share and cannibalization impact of opening one new store under the
/// Huff (1964, not opened) spatial gravity model.
///
/// Compares the trade area over the `n_stores` existing stores against the `n_stores + 1` market
/// formed by appending the new store with attractiveness `new_attractiveness` and origin distances
/// `new_distances`. Cannibalized demand from existing store `j` is computed via the exact IIA
/// identity `sum_i D_i * P_before_{ij} * P_after_{i,new}`, avoiding catastrophic cancellation, so
/// that `sum_j cannibalized_demand[j] = new_store_demand` up to rounding.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) on invalid incumbent inputs,
///   nonfinite or nonpositive `new_attractiveness` or `new_distances`, or mismatched
///   `new_distances.len()`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `n_stores + 1` or total cells exceed
///   module limits.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate log-utilities or
///   demand sums overflow finite `f64`.
pub fn huff_new_store_impact<R: AsRef<[f64]>>(
    existing_attractiveness: &[f64],
    existing_distances: &[R],
    origin_demands: &[f64],
    new_attractiveness: f64,
    new_distances: &[f64],
    alpha: f64,
    beta: f64,
) -> Result<HuffNewStoreImpact, Error> {
    let (n_origins, n_existing) =
        validate_huff_grid(existing_attractiveness, existing_distances, alpha, beta)?;
    validate_demands(origin_demands, n_origins)?;
    if !new_attractiveness.is_finite() || new_attractiveness <= 0.0 {
        return Err(Error::invalid(
            "reach: new_attractiveness must be finite and strictly positive",
        ));
    }
    if new_distances.len() != n_origins {
        return Err(Error::invalid(
            "reach: new_distances length must match number of origins",
        ));
    }
    for &d in new_distances {
        if !d.is_finite() || d <= 0.0 {
            return Err(Error::invalid(
                "reach: new_distances must be finite and strictly positive",
            ));
        }
    }
    let n_after = n_existing + 1;
    if n_after > MAX_STORES {
        return Err(Error::work_limit(
            "reach: store count after entry exceeds MAX_STORES",
        ));
    }
    if n_origins.saturating_mul(n_after) > MAX_CELLS {
        return Err(Error::work_limit(
            "reach: origin-by-store cell count after entry exceeds MAX_CELLS",
        ));
    }

    let before_probs =
        huff_probabilities_unchecked(existing_attractiveness, existing_distances, alpha, beta)?;
    let before = trade_area_from_probabilities(before_probs, origin_demands, n_existing)?;

    let mut after_attractiveness = Vec::with_capacity(n_after);
    after_attractiveness.extend_from_slice(existing_attractiveness);
    after_attractiveness.push(new_attractiveness);

    let mut after_distances = Vec::with_capacity(n_origins);
    for (i, row) in existing_distances.iter().enumerate() {
        let mut ext = Vec::with_capacity(n_after);
        ext.extend_from_slice(row.as_ref());
        ext.push(new_distances[i]);
        after_distances.push(ext);
    }

    let after_probs =
        huff_probabilities_unchecked(&after_attractiveness, &after_distances, alpha, beta)?;
    let after = trade_area_from_probabilities(after_probs, origin_demands, n_after)?;

    // Exact IIA cannibalization: D_i * P_before_{ij} * P_after_{i,new}.
    let mut cannibalized_demand = vec![0.0; n_existing];
    let mut comp = vec![0.0; n_existing];
    for (&d_i, (a_row, b_row)) in origin_demands
        .iter()
        .zip(&after.probabilities)
        .zip(&before.probabilities)
        .map(|((d, a), b)| (d, (a, b)))
    {
        if d_i == 0.0 {
            continue;
        }
        let p_new = a_row[n_existing];
        let d_p_new = d_i * p_new;
        for j in 0..n_existing {
            neumaier_add(
                &mut cannibalized_demand[j],
                &mut comp[j],
                d_p_new * b_row[j],
            );
        }
    }
    for j in 0..n_existing {
        cannibalized_demand[j] += comp[j];
        if !cannibalized_demand[j].is_finite() {
            return Err(Error::out_of_range(
                "reach: cannibalized demand overflowed finite binary64 range",
            ));
        }
    }

    let new_store_demand = after.expected_demand[n_existing];
    let new_store_share = after.market_shares[n_existing];

    let cannibalization_rates = (0..n_existing)
        .map(|j| {
            let pre = before.expected_demand[j];
            if pre > 0.0 {
                (cannibalized_demand[j] / pre).min(1.0)
            } else {
                0.0
            }
        })
        .collect();

    let mut source_of_volume = cannibalized_demand.clone();
    if !shares_out(&mut source_of_volume).is_finite() {
        return Err(Error::out_of_range(
            "reach: cannibalized demand overflowed finite binary64 range",
        ));
    }

    Ok(HuffNewStoreImpact {
        before,
        after,
        new_store_demand,
        new_store_share,
        cannibalized_demand,
        cannibalization_rates,
        source_of_volume,
    })
}

/// Calibrates Huff (1964, not opened) exponents `(alpha, beta)` from observed origin-to-store patronage shares
/// via the Nakanishi and Cooper (1974, not opened) log-centering OLS transformation.
///
/// Transforms each origin row `i` by subtracting the within-origin mean of logarithms across
/// stores:
/// `ln(P_{ij} / g_i(P)) = alpha * ln(S_j / g(S)) - beta * ln(d_{ij} / g_i(d)) + e_{ij}`.
///
/// The residual degrees of freedom is `n_origins * (n_stores - 1) - 2`, accounting for the
/// `n_origins` origin-level normalizing constants eliminated by log-centering.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `n_stores < 2`, `n_origins == 0`,
///   `n_origins * (n_stores - 1) <= 2` (insufficient degrees of freedom), dimensions mismatch, any
///   attractiveness or distance is nonfinite or `<= 0.0`, any observed share is outside `(0.0, 1.0]`
///   or nonfinite, or any observed share row does not sum to `1.0` within [`SHARE_SUM_TOLERANCE`].
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if dimensions exceed module limits.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if store attractiveness is
///   constant or log-centered attractiveness and distance are collinear.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if the normal
///   equations exceed the Cholesky solver's scaled condition limit (`1e10`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate sums or statistics
///   overflow finite `f64`.
pub fn fit_huff<R1: AsRef<[f64]>, R2: AsRef<[f64]>>(
    attractiveness: &[f64],
    distances: &[R1],
    observed_shares: &[R2],
) -> Result<HuffFit, Error> {
    let (n_origins, n_stores) = validate_huff_grid(attractiveness, distances, 0.0, 0.0)?;
    if n_stores < 2 {
        return Err(Error::invalid(
            "reach: fit_huff requires at least 2 competing stores",
        ));
    }
    if observed_shares.len() != n_origins {
        return Err(Error::invalid(
            "reach: observed_shares row count must match distances",
        ));
    }
    let effective_obs = n_origins.saturating_mul(n_stores - 1);
    if effective_obs <= 2 {
        return Err(Error::invalid(
            "reach: fit_huff requires n_origins * (n_stores - 1) > 2 for positive degrees of freedom",
        ));
    }
    let df = effective_obs - 2;

    for row in observed_shares {
        let r = row.as_ref();
        if r.len() != n_stores {
            return Err(Error::invalid(
                "reach: each observed_shares row must have length equal to attractiveness",
            ));
        }
        for &p in r {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                return Err(Error::invalid(
                    "reach: observed patronage shares must be finite and in (0.0, 1.0]",
                ));
            }
        }
        if !add_up_to_one(r, SHARE_SUM_TOLERANCE) {
            return Err(Error::invalid(
                "reach: each observed_shares row must sum to 1.0 within SHARE_SUM_TOLERANCE",
            ));
        }
    }

    // Log is monotone, so test for a common level before taking it.
    if crate::close_fit::constant(attractiveness.iter().copied())
        || distances
            .iter()
            .all(|row| crate::close_fit::constant(row.as_ref().iter().copied()))
    {
        return Err(Error::not_identified(
            "reach: a Huff predictor is constant within rounding.",
        ));
    }
    // Centered log attractiveness x1_j = ln(S_j) - mean_k(ln(S_k)).
    let n_stores_f = n_stores as f64;
    let mut ln_s = vec![0.; n_stores];
    log_row(attractiveness, &mut ln_s);
    let mean_ln_s = neumaier_sum(ln_s.iter().copied()) / n_stores_f;
    let x1: Vec<f64> = ln_s.into_iter().map(|v| v - mean_ln_s).collect();

    // Equal shares of an origin, such as thirds, differ by rounding alone.
    let observed_shares: Vec<_> = (observed_shares.iter())
        .map(|row| leveled(row.as_ref()))
        .collect();
    let n_total = n_origins * n_stores;
    let mut y_cent = Vec::with_capacity(n_total);
    let mut x2_cent = Vec::with_capacity(n_total);

    // Accumulate 2x2 normal equations with Neumaier summation.
    let (mut g00, mut g00_c) = (0.0, 0.0);
    let (mut g01, mut g01_c) = (0.0, 0.0);
    let (mut g11, mut g11_c) = (0.0, 0.0);
    let (mut r0, mut r0_c) = (0.0, 0.0);
    let (mut r1, mut r1_c) = (0.0, 0.0);
    let (mut tss, mut tss_c) = (0.0, 0.0);
    let mut ln_d_row = vec![0.0; n_stores];
    let mut ln_p_row = vec![0.0; n_stores];
    for i in 0..n_origins {
        let d_row = distances[i].as_ref();
        let p_row = &observed_shares[i];
        log_row(d_row, &mut ln_d_row);
        log_row(p_row, &mut ln_p_row);
        let mean_ln_d = neumaier_sum(ln_d_row.iter().copied()) / n_stores_f;
        let mean_ln_p = neumaier_sum(ln_p_row.iter().copied()) / n_stores_f;
        for j in 0..n_stores {
            let y_ij = ln_p_row[j] - mean_ln_p;
            let x1_j = x1[j];
            let x2_ij = -(ln_d_row[j] - mean_ln_d);
            y_cent.push(y_ij);
            x2_cent.push(x2_ij);
            neumaier_add(&mut g00, &mut g00_c, x1_j * x1_j);
            neumaier_add(&mut g01, &mut g01_c, x1_j * x2_ij);
            neumaier_add(&mut g11, &mut g11_c, x2_ij * x2_ij);
            neumaier_add(&mut r0, &mut r0_c, x1_j * y_ij);
            neumaier_add(&mut r1, &mut r1_c, x2_ij * y_ij);
            neumaier_add(&mut tss, &mut tss_c, y_ij * y_ij);
        }
    }

    let gram = [g00 + g00_c, g01 + g01_c, g01 + g01_c, g11 + g11_c];
    let rhs = [r0 + r0_c, r1 + r1_c];
    let solver = solve_normal_equations(
        2,
        &gram,
        "reach: Huff design matrix is rank-deficient (constant attractiveness or collinear distances)",
        "reach: Huff normal equations are too ill-conditioned for the accuracy limit",
    )?;
    let coef = solver.solve(&rhs)?;
    let mut alpha = coef[0];
    let mut beta = coef[1];

    let mut rss = 0.0;
    let mut rss_c = 0.0;
    for i in 0..n_origins {
        let base = i * n_stores;
        for j in 0..n_stores {
            let pred = alpha * x1[j] + beta * x2_cent[base + j];
            let res = y_cent[base + j] - pred;
            neumaier_add(&mut rss, &mut rss_c, res * res);
        }
    }
    let rss_raw = rss + rss_c;
    let tss_raw = tss + tss_c;
    if !rss_raw.is_finite() || !tss_raw.is_finite() {
        return Err(Error::out_of_range(
            "reach: Huff residual or total sum of squares overflowed finite binary64 range",
        ));
    }
    let mut rss = rss_raw.max(0.0);
    let tss = tss_raw.max(0.0);
    let size = tss.sqrt() + alpha.abs() * gram[0].sqrt() + beta.abs() * gram[3].sqrt();
    if rss.sqrt() <= NEARLY_PERFECT * size {
        let a = contrasts(1, n_stores, false, |_, j| attractiveness[j]);
        let d = contrasts(n_origins, n_stores, false, |i, j| distances[i].as_ref()[j]);
        let y = contrasts(n_origins, n_stores, false, |i, j| observed_shares[i][j]);
        let columns = Columns {
            n_obs: n_total,
            n_predictors: 2,
            removed: 0.,
            step: |j, t: usize| match j {
                0 => a.values[t % n_stores],
                1 => dd::neg(d.values[t]),
                _ => y.values[t],
            },
            centered: |j, t: usize| if j == 0 { x1[t % n_stores] } else { x2_cent[t] },
            gram: &gram,
            solver: &solver,
        };
        let refined = close_fit(&columns, &coef, None)?;
        alpha = refined.slopes[0];
        beta = refined.slopes[1];
        rss = refined.rss;
    }

    let residual_variance = rss / (df as f64);
    let inv = solver.inverse();
    let covariance = [
        residual_variance * inv[0],
        residual_variance * inv[1],
        residual_variance * inv[2],
        residual_variance * inv[3],
    ];
    if covariance.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "reach: Huff covariance matrix overflowed finite binary64 range",
        ));
    }
    let alpha_se = covariance[0].max(0.0).sqrt();
    let beta_se = covariance[3].max(0.0).sqrt();
    let r_squared = if tss == 0. {
        0.0
    } else {
        (1.0 - rss / tss).clamp(0.0, 1.0)
    };

    Ok(HuffFit {
        alpha,
        beta,
        alpha_se,
        beta_se,
        covariance,
        r_squared,
        residual_variance,
        df,
        n_origins,
        n_stores,
    })
}

// ---------------------------------------------------------------------------
// 2. Multiplicative Competitive Interaction (MCI) model (Nakanishi & Cooper 1974, not opened)
// ---------------------------------------------------------------------------

/// Computes MCI own- and cross-share elasticity matrices at market shares `shares`.
///
/// For each instrument `k` (`0..beta.len()`), affected brand `j` (`0..shares.len()`), and acting
/// brand `i` (`0..shares.len()`):
/// - Own-share elasticity (`j == i`): `e_{ii,k} = beta[k] * (1.0 - shares[i])`.
/// - Cross-share elasticity (`j != i`): `e_{ji,k} = -beta[k] * shares[i]`.
///
/// When `sum_j shares[j] == 1.0`, both the share-weighted column sum `sum_j shares[j] * e_{ji,k}`
/// and the unweighted row sum `sum_i e_{ji,k}` are zero up to rounding. The shares are used as given: they are not
/// divided by their total.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `beta` or `shares` is empty,
///   any entry is nonfinite, any share is outside `[0.0, 1.0]`, or `shares` does not sum to `1.0`
///   within [`SHARE_SUM_TOLERANCE`].
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `beta.len() > MAX_MCI_INSTRUMENTS`,
///   `shares.len() > MAX_BRANDS`, or `beta.len() * shares.len() * shares.len() > MAX_CELLS`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any elasticity overflows finite
///   `f64`.
pub fn mci_elasticities(beta: &[f64], shares: &[f64]) -> Result<Vec<Vec<Vec<f64>>>, Error> {
    let n_inst = beta.len();
    let n_brands = shares.len();
    if n_inst == 0 {
        return Err(Error::invalid("reach: beta must not be empty"));
    }
    if n_brands == 0 {
        return Err(Error::invalid("reach: shares must not be empty"));
    }
    if n_inst > MAX_MCI_INSTRUMENTS {
        return Err(Error::work_limit(
            "reach: instrument count exceeds MAX_MCI_INSTRUMENTS",
        ));
    }
    if n_brands > MAX_BRANDS {
        return Err(Error::work_limit("reach: brand count exceeds MAX_BRANDS"));
    }
    if n_inst.saturating_mul(n_brands).saturating_mul(n_brands) > MAX_CELLS {
        return Err(Error::work_limit(
            "reach: elasticity tensor size exceeds MAX_CELLS",
        ));
    }
    for &b in beta {
        if !b.is_finite() {
            return Err(Error::invalid("reach: beta entries must be finite"));
        }
    }
    for &s in shares {
        if !s.is_finite() || !(0.0..=1.0).contains(&s) {
            return Err(Error::invalid(
                "reach: market shares must be finite and in [0.0, 1.0]",
            ));
        }
    }
    if !add_up_to_one(shares, SHARE_SUM_TOLERANCE) {
        return Err(Error::invalid(
            "reach: market shares must sum to 1.0 within SHARE_SUM_TOLERANCE",
        ));
    }

    mci_elasticities_unchecked(beta, shares)
}

fn mci_elasticities_unchecked(beta: &[f64], shares: &[f64]) -> Result<Vec<Vec<Vec<f64>>>, Error> {
    let n_inst = beta.len();
    let n_brands = shares.len();
    let mut matrices = Vec::with_capacity(n_inst);
    for &bk in beta {
        let mut mat = Vec::with_capacity(n_brands);
        for j in 0..n_brands {
            let mut row = Vec::with_capacity(n_brands);
            for (i, &si) in shares.iter().enumerate() {
                let e = if j == i { bk * (1.0 - si) } else { -bk * si };
                if !e.is_finite() {
                    return Err(Error::out_of_range(
                        "reach: MCI elasticity overflowed finite binary64 range",
                    ));
                }
                row.push(e);
            }
            mat.push(row);
        }
        matrices.push(mat);
    }
    Ok(matrices)
}

/// Predicts MCI brand market shares from log-scale brand intercepts `brand_intercepts`, instrument
/// attraction elasticities `beta`, and strictly positive per-brand marketing-mix instruments
/// (`n_brands x n_instruments`).
///
/// Computes log-sum-exp stabilized shares:
/// `s_i = exp(a_i + sum_k beta_k * ln X_{ik}) / sum_j exp(a_j + sum_k beta_k * ln X_{jk})`.
///
/// Shares are nonnegative and normalized to unit sum up to rounding. A common intercept
/// shift or a common positive multiplier on one instrument column cancels in the model.
/// In binary64 either change can affect the result, especially with large coefficients.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `brand_intercepts`, `beta`, or
///   `instruments` is empty, dimensions mismatch, any `brand_intercepts` or `beta` is nonfinite,
///   or any instrument value is nonfinite or `<= 0.0`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if dimensions exceed [`MAX_BRANDS`],
///   [`MAX_MCI_INSTRUMENTS`], or [`MAX_CELLS`].
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate log-utilities
///   overflow finite `f64`.
pub fn predict_mci<R: AsRef<[f64]>>(
    brand_intercepts: &[f64],
    beta: &[f64],
    instruments: &[R],
) -> Result<Vec<f64>, Error> {
    let n_brands = brand_intercepts.len();
    let n_inst = beta.len();
    if n_brands == 0 {
        return Err(Error::invalid("reach: brand_intercepts must not be empty"));
    }
    if n_inst == 0 {
        return Err(Error::invalid("reach: beta must not be empty"));
    }
    if n_brands > MAX_BRANDS {
        return Err(Error::work_limit("reach: brand count exceeds MAX_BRANDS"));
    }
    if n_inst > MAX_MCI_INSTRUMENTS {
        return Err(Error::work_limit(
            "reach: instrument count exceeds MAX_MCI_INSTRUMENTS",
        ));
    }
    if n_brands.saturating_mul(n_inst) > MAX_CELLS {
        return Err(Error::work_limit(
            "reach: instrument matrix size exceeds MAX_CELLS",
        ));
    }
    if instruments.len() != n_brands {
        return Err(Error::invalid(
            "reach: instruments row count must match brand_intercepts",
        ));
    }
    for &a in brand_intercepts {
        if !a.is_finite() {
            return Err(Error::invalid("reach: brand_intercepts must be finite"));
        }
    }
    for &b in beta {
        if !b.is_finite() {
            return Err(Error::invalid("reach: beta entries must be finite"));
        }
    }

    // Store ln(X_{ik}) and pre-center each instrument column by its minimum, so that a common scale
    // changes no more than rounding, and to prevent spurious overflow for large X_{ik}.
    let mut ln_x = vec![0.0; n_brands * n_inst];
    let mut ln_x_min = vec![f64::INFINITY; n_inst];
    for (i, row) in instruments.iter().enumerate() {
        let r = row.as_ref();
        if r.len() != n_inst {
            return Err(Error::invalid(
                "reach: each instruments row must have length equal to beta",
            ));
        }
        for (k, &x) in r.iter().enumerate() {
            if !x.is_finite() || x <= 0.0 {
                return Err(Error::invalid(
                    "reach: MCI instrument values must be finite and strictly positive",
                ));
            }
            let l = x.ln();
            ln_x[i * n_inst + k] = l;
            if l < ln_x_min[k] {
                ln_x_min[k] = l;
            }
        }
    }

    let mut utilities = Vec::with_capacity(n_brands);
    for i in 0..n_brands {
        let mut sum = brand_intercepts[i];
        let mut comp = 0.0;
        for k in 0..n_inst {
            let term = beta[k] * (ln_x[i * n_inst + k] - ln_x_min[k]);
            if !term.is_finite() {
                return Err(Error::out_of_range(
                    "reach: MCI log-utility term overflowed finite binary64 range",
                ));
            }
            neumaier_add(&mut sum, &mut comp, term);
        }
        let u = sum + comp;
        if !u.is_finite() {
            return Err(Error::out_of_range(
                "reach: MCI log-utility overflowed finite binary64 range",
            ));
        }
        utilities.push(u);
    }

    softmax_utilities(&utilities)
}

/// Estimates a Multiplicative Competitive Interaction (MCI) market-share model using the
/// Nakanishi and Cooper (1974, not opened) log-centering OLS estimator.
///
/// The check for a nearly perfect fit keeps the rounding remainders in the
/// squared lengths of the contrasts over the periods.
///
/// Round calculated instruments to their intended decimals before fitting,
/// especially after subtraction or conversion from single precision.
/// See [predictor precision](crate::panel#predictor-precision).
///
/// Transforms each period `t` by subtracting within-period means across brands:
/// `ln(s_{it} / g_t(s)) = a_i + sum_k beta_k * ln(X_{ikt} / g_t(X_k)) + u_{it}`,
/// subject to zero-sum log-scale brand intercepts `sum_i a_i == 0`.
///
/// Uses the doubly-centered Frisch-Waugh-Lovell decomposition to estimate `beta` via a
/// `K x K` checked Cholesky solve, then recovers zero-sum `a_i`, OLS standard errors for
/// both `beta` and `a_i`, `R^2`, and own- and cross-share elasticities at sample mean shares.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if fewer than 2 periods or 2
///   brands are given, `n_instruments == 0`, dimensions are inconsistent across periods,
///   `(n_brands - 1) * (n_periods - 1) <= n_instruments`, any share is outside `(0.0, 1.0]` or
///   nonfinite, any instrument is nonfinite or `<= 0.0`, or any period's shares do not sum to
///   `1.0` within [`SHARE_SUM_TOLERANCE`].
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if dimensions exceed [`MAX_BRANDS`],
///   [`MAX_MCI_INSTRUMENTS`], `n_periods * n_brands * n_instruments > MAX_CELLS`, or
///   `n_instruments * n_brands * n_brands > MAX_CELLS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if doubly-centered log
///   instruments are rank-deficient, collinear or vary only by rounding.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if the normal
///   equations exceed the Cholesky solver's scaled condition limit (`1e10`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if intermediate sums, brand
///   attractiveness `exp(a_i)`, or covariances overflow finite `f64`.
pub fn fit_mci(periods: &[MciPeriod]) -> Result<MciFit, Error> {
    let n_periods = periods.len();
    if n_periods < 2 {
        return Err(Error::invalid(
            "reach: fit_mci requires at least 2 periods to identify brand intercepts and slopes",
        ));
    }
    let n_brands = periods[0].shares.len();
    if n_brands < 2 {
        return Err(Error::invalid(
            "reach: fit_mci requires at least 2 competing brands",
        ));
    }
    if n_brands > MAX_BRANDS {
        return Err(Error::work_limit("reach: brand count exceeds MAX_BRANDS"));
    }
    if periods[0].instruments.len() != n_brands {
        return Err(Error::invalid(
            "reach: period instruments row count must match shares length",
        ));
    }
    let n_inst = periods[0].instruments[0].len();
    if n_inst == 0 {
        return Err(Error::invalid(
            "reach: fit_mci requires at least 1 marketing-mix instrument",
        ));
    }
    if n_inst > MAX_MCI_INSTRUMENTS {
        return Err(Error::work_limit(
            "reach: instrument count exceeds MAX_MCI_INSTRUMENTS",
        ));
    }
    if n_periods.saturating_mul(n_brands).saturating_mul(n_inst) > MAX_CELLS {
        return Err(Error::work_limit(
            "reach: MCI panel cell count exceeds MAX_CELLS",
        ));
    }
    if n_inst.saturating_mul(n_brands).saturating_mul(n_brands) > MAX_CELLS {
        return Err(Error::work_limit(
            "reach: elasticity tensor size exceeds MAX_CELLS",
        ));
    }
    let effective_obs = (n_brands - 1).saturating_mul(n_periods - 1);
    if effective_obs <= n_inst {
        return Err(Error::invalid(
            "reach: fit_mci requires (n_brands - 1) * (n_periods - 1) > n_instruments",
        ));
    }
    let df = effective_obs - n_inst;

    // Validate every period and compute within-period log-centered y[t][i] and z[t][i][k].
    let n_brands_f = n_brands as f64;
    let n_periods_f = n_periods as f64;

    let mut y_cent = vec![0.0; n_periods * n_brands];
    let mut z_cent = vec![0.0; n_periods * n_brands * n_inst];
    let mut y_bar = vec![0.0; n_brands];
    let mut y_bar_c = vec![0.0; n_brands];
    let mut z_bar = vec![0.0; n_brands * n_inst];
    let mut z_bar_c = vec![0.0; n_brands * n_inst];
    let mut mean_shares = vec![0.0; n_brands];
    let mut mean_shares_c = vec![0.0; n_brands];
    let mut sum_sq_ln_x = vec![0.0; n_inst];
    let mut sum_sq_ln_x_c = vec![0.0; n_inst];

    let shares = leveled_shares(periods, n_brands);
    let mut ln_s_buf = vec![0.0; n_brands];
    let mut ln_x_buf = vec![0.0; n_brands * n_inst];

    for (t, period) in periods.iter().enumerate() {
        if period.shares.len() != n_brands {
            return Err(Error::invalid(
                "reach: every MciPeriod must have the same number of brands",
            ));
        }
        if period.instruments.len() != n_brands {
            return Err(Error::invalid(
                "reach: period instruments row count must match shares length",
            ));
        }
        for (i, &s) in period.shares.iter().enumerate() {
            if !s.is_finite() || s <= 0.0 || s > 1.0 {
                return Err(Error::invalid(
                    "reach: observed brand shares must be finite and in (0.0, 1.0]",
                ));
            }
            neumaier_add(&mut mean_shares[i], &mut mean_shares_c[i], s);

            let row = &period.instruments[i];
            if row.len() != n_inst {
                return Err(Error::invalid(
                    "reach: every brand instrument vector must have consistent length",
                ));
            }
            for (k, &x) in row.iter().enumerate() {
                if !x.is_finite() || x <= 0.0 {
                    return Err(Error::invalid(
                        "reach: MCI instrument values must be finite and strictly positive",
                    ));
                }
                let lx = x.ln();
                ln_x_buf[i * n_inst + k] = lx;
                neumaier_add(&mut sum_sq_ln_x[k], &mut sum_sq_ln_x_c[k], lx * lx);
            }
        }
        if !add_up_to_one(&period.shares, SHARE_SUM_TOLERANCE) {
            return Err(Error::invalid(
                "reach: each period's brand shares must sum to 1.0 within SHARE_SUM_TOLERANCE",
            ));
        }

        log_row(&shares[t], &mut ln_s_buf);
        let mean_ln_s = neumaier_sum(ln_s_buf.iter().copied()) / n_brands_f;
        for i in 0..n_brands {
            let y_ti = ln_s_buf[i] - mean_ln_s;
            y_cent[t * n_brands + i] = y_ti;
            neumaier_add(&mut y_bar[i], &mut y_bar_c[i], y_ti);
        }

        for k in 0..n_inst {
            let mut sum_k = 0.0;
            let mut comp_k = 0.0;
            for i in 0..n_brands {
                neumaier_add(&mut sum_k, &mut comp_k, ln_x_buf[i * n_inst + k]);
            }
            let mean_ln_x = (sum_k + comp_k) / n_brands_f;
            for i in 0..n_brands {
                let z_tik = ln_x_buf[i * n_inst + k] - mean_ln_x;
                z_cent[(t * n_brands + i) * n_inst + k] = z_tik;
                neumaier_add(
                    &mut z_bar[i * n_inst + k],
                    &mut z_bar_c[i * n_inst + k],
                    z_tik,
                );
            }
        }
    }

    for i in 0..n_brands {
        y_bar[i] = (y_bar[i] + y_bar_c[i]) / n_periods_f;
        mean_shares[i] = (mean_shares[i] + mean_shares_c[i]) / n_periods_f;
        for k in 0..n_inst {
            let idx = i * n_inst + k;
            z_bar[idx] = (z_bar[idx] + z_bar_c[idx]) / n_periods_f;
        }
    }

    // Recompute weak contrasts before testing rank. A period multiplier
    // common to all brands supplies no information about the slope.
    let n_obs = n_periods * n_brands;
    let instrument = |k: usize| {
        contrasts(n_periods, n_brands, true, |t, i| {
            periods[t].instruments[i][k]
        })
    };
    let mut weak = false;
    for k in 0..n_inst {
        // A calculated discount can carry the rounding of the list
        // price. Compare it in the instrument's units before taking logs.
        let column = || {
            periods
                .iter()
                .flat_map(|p| p.instruments.iter().map(|x| x[k]))
        };
        let over_time = |i: usize| periods.iter().map(move |p| p.instruments[i][k]);
        if crate::close_fit::constant_within(n_brands, over_time, column()) {
            return Err(Error::not_identified(
                "reach: an MCI instrument is constant within each brand up to rounding",
            ));
        }
        let across_brands = |t: usize| periods[t].instruments.iter().map(|x| x[k]);
        if crate::close_fit::constant_within(n_periods, across_brands, column()) {
            return Err(Error::not_identified(
                "reach: an MCI instrument is the same for every brand within each period up to rounding",
            ));
        }
        let ss = neumaier_sum(
            (0..n_obs)
                .map(|t| (z_cent[t * n_inst + k] - z_bar[(t % n_brands) * n_inst + k]).powi(2)),
        );
        if ss <= 1e-16 * (n_obs as f64 + sum_sq_ln_x[k] + sum_sq_ln_x_c[k]) {
            let z = instrument(k);
            let norm = neumaier_sum(z.values.iter().map(|d| d.hi * d.hi)).sqrt();
            if norm <= LOG_FLOOR * z.norm || common_brand_levels(periods, k, &z.values) {
                return Err(Error::not_identified(
                    "reach: an MCI instrument has no relative variation over time beyond rounding",
                ));
            }
            weak = true;
            for (t, x) in z.values.iter().enumerate() {
                z_cent[t * n_inst + k] = x.hi;
            }
            for i in 0..n_brands {
                z_bar[i * n_inst + k] = 0.;
            }
        }
    }

    // Form doubly-centered K x K normal equations: (Z_tilde^T Z_tilde) beta = Z_tilde^T y_tilde.
    let mut gram = vec![0.0; n_inst * n_inst];
    let mut gram_c = vec![0.0; n_inst * n_inst];
    let mut rhs = vec![0.0; n_inst];
    let mut rhs_c = vec![0.0; n_inst];
    let mut tss = 0.0;
    let mut tss_c = 0.0;
    let mut zt_row = vec![0.0; n_inst];

    for t in 0..n_periods {
        for i in 0..n_brands {
            let y_ti = y_cent[t * n_brands + i];
            let yt_ti = y_ti - y_bar[i];
            neumaier_add(&mut tss, &mut tss_c, y_ti * y_ti);

            let z_off = (t * n_brands + i) * n_inst;
            let zb_off = i * n_inst;
            for k in 0..n_inst {
                zt_row[k] = z_cent[z_off + k] - z_bar[zb_off + k];
            }
            for (r, &zr) in zt_row.iter().enumerate() {
                neumaier_add(&mut rhs[r], &mut rhs_c[r], zr * yt_ti);
                for (c, &zc) in zt_row[..=r].iter().enumerate() {
                    let g_idx = r * n_inst + c;
                    neumaier_add(&mut gram[g_idx], &mut gram_c[g_idx], zr * zc);
                }
            }
        }
    }
    for r in 0..n_inst {
        rhs[r] += rhs_c[r];
        for c in 0..=r {
            let val = gram[r * n_inst + c] + gram_c[r * n_inst + c];
            gram[r * n_inst + c] = val;
            gram[c * n_inst + r] = val;
        }
    }

    let solver = solve_normal_equations(
        n_inst,
        &gram,
        "reach: MCI doubly-centered instrument matrix is rank-deficient or collinear",
        "reach: MCI normal equations are too ill-conditioned for the accuracy limit",
    )?;
    let mut beta = solver.solve(&rhs)?;

    // Zero-sum brand intercepts a_i = y_bar_i - z_bar_i' beta (re-centered to eliminate rounding drift).
    let mut brand_intercepts = Vec::with_capacity(n_brands);
    for i in 0..n_brands {
        let mut dot = 0.0;
        let mut dot_c = 0.0;
        for k in 0..n_inst {
            neumaier_add(&mut dot, &mut dot_c, beta[k] * z_bar[i * n_inst + k]);
        }
        brand_intercepts.push(y_bar[i] - (dot + dot_c));
    }
    let a_mean = neumaier_sum(brand_intercepts.iter().copied()) / n_brands_f;
    for a in &mut brand_intercepts {
        *a -= a_mean;
    }

    // Residual sum of squares over full period-centered model: y_{it} - a_i - z_{it}' beta.
    let mut rss = 0.0;
    let mut rss_c = 0.0;
    for t in 0..n_periods {
        for i in 0..n_brands {
            let mut pred = brand_intercepts[i];
            let mut pred_c = 0.0;
            let z_off = (t * n_brands + i) * n_inst;
            for k in 0..n_inst {
                neumaier_add(&mut pred, &mut pred_c, beta[k] * z_cent[z_off + k]);
            }
            let res = y_cent[t * n_brands + i] - (pred + pred_c);
            neumaier_add(&mut rss, &mut rss_c, res * res);
        }
    }
    let rss_raw = rss + rss_c;
    let tss_raw = tss + tss_c;

    if !rss_raw.is_finite() || !tss_raw.is_finite() {
        return Err(Error::out_of_range(
            "reach: MCI residual or total sum of squares overflowed finite binary64 range",
        ));
    }
    let mut rss = rss_raw.max(0.0);
    let tss = tss_raw.max(0.0);
    let size = tss.sqrt()
        + beta
            .iter()
            .enumerate()
            .map(|(k, b)| b.abs() * (sum_sq_ln_x[k] + sum_sq_ln_x_c[k]).sqrt())
            .sum::<f64>();
    if weak || rss.sqrt() <= NEARLY_PERFECT * size {
        let z: Vec<_> = (0..n_inst).map(instrument).collect();
        let y = contrasts(n_periods, n_brands, true, |t, i| shares[t][i]);
        let removed = y.norm
            + z.iter()
                .zip(&beta)
                .map(|(x, b)| x.norm * b.abs())
                .sum::<f64>();
        let columns = Columns {
            n_obs,
            n_predictors: n_inst,
            removed,
            step: |j, t: usize| z.get(j).unwrap_or(&y).values[t],
            centered: |j: usize, t: usize| z[j].values[t].hi,
            gram: &gram,
            solver: &solver,
        };
        let refined = close_fit(&columns, &beta, None)?;
        for i in 0..n_brands {
            for k in 0..n_inst {
                z_bar[i * n_inst + k] = z[k].means[i].hi;
            }
            brand_intercepts[i] = refined.intercept(|k| z.get(k).unwrap_or(&y).means[i])?;
        }
        beta = refined.slopes;
        rss = refined.rss;
    }
    let mut brand_attractiveness = Vec::with_capacity(n_brands);
    for &a in &brand_intercepts {
        let alpha_i = a.exp();
        if !alpha_i.is_finite() {
            return Err(Error::out_of_range(
                "reach: brand_attractiveness exp(a_i) overflowed finite binary64 range",
            ));
        }
        brand_attractiveness.push(alpha_i);
    }

    let residual_variance = rss / (df as f64);
    let r_squared = if tss == 0. {
        0.0
    } else {
        (1.0 - rss / tss).clamp(0.0, 1.0)
    };

    let inv = solver.inverse();
    let mut beta_covariance = Vec::with_capacity(n_inst * n_inst);
    for &entry in inv {
        let v = residual_variance * entry;
        if !v.is_finite() {
            return Err(Error::out_of_range(
                "reach: MCI beta covariance overflowed finite binary64 range",
            ));
        }
        beta_covariance.push(v);
    }
    let beta_se: Vec<f64> = (0..n_inst)
        .map(|k| beta_covariance[k * n_inst + k].max(0.0).sqrt())
        .collect();

    // Exact brand-intercept variance: sigma^2 * ((M - 1) / (M * T) + z_bar_i' B z_bar_i).
    let base_var_factor = ((n_brands - 1) as f64) / ((n_brands * n_periods) as f64);
    let mut brand_intercept_se = Vec::with_capacity(n_brands);
    for i in 0..n_brands {
        let zb = &z_bar[i * n_inst..(i + 1) * n_inst];
        let mut quad = 0.0;
        let mut quad_c = 0.0;
        for r in 0..n_inst {
            for c in 0..n_inst {
                neumaier_add(&mut quad, &mut quad_c, zb[r] * inv[r * n_inst + c] * zb[c]);
            }
        }
        let quad_raw = quad + quad_c;
        if !quad_raw.is_finite() {
            return Err(Error::out_of_range(
                "reach: MCI brand intercept variance overflowed finite binary64 range",
            ));
        }
        let var_a = residual_variance * (base_var_factor + quad_raw.max(0.0));
        if !var_a.is_finite() {
            return Err(Error::out_of_range(
                "reach: MCI brand intercept variance overflowed finite binary64 range",
            ));
        }
        brand_intercept_se.push(var_a.max(0.0).sqrt());
    }

    let elasticity_matrices = mci_elasticities_unchecked(&beta, &mean_shares)?;
    let own_elasticities = (0..n_inst)
        .map(|k| {
            (0..n_brands)
                .map(|i| elasticity_matrices[k][i][i])
                .collect()
        })
        .collect();

    Ok(MciFit {
        brand_intercepts,
        brand_attractiveness,
        brand_intercept_se,
        beta,
        beta_se,
        beta_covariance,
        r_squared,
        residual_variance,
        df,
        n_brands,
        n_periods,
        n_instruments: n_inst,
        mean_shares,
        own_elasticities,
        elasticity_matrices,
    })
}

// ---------------------------------------------------------------------------
// 3. Duplication of Purchase & Brand Diversion Ratios (Goodhardt et al. 1984, Section 4.1)
// ---------------------------------------------------------------------------

/// Computes Duplication of Purchase (Goodhardt, Ehrenberg, and Chatfield 1984, p. 635) diagnostics and
/// brand diversion ratios from a binary buyer-by-brand purchase matrix (`n_buyers x n_brands`).
///
/// Entry `purchases[n][j]` is `true` if buyer `n` purchased brand `j` during the observation
/// period. Buyers who purchased no brand in the category (`all false`) are included in the panel
/// base `n_buyers`. Every brand must have at least one buyer (`brand_buyers[j] >= 1`).
///
/// Buying both brands is not switching: the ratios do not say where buyers go when a brand is gone.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `purchases` is empty,
///   `n_brands < 2`, row lengths are inconsistent, or any brand has zero buyers.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `n_buyers > MAX_BUYERS`,
///   `n_brands > MAX_BRANDS`, `n_buyers * n_brands > 2 * MAX_BUYERS`, or
///   `n_brands * n_brands > MAX_CELLS`.
pub fn duplication_of_purchase<R: AsRef<[bool]>>(
    purchases: &[R],
) -> Result<DuplicationResult, Error> {
    let n_buyers = purchases.len();
    if n_buyers == 0 {
        return Err(Error::invalid("reach: purchases must not be empty"));
    }
    if n_buyers > MAX_BUYERS {
        return Err(Error::work_limit("reach: buyer count exceeds MAX_BUYERS"));
    }
    let n_brands = purchases[0].as_ref().len();
    if n_brands < 2 {
        return Err(Error::invalid(
            "reach: duplication_of_purchase requires at least 2 brands",
        ));
    }
    if n_brands > MAX_BRANDS {
        return Err(Error::work_limit("reach: brand count exceeds MAX_BRANDS"));
    }
    // Rows are read in place. Allow every buyer at the minimum of two
    // brands without raising the bound on the allocated square matrix.
    if n_buyers.saturating_mul(n_brands) > 2 * MAX_BUYERS {
        return Err(Error::work_limit(
            "reach: buyer-by-brand cell count exceeds twice MAX_BUYERS",
        ));
    }
    if n_brands.saturating_mul(n_brands) > MAX_CELLS {
        return Err(Error::work_limit(
            "reach: co_buyers matrix size exceeds MAX_CELLS",
        ));
    }

    let mut co_buyers = vec![vec![0u64; n_brands]; n_brands];
    let mut bought = Vec::with_capacity(n_brands);
    for row in purchases {
        let r = row.as_ref();
        if r.len() != n_brands {
            return Err(Error::invalid(
                "reach: every buyer row must have the same number of brands",
            ));
        }
        bought.clear();
        for (j, &flag) in r.iter().enumerate() {
            if flag {
                bought.push(j);
            }
        }
        for (pos_a, &i) in bought.iter().enumerate() {
            co_buyers[i][i] += 1;
            for &j in &bought[(pos_a + 1)..] {
                co_buyers[i][j] += 1;
                co_buyers[j][i] += 1;
            }
        }
    }

    duplication_of_purchase_from_counts(n_buyers as u64, &co_buyers)
}

/// Computes Duplication of Purchase (Goodhardt, Ehrenberg, and Chatfield 1984, p. 635) diagnostics and
/// brand diversion ratios from a panel size `n_buyers` and a symmetric `n_brands x n_brands`
/// pairwise co-buyer count matrix.
///
/// Diagonal entry `co_buyers[i][i]` is the buyer count `n_i` of brand `i`, and off-diagonal entry
/// `co_buyers[i][j]` is the number of buyers `n_{ij}` who bought both brand `i` and brand `j`.
///
/// Buying both brands is not switching: the ratios do not say where buyers go when a brand is gone.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `n_buyers == 0`,
///   `n_brands < 2`, `co_buyers` is not square or symmetric, any brand has zero buyers or exceeds
///   `n_buyers`, any pair violates set-intersection bounds
///   `max(0, n_i + n_j - n_buyers) <= n_{ij} <= min(n_i, n_j)`, or (when `n_brands <= 500`) any
///   brand triple `(i, j, k)` fails the 3-way set-intersection realizability bounds
///   `max(0, n_{ij} + n_{ik} - n_i, n_{ij} + n_{jk} - n_j, n_{ik} + n_{jk} - n_k) <= min(n_{ij}, n_{ik}, n_{jk}, n_buyers - n_i - n_j - n_k + n_{ij} + n_{ik} + n_{jk})`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `n_brands > MAX_BRANDS` or
///   `n_brands * n_brands > MAX_CELLS`.
pub fn duplication_of_purchase_from_counts<R: AsRef<[u64]>>(
    n_buyers: u64,
    co_buyers: &[R],
) -> Result<DuplicationResult, Error> {
    if n_buyers == 0 {
        return Err(Error::invalid("reach: n_buyers must be at least 1"));
    }
    let n_brands = co_buyers.len();
    if n_brands < 2 {
        return Err(Error::invalid(
            "reach: duplication_of_purchase requires at least 2 brands",
        ));
    }
    if n_brands > MAX_BRANDS {
        return Err(Error::work_limit("reach: brand count exceeds MAX_BRANDS"));
    }
    if n_brands.saturating_mul(n_brands) > MAX_CELLS {
        return Err(Error::work_limit(
            "reach: co_buyers matrix size exceeds MAX_CELLS",
        ));
    }

    let mut owned_co = Vec::with_capacity(n_brands);
    let mut brand_buyers = Vec::with_capacity(n_brands);
    for (i, row) in co_buyers.iter().enumerate() {
        let r = row.as_ref();
        if r.len() != n_brands {
            return Err(Error::invalid("reach: co_buyers matrix must be square"));
        }
        let n_i = r[i];
        if n_i == 0 {
            return Err(Error::invalid(
                "reach: every brand must have at least 1 buyer for conditional duplication",
            ));
        }
        if n_i > n_buyers {
            return Err(Error::invalid(
                "reach: brand buyer count cannot exceed n_buyers",
            ));
        }
        brand_buyers.push(n_i);
        owned_co.push(r.to_vec());
    }

    let n_total_128 = u128::from(n_buyers);
    for i in 0..n_brands {
        let n_i = brand_buyers[i];
        for j in (i + 1)..n_brands {
            let n_ij = owned_co[i][j];
            if n_ij != owned_co[j][i] {
                return Err(Error::invalid("reach: co_buyers matrix must be symmetric"));
            }
            let n_j = brand_buyers[j];
            if n_ij > n_i.min(n_j) {
                return Err(Error::invalid(
                    "reach: co-buyer count cannot exceed either brand's buyer count",
                ));
            }
            // Bonferroni lower bound: |A union B| = n_i + n_j - n_ij <= n_buyers.
            if u128::from(n_ij) + n_total_128 < u128::from(n_i) + u128::from(n_j) {
                return Err(Error::invalid(
                    "reach: co-buyer count violates panel size union bound (n_i + n_j - n_ij > n_buyers)",
                ));
            }
        }
    }

    // Check full 3-brand inclusion-exclusion and triangle consistency when O(B^3) is bounded.
    if (3..=500).contains(&n_brands) {
        let n_tot_i = i128::from(n_buyers);
        for i in 0..n_brands {
            let ni = i128::from(brand_buyers[i]);
            for j in (i + 1)..n_brands {
                let nj = i128::from(brand_buyers[j]);
                let nij = i128::from(owned_co[i][j]);
                for ((&bk, &c_ik), &c_jk) in brand_buyers[j + 1..n_brands]
                    .iter()
                    .zip(&owned_co[i][j + 1..n_brands])
                    .zip(&owned_co[j][j + 1..n_brands])
                {
                    let nk = i128::from(bk);
                    let nik = i128::from(c_ik);
                    let njk = i128::from(c_jk);
                    let lo = 0_i128
                        .max(nij + nik - ni)
                        .max(nij + njk - nj)
                        .max(nik + njk - nk);
                    let hi = nij
                        .min(nik)
                        .min(njk)
                        .min(n_tot_i - ni - nj - nk + nij + nik + njk);
                    if lo > hi {
                        return Err(Error::invalid(
                            "reach: triple brand counts violate 3-way set-intersection realizability bounds",
                        ));
                    }
                }
            }
        }
    }

    let n_f = n_buyers as f64;
    let penetrations: Vec<f64> = brand_buyers.iter().map(|&n_i| (n_i as f64) / n_f).collect();

    let mut observed_duplication = vec![vec![0.0; n_brands]; n_brands];
    for i in 0..n_brands {
        let n_i_f = brand_buyers[i] as f64;
        for j in 0..n_brands {
            observed_duplication[i][j] = if i == j {
                1.0
            } else {
                (owned_co[i][j] as f64) / n_i_f
            };
        }
    }

    // Penetration-weighted Duplication Coefficient:
    // D_hat = sum_{i != j} b_{ij} / sum_{i != j} b_i b_j = N * sum_{i < j} n_{ij} / sum_{i < j} n_i n_j.
    // Accumulate exact u128 integer sums when they fit, and fall back to Neumaier-summed f64
    // penetration sums if u128 would overflow (for instance at counts near u64::MAX).
    let mut sum_co_u128: Option<u128> = Some(0);
    let mut sum_prod_u128: Option<u128> = Some(0);
    let (mut sum_bij_f, mut sum_bij_c) = (0.0, 0.0);
    let (mut sum_bibj_f, mut sum_bibj_c) = (0.0, 0.0);
    let (mut pair_ratio_sum, mut pair_ratio_comp) = (0.0, 0.0);
    let mut n_unordered_pairs: u64 = 0;

    for i in 0..n_brands {
        let n_i_128 = u128::from(brand_buyers[i]);
        let b_i = penetrations[i];
        for j in (i + 1)..n_brands {
            let n_ij = owned_co[i][j];
            let n_j_128 = u128::from(brand_buyers[j]);
            let b_j = penetrations[j];

            if let (Some(co_acc), Some(prod_acc)) = (sum_co_u128, sum_prod_u128) {
                sum_co_u128 = co_acc.checked_add(u128::from(n_ij));
                sum_prod_u128 = n_i_128
                    .checked_mul(n_j_128)
                    .and_then(|prod| prod_acc.checked_add(prod));
            }

            let b_ij = (n_ij as f64) / n_f;
            neumaier_add(&mut sum_bij_f, &mut sum_bij_c, b_ij);
            neumaier_add(&mut sum_bibj_f, &mut sum_bibj_c, b_i * b_j);

            let pair_d = observed_duplication[i][j] / b_j;
            neumaier_add(&mut pair_ratio_sum, &mut pair_ratio_comp, pair_d);
            n_unordered_pairs += 1;
        }
    }

    let duplication_coefficient = match (sum_co_u128, sum_prod_u128) {
        (Some(sum_co), Some(sum_prod)) => (n_f * (sum_co as f64)) / (sum_prod as f64),
        _ => (sum_bij_f + sum_bij_c) / (sum_bibj_f + sum_bibj_c),
    };
    let mean_pair_duplication_coefficient =
        (pair_ratio_sum + pair_ratio_comp) / (n_unordered_pairs as f64);

    let mut expected_duplication = vec![vec![0.0; n_brands]; n_brands];
    let mut partition_matrix = vec![vec![0.0; n_brands]; n_brands];
    let mut diversion_ratios = vec![vec![0.0; n_brands]; n_brands];
    let mut theoretical_diversion_ratios = vec![vec![0.0; n_brands]; n_brands];

    let total_brand_buyers: u128 = brand_buyers.iter().map(|&n_i| u128::from(n_i)).sum();

    for i in 0..n_brands {
        let cross_sum: u128 = owned_co[i]
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, &cnt)| u128::from(cnt))
            .sum();
        let other_buyers = total_brand_buyers - u128::from(brand_buyers[i]);
        let other_buyers_f = other_buyers as f64;
        let cross_sum_f = cross_sum as f64;

        for j in 0..n_brands {
            if i == j {
                expected_duplication[i][j] = 1.0;
                partition_matrix[i][j] = 0.0;
                diversion_ratios[i][j] = 0.0;
                theoretical_diversion_ratios[i][j] = 0.0;
            } else {
                let exp_d = duplication_coefficient * penetrations[j];
                expected_duplication[i][j] = exp_d;
                partition_matrix[i][j] = observed_duplication[i][j] - exp_d;
                diversion_ratios[i][j] = if cross_sum > 0 {
                    (owned_co[i][j] as f64) / cross_sum_f
                } else {
                    0.0
                };
                theoretical_diversion_ratios[i][j] = (brand_buyers[j] as f64) / other_buyers_f;
            }
        }
    }

    Ok(DuplicationResult {
        n_buyers,
        n_brands,
        brand_buyers,
        co_buyers: owned_co,
        penetrations,
        observed_duplication,
        duplication_coefficient,
        mean_pair_duplication_coefficient,
        expected_duplication,
        partition_matrix,
        diversion_ratios,
        theoretical_diversion_ratios,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn huff_scale_invariance_and_extreme_exponents() {
        let s = [100.0, 250.0, 160.0];
        let d = [[2.0, 5.0, 4.0], [6.0, 3.0, 2.0]];
        let p_base = huff_probabilities(&s, &d, 0.9, 1.8).unwrap();

        let s_scaled: Vec<f64> = s.iter().map(|&v| v * 1e6).collect();
        let d_scaled: Vec<Vec<f64>> = d
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let factor = if i == 0 { 1e9 } else { 1e-6 };
                row.iter().map(|&v| v * factor).collect()
            })
            .collect();
        let p_scaled = huff_probabilities(&s_scaled, &d_scaled, 0.9, 1.8).unwrap();
        for i in 0..2 {
            assert!((p_base[i].iter().sum::<f64>() - 1.0).abs() < 1e-14);
            for j in 0..3 {
                assert!((p_base[i][j] - p_scaled[i][j]).abs() < 1e-14);
            }
        }

        // Steep distance decay with large distances does not overflow or underflow to NaN.
        let p_ext = huff_probabilities(&[1.0, 2.0], &[[1e100, 1.01e100]], 1.0, 500.0).unwrap();
        assert!(p_ext[0].iter().all(|v| v.is_finite()));
        assert!((p_ext[0].iter().sum::<f64>() - 1.0).abs() < 1e-14);
    }

    #[test]
    fn mci_elasticity_identities_hold_for_valid_shares() {
        let beta = [-1.75, 0.45, 1.1];
        let shares = [0.42, 0.31, 0.17, 0.10];
        let mats = mci_elasticities(&beta, &shares).unwrap();
        for (k, mat) in mats.iter().enumerate() {
            for i in 0..shares.len() {
                let col_weighted: f64 = shares
                    .iter()
                    .zip(mat.iter())
                    .map(|(&s, row)| s * row[i])
                    .sum();
                assert!(
                    col_weighted.abs() < 1e-14,
                    "k={k}, i={i}: weighted col sum {col_weighted}"
                );
            }
            for (j, row) in mat.iter().enumerate() {
                let row_sum: f64 = row.iter().sum();
                assert!(row_sum.abs() < 1e-14, "k={k}, j={j}: row sum {row_sum}");
            }
        }
    }

    #[test]
    fn dop_refuses_impossible_bonferroni_co_buyers() {
        // N = 10, brand 0 has 7 buyers, brand 1 has 6 buyers -> minimum overlap is 7 + 6 - 10 = 3.
        let bad = [[7, 2], [2, 6]];
        let err = duplication_of_purchase_from_counts(10, &bad).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);

        let ok = [[7, 3], [3, 6]];
        assert!(duplication_of_purchase_from_counts(10, &ok).is_ok());
    }
}
