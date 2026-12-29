// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use crate::bgbb::dd::Dd;
use crate::close_fit::{
    CloseFit, Columns, NEARLY_PERFECT, Numbers, close_fit, differ_by_at_most, is_flat,
    plane_through, rounding_leaves,
};
use crate::exact_sum::{ExactSum, exact_mean, mean_rest};
use crate::saved::{probability, ratio_agrees};
use crate::{Error, cholesky};

/// Maximum number of products supported by [`linear_cross_demand_fit`],
/// [`bertrand_linear_equilibrium`], and [`bertrand_implied_marginal_costs`].
pub const MAX_PORTFOLIO_PRODUCTS: usize = super::MAX_PRODUCTS;

/// Maximum Gram-matrix multiply-accumulate work (`n_observations * n_products^2`) admitted by
/// [`linear_cross_demand_fit`].
pub const MAX_PORTFOLIO_GRAM_OPS: usize = 20_000_000;

/// Fitted multi-product linear cross-price demand system
/// `Q_i = a_i + sum_j B_{ij} P_j + eps_i`.
///
/// Prediction checks the finite intercepts and the length of each slope
/// list. A slope has a standard error, a t-statistic and a p-value, or none of
/// the three. A slope or standard error must be zero or at least
/// [`f64::MIN_POSITIVE`] in size, errors nonnegative and p-values in
/// `[0, 1]`. A zero slope requires a zero
/// t-statistic. A nonzero slope over zero error requires the signed
/// maximum finite value. Otherwise the statistic must not have the
/// opposite sign and must match slope divided by error to `1e-9`
/// relative. The comparison caps an overflowing ratio at the signed
/// maximum and uses the smallest normal number as the minimum scale.
/// Prediction does not recompute p-values or check the
/// observation count, residual standard deviations or R-squared values.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LinearCrossDemandFit {
    /// Number of products `m`.
    pub n_products: usize,
    /// Number of observed periods `n`.
    pub n_observations: usize,
    /// Estimated intercepts `a_i` (length `m`).
    pub intercepts: Vec<f64>,
    /// Row-major `m x m` slope matrix `B` with entry `B_{ij} = dQ_i / dP_j`.
    pub slopes: Vec<f64>,
    /// Row-major `m x m` classical OLS standard errors for `B_{ij}`. They, the t-statistics and the p-values are
    /// `None` for a product with [a perfect fit](linear_cross_demand_fit#a-perfect-fit) or numbers that
    /// [hardly vary](linear_cross_demand_fit#prices-and-quantities-that-hardly-vary).
    pub slope_standard_errors: Vec<Option<f64>>,
    /// Row-major `m x m` Student-t statistics for `B_{ij} = 0` (`df = n - m - 1`).
    pub t_statistics: Vec<Option<f64>>,
    /// Row-major `m x m` two-sided Student-t p-values (`df = n - m - 1`).
    pub p_values: Vec<Option<f64>>,
    /// Per-product coefficient of determination `R^2` (length `m`).
    pub r_squared: Vec<f64>,
    /// Per-product residual standard deviation `sqrt(RSS_i / (n - m - 1))` (length `m`).
    pub residual_stds: Vec<f64>,
}

impl LinearCrossDemandFit {
    /// Predicts linear demand quantities `q(p) = a + B p` at a candidate price vector `prices`.
    ///
    /// # Units
    ///
    /// - `prices`: currency per unit matching the fitted price columns.
    /// - Return value: predicted quantities in the same units as the fitted quantity columns.
    ///
    /// # Limits
    ///
    /// Runs in `O(m^2)` where `m <= MAX_PORTFOLIO_PRODUCTS` (`128`).
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `prices.len() != self.n_products`,
    ///   any price or fitted intercept is non-finite, `intercepts.len() != n_products`,
    ///   zero products, or failure of the [slope checks](LinearCrossDemandFit).
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `self.n_products`, changed or read
    ///   from a file, exceeds [`MAX_PORTFOLIO_PRODUCTS`].
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): predicted quantity overflows
    ///   `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::pricing::{CrossDemandInput, linear_cross_demand_fit};
    ///
    /// let p1 = [10.0, 12.0, 8.0, 14.0, 9.0, 11.0];
    /// let p2 = [6.0, 9.0, 11.0, 7.0, 8.0, 10.0];
    /// let q1 = [76.5, 73.0, 87.0, 64.5, 81.5, 77.0];
    /// let q2 = [61.0, 56.5, 48.0, 62.0, 55.5, 53.0];
    /// let fit = linear_cross_demand_fit(&CrossDemandInput {
    ///     prices: &[&p1, &p2],
    ///     quantities: &[&q1, &q2],
    /// })?;
    /// let q_hat = fit.predict_quantities(&[10.0, 8.0])?;
    /// assert_eq!(q_hat.len(), 2);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn predict_quantities(&self, prices: &[f64]) -> Result<Vec<f64>, Error> {
        let m = self.n_products;
        if m > MAX_PORTFOLIO_PRODUCTS {
            return Err(Error::work_limit(
                "Product count exceeds MAX_PORTFOLIO_PRODUCTS (128).",
            ));
        }
        if prices.len() != m || prices.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "Price vector must have length n_products with finite values.",
            ));
        }
        if m == 0 || self.intercepts.len() != m || self.slopes.len() != m * m {
            return Err(Error::invalid(
                "Demand fit must have n_products intercepts and n_products^2 slopes.",
            ));
        }
        if self.intercepts.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("Demand fit intercepts must be finite."));
        }
        let (errors, ratios) = (&self.slope_standard_errors, &self.t_statistics);
        let lists = [errors, ratios, &self.p_values];
        let invalid_ratio =
            Error::invalid("Each t-statistic must be its slope divided by its standard error.");
        if lists.iter().any(|list| list.len() != self.slopes.len()) {
            return Err(Error::invalid(
                "Demand fit statistics must have one entry per slope.",
            ));
        }
        if !self.p_values.iter().flatten().copied().all(probability) {
            return Err(Error::invalid("Demand p-values must be in [0, 1]."));
        }
        for (i, &b) in self.slopes.iter().enumerate() {
            let agrees = match (errors[i], ratios[i], self.p_values[i]) {
                (Some(se), Some(t), Some(_)) => ratio_agrees(b, se, t),
                (None, None, None) => b == 0.0 || b.is_normal(),
                _ => false,
            };
            if !agrees {
                return Err(invalid_ratio);
            }
        }
        let mut out = Vec::with_capacity(m);
        for i in 0..m {
            let mut q_acc = ExactSum::new();
            q_acc.add(self.intercepts[i]);
            for (j, &p) in prices.iter().enumerate() {
                let term = self.slopes[i * m + j] * p;
                if !term.is_finite() {
                    return Err(Error::out_of_range(
                        "Predicted quantity overflowed binary64.",
                    ));
                }
                q_acc.add(term);
            }
            let q = q_acc.sum("Portfolio pricing sum overflowed binary64.")?;
            if !q.is_finite() {
                return Err(Error::out_of_range(
                    "Predicted quantity overflowed binary64.",
                ));
            }
            out.push(normalize_zero(q));
        }
        Ok(out)
    }
}

/// Multi-product Bertrand-Nash equilibrium under linear demand `q(p) = a + B p`
/// (Conlon and Gortmaker 2020, eqs. 5–6).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BertrandEquilibrium {
    /// Equilibrium prices `p*` (length `m`).
    pub prices: Vec<f64>,
    /// Equilibrium quantities `q* = a + B p*` (length `m`). A value below zero by no more than
    /// `1e-10` of the largest term in its sum is set to `0.0`.
    pub quantities: Vec<f64>,
    /// Per-product markups `p*_i - c_i` (length `m`).
    pub markups: Vec<f64>,
    /// Per-product Lerner indices `(p*_i - c_i) / p*_i` (length `m`; `None` when `p*_i == 0.0`
    /// or the ratio overflows).
    pub lerner_indices: Vec<Option<f64>>,
    /// Per-product revenues `p*_i * q*_i` (length `m`).
    pub revenues: Vec<f64>,
    /// Sum of revenues across all `m` products.
    pub total_revenue: f64,
    /// Per-product profits `q*_i * (p*_i - c_i)` (length `m`).
    pub profits: Vec<f64>,
    /// Sum of profits across all `m` products.
    pub total_profit: f64,
}

/// Implied markups and marginal costs recovered from observed prices, quantities,
/// demand derivatives, and ownership structure via `eta = Delta^{-1} q`, `c = p - eta`
/// (Conlon and Gortmaker 2020, eqs. 5–6).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BertrandImpliedCosts {
    /// Implied Bertrand markups `eta = Delta^{-1} q` (length `m`).
    pub markups: Vec<f64>,
    /// Implied marginal costs `c = p - eta` (length `m`).
    pub marginal_costs: Vec<f64>,
    /// Implied Lerner indices `eta_i / p_i` (length `m`; `None` when `p_i == 0.0` or
    /// the ratio overflows).
    pub implied_lerner_indices: Vec<Option<f64>>,
    /// Implied per-product profits `q_i * eta_i` (length `m`).
    pub implied_profits: Vec<f64>,
    /// Sum of implied profits across all `m` products.
    pub total_implied_profit: f64,
    /// Implied linear demand intercepts `a = q - B p` (length `m`) such that `q(p) = a + B p`.
    pub implied_intercepts: Vec<f64>,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Error-free transformation `a - b = s + e` (Shewchuk 1997, Theorem 7, p. 8, with `-b`).
#[inline]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let s = a - b;
    let b_virt = a - s;
    let a_virt = s + b_virt;
    let b_err = b_virt - b;
    let a_err = a - a_virt;
    (s, a_err + b_err)
}

/// Exact power of two matching the magnitude of `x > 0`, so dividing by it introduces no rounding.
#[inline]
fn exact_pow2_scale(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 1.0;
    }
    let exp = x.log2().floor() as i32;
    2.0_f64.powi(exp.clamp(-1000, 1000))
}

/// Multiplies `val * (num / den)` while avoiding avoidable intermediate overflow/underflow.
#[inline]
fn rescale_ratio(val: f64, num: f64, den: f64) -> f64 {
    if val == 0.0 || num == 0.0 {
        return 0.0;
    }
    let r = num / den;
    if r.is_finite() && r != 0.0 {
        val * r
    } else {
        let p = val * num;
        if p.is_finite() && p != 0.0 {
            p / den
        } else {
            (val / den) * num
        }
    }
}

type CenteredColumn = (f64, Vec<(f64, f64)>, f64, f64);

/// Computes a centered column representation `(hi, lo)` normalized by a power-of-two scale
/// `pow2_scale` so `(hi[t] + lo[t]) * pow2_scale == col[t] - mean`, exactly unless a part
/// underflows. The subtraction does not overflow near `f64::MAX`; a scale that does is refused.
///
/// The last value is what the rounding of the mean left: the mean of `hi + lo`. The sums over the
/// columns take it out again.
fn center_column_exact(col: &[f64]) -> Result<CenteredColumn, Error> {
    let mean = exact_mean(col, "Portfolio pricing sum overflowed binary64.")?;
    let max_abs = col.iter().fold(mean.abs(), |acc, &v| acc.max(v.abs()));
    let pre_scale = if max_abs > 1e150 {
        2.0_f64.powi(512)
    } else if max_abs > 0.0 && max_abs < 1e-150 {
        2.0_f64.powi(-512)
    } else {
        1.0
    };
    let inv_pre = 1.0 / pre_scale;
    let mean_s = mean * inv_pre;

    let mut pairs = Vec::new();
    pairs
        .try_reserve_exact(col.len())
        .map_err(|_| Error::work_limit("Column buffer allocation exceeded available memory."))?;
    let mut max_dev = 0.0_f64;
    for &v in col {
        let (hi, lo) = two_diff(v * inv_pre, mean_s);
        max_dev = max_dev.max(hi.abs()).max(lo.abs());
        pairs.push((hi, lo));
    }
    if max_dev == 0.0 {
        return Ok((mean, pairs, 0.0, 0.0));
    }
    let inner_pow2 = exact_pow2_scale(max_dev);
    let inv_inner = 1.0 / inner_pow2;
    for (hi, lo) in &mut pairs {
        *hi *= inv_inner;
        *lo *= inv_inner;
    }
    let total_scale = pre_scale * inner_pow2;
    if !total_scale.is_finite() || total_scale == 0.0 {
        return Err(Error::out_of_range(
            "Column scale exceeded binary64 normal range.",
        ));
    }
    let rest = mean_rest(col, mean, "Portfolio pricing sum overflowed binary64.")?
        / pre_scale
        / inner_pow2;
    Ok((mean, pairs, total_scale, rest))
}

/// Solves a dense `m x m` general linear system `A x = b` with scale normalization,
/// scaled partial pivoting, and scale-invariant residual checking.
fn solve_general_linear(m: usize, a_in: &[f64], b_in: &[f64]) -> Result<Vec<f64>, Error> {
    let a_scale = a_in.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !a_scale.is_finite() || a_scale == 0.0 {
        return Err(Error::not_identified(
            "Bertrand first-order system is singular.",
        ));
    }
    let b_scale = b_in.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if !b_scale.is_finite() {
        return Err(Error::out_of_range(
            "Bertrand right-hand side overflowed binary64.",
        ));
    }

    let a_norm: Vec<f64> = a_in.iter().map(|&v| v / a_scale).collect();
    let b_norm: Vec<f64> = if b_scale > 0.0 {
        b_in.iter().map(|&v| v / b_scale).collect()
    } else {
        vec![0.0_f64; m]
    };

    let mut a = a_norm.clone();
    let mut b = b_norm.clone();

    let mut row_scale = vec![0.0_f64; m];
    for i in 0..m {
        let mut s = 0.0_f64;
        for j in 0..m {
            s = s.max(a[i * m + j].abs());
        }
        if !s.is_finite() || s == 0.0 {
            return Err(Error::not_identified(
                "Bertrand first-order system is singular.",
            ));
        }
        row_scale[i] = s;
    }

    for col in 0..m {
        let mut piv_row = col;
        let mut best_ratio = 0.0_f64;
        for r in col..m {
            let ratio = a[r * m + col].abs() / row_scale[r];
            if ratio > best_ratio {
                best_ratio = ratio;
                piv_row = r;
            }
        }
        if best_ratio <= 1e-12 {
            return Err(Error::not_identified(
                "Bertrand first-order system is singular or nearly singular.",
            ));
        }
        if piv_row != col {
            for j in col..m {
                a.swap(col * m + j, piv_row * m + j);
            }
            b.swap(col, piv_row);
            row_scale.swap(col, piv_row);
        }

        let piv = a[col * m + col];
        for r in (col + 1)..m {
            let factor = a[r * m + col] / piv;
            if factor != 0.0 {
                a[r * m + col] = 0.0;
                for j in (col + 1)..m {
                    a[r * m + j] -= factor * a[col * m + j];
                }
                b[r] -= factor * b[col];
            }
        }
    }

    if b_scale == 0.0 {
        return Ok(vec![0.0_f64; m]);
    }

    let mut x_norm = vec![0.0_f64; m];
    for i in (0..m).rev() {
        let mut rhs = ExactSum::new();
        rhs.add(b[i]);
        for j in (i + 1)..m {
            rhs.add(-(a[i * m + j] * x_norm[j]));
        }
        let xi = rhs.sum("Portfolio pricing sum overflowed binary64.")? / a[i * m + i];
        if !xi.is_finite() {
            return Err(Error::out_of_range(
                "Bertrand equilibrium solution overflowed binary64.",
            ));
        }
        x_norm[i] = normalize_zero(xi);
    }

    // Scale-invariant residual backward-error check on normalized matrix.
    let mut norm_x = 0.0_f64;
    let mut norm_b = 0.0_f64;
    let mut norm_r = 0.0_f64;
    let mut norm_a = 0.0_f64;
    for i in 0..m {
        let mut ax = ExactSum::new();
        let mut row_l1 = 0.0_f64;
        for j in 0..m {
            let aij = a_norm[i * m + j];
            ax.add(aij * x_norm[j]);
            row_l1 += aij.abs();
        }
        ax.add(-b_norm[i]);
        norm_a = norm_a.max(row_l1);
        norm_x = norm_x.max(x_norm[i].abs());
        norm_b = norm_b.max(b_norm[i].abs());
        norm_r = norm_r.max(ax.sum("Portfolio pricing sum overflowed binary64.")?.abs());
    }
    let denom = norm_a * norm_x + norm_b;
    if !norm_r.is_finite() || !denom.is_finite() || norm_r > 1e-8 * denom {
        return Err(Error::precision(
            "Bertrand linear system is too ill-conditioned for a reliable solution.",
        ));
    }

    let mut x = Vec::with_capacity(m);
    for &xh in &x_norm {
        let xi = rescale_ratio(xh, b_scale, a_scale);
        if !xi.is_finite() {
            return Err(Error::out_of_range(
                "Bertrand equilibrium solution overflowed binary64.",
            ));
        }
        x.push(normalize_zero(xi));
    }
    Ok(x)
}

/// Named inputs for [`linear_cross_demand_fit`].
///
/// Naming `prices` and `quantities` helps to prevent swapping price columns with quantity columns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrossDemandInput<'a> {
    /// Observed product prices (`m` product slices, each of length `n >= m + 2`).
    pub prices: &'a [&'a [f64]],
    /// Observed product unit quantities (`m` product slices, each of length `n`).
    pub quantities: &'a [&'a [f64]],
}

/// Estimates a multi-product linear cross-price demand system `Q_i = a_i + sum_j B_{ij} P_j`
/// by ordinary least squares.
///
/// `prices` and `quantities` each contain `m` aligned column slices of length `n`, where
/// `1 <= m <= MAX_PORTFOLIO_PRODUCTS`, `n >= m + 2`, and `n * m * m <= MAX_PORTFOLIO_GRAM_OPS`.
/// The centered and scaled `m x m` price Gram matrix is factored once by the crate's
/// checked Cholesky solver (enforcing a scaled condition number limit of `1e10`).
///
/// The price must have moved for reasons of its own (see [what the fits can
/// show](crate::pricing#what-the-fits-can-show)).
///
/// # Units
///
/// - `prices`: currency per unit (consistent currency across all products).
/// - `quantities`: units sold per observation period.
/// - Returned `intercepts` and `residual_stds`: quantity units; `slopes` and
///   `slope_standard_errors`: quantity units per currency unit; `t_statistics`, `p_values`, and
///   `r_squared`: dimensionless.
///
/// # A perfect fit
///
/// When every observation of a product lies on one plane, there is no spread to compare its slopes with. The
/// slopes are returned, and one that is zero is 0. Its `residual_stds` is 0, and the standard errors, t-statistics
/// and p-values of that product are `None`. The
/// [linear fit checks](crate::pricing#conventions) use the original prices and quantities. Typed decimals are compared
/// as on paper, and calculated ones fit a plane when [rounding explains](crate::experiment#when-an-error-is-zero) what
/// is left.
///
/// # Prices and quantities that hardly vary
///
/// A column whose largest and smallest number differ by a billionth of its largest absolute value or less has no spread:
/// a cent on 10 million. The slopes are returned, but the standard errors, t-statistics and p-values are `None`: for
/// one product when its quantities vary so little, and for all of them when a price does. A price that does not vary,
/// or only by rounding, is refused.
///
/// # Limits
///
/// - At most [`MAX_PORTFOLIO_PRODUCTS`] (`128`) products.
/// - Gram accumulation work `n * m^2` capped at [`MAX_PORTFOLIO_GRAM_OPS`] (`20,000,000`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): zero products, mismatched
///   product or period counts, fewer than `m + 2` observations, or non-finite entries.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `m > MAX_PORTFOLIO_PRODUCTS` or
///   `n * m * m > MAX_PORTFOLIO_GRAM_OPS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): collinear or constant
///   price columns.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): centered
///   price Gram matrix fails the scaled condition bound or a nearly perfect fit cannot
///   resolve a nonzero residual or coefficient. Collinear columns can also end here,
///   when rounding hides that they are collinear.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate sums or unscaled
///   coefficients overflow `binary64`, or a slope or standard error that is not zero falls below its smallest
///   normal number.
///
/// # Examples
///
/// ```
/// use marketing::pricing::{CrossDemandInput, linear_cross_demand_fit};
///
/// let p1 = [10.0, 12.0, 8.0, 14.0, 9.0, 11.0];
/// let p2 = [6.0, 9.0, 11.0, 7.0, 8.0, 10.0];
/// let q1 = [76.5, 73.0, 87.0, 64.5, 81.5, 77.0];
/// let q2 = [61.0, 56.5, 48.0, 62.0, 55.5, 53.0];
/// let fit = linear_cross_demand_fit(&CrossDemandInput {
///     prices: &[&p1, &p2],
///     quantities: &[&q1, &q2],
/// })?;
/// assert_eq!(fit.n_products, 2);
/// assert!(fit.slopes[0] < 0.0); // own-price slope of product 0
/// assert!(fit.slopes[1] > 0.0); // cross-price substitute slope
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional slice arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::pricing::linear_cross_demand_fit;
///
/// let p = [10.0, 12.0, 8.0, 14.0];
/// let q = [76.5, 73.0, 87.0, 64.5];
/// let _ = linear_cross_demand_fit(&[&q], &[&p]);
/// ```
pub fn linear_cross_demand_fit(
    input: &CrossDemandInput<'_>,
) -> Result<LinearCrossDemandFit, Error> {
    let CrossDemandInput { prices, quantities } = *input;
    let m = prices.len();
    if m == 0 {
        return Err(Error::invalid(
            "Linear cross-demand fit requires at least one product.",
        ));
    }
    if m > MAX_PORTFOLIO_PRODUCTS {
        return Err(Error::work_limit(
            "Product count exceeds MAX_PORTFOLIO_PRODUCTS (128).",
        ));
    }
    if quantities.len() != m {
        return Err(Error::invalid(
            "Prices and quantities must contain the same number of products.",
        ));
    }
    let n = prices[0].len();
    if n < m + 2 {
        return Err(Error::invalid(
            "Linear cross-demand fit requires at least m + 2 observations.",
        ));
    }
    let gram_ops = n
        .checked_mul(m)
        .and_then(|v| v.checked_mul(m))
        .ok_or_else(|| Error::work_limit("Portfolio Gram work exceeds MAX_PORTFOLIO_GRAM_OPS."))?;
    if gram_ops > MAX_PORTFOLIO_GRAM_OPS {
        return Err(Error::work_limit(
            "Portfolio Gram work n * m^2 exceeds MAX_PORTFOLIO_GRAM_OPS (20,000,000).",
        ));
    }
    for col in prices.iter().chain(quantities.iter()) {
        if col.len() != n {
            return Err(Error::invalid(
                "All price and quantity series must have equal lengths.",
            ));
        }
        if col.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "All price and quantity observations must be finite.",
            ));
        }
    }

    if prices
        .iter()
        .any(|v| crate::close_fit::constant(v.iter().copied()))
    {
        return Err(Error::not_identified(
            "A price column is constant within rounding.",
        ));
    }
    // Asked of the numbers as they came. After the centering a line through such prices leaves rounding.
    let flat_price = prices.iter().any(|v| is_flat(v));
    let df = n - m - 1;
    let df_f = df as f64;

    let mut p_means = Vec::with_capacity(m);
    let mut p_centered = Vec::with_capacity(m);
    let mut p_scales = Vec::with_capacity(m);
    let mut p_rests = Vec::with_capacity(m);
    let mut p_has_lo = Vec::with_capacity(m);
    for col in prices {
        let (mean, pairs, scale, rest) = center_column_exact(col)?;
        if scale == 0.0 {
            return Err(Error::not_identified(
                "Price columns are constant or collinear.",
            ));
        }
        p_has_lo.push(pairs.iter().any(|&(_, lo)| lo != 0.0));
        p_means.push(mean);
        p_centered.push(pairs);
        p_scales.push(scale);
        p_rests.push(rest);
    }

    let mut gram = vec![0.0_f64; m * m];
    let mut acc = ExactSum::new();
    for i in 0..m {
        let col_i = &p_centered[i];
        let hi_only_i = !p_has_lo[i];
        for j in 0..=i {
            let col_j = &p_centered[j];
            acc.clear();
            if hi_only_i && !p_has_lo[j] {
                for (&(pi_hi, _), &(pj_hi, _)) in col_i.iter().zip(col_j) {
                    acc.add(pi_hi * pj_hi);
                }
            } else {
                for (&(pi_hi, pi_lo), &(pj_hi, pj_lo)) in col_i.iter().zip(col_j) {
                    acc.add(pi_hi * pj_hi);
                    if pi_lo != 0.0 {
                        acc.add(pi_lo * pj_hi);
                    }
                    if pj_lo != 0.0 {
                        acc.add(pi_hi * pj_lo);
                    }
                    if pi_lo != 0.0 && pj_lo != 0.0 {
                        acc.add(pi_lo * pj_lo);
                    }
                }
            }
            acc.add(-(n as f64 * p_rests[i] * p_rests[j]));
            let val = acc.sum("Portfolio pricing sum overflowed binary64.")?;
            if !val.is_finite() {
                return Err(Error::out_of_range(
                    "Price Gram matrix overflowed binary64.",
                ));
            }
            gram[i * m + j] = val;
            gram[j * m + i] = val;
        }
    }

    let solver = cholesky::wide_solver(m, &gram).map_err(|e| {
        if e == cholesky::NOT_POSITIVE_DEFINITE || e == cholesky::NOT_POSITIVE_DIAGONAL {
            Error::not_identified("Price columns are constant or collinear.")
        } else {
            e
        }
    })?;
    let gram_inv = solver.inverse();
    // Use fixed anchors when restoring the intercept and estimating its resolution.
    let minimum = |col: &&[f64]| col.iter().copied().fold(f64::INFINITY, f64::min);
    let price_minima = std::cell::OnceCell::new();
    let step = |value: f64, base: f64, scale: f64| {
        let (hi, lo) = two_diff(value, base);
        Dd {
            hi: hi / scale,
            lo: lo / scale,
        }
    };

    // Pre-transpose centered price hi-parts row-major (`n x m`) once for sequential cache-friendly
    // residual evaluation across all `m` quantity regressions.
    let any_p_lo = p_has_lo.iter().any(|&has| has);
    let p_rows_hi = if !any_p_lo {
        let mut rows = Vec::new();
        rows.try_reserve_exact(n * m)
            .map_err(|_| Error::work_limit("Cross-demand transpose buffer exceeded memory."))?;
        rows.resize(n * m, 0.0_f64);
        for (j, col) in p_centered.iter().enumerate() {
            for (t, &(p_hi, _)) in col.iter().enumerate() {
                rows[t * m + j] = p_hi;
            }
        }
        rows
    } else {
        Vec::new()
    };

    let mut intercepts = Vec::with_capacity(m);
    let mut slopes = Vec::with_capacity(m * m);
    let mut slope_standard_errors = Vec::with_capacity(m * m);
    let mut t_statistics = Vec::with_capacity(m * m);
    let mut p_values = Vec::with_capacity(m * m);
    let mut r_squared = Vec::with_capacity(m);
    let mut residual_stds = Vec::with_capacity(m);
    let mut rhs_unit = vec![0.0_f64; m];
    let mut resid_acc = ExactSum::new();
    let mut rss_unit = ExactSum::new();
    let mut tss_unit = ExactSum::new();
    let mut intercept_acc = ExactSum::new();

    for q_col in quantities {
        let flat = flat_price || is_flat(q_col);
        let q_col = &&crate::close_fit::leveled(q_col)[..];
        let (q_mean, q_centered, q_scale, q_rest) = center_column_exact(q_col)?;

        if q_scale == 0.0 {
            intercepts.push(normalize_zero(q_mean));
            r_squared.push(1.0);
            residual_stds.push(0.0);
            for _ in 0..m {
                slopes.push(0.0);
                slope_standard_errors.push(None);
                t_statistics.push(None);
                p_values.push(None);
            }
            continue;
        }

        let q_has_lo = q_centered.iter().any(|&(_, lo)| lo != 0.0);
        for (j, p_c) in p_centered.iter().enumerate() {
            acc.clear();
            if !p_has_lo[j] && !q_has_lo {
                for (&(p_hi, _), &(q_hi, _)) in p_c.iter().zip(&q_centered) {
                    acc.add(p_hi * q_hi);
                }
            } else {
                for (&(p_hi, p_lo), &(q_hi, q_lo)) in p_c.iter().zip(&q_centered) {
                    acc.add(p_hi * q_hi);
                    if q_lo != 0.0 {
                        acc.add(p_hi * q_lo);
                    }
                    if p_lo != 0.0 {
                        acc.add(p_lo * q_hi);
                    }
                    if p_lo != 0.0 && q_lo != 0.0 {
                        acc.add(p_lo * q_lo);
                    }
                }
            }
            acc.add(-(n as f64 * p_rests[j] * q_rest));
            let val = acc.sum("Portfolio pricing sum overflowed binary64.")?;
            if !val.is_finite() {
                return Err(Error::out_of_range(
                    "Cross-demand right-hand side overflowed binary64.",
                ));
            }
            rhs_unit[j] = val;
        }

        let mut b_unit = solver.solve(&rhs_unit)?;
        let mut close: Option<(CloseFit, f64)> = None;
        let (b, intercept, rss_u, tss_u) = loop {
            let mut b = Vec::with_capacity(m);
            for (&bu, &ps) in b_unit.iter().zip(&p_scales) {
                let bj = rescale_ratio(bu, q_scale, ps);
                if !bj.is_finite() {
                    return Err(Error::out_of_range(
                        "Cross-demand slope overflowed binary64.",
                    ));
                }
                b.push(bj);
            }

            intercept_acc.clear();
            intercept_acc.add(q_mean);
            for (&bj, &pm) in b.iter().zip(&p_means) {
                let term = bj * pm;
                if !term.is_finite() {
                    return Err(Error::out_of_range(
                        "Cross-demand intercept overflowed binary64.",
                    ));
                }
                intercept_acc.add(-term);
            }
            let mut resid_rest = q_rest;
            for ((&bj, &bu), (&p_rest, &ps)) in
                b.iter().zip(&b_unit).zip(p_rests.iter().zip(&p_scales))
            {
                resid_rest -= bu * p_rest;
                intercept_acc.add(-(bj * (p_rest * ps)));
            }
            intercept_acc.add(q_rest * q_scale);
            let intercept = intercept_acc.sum("Portfolio pricing sum overflowed binary64.")?;
            if !intercept.is_finite() {
                return Err(Error::out_of_range(
                    "Cross-demand intercept overflowed binary64.",
                ));
            }

            rss_unit.clear();
            tss_unit.clear();
            // The deviations are at most 2 in these units.
            let close_by =
                NEARLY_PERFECT * (2.0 + 2.0 * b_unit.iter().map(|b| b.abs()).sum::<f64>());
            let mut nearly_perfect = true;
            if !any_p_lo {
                for (p_row, &(q_hi, q_lo)) in p_rows_hi.chunks_exact(m).zip(&q_centered) {
                    resid_acc.clear();
                    resid_acc.add(q_hi);
                    if q_lo != 0.0 {
                        resid_acc.add(q_lo);
                    }
                    for (&bu, &p_hi) in b_unit.iter().zip(p_row) {
                        resid_acc.add(-(bu * p_hi));
                    }
                    let resid = resid_acc.sum("Portfolio pricing sum overflowed binary64.")?;
                    nearly_perfect &= (resid - resid_rest).abs() <= close_by;
                    rss_unit.add(resid * resid);
                    let qv = q_hi + q_lo;
                    tss_unit.add(qv * qv);
                }
            } else {
                for (t, &(q_hi, q_lo)) in q_centered.iter().enumerate() {
                    resid_acc.clear();
                    resid_acc.add(q_hi);
                    if q_lo != 0.0 {
                        resid_acc.add(q_lo);
                    }
                    for (&bu, p_c) in b_unit.iter().zip(&p_centered) {
                        let (p_hi, p_lo) = p_c[t];
                        resid_acc.add(-(bu * p_hi));
                        if p_lo != 0.0 {
                            resid_acc.add(-(bu * p_lo));
                        }
                    }
                    let resid = resid_acc.sum("Portfolio pricing sum overflowed binary64.")?;
                    nearly_perfect &= (resid - resid_rest).abs() <= close_by;
                    rss_unit.add(resid * resid);
                    let qv = q_hi + q_lo;
                    tss_unit.add(qv * qv);
                }
            }
            rss_unit.add(-(n as f64 * resid_rest * resid_rest));
            tss_unit.add(-(n as f64 * q_rest * q_rest));
            let rss_u = rss_unit.sum("Portfolio pricing sum overflowed binary64.")?;
            let tss_u = tss_unit.sum("Portfolio pricing sum overflowed binary64.")?;
            if !rss_u.is_finite() || !tss_u.is_finite() {
                return Err(Error::out_of_range(
                    "Cross-demand residual sums overflowed binary64.",
                ));
            }
            let value = |t: usize, j: usize| if j < m { prices[j][t] } else { q_col[t] };
            if close.is_none() && (nearly_perfect || plane_through(n, m, value, false)?[m + 1]) {
                let anchors =
                    price_minima.get_or_init(|| prices.iter().map(minimum).collect::<Vec<_>>());
                let base = minimum(q_col);
                let columns = Columns {
                    removed: 0.,
                    n_obs: n,
                    n_predictors: m,
                    step: |j: usize, t: usize| match prices.get(j) {
                        Some(col) => step(col[t], anchors[j], p_scales[j]),
                        None => step(q_col[t], base, q_scale),
                    },
                    centered: |j: usize, t: usize| p_centered[j][t].0,
                    gram: &gram,
                    solver: &solver,
                };
                let fit = close_fit(&columns, &b_unit, Some((&value, Numbers::OnPaper)))?;
                b_unit.clone_from(&fit.slopes);
                let intercept = fit.intercept(|j| {
                    if j < m {
                        Dd::from_f64(anchors[j] / p_scales[j])
                    } else {
                        Dd::from_f64(base / q_scale)
                    }
                })?;
                let scaled = intercept * q_scale;
                if !scaled.is_finite() || (intercept != 0. && scaled == 0.) {
                    return Err(Error::out_of_range(
                        "Cross-demand intercept is outside binary64 range.",
                    ));
                }
                close = Some((fit, scaled));
                continue;
            }
            if let Some((fit, value)) = &close {
                break (b, *value, fit.rss, tss_u);
            }
            break (b, intercept, rss_u, tss_u);
        };

        // What the rounding of the numbers alone can leave of a plane is no spread.
        let rounding = {
            let predictors: Vec<_> = b.iter().copied().zip(prices.iter().copied()).collect();
            rounding_leaves(q_col, &predictors, q_scale)
        };
        let rss_u = if rss_u <= rounding { 0.0 } else { rss_u };
        let s_res_unit = (rss_u / df_f).max(0.0).sqrt();
        let s_res = s_res_unit * q_scale;
        if !s_res.is_finite() {
            return Err(Error::out_of_range(
                "Cross-demand residual standard deviation overflowed binary64.",
            ));
        }
        let r2 = if tss_u > 0.0 {
            (1.0 - rss_u / tss_u).clamp(0.0, 1.0)
        } else if rss_u == 0.0 {
            1.0
        } else {
            0.0
        };

        intercepts.push(normalize_zero(intercept));
        r_squared.push(normalize_zero(r2));
        residual_stds.push(normalize_zero(s_res));

        for j in 0..m {
            let se_unit = s_res_unit * gram_inv[j * m + j].max(0.0).sqrt();
            let slope_unit = b_unit[j];
            let se = rescale_ratio(se_unit, q_scale, p_scales[j]);
            if !se.is_finite() {
                return Err(Error::out_of_range(
                    "Cross-demand slope standard error overflowed binary64.",
                ));
            }
            // On a perfect plane there is no spread to compare a slope with, so that zero must be zero.
            let is_zero = close.as_ref().is_some_and(|(fit, _)| fit.is_zero[j]);
            // Below the smallest normal number a value loses its digits, and in the end all of it.
            let is_lost = |unit: f64, value: f64| unit != 0.0 && value.abs() < f64::MIN_POSITIVE;
            if !is_zero && (is_lost(slope_unit, b[j]) || is_lost(se_unit, se)) {
                return Err(Error::out_of_range(
                    "A cross-demand slope or its standard error is too small for binary64. Use a larger unit for the prices or a smaller one for the quantities.",
                ));
            }
            let (t_stat, p_val) = if is_zero {
                (0.0, 1.0)
            } else if se_unit > 0.0 && (slope_unit / se_unit).is_finite() {
                let t_val = slope_unit / se_unit;
                let pv = super::student_t_two_sided_p_value(t_val, df)?;
                (t_val, pv)
            } else if slope_unit == 0.0 || b[j] == 0.0 {
                (0.0, 1.0)
            } else {
                // JSON has no infinity, so that a fit saved with one could not be read again.
                (slope_unit.signum() * f64::MAX, 0.0)
            };
            slopes.push(normalize_zero(b[j]));
            let known = |v: f64| (!flat && s_res_unit > 0.0).then(|| normalize_zero(v));
            slope_standard_errors.push(known(se));
            t_statistics.push(known(t_stat));
            p_values.push(known(p_val));
        }
    }

    Ok(LinearCrossDemandFit {
        n_products: m,
        n_observations: n,
        intercepts,
        slopes,
        slope_standard_errors,
        t_statistics,
        p_values,
        r_squared,
        residual_stds,
    })
}

/// Named inputs for [`bertrand_linear_equilibrium`].
///
/// Naming `intercepts`, `slopes`, `marginal_costs`, and `ownership` prevents swapping
/// equal-length vectors (`intercepts` vs `marginal_costs`) or `m x m` matrices (`slopes` vs
/// `ownership`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BertrandEquilibriumInput<'a> {
    /// Linear demand intercepts `a_i` (quantity units per period, length `m`).
    pub intercepts: &'a [f64],
    /// Row-major `m x m` demand derivative matrix `B` with entry `B_{ij} = dQ_i / dP_j`
    /// (quantity units per currency unit; diagonal `B_{ii}` must be `< 0`).
    pub slopes: &'a [f64],
    /// Constant marginal costs `c_i` (currency per unit, length `m`).
    pub marginal_costs: &'a [f64],
    /// Row-major `m x m` symmetric ownership matrix `H` with `H_{ii} = 1` and `H_{ij} in [0, 1]`.
    pub ownership: &'a [f64],
}

/// Solves for multi-product Bertrand-Nash equilibrium prices under linear demand
/// `q(p) = intercepts + B * p` and ownership matrix `H` (Conlon and Gortmaker 2020,
/// eqs. 5–6).
///
/// The row-major `m x m` slope matrix `slopes` has entry `B_{ij} = dq_i / dp_j`, and
/// `ownership` (`H`, row-major `m x m`) has `H_{ii} = 1` and `H_{ij} = H_{ji} in [0, 1]`
/// (typically `1` when products `i` and `j` belong to the same firm and `0` otherwise).
/// Defining `Delta = -(H o B^T)` (`Delta_{jk} = -H_{jk} B_{kj}`), the matrix first-order
/// condition `q(p) = Delta (p - c)` is the linear system `(Delta - B) p = a + Delta c`.
///
/// Second-order concavity is checked via positive definiteness of `-(H o (B + B^T))`. When `H`
/// holds only zeros and ones that split the products into firms, this is the negative Hessian of
/// the firms' profits. For other `H` it is a condition that this function sets. Equilibrium
/// quantities must be non-negative.
///
/// An ownership entry is [compared as stored](crate#numbers-as-stored) with 1.
///
/// # Units
///
/// - `intercepts`: quantity units per period.
/// - `slopes`: quantity units per currency unit (`dQ_i / dP_j`).
/// - `marginal_costs`: currency per unit (consistent currency across all products).
/// - `ownership`: dimensionless entries in `[0, 1]` (`1` on diagonal).
/// - Returned `prices` and `markups`: currency per unit; `quantities`: quantity units;
///   `revenues`, `total_revenue`, `profits`, and `total_profit`: currency per period;
///   `lerner_indices`: dimensionless fractions.
///
/// # Limits
///
/// At most [`MAX_PORTFOLIO_PRODUCTS`] (`128`) products.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): zero products, dimension
///   mismatches, non-finite inputs, asymmetric ownership matrix or `H_{ii} != 1` (each beyond
///   `1e-12`), or entries of `H` outside `[0, 1]`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `m > MAX_PORTFOLIO_PRODUCTS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): non-negative own-price
///   slope `B_{ii} >= 0`, failure of strict second-order concavity `-(H o (B + B^T))` SPD,
///   singular or nearly singular `(Delta - B)`, or an implied equilibrium quantity `q*_i` below
///   zero by more than `1e-10` of the largest term in its sum.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision):
///   ill-conditioned `-(H o (B + B^T))` or linear system.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): arithmetic overflow.
///
/// # Source
///
/// C. Conlon and J. Gortmaker (2020), "Best Practices for Differentiated Products Demand
/// Estimation with PyBLP," *RAND Journal of Economics* 51(4), 1108–1161,
/// DOI `10.1111/1756-2171.12352` (author manuscript
/// `https://chrisconlon.github.io/site/pyblp.pdf`, pp. 7–8, eqs. 5–6).
///
/// # Examples
///
/// ```
/// use marketing::pricing::{BertrandEquilibriumInput, bertrand_linear_equilibrium};
///
/// // Two-product symmetric monopoly: q_1 = 20 - 2 p_1 + p_2, q_2 = 20 + p_1 - 2 p_2, c = 4.
/// let eq = bertrand_linear_equilibrium(&BertrandEquilibriumInput {
///     intercepts: &[20.0, 20.0],
///     slopes: &[-2.0, 1.0, 1.0, -2.0],
///     marginal_costs: &[4.0, 4.0],
///     ownership: &[1.0, 1.0, 1.0, 1.0],
/// })?;
/// assert!((eq.prices[0] - 12.0).abs() < 1e-12);
/// assert!((eq.total_profit - 128.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional slice arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::pricing::bertrand_linear_equilibrium;
///
/// let _ = bertrand_linear_equilibrium(
///     &[4.0, 4.0],
///     &[-2.0, 1.0, 1.0, -2.0],
///     &[20.0, 20.0],
///     &[1.0, 1.0, 1.0, 1.0],
/// );
/// ```
pub fn bertrand_linear_equilibrium(
    input: &BertrandEquilibriumInput<'_>,
) -> Result<BertrandEquilibrium, Error> {
    let BertrandEquilibriumInput {
        intercepts,
        slopes,
        marginal_costs,
        ownership,
    } = *input;
    let m = intercepts.len();
    if m == 0 {
        return Err(Error::invalid(
            "Bertrand equilibrium requires at least one product.",
        ));
    }
    if m > MAX_PORTFOLIO_PRODUCTS {
        return Err(Error::work_limit(
            "Product count exceeds MAX_PORTFOLIO_PRODUCTS (128).",
        ));
    }
    if slopes.len() != m * m || marginal_costs.len() != m || ownership.len() != m * m {
        return Err(Error::invalid(
            "Slopes and ownership must be m x m and marginal_costs must have length m.",
        ));
    }
    if intercepts.iter().any(|v| !v.is_finite())
        || slopes.iter().any(|v| !v.is_finite())
        || marginal_costs.iter().any(|v| !v.is_finite())
        || ownership.iter().any(|v| !v.is_finite())
    {
        return Err(Error::invalid(
            "All Bertrand equilibrium inputs must be finite.",
        ));
    }
    for i in 0..m {
        if !differ_by_at_most(ownership[i * m + i], 1.0, 1e-12) {
            return Err(Error::invalid(
                "Ownership matrix diagonal entries must equal 1.",
            ));
        }
        if slopes[i * m + i] >= 0.0 {
            return Err(Error::not_identified(
                "Own-price demand slopes B_{ii} must be strictly negative for a Bertrand optimum (check that slopes and ownership were not swapped and own-price slopes are negative).",
            ));
        }
        for j in 0..m {
            let hij = ownership[i * m + j];
            if !(0.0..=1.0).contains(&hij) {
                return Err(Error::invalid(
                    "Ownership matrix entries must lie in [0, 1].",
                ));
            }
            if !differ_by_at_most(hij, ownership[j * m + i], 1e-12) {
                return Err(Error::invalid("Ownership matrix must be symmetric."));
            }
        }
    }

    // Second-order concavity check: -(H o (B + B^T)) must be positive definite (scale-normalized).
    let slope_scale = slopes.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let mut neg_hess = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in 0..m {
            let bs_ij = slopes[i * m + j] / slope_scale;
            let bs_ji = slopes[j * m + i] / slope_scale;
            neg_hess[i * m + j] = -ownership[i * m + j] * (bs_ij + bs_ji);
        }
    }
    cholesky::wide_solver(m, &neg_hess).map_err(|e| {
        if e == cholesky::NOT_POSITIVE_DEFINITE || e == cholesky::NOT_POSITIVE_DIAGONAL {
            Error::not_identified(
                "Profit objective fails strict second-order concavity under the supplied demand slopes and ownership.",
            )
        } else {
            e
        }
    })?;

    // Delta_{jk} = -H_{jk} * B_{kj}; system (Delta - B) p = a + Delta c.
    let mut sys = vec![0.0_f64; m * m];
    let mut rhs = vec![0.0_f64; m];
    for j in 0..m {
        let mut r_acc = ExactSum::new();
        r_acc.add(intercepts[j]);
        for k in 0..m {
            let delta_jk = -ownership[j * m + k] * slopes[k * m + j];
            sys[j * m + k] = delta_jk - slopes[j * m + k];
            let term = delta_jk * marginal_costs[k];
            if !sys[j * m + k].is_finite() || !term.is_finite() {
                return Err(Error::out_of_range(
                    "Bertrand linear system overflowed binary64.",
                ));
            }
            r_acc.add(term);
        }
        let r = r_acc.sum("Portfolio pricing sum overflowed binary64.")?;
        if !r.is_finite() {
            return Err(Error::out_of_range(
                "Bertrand right-hand side overflowed binary64.",
            ));
        }
        rhs[j] = r;
    }

    let prices = solve_general_linear(m, &sys, &rhs)?;
    let mut quantities = Vec::with_capacity(m);
    let mut markups = Vec::with_capacity(m);
    let mut lerner_indices = Vec::with_capacity(m);
    let mut revenues = Vec::with_capacity(m);
    let mut profits = Vec::with_capacity(m);
    let mut total_revenue_acc = ExactSum::new();
    let mut total_profit_acc = ExactSum::new();

    for i in 0..m {
        let mut q_acc = ExactSum::new();
        q_acc.add(intercepts[i]);
        let mut q_scale = intercepts[i].abs();
        for j in 0..m {
            let term = slopes[i * m + j] * prices[j];
            if !term.is_finite() {
                return Err(Error::out_of_range(
                    "Equilibrium quantity overflowed binary64.",
                ));
            }
            q_scale = q_scale.max(term.abs());
            q_acc.add(term);
        }
        let q = q_acc.sum("Portfolio pricing sum overflowed binary64.")?;
        if !q.is_finite() {
            return Err(Error::out_of_range(
                "Equilibrium quantity overflowed binary64.",
            ));
        }
        if q < -1e-10 * q_scale {
            return Err(Error::not_identified(
                "Unconstrained linear Bertrand equilibrium implies negative demand for at least one product.",
            ));
        }
        let q_clean = normalize_zero(q.max(0.0));
        let mk = normalize_zero(prices[i] - marginal_costs[i]);
        let rev = normalize_zero(q_clean * prices[i]);
        let prof = normalize_zero(q_clean * mk);
        if !mk.is_finite() || !rev.is_finite() || !prof.is_finite() {
            return Err(Error::out_of_range(
                "Equilibrium markup, revenue, or profit overflowed binary64.",
            ));
        }
        let lerner = if prices[i] != 0.0 {
            let l = mk / prices[i];
            l.is_finite().then_some(normalize_zero(l))
        } else {
            None
        };
        total_revenue_acc.add(rev);
        total_profit_acc.add(prof);
        quantities.push(q_clean);
        markups.push(mk);
        lerner_indices.push(lerner);
        revenues.push(rev);
        profits.push(prof);
    }
    let total_revenue = total_revenue_acc.sum("Portfolio pricing sum overflowed binary64.")?;
    let total_profit = total_profit_acc.sum("Portfolio pricing sum overflowed binary64.")?;
    if !total_revenue.is_finite() || !total_profit.is_finite() {
        return Err(Error::out_of_range(
            "Total revenue or profit overflowed binary64.",
        ));
    }

    Ok(BertrandEquilibrium {
        prices,
        quantities,
        markups,
        lerner_indices,
        revenues,
        total_revenue: normalize_zero(total_revenue),
        profits,
        total_profit: normalize_zero(total_profit),
    })
}

/// Named inputs for [`bertrand_implied_marginal_costs`].
///
/// Naming `prices`, `quantities`, `slopes`, and `ownership` prevents swapping observed
/// `prices` with `quantities` or `slopes` with `ownership`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BertrandImpliedCostsInput<'a> {
    /// Observed product prices `p_i` (currency per unit, length `m`).
    pub prices: &'a [f64],
    /// Observed non-negative product quantities `q_i` (units per period, length `m`).
    pub quantities: &'a [f64],
    /// Row-major `m x m` demand derivative matrix `B` with entry `B_{ij} = dQ_i / dP_j`.
    pub slopes: &'a [f64],
    /// Row-major `m x m` symmetric ownership matrix `H` with `H_{ii} = 1` and `H_{ij} in [0, 1]`.
    pub ownership: &'a [f64],
}

/// Recovers implied Bertrand markups `eta = Delta^{-1} q` and marginal costs `c = p - eta`
/// from observed prices, quantities, demand derivatives `B_{ij} = dq_i / dp_j`, and
/// ownership matrix `H` (Conlon and Gortmaker 2020, eqs. 5–6).
///
/// An ownership entry is [compared as stored](crate#numbers-as-stored) with 1.
///
/// # Units
///
/// - `prices`: currency per unit; `quantities`: non-negative physical units per period.
/// - `slopes`: quantity units per currency unit (`dQ_i / dP_j`); `ownership`: dimensionless
///   entries in `[0, 1]` with `1` on the diagonal.
/// - Returned `markups` and `marginal_costs`: currency per unit; `implied_lerner_indices`:
///   dimensionless fractions; `implied_profits` and `total_implied_profit`: currency per period;
///   `implied_intercepts`: quantity units per period.
///
/// # Limits
///
/// At most [`MAX_PORTFOLIO_PRODUCTS`] (`128`) products.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): zero products, dimension
///   mismatches, non-finite inputs, negative quantities, or invalid ownership entries.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `m > MAX_PORTFOLIO_PRODUCTS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): singular or nearly
///   singular `Delta = -(H o B^T)`.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision):
///   ill-conditioned `Delta`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): arithmetic overflow.
///
/// # Source
///
/// C. Conlon and J. Gortmaker (2020), *RAND Journal of Economics* 51(4), 1108–1161
/// (`https://chrisconlon.github.io/site/pyblp.pdf`, pp. 7–8, eqs. 5–6).
///
/// # Examples
///
/// ```
/// use marketing::pricing::{BertrandImpliedCostsInput, bertrand_implied_marginal_costs};
///
/// // Inverse of the symmetric two-product monopoly example (p = 12, q = 8 => c = 4).
/// let rec = bertrand_implied_marginal_costs(&BertrandImpliedCostsInput {
///     prices: &[12.0, 12.0],
///     quantities: &[8.0, 8.0],
///     slopes: &[-2.0, 1.0, 1.0, -2.0],
///     ownership: &[1.0, 1.0, 1.0, 1.0],
/// })?;
/// assert!((rec.marginal_costs[0] - 4.0).abs() < 1e-12);
/// assert!((rec.markups[0] - 8.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional slice arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::pricing::bertrand_implied_marginal_costs;
///
/// let _ = bertrand_implied_marginal_costs(
///     &[8.0, 8.0],
///     &[12.0, 12.0],
///     &[-2.0, 1.0, 1.0, -2.0],
///     &[1.0, 1.0, 1.0, 1.0],
/// );
/// ```
pub fn bertrand_implied_marginal_costs(
    input: &BertrandImpliedCostsInput<'_>,
) -> Result<BertrandImpliedCosts, Error> {
    let BertrandImpliedCostsInput {
        prices,
        quantities,
        slopes,
        ownership,
    } = *input;
    let m = prices.len();
    if m == 0 {
        return Err(Error::invalid(
            "Implied marginal cost recovery requires at least one product.",
        ));
    }
    if m > MAX_PORTFOLIO_PRODUCTS {
        return Err(Error::work_limit(
            "Product count exceeds MAX_PORTFOLIO_PRODUCTS (128).",
        ));
    }
    if quantities.len() != m || slopes.len() != m * m || ownership.len() != m * m {
        return Err(Error::invalid(
            "Quantities must have length m and slopes/ownership must be m x m.",
        ));
    }
    if prices.iter().any(|v| !v.is_finite())
        || quantities.iter().any(|v| !v.is_finite() || *v < 0.0)
        || slopes.iter().any(|v| !v.is_finite())
        || ownership.iter().any(|v| !v.is_finite())
    {
        return Err(Error::invalid(
            "All inputs must be finite and quantities must be non-negative.",
        ));
    }
    for i in 0..m {
        if !differ_by_at_most(ownership[i * m + i], 1.0, 1e-12) {
            return Err(Error::invalid(
                "Ownership matrix diagonal entries must equal 1.",
            ));
        }
        for j in 0..m {
            let hij = ownership[i * m + j];
            if !(0.0..=1.0).contains(&hij) || !differ_by_at_most(hij, ownership[j * m + i], 1e-12) {
                return Err(Error::invalid(
                    "Ownership matrix must be symmetric with entries in [0, 1].",
                ));
            }
        }
    }

    let mut delta = vec![0.0_f64; m * m];
    for j in 0..m {
        for k in 0..m {
            delta[j * m + k] = -ownership[j * m + k] * slopes[k * m + j];
        }
    }

    let markups = solve_general_linear(m, &delta, quantities)?;
    let mut marginal_costs = Vec::with_capacity(m);
    let mut implied_lerner_indices = Vec::with_capacity(m);
    let mut implied_profits = Vec::with_capacity(m);
    let mut implied_intercepts = Vec::with_capacity(m);
    let mut total_implied_profit_acc = ExactSum::new();
    for i in 0..m {
        let c = prices[i] - markups[i];
        let prof = normalize_zero(quantities[i] * markups[i]);
        if !c.is_finite() || !prof.is_finite() {
            return Err(Error::out_of_range(
                "Implied marginal cost or profit overflowed binary64.",
            ));
        }
        let lerner = if prices[i] != 0.0 {
            let l = markups[i] / prices[i];
            l.is_finite().then_some(normalize_zero(l))
        } else {
            None
        };
        let mut int_acc = ExactSum::new();
        int_acc.add(quantities[i]);
        for j in 0..m {
            let bp = slopes[i * m + j] * prices[j];
            if !bp.is_finite() {
                return Err(Error::out_of_range(
                    "Implied demand intercept overflowed binary64.",
                ));
            }
            int_acc.add(-bp);
        }
        let intercept = int_acc.sum("Implied demand intercept overflowed binary64.")?;
        if !intercept.is_finite() {
            return Err(Error::out_of_range(
                "Implied demand intercept overflowed binary64.",
            ));
        }
        marginal_costs.push(normalize_zero(c));
        implied_lerner_indices.push(lerner);
        implied_profits.push(prof);
        implied_intercepts.push(normalize_zero(intercept));
        total_implied_profit_acc.add(prof);
    }
    let total_implied_profit =
        total_implied_profit_acc.sum("Total implied profit overflowed binary64.")?;
    if !total_implied_profit.is_finite() {
        return Err(Error::out_of_range(
            "Total implied profit overflowed binary64.",
        ));
    }

    Ok(BertrandImpliedCosts {
        markups,
        marginal_costs,
        implied_lerner_indices,
        implied_profits,
        total_implied_profit: normalize_zero(total_implied_profit),
        implied_intercepts,
    })
}
