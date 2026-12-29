//! Pricing analytics: price elasticity, profit-maximizing pricing, cross-price elasticity
//! matrices, the Van Westendorp Price Sensitivity Meter, and Gabor-Granger price-demand
//! optimization.
//!
//! This module provides pure mathematical and statistical kernels operating on dimensionless
//! numeric prices, unit costs, quantities, and survey responses:
//!
//! - [`lerner_optimal_price`]: Monopoly profit-maximizing price `p* = c / (1 + 1 / epsilon)`
//!   under constant price elasticity `epsilon < -1` and positive unit cost `c > 0`, satisfying
//!   the Lerner (1934, not opened) markup identity `(p* - c) / p* = -1 / epsilon`.
//! - [`constant_elasticity_fit`]: Ordinary least squares estimation of the constant-elasticity
//!   (log-log) demand curve `ln Q = alpha + epsilon * ln P` with standard errors, t-statistics,
//!   two-sided Student's t p-values, `R^2`, quantity prediction, and Lerner optimal pricing.
//! - [`linear_demand_fit`]: Ordinary least squares estimation of linear demand `Q = a + b * P`
//!   with standard errors, t-statistics, two-sided Student's t p-values, `R^2`, point
//!   elasticity `e(p) = b * p / (a + b * p)`, revenue-maximizing price `p_rev = -a / (2 b)`,
//!   and profit-maximizing price `p_profit = (-a / b + c) / 2`.
//! - [`cross_price_elasticity`]: Multi-product log-log OLS estimation of
//!   `ln Q_i = alpha_i + sum_j E_{ij} ln P_j`, returning the `m x m` own- and cross-price
//!   elasticity matrix `E_{ij} = d ln Q_i / d ln P_j` together with standard errors, t-statistics,
//!   two-sided p-values, and per-product `R^2`.
//! - [`van_westendorp`]: Empirical cumulative curves and piecewise-linear price intersections for
//!   the Van Westendorp Price Sensitivity Meter (Point of Marginal Cheapness `PMC`, Point of
//!   Marginal Expensiveness `PME`, Optimal Price Point `OPP`, and Indifference Price Point `IDP`).
//! - [`gabor_granger`] and [`gabor_granger_from_counts`]: Empirical demand curve `D(p)`,
//!   expected revenue `R(p) = p * D(p)`, expected gross profit `(p - c) * D(p)`, midpoint arc
//!   price elasticities between consecutive price rungs, revenue- and profit-maximizing price
//!   points, non-monotonicity diagnostics, and non-increasing isotonic demand projection, all
//!   computed as this crate defines them from a price ladder in the manner of Gabor and Granger
//!   (1966).
//! - [`linear_cross_demand_fit`], [`bertrand_linear_equilibrium`], and
//!   [`bertrand_implied_marginal_costs`]: Multi-product linear cross-price demand OLS
//!   (`Q_i = a_i + sum_j B_{ij} P_j`), multi-product Bertrand-Nash equilibrium prices under an
//!   ownership matrix `H`, and implied marginal costs from observed prices and quantities
//!   (Conlon and Gortmaker, 2020).
//! - [`fit_bid_response`], [`optimal_bid_price`], and [`evaluate_bid_grid`]: B2B customized
//!   logistic bid-response estimation (wrapping [`crate::logistic`] with its
//!   separation screening), the profit-maximizing bid price under that curve via Lambert W
//!   inversion, and bid-grid evaluation (Agrawal and Ferguson, 2007).
//!
//! # Sources and conventions
//!
//! - A. P. Lerner (1934, not opened), "The Concept of Monopoly and the Measurement of Monopoly Power,"
//!   *The Review of Economic Studies* 1(3), 157-175. <https://doi.org/10.2307/2967480>.
//! - A. Gabor and C. W. J. Granger (1966), "Price as an Indicator of Quality: Report on an
//!   Enquiry," *Economica* 33(129), 43-70. <https://doi.org/10.2307/2552272>. One method
//!   asks each person for a lowest and a highest price. The other names six prices to each person,
//!   who answers that they would buy, or that the price is too high or too low (pp. 45-46 and
//!   69). The lists held 24 or 36 prices, split into sets of six, so each price has its own group of
//!   respondents (pp. 69-70), and the shares are taken within that group (p. 49). This crate uses
//!   the second method. The share who would buy at each price is the buy-response curve, which says
//!   nothing about quantities (pp. 46-47). It can rise with the price where prices are low, and its
//!   peak need not be the most profitable price (p. 48). The revenue, profit, arc elasticity and
//!   isotonic steps of [`gabor_granger`] are choices of this crate and are not in the paper.
//! - P. H. van Westendorp (1976, not opened), "NSS-Price Sensitivity Meter (PSM): A New Approach to Study
//!   Consumer Perception of Price," *Proceedings of the ESOMAR 29th Congress*, Venice, 139-167.
//! - D. Kloss and M. Kunter (2016), "The Van Westendorp Price-Sensitivity Meter as a direct measure
//!   of willingness-to-pay," *European Journal of Management* 16(2), 45-54.
//!   <https://doi.org/10.18374/EJM-16-2.4> (read as the nine-page manuscript, whose own page
//!   numbers are used here: the four questions, the six curves, PMC and PME on p. 2; OPP, the
//!   indifference point and the acceptable range on p. 3).
//! - M. Huettermann, F. Haefliger and V. Stallone (2021), "Video Production and Distribution
//!   Platform in Swiss Sports Teams: An Analysis of Acceptance and Willingness to Pay,"
//!   *Frontiers in Sports and Active Living* 3, 722043.
//!   <https://doi.org/10.3389/fspor.2021.722043> (open access; the same four intersections, p. 3).
//! - C. Conlon and J. Gortmaker (2020), "Best Practices for Differentiated Products Demand
//!   Estimation with PyBLP," *The RAND Journal of Economics* 51(4), 1108-1161.
//!   <https://doi.org/10.1111/1756-2171.12352> (author manuscript
//!   `https://chrisconlon.github.io/site/pyblp.pdf`, pp. 7-8, eqs. 5-6).
//! - V. Agrawal and M. Ferguson (2007), "Bid-Response Models for Customised Pricing,"
//!   *Journal of Revenue and Pricing Management* 6, 212-228.
//!   <https://doi.org/10.1057/palgrave.rpm.5160085> (Georgia Tech manuscript, pp. 9-15).
//! - Two-sided Student's t p-values evaluate the regularized incomplete beta function via
//!   the continued fraction of NIST DLMF 8.17(v) and the modified Lentz method. The crate cites
//!   I. J. Thompson and A. R. Barnett (1986, not opened), *Journal of Computational Physics* 64(2),
//!   490-509.
//!
//! # Conventions
//! - OLS estimators center predictors and outcomes around shifted-anchor means to avoid
//!   cancellation on large price offsets. In [`cross_price_elasticity`], the centered `m x m`
//!   log-price Gram matrix is factored once by the crate's checked Cholesky solver, enforcing a
//!   maximum scaled condition number of `1e10` and a maximum product count of [`MAX_PRODUCTS`]
//!   (`128`).
//! - The rules for [predictor precision](crate::panel#predictor-precision)
//!   determine whether an entire predictor is constant.
//! - Near the condition limit of `1e10`, rounding can cost about two parts
//!   per million in a fitted slope, even with well measured inputs.
//! - Near a perfect fit, use about 32 digits on differences between observations.
//!   For linear demand, check the plane and zero coefficients on the original
//!   numbers modulo two primes. A false zero requires a nonzero numerator divisible
//!   by both primes, whose product exceeds `2^123`. For log demand, form the
//!   relative change before taking the logarithm when prices are close.
//! - In centered units, the resolution is `1e-26` times the sum of the norms of the
//!   fitted terms and the residual. A slope uses that resolution times the square
//!   root of its inverse Gram diagonal. The intercept includes the resulting
//!   uncertainty at the column minima. On perfect log fits, coefficients within
//!   this resolution count as zero. A linear fit that cannot resolve a verified
//!   nonzero returns `InsufficientPrecision`.
//! - In [`van_westendorp`], the empirical cumulative curves on the sorted unique price grid are
//!   `too_cheap(p) = P(too_cheap >= p)`, `cheap(p) = P(cheap >= p)`,
//!   `not_cheap(p) = P(cheap <= p)`, `expensive(p) = P(expensive <= p)`,
//!   `not_expensive(p) = P(expensive >= p)`, and `too_expensive(p) = P(too_expensive <= p)`.
//!   Kloss and Kunter (2016, manuscript pp. 2-3) give the pairs of curves: `PMC` (`too_cheap`
//!   intersects `not_cheap`), `PME` (`not_expensive` intersects `too_expensive`), `OPP`
//!   (`too_cheap` intersects `too_expensive`), and `IDP` (`cheap` intersects `expensive`).
//!   They do not say how to compute a crossing from a sample, so the rest is this crate's
//!   convention. An answer equal to `p` counts in both the rising and the falling curve. Each
//!   intersection uses piecewise-linear interpolation on the two relevant price columns, and a
//!   flat crossing gives its midpoint. If this puts OPP or IDP outside the range, all four use
//!   the midpoint of the corresponding empirical step-curve crossing interval.
//! - In [`gabor_granger`], the maximum is taken over the computed values `p * D(p)` and
//!   `(p - c) * D(p)`, and the lowest price rung wins when computed values are equal. Rungs
//!   with mathematically equal revenue or profit can compute to different values, so a rung
//!   can win or lose by one rounding. Non-monotone empirical demand curves
//!   (such as price-as-quality effects) are accepted and flagged via `is_monotone_non_increasing`,
//!   `non_monotone_steps`, and the unit-weighted non-increasing Pool Adjacent Violators
//!   projection `isotonic_demand`.
//!
//! # What the fits can show
//!
//! The demand fits take the periods as independent, and their errors can be too small when one period
//! is like the one before: see [Rows that belong together](crate#rows-that-belong-together).
//! [`linear_cross_demand_fit`] gives a p-value for each pair of products: see [Many tests at
//! once](crate#many-tests-at-once).
//!
//! The price must have moved for reasons of its own. When promotions or a season moved with it, the fits credit the
//! price with their effect, and the best price can point the wrong way. Compare periods that differ only in price.
//!
//! A best price asks for a slope of the right sign, and with [`LinearDemandFit`] also for demand at the unit cost. It
//! does not ask whether the slope is known. [`LinearDemandFit::profit_maximizing_price`] and
//! [`BidResponseFit::optimal_bid`] gave one in half of the simulated samples in which the price had no effect. Look
//! at the standard error of the slope first.
//!
//! ```
//! use marketing::pricing::{
//!     VanWestendorpResponse, constant_elasticity_fit, gabor_granger, lerner_optimal_price,
//!     linear_demand_fit, van_westendorp,
//! };
//!
//! // Constant-elasticity fit and Lerner optimal price
//! let prices = [10.0, 12.0, 15.0, 18.0, 22.0, 26.0];
//! let quantities = [480.0, 325.0, 210.0, 145.0, 95.0, 68.0];
//! let ce = constant_elasticity_fit(&prices, &quantities)?;
//! let p_opt = ce.optimal_price(6.0)?;
//! assert!(p_opt > 6.0);
//! assert!((lerner_optimal_price(10.0, -2.5)? - (10.0 / 0.6)).abs() < 1e-12);
//!
//! // Linear demand fit
//! let lin = linear_demand_fit(&[10.0, 20.0, 30.0, 40.0], &[90.0, 70.0, 50.0, 30.0])?;
//! assert!((lin.revenue_maximizing_price()? - 27.5).abs() < 1e-12);
//!
//! // Van Westendorp Price Sensitivity Meter
//! let vw = van_westendorp(&[
//!     VanWestendorpResponse::new(10.0, 18.0, 30.0, 42.0),
//!     VanWestendorpResponse::new(14.0, 22.0, 34.0, 48.0),
//!     VanWestendorpResponse::new(18.0, 26.0, 40.0, 54.0),
//! ])?;
//! assert!(vw.pmc <= vw.idp && vw.idp <= vw.pme);
//! assert!(vw.pmc <= vw.opp && vw.opp <= vw.pme);
//!
//! // Gabor-Granger price-demand ladder
//! let gg = gabor_granger(&[10.0, 20.0, 30.0], &[0.9, 0.6, 0.25], Some(8.0))?;
//! assert_eq!(gg.revenue_maximizing_price, 20.0);
//! assert_eq!(gg.profit_maximizing_price, Some(20.0));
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
    Columns, NEARLY_PERFECT, Numbers, Own, cancels_on_paper, close_fit, has_no_sign,
    has_no_sign_after_search,
};
use crate::experiment::typed::whole_steps;
use crate::products::{self, Products, RowSum};
use std::f64::consts::PI;

mod bid_response;
mod portfolio;

pub use bid_response::{
    BidDeal, BidGridInput, BidGridPoint, BidQuote, BidResponseFit, BidResponseFitInput,
    MAX_BID_GRID_POINTS, MAX_BID_QUOTES, OptimalBid, OptimalBidInput, evaluate_bid_grid,
    fit_bid_response, optimal_bid_price,
};
pub use portfolio::{
    BertrandEquilibrium, BertrandEquilibriumInput, BertrandImpliedCosts, BertrandImpliedCostsInput,
    CrossDemandInput, LinearCrossDemandFit, MAX_PORTFOLIO_GRAM_OPS, MAX_PORTFOLIO_PRODUCTS,
    bertrand_implied_marginal_costs, bertrand_linear_equilibrium, linear_cross_demand_fit,
};

/// Maximum number of products admitted by [`cross_price_elasticity`].
///
/// The centered log-price Gram matrix has order `m`, matching the crate's checked
/// wide Cholesky solver limit of `128`.
pub const MAX_PRODUCTS: usize = cholesky::MAX_WIDE_ORDER;

// ---------------------------------------------------------------------------
// 1. Price Elasticity & Profit-Maximizing Pricing
// ---------------------------------------------------------------------------

/// Profit-maximizing price under constant price elasticity (Lerner, 1934, not opened).
///
/// For marginal unit cost `c > 0` and constant price elasticity `epsilon < -1`,
/// profit `(p - c) Q(p)` is uniquely maximized at
///
/// `p* = c / (1 + 1 / epsilon) = c * epsilon / (epsilon + 1)`
///
/// satisfying the Lerner markup identity `(p* - c) / p* = -1 / epsilon`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `unit_cost` is not finite or
///   not strictly positive, if `elasticity` is not finite, or if `elasticity >= -1.0`. Above -1
///   profit rises with the price without limit. At -1 it comes ever closer to a limit that no finite price reaches.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the optimal price overflows
///   finite binary64 arithmetic.
pub fn lerner_optimal_price(unit_cost: f64, elasticity: f64) -> Result<f64, Error> {
    if !unit_cost.is_finite() || unit_cost <= 0.0 {
        return Err(Error::invalid(
            "Unit cost must be finite and strictly positive.",
        ));
    }
    if !elasticity.is_finite() {
        return Err(Error::invalid("Price elasticity must be finite."));
    }
    let denom = elasticity + 1.0;
    if elasticity >= -1.0 || denom >= 0.0 {
        return Err(Error::invalid(
            "Price elasticity must be strictly less than -1 for a finite profit-maximizing price.",
        ));
    }
    let factor = elasticity / denom;
    let price = unit_cost * factor;
    if !price.is_finite() || price <= 0.0 {
        return Err(Error::out_of_range(
            "Optimal Lerner price overflows finite binary64 range.",
        ));
    }
    Ok(price)
}

/// Fitted constant-elasticity (log-log) demand model `ln Q = alpha + epsilon * ln P`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConstantElasticityFit {
    /// Estimated log-demand intercept `alpha`.
    pub intercept: f64,
    /// Estimated constant price elasticity `epsilon = d ln Q / d ln P`.
    pub elasticity: f64,
    /// Classical OLS standard error of `intercept`.
    pub intercept_se: f64,
    /// Classical OLS standard error of `elasticity`.
    pub elasticity_se: f64,
    /// t-statistic `intercept / intercept_se`. Next to a standard error of
    /// zero, the t-statistic of an estimate that is not zero is infinite, and that of zero is zero.
    /// An infinite one is saved as `f64::MAX`, because JSON has no infinity, and read back as infinite.
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub intercept_t_stat: f64,
    /// t-statistic `elasticity / elasticity_se`.
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub elasticity_t_stat: f64,
    /// Two-sided Student's t p-value for `H0: intercept = 0` with `df` degrees of freedom.
    pub intercept_p_value: f64,
    /// Two-sided Student's t p-value for `H0: elasticity = 0` with `df` degrees of freedom.
    pub elasticity_p_value: f64,
    /// Coefficient of determination `R^2` in log-log space.
    pub r_squared: f64,
    /// Residual standard error `sqrt(RSS / df)` in log-quantity units.
    pub residual_std_error: f64,
    /// Number of observations `n`.
    pub n_obs: usize,
    /// Residual degrees of freedom `n - 2`.
    pub df: usize,
}

impl ConstantElasticityFit {
    /// Predicts quantity `Q(price) = exp(intercept + elasticity * ln(price))`.
    ///
    /// This is the typical quantity, not the average. When the errors of the logarithms are normal,
    /// the average is higher by a factor of about `exp(residual_std_error^2 / 2)`.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `price` is not finite or
    ///   not strictly positive, or if fitted parameters are not finite.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the predicted quantity
    ///   overflows finite binary64 arithmetic or underflows to zero.
    pub fn predict_quantity(&self, price: f64) -> Result<f64, Error> {
        if !price.is_finite() || price <= 0.0 {
            return Err(Error::invalid(
                "Price must be finite and strictly positive.",
            ));
        }
        if !self.intercept.is_finite() || !self.elasticity.is_finite() {
            return Err(Error::invalid("Fitted parameters must be finite."));
        }
        let log_q = self.intercept + self.elasticity * price.ln();
        if !log_q.is_finite() {
            return Err(Error::out_of_range("Predicted log-quantity is not finite."));
        }
        let q = log_q.exp();
        if !q.is_finite() || q <= 0.0 {
            return Err(Error::out_of_range(
                "Predicted quantity lies outside positive finite binary64 range.",
            ));
        }
        Ok(q)
    }

    /// Computes the profit-maximizing price for `unit_cost` using [`lerner_optimal_price`]
    /// with the fitted `elasticity`.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`lerner_optimal_price`], including refusing when
    /// `self.elasticity >= -1.0`. A fit counts as −1 within one millionth of −1.
    /// Just below −1 in that range the price would exceed a million times the unit
    /// cost, and the last digits of sales could decide it. The fit also counts as −1
    /// within one millionth of its standard error or `1e-12` times one plus that error.
    /// The direct formula in [`lerner_optimal_price`] takes the elasticity as given.
    pub fn optimal_price(&self, unit_cost: f64) -> Result<f64, Error> {
        let gap = self.elasticity + 1.0;
        let is_unit = gap.abs() <= 1e-6
            || has_no_sign(gap, 1.0 + self.elasticity_se)
            || has_no_sign_after_search(gap, self.elasticity_se);
        lerner_optimal_price(unit_cost, if is_unit { -1.0 } else { self.elasticity })
    }
}

/// Fits a constant-elasticity (log-log) demand model `ln Q = alpha + epsilon * ln P` by OLS.
///
/// The fit scales differences by powers of two and keeps the rounding remainders
/// in centered products for the slope, intercept, R² and standard errors.
///
/// The price must have moved for reasons of its own (see [what the fits can
/// show](crate::pricing#what-the-fits-can-show)).
///
/// # A perfect fit
///
/// A residual norm no larger than the [logarithmic resolution](crate::pricing#conventions)
/// counts as zero. A perfect fit gives zero standard errors. A zero estimate
/// gives t = 0 and p = 1. Any other estimate gives signed infinite t and p = 0.
/// The numbers count as they are stored, so decimals that fit on paper leave tiny errors of rounding in place of zeros.
/// Both, and the p-values that go with them, come from the formula. They are no evidence of a relation, because a
/// few rows can lie on a line [by chance](crate#how-far-to-trust-a-small-sample), and an intercept with a p-value of
/// 1 is not proven to be zero.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `prices` and `quantities`
///   differ in length, have fewer than 3 observations (`df = n - 2 >= 1` required), or contain
///   any non-finite or non-positive (`<= 0`) value.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if all prices are identical
///   (zero variance in `ln P`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if an intermediate statistic
///   overflows finite binary64 arithmetic.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if the
///   two-sided Student's t p-value cannot be evaluated to full precision.
pub fn constant_elasticity_fit(
    prices: &[f64],
    quantities: &[f64],
) -> Result<ConstantElasticityFit, Error> {
    if prices.len() != quantities.len() {
        return Err(Error::invalid(
            "Prices and quantities must have the same length.",
        ));
    }
    if prices.len() < 3 {
        return Err(Error::invalid(
            "Constant-elasticity fit requires at least 3 observations (df >= 1).",
        ));
    }
    for (&p, &q) in prices.iter().zip(quantities.iter()) {
        if !p.is_finite() || p <= 0.0 {
            return Err(Error::invalid(
                "All prices must be finite and strictly positive.",
            ));
        }
        if !q.is_finite() || q <= 0.0 {
            return Err(Error::invalid(
                "All quantities must be finite and strictly positive for log-log regression.",
            ));
        }
    }
    if crate::close_fit::constant(prices.iter().copied()) {
        return Err(Error::not_identified(
            "Prices are constant within rounding.",
        ));
    }
    let quantities = &crate::close_fit::leveled(quantities)[..];
    let ols = simple_ols([Values::Logs(prices), Values::Logs(quantities)])?;
    Ok(ConstantElasticityFit {
        intercept: ols.intercept,
        elasticity: ols.slope,
        intercept_se: ols.intercept_se,
        elasticity_se: ols.slope_se,
        intercept_t_stat: ols.intercept_t_stat,
        elasticity_t_stat: ols.slope_t_stat,
        intercept_p_value: ols.intercept_p_value,
        elasticity_p_value: ols.slope_p_value,
        r_squared: ols.r_squared,
        residual_std_error: ols.residual_std_error,
        n_obs: ols.n_obs,
        df: ols.df,
    })
}

/// Fitted linear demand model `Q = a + b * P`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LinearDemandFit {
    /// Estimated demand intercept `a`.
    pub intercept: f64,
    /// Estimated demand slope `b = dQ / dP`.
    pub slope: f64,
    /// Classical OLS standard error of `intercept`.
    pub intercept_se: f64,
    /// Classical OLS standard error of `slope`.
    pub slope_se: f64,
    /// t-statistic `intercept / intercept_se`. Next to a standard error of
    /// zero, the t-statistic of an estimate that is not zero is infinite, and that of zero is zero.
    /// An infinite one is saved as `f64::MAX`, because JSON has no infinity, and read back as infinite.
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub intercept_t_stat: f64,
    /// t-statistic `slope / slope_se`.
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub slope_t_stat: f64,
    /// Two-sided Student's t p-value for `H0: intercept = 0` with `df` degrees of freedom.
    pub intercept_p_value: f64,
    /// Two-sided Student's t p-value for `H0: slope = 0` with `df` degrees of freedom.
    pub slope_p_value: f64,
    /// Coefficient of determination `R^2`.
    pub r_squared: f64,
    /// Residual standard error `sqrt(RSS / df)`.
    pub residual_std_error: f64,
    /// Number of observations `n`.
    pub n_obs: usize,
    /// Residual degrees of freedom `n - 2`.
    pub df: usize,
}

impl LinearDemandFit {
    /// Predicts linear demand `Q(price) = intercept + slope * price`.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `price` is not finite or
    ///   not strictly positive, or if fitted parameters are not finite.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the predicted quantity
    ///   overflows finite binary64 arithmetic.
    pub fn predict_quantity(&self, price: f64) -> Result<f64, Error> {
        if !price.is_finite() || price <= 0.0 {
            return Err(Error::invalid(
                "Price must be finite and strictly positive.",
            ));
        }
        if !self.intercept.is_finite() || !self.slope.is_finite() {
            return Err(Error::invalid("Fitted parameters must be finite."));
        }
        let q = self.slope.mul_add(price, self.intercept);
        if !q.is_finite() {
            return Err(Error::out_of_range("Predicted quantity is not finite."));
        }
        Ok(q)
    }

    /// Whether the demand left on the fitted line is large enough to use.
    fn has_demand(&self, quantity: f64) -> bool {
        quantity > 1e-9 * self.intercept.abs()
    }

    /// Computes point price elasticity `e(price) = b * price / (a + b * price)`.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `price` is not finite or
    ///   not strictly positive, or if predicted demand `a + b * price` is at most one
    ///   billionth of `|a|`. Near the price where demand ends, the last digits of
    ///   the sales can dominate this ratio.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the elasticity overflows
    ///   finite binary64 arithmetic.
    pub fn point_elasticity(&self, price: f64) -> Result<f64, Error> {
        let q = self.predict_quantity(price)?;
        if !self.has_demand(q) {
            return Err(Error::invalid(
                "Predicted demand must be above one billionth of the absolute intercept to compute point elasticity.",
            ));
        }
        let e = (self.slope * price) / q;
        if !e.is_finite() {
            return Err(Error::out_of_range("Point price elasticity is not finite."));
        }
        Ok(e)
    }

    /// Computes the revenue-maximizing price `p_rev = -a / (2 b)` for downward-sloping demand.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if fitted parameters are not
    ///   finite, if `slope >= 0.0`, or if `intercept <= 0.0` (choke price is not positive).
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the optimal price overflows
    ///   finite binary64 arithmetic.
    pub fn revenue_maximizing_price(&self) -> Result<f64, Error> {
        if !self.intercept.is_finite() || !self.slope.is_finite() {
            return Err(Error::invalid("Fitted parameters must be finite."));
        }
        if self.slope >= 0.0 {
            return Err(Error::invalid(
                "Demand slope must be strictly negative for a revenue-maximizing price.",
            ));
        }
        if self.intercept <= 0.0 {
            return Err(Error::invalid(
                "Demand intercept must be strictly positive for a positive revenue-maximizing price.",
            ));
        }
        let price = 0.5 * (-self.intercept / self.slope);
        if !price.is_finite() || price <= 0.0 {
            return Err(Error::out_of_range(
                "Revenue-maximizing price is outside positive finite binary64 range.",
            ));
        }
        Ok(price)
    }

    /// Computes the profit-maximizing price `p_profit = (-a / b + c) / 2` for marginal unit
    /// cost `c >= 0`.
    ///
    /// When `unit_cost == 0.0`, this reduces to [`Self::revenue_maximizing_price`].
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `unit_cost` is not finite
    ///   or negative, if fitted parameters are not finite, or if `slope >= 0.0`.
    ///   Demand at cost, `a + b * unit_cost`, must exceed one billionth of `|a|`.
    ///   Below that limit the last digits of sales could decide whether any
    ///   profitable price exists.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the optimal price overflows
    ///   finite binary64 arithmetic.
    pub fn profit_maximizing_price(&self, unit_cost: f64) -> Result<f64, Error> {
        if !unit_cost.is_finite() || unit_cost < 0.0 {
            return Err(Error::invalid("Unit cost must be finite and non-negative."));
        }
        if !self.intercept.is_finite() || !self.slope.is_finite() {
            return Err(Error::invalid("Fitted parameters must be finite."));
        }
        if self.slope >= 0.0 {
            return Err(Error::invalid(
                "Demand slope must be strictly negative for a profit-maximizing price.",
            ));
        }
        let choke_price = -self.intercept / self.slope;
        if !choke_price.is_finite() {
            return Err(Error::out_of_range("Demand choke price is not finite."));
        }
        if choke_price <= unit_cost
            || !self.has_demand(self.slope.mul_add(unit_cost, self.intercept))
        {
            return Err(Error::invalid(
                "Demand choke price (-intercept / slope) must exceed unit cost, with a predicted demand at that cost above one billionth of the absolute intercept.",
            ));
        }
        let price = unit_cost + 0.5 * (choke_price - unit_cost);
        if !price.is_finite() || price <= 0.0 {
            return Err(Error::out_of_range(
                "Profit-maximizing price is outside positive finite binary64 range.",
            ));
        }
        Ok(price)
    }
}

/// Fits a linear demand model `Q = a + b * P` by OLS.
///
/// The fit scales differences by powers of two and keeps the rounding remainders
/// in centered products for the slope, intercept, R² and standard errors.
///
/// Prices must be strictly positive and quantities must be non-negative (allowing zero quantity
/// at or above the choke price).
///
/// The price must have moved for reasons of its own (see [what the fits can
/// show](crate::pricing#what-the-fits-can-show)).
///
/// # A perfect fit
///
/// A perfect fit requires the stored observations to lie on a common line.
/// All standard errors are then zero. A zero estimate gives t = 0 and p = 1. Any other estimate gives signed infinite t and p = 0.
/// The numbers count as they are stored, so decimals that lie on a line on paper leave tiny errors of rounding in place
/// of zeros. Typed prices and quantities that have no slope on paper give a slope of zero.
/// Both kinds of error, and the p-values that go with them, come from the formula. They are no evidence of a relation, because a
/// few rows can lie on a line [by chance](crate#how-far-to-trust-a-small-sample), and an intercept with a p-value of
/// 1 is not proven to be zero.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `prices` and `quantities`
///   differ in length, have fewer than 3 observations (`df = n - 2 >= 1` required), contain any
///   non-finite value, any non-positive price (`<= 0`), or any negative quantity (`< 0`).
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if all prices are identical
///   (zero variance in `P`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if an intermediate statistic
///   overflows finite binary64 arithmetic.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if the
///   two-sided Student's t p-value cannot be evaluated to full precision or a
///   nearly perfect fit cannot resolve a nonzero residual or coefficient.
pub fn linear_demand_fit(prices: &[f64], quantities: &[f64]) -> Result<LinearDemandFit, Error> {
    if prices.len() != quantities.len() {
        return Err(Error::invalid(
            "Prices and quantities must have the same length.",
        ));
    }
    if prices.len() < 3 {
        return Err(Error::invalid(
            "Linear demand fit requires at least 3 observations (df >= 1).",
        ));
    }
    for (&p, &q) in prices.iter().zip(quantities.iter()) {
        if !p.is_finite() || p <= 0.0 {
            return Err(Error::invalid(
                "All prices must be finite and strictly positive.",
            ));
        }
        if !q.is_finite() || q < 0.0 {
            return Err(Error::invalid(
                "All quantities must be finite and non-negative.",
            ));
        }
    }
    if crate::close_fit::constant(prices.iter().copied()) {
        return Err(Error::not_identified(
            "Prices are constant within rounding.",
        ));
    }
    let quantities = crate::close_fit::leveled(quantities);
    let ols = simple_ols([Values::Plain(prices), Values::Plain(&quantities)])?;
    Ok(LinearDemandFit {
        intercept: ols.intercept,
        slope: ols.slope,
        intercept_se: ols.intercept_se,
        slope_se: ols.slope_se,
        intercept_t_stat: ols.intercept_t_stat,
        slope_t_stat: ols.slope_t_stat,
        intercept_p_value: ols.intercept_p_value,
        slope_p_value: ols.slope_p_value,
        r_squared: ols.r_squared,
        residual_std_error: ols.residual_std_error,
        n_obs: ols.n_obs,
        df: ols.df,
    })
}

/// Multi-product log-log own- and cross-price elasticity estimates.
///
/// Row `i`, column `j` of [`Self::elasticities`] holds `E_{ij} = d ln Q_i / d ln P_j`,
/// the percentage change in product `i`'s quantity for a one-percent change in product `j`'s
/// price. Diagonal entries `[i][i]` are own-price elasticities; off-diagonal entries `[i][j]`
/// are cross-price elasticities (positive for gross substitutes, negative for gross complements).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrossPriceElasticity {
    /// Number of products `m`.
    pub n_products: usize,
    /// Number of observations `n`.
    pub n_obs: usize,
    /// Residual degrees of freedom `n - m - 1` per equation.
    pub df: usize,
    /// Estimated log-demand intercepts `[alpha_0, ..., alpha_{m-1}]`.
    pub intercepts: Vec<f64>,
    /// Classical OLS standard errors of `intercepts`.
    pub intercept_se: Vec<f64>,
    /// `m x m` elasticity matrix where `elasticities[i][j] = d ln Q_i / d ln P_j`.
    pub elasticities: Vec<Vec<f64>>,
    /// `m x m` classical OLS standard errors aligned with `elasticities`.
    pub standard_errors: Vec<Vec<f64>>,
    /// `m x m` t-statistics aligned with `elasticities`. Next to a standard error of
    /// zero, the t-statistic of an estimate that is not zero is infinite, and that of zero is zero.
    /// An infinite one is saved as `f64::MAX`, because JSON has no infinity, and read back as infinite.
    #[cfg_attr(feature = "serde", serde(with = "crate::saved_infinity"))]
    pub t_stats: Vec<Vec<f64>>,
    /// `m x m` two-sided Student's t p-values (`df` degrees of freedom) aligned with `elasticities`.
    pub p_values: Vec<Vec<f64>>,
    /// Per-equation coefficient of determination `R^2` in log-log space (length `m`).
    pub r_squared: Vec<f64>,
}

impl CrossPriceElasticity {
    /// Returns the diagonal own-price elasticities `[E_{0,0}, ..., E_{m-1,m-1}]`.
    /// If callers edit the public fields, missing diagonal entries are skipped.
    pub fn own_elasticities(&self) -> Vec<f64> {
        self.elasticities
            .iter()
            .take(self.n_products)
            .enumerate()
            .filter_map(|(i, row)| row.get(i).copied())
            .collect()
    }

    /// Returns `E_{quantity_product, price_product} = d ln Q_i / d ln P_j` if both indices
    /// are in bounds.
    pub fn elasticity(&self, quantity_product: usize, price_product: usize) -> Option<f64> {
        self.elasticities
            .get(quantity_product)
            .and_then(|row| row.get(price_product))
            .copied()
    }
}

/// Estimates the `m x m` own- and cross-price elasticity matrix by log-log OLS.
///
/// The sums for total and residual variation keep rounding remainders over the observations.
///
/// For each product `i in 0..m`, fits
///
/// `ln Q_{t,i} = alpha_i + sum_{j=0}^{m-1} E_{ij} ln P_{t,j} + eps_{t,i}`
///
/// where `prices[t][j]` is the price of product `j` in observation `t` and `quantities[t][i]`
/// is the quantity of product `i` in observation `t`.
///
/// The centered log-price Gram matrix is factored once via the crate's checked Cholesky solver.
///
/// Each of the `m x m` elasticities has a p-value of its own: see [Many tests at once](crate#many-tests-at-once).
///
/// # A perfect fit
///
/// A residual norm no larger than the [logarithmic resolution](crate::pricing#conventions)
/// counts as zero. A perfect fit gives zero standard errors. A zero estimate
/// gives t = 0 and p = 1. Any other estimate gives signed infinite t and p = 0.
/// The numbers count as they are stored, so decimals that fit on paper leave tiny errors of rounding in place of zeros.
/// Both, and the p-values that go with them, come from the formula. They are no evidence of a relation, because a
/// few rows can lie on a line [by chance](crate#how-far-to-trust-a-small-sample), and an intercept with a p-value of
/// 1 is not proven to be zero.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `prices` and `quantities`
///   are empty, differ in row count, have zero products (`m == 0`), have ragged rows, contain any
///   non-finite or non-positive price or quantity, or have `n <= m + 1` (`df < 1`).
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if the product count `m` exceeds
///   [`MAX_PRODUCTS`] (`128`).
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if the centered log-price
///   design matrix is singular or collinear.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if the
///   centered log-price Gram matrix exceeds the solver's scaled condition limit (`1e10`), or if
///   a Student's t p-value cannot be evaluated to full precision.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if an intermediate matrix entry
///   or estimate overflows finite binary64 arithmetic.
pub fn cross_price_elasticity<P: AsRef<[f64]>, Q: AsRef<[f64]>>(
    prices: &[P],
    quantities: &[Q],
) -> Result<CrossPriceElasticity, Error> {
    let n = prices.len();
    if n == 0 || quantities.len() != n {
        return Err(Error::invalid(
            "Prices and quantities must be non-empty and have the same number of observations.",
        ));
    }
    let m = prices[0].as_ref().len();
    if m == 0 {
        return Err(Error::invalid(
            "Cross-price elasticity requires at least one product (m >= 1).",
        ));
    }
    if m > MAX_PRODUCTS {
        return Err(Error::work_limit(
            "Product count exceeds MAX_PRODUCTS (128).",
        ));
    }
    if n <= m + 1 {
        return Err(Error::invalid(
            "Cross-price elasticity requires n > m + 1 observations (df >= 1).",
        ));
    }
    let df = n - m - 1;

    let mut p_cols = vec![vec![0.0; n]; m];
    let mut q_cols = vec![vec![0.0; n]; m];
    for t in 0..n {
        let p_row = prices[t].as_ref();
        let q_row = quantities[t].as_ref();
        if p_row.len() != m || q_row.len() != m {
            return Err(Error::invalid(
                "All price and quantity rows must have the same number of products.",
            ));
        }
        for j in 0..m {
            let p = p_row[j];
            let q = q_row[j];
            if !p.is_finite() || p <= 0.0 {
                return Err(Error::invalid(
                    "All prices must be finite and strictly positive.",
                ));
            }
            if !q.is_finite() || q <= 0.0 {
                return Err(Error::invalid(
                    "All quantities must be finite and strictly positive.",
                ));
            }
            p_cols[j][t] = p;
            q_cols[j][t] = q;
        }
    }

    for q_col in &mut q_cols {
        *q_col = crate::close_fit::leveled(q_col).into_owned();
    }

    let mut lp_mean = vec![0.0; m];
    let mut z_cols = vec![vec![0.0; n]; m];
    for j in 0..m {
        if crate::close_fit::constant(p_cols[j].iter().copied()) {
            return Err(Error::not_identified(
                "A price column is constant within rounding.",
            ));
        }
        let (mean, centered) = shifted_log_center(&p_cols[j])?;
        lp_mean[j] = mean;
        z_cols[j] = centered;
    }

    let mut products = Products::new(m);
    let mut z_row = vec![0.0; m];
    for t in 0..n {
        for (z, column) in z_row.iter_mut().zip(&z_cols) {
            *z = column[t];
        }
        products.add(1.0, &z_row);
    }
    let gram_dd = products.matrix();
    let gram = products::rounded(&gram_dd);
    if gram.iter().any(|v| !v.is_finite()) {
        return Err(Error::out_of_range(
            "Log-price Gram matrix entry is not finite.",
        ));
    }

    let solver = match cholesky::precise_wide_solver(m, &gram_dd) {
        Ok(s) => s,
        Err(e)
            if e == cholesky::NOT_POSITIVE_DIAGONAL
                || e == cholesky::NOT_POSITIVE_DEFINITE
                || e == cholesky::BELOW_FLOOR =>
        {
            return Err(Error::not_identified(
                "Log-price design matrix is singular or collinear.",
            ));
        }
        Err(e) if e == cholesky::TOO_ILL_CONDITIONED => {
            return Err(Error::precision(
                "Log-price design matrix is too ill-conditioned.",
            ));
        }
        Err(e) => return Err(e),
    };
    let g_inv = solver.inverse();

    // Compute mu^T G^{-1} mu once for intercept standard errors across all products.
    let mu: Vec<Dd> = lp_mean.iter().map(|&v| Dd::from_f64(v)).collect();
    let mu_ginv_mu = solver
        .solve_double(&mu)?
        .iter()
        .zip(&mu)
        .fold(dd::ZERO, |sum, (&v, &mu)| dd::add(sum, dd::mul(v, mu)))
        .hi;
    let intercept_var_scale = 1.0 / (n as f64) + mu_ginv_mu;
    if !intercept_var_scale.is_finite() {
        return Err(Error::out_of_range(
            "Intercept variance scale factor is not finite.",
        ));
    }

    let mut intercepts = Vec::with_capacity(m);
    let mut intercept_se = Vec::with_capacity(m);
    let mut elasticities = Vec::with_capacity(m);
    let mut standard_errors = Vec::with_capacity(m);
    let mut t_stats = Vec::with_capacity(m);
    let mut p_values = Vec::with_capacity(m);
    let mut r_squared = Vec::with_capacity(m);

    let mut rhs = vec![dd::ZERO; m];
    // The logarithms of the prices with about 32 digits, for a fit that needs them.
    let mut price_steps: Option<Vec<Vec<Dd>>> = None;
    for q_col in &q_cols {
        let (y_mean, yc) = shifted_log_center(q_col)?;
        for j in 0..m {
            let pairs = z_cols[j].iter().zip(&yc);
            let sum = pairs.fold(dd::ZERO, |sum, (&z, &y)| dd::add(sum, dd::two_prod(z, y)));
            if !sum.hi.is_finite() {
                return Err(Error::out_of_range(
                    "Normal-equation right-hand side is not finite.",
                ));
            }
            rhs[j] = sum;
        }
        let mut e_row = products::rounded(&solver.solve_double(&rhs)?);
        let mut rss = RowSum::default();
        let mut tss = RowSum::default();
        for t in 0..n {
            let mut pred_c = 0.0;
            for (col, &coef) in z_cols.iter().zip(&e_row) {
                pred_c += col[t] * coef;
            }
            let resid = yc[t] - pred_c;
            rss.add(resid * resid);
            tss.add(yc[t] * yc[t]);
        }
        let mut rss = rss.total();
        let tss = tss.total();
        if !rss.is_finite() || !tss.is_finite() {
            return Err(Error::out_of_range(
                "Residual or total sum of squares is not finite.",
            ));
        }

        let parts = tss.sqrt()
            + e_row
                .iter()
                .enumerate()
                .map(|(j, e)| e.abs() * gram[j * m + j].sqrt())
                .sum::<f64>();
        let mut close = None;
        if rss.sqrt() <= NEARLY_PERFECT * parts {
            let price_steps = price_steps
                .get_or_insert_with(|| p_cols.iter().map(|p| Values::Logs(p).steps(1.0)).collect());
            let quantity_steps = Values::Logs(q_col).steps(1.0);
            let columns = Columns {
                removed: 0.,
                n_obs: n,
                n_predictors: m,
                step: |j: usize, t: usize| price_steps.get(j).unwrap_or(&quantity_steps)[t],
                centered: |j: usize, t: usize| z_cols[j][t],
                gram: &gram,
                solver: &solver,
            };
            close = Some(close_fit(&columns, &e_row, None)?);
        }
        if let Some(fit) = &close {
            e_row.clone_from(&fit.slopes);
            rss = fit.rss;
        }
        let alpha = match &close {
            Some(fit) => {
                fit.intercept(|j| Values::Logs(p_cols.get(j).unwrap_or(q_col)).anchor())?
            }
            None => e_row
                .iter()
                .zip(&lp_mean)
                .fold(y_mean, |left, (e, mean)| left - e * mean),
        };
        if !alpha.is_finite() {
            return Err(Error::out_of_range(
                "Estimated log-demand intercept is not finite.",
            ));
        }

        let s2 = rss / (df as f64);
        let a_var = s2 * intercept_var_scale;
        if !a_var.is_finite() {
            return Err(Error::out_of_range("Intercept variance is not finite."));
        }
        let a_se = if a_var > 0.0 { a_var.sqrt() } else { 0.0 };

        let mut se_row = Vec::with_capacity(m);
        let mut t_row = Vec::with_capacity(m);
        let mut p_row = Vec::with_capacity(m);
        for j in 0..m {
            let var = s2 * g_inv[j * m + j];
            if !var.is_finite() {
                return Err(Error::out_of_range("Elasticity variance is not finite."));
            }
            let se = if var > 0.0 { var.sqrt() } else { 0.0 };
            let t_val = ratio_t_stat(e_row[j], se);
            let p_val = student_t_two_sided_p_value(t_val, df)?;
            se_row.push(se);
            t_row.push(t_val);
            p_row.push(p_val);
        }

        let r2 = if tss > 0.0 {
            (1.0 - rss / tss).clamp(0.0, 1.0)
        } else {
            0.0
        };

        intercepts.push(alpha);
        intercept_se.push(a_se);
        elasticities.push(e_row);
        standard_errors.push(se_row);
        t_stats.push(t_row);
        p_values.push(p_row);
        r_squared.push(r2);
    }

    Ok(CrossPriceElasticity {
        n_products: m,
        n_obs: n,
        df,
        intercepts,
        intercept_se,
        elasticities,
        standard_errors,
        t_stats,
        p_values,
        r_squared,
    })
}

// ---------------------------------------------------------------------------
// 2. Van Westendorp Price Sensitivity Meter
// ---------------------------------------------------------------------------

/// One respondent's four price-threshold answers for the Van Westendorp Price Sensitivity Meter.
///
/// Valid responses must be finite, strictly positive, and monotonically non-decreasing:
/// `too_cheap <= cheap <= expensive <= too_expensive`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VanWestendorpResponse {
    /// Price below which the product seems so cheap that quality is doubted.
    pub too_cheap: f64,
    /// Price considered cheap or a bargain.
    pub cheap: f64,
    /// Price considered expensive (getting high, though still considered).
    pub expensive: f64,
    /// Price considered too expensive to buy.
    pub too_expensive: f64,
}

impl VanWestendorpResponse {
    /// Creates a [`VanWestendorpResponse`] from `(too_cheap, cheap, expensive, too_expensive)`.
    pub const fn new(too_cheap: f64, cheap: f64, expensive: f64, too_expensive: f64) -> Self {
        Self {
            too_cheap,
            cheap,
            expensive,
            too_expensive,
        }
    }
}

/// Empirical cumulative proportions at one price level of the Van Westendorp grid.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VanWestendorpCurvePoint {
    /// Price point on the sorted unique respondent price grid.
    pub price: f64,
    /// Upper cumulative proportion `P(too_cheap >= price)` (non-increasing in price).
    pub too_cheap: f64,
    /// Upper cumulative proportion `P(cheap >= price)` (non-increasing in price).
    pub cheap: f64,
    /// Lower cumulative proportion `P(cheap <= price)` (non-decreasing in price).
    pub not_cheap: f64,
    /// Lower cumulative proportion `P(expensive <= price)` (non-decreasing in price).
    pub expensive: f64,
    /// Upper cumulative proportion `P(expensive >= price)` (non-increasing in price).
    pub not_expensive: f64,
    /// Lower cumulative proportion `P(too_expensive <= price)` (non-decreasing in price).
    pub too_expensive: f64,
}

/// Output of the Van Westendorp Price Sensitivity Meter ([`van_westendorp`]).
///
/// See [`van_westendorp`] for the interpolation and tie conventions.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VanWestendorpResult {
    /// Point of Marginal Cheapness (`too_cheap` intersects `not_cheap`).
    pub pmc: f64,
    /// Point of Marginal Expensiveness (`not_expensive` intersects `too_expensive`).
    pub pme: f64,
    /// Optimal Price Point (`too_cheap` intersects `too_expensive`).
    pub opp: f64,
    /// Indifference Price Point (`cheap` intersects `expensive`).
    pub idp: f64,
    /// Acceptable price range `(pmc, pme)`.
    pub acceptable_price_range: (f64, f64),
    /// Number of respondents in the survey.
    pub n_respondents: usize,
    /// Empirical cumulative curves evaluated at each sorted unique price.
    pub curves: Vec<VanWestendorpCurvePoint>,
}

/// Evaluates the Van Westendorp Price Sensitivity Meter on respondent price thresholds.
///
/// Computes the empirical cumulative curves (`too_cheap`, `cheap`, `not_cheap`, `expensive`,
/// `not_expensive`, `too_expensive`) on the sorted unique price grid and locates the four
/// intersections in Kloss and Kunter (2016, manuscript pp. 2-3): `PMC`, `PME`, `OPP` and `IDP`.
///
/// How a crossing is computed is this crate's convention. Each is found on the sorted
/// unique knot grid of only the two curves being intersected. A flat zero
/// span contributes its midpoint. If independent interpolation inverts
/// the order of the crossings, the four prices use the empirical steps
/// instead. Each is the midpoint of the two central pooled thresholds.
///
/// Prices are ranked and counted [as stored](crate#numbers-as-stored), so two that are equal on paper can be
/// parted when one of them was calculated. Round them to cents first.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `responses` is empty, if any
///   price is not finite or not strictly positive, or if any respondent violates
///   `too_cheap <= cheap <= expensive <= too_expensive`.
pub fn van_westendorp(responses: &[VanWestendorpResponse]) -> Result<VanWestendorpResult, Error> {
    let n = responses.len();
    if n == 0 {
        return Err(Error::invalid(
            "Van Westendorp analysis requires at least one respondent.",
        ));
    }

    let mut tc_sorted = Vec::with_capacity(n);
    let mut ch_sorted = Vec::with_capacity(n);
    let mut ex_sorted = Vec::with_capacity(n);
    let mut te_sorted = Vec::with_capacity(n);
    let mut all_prices = Vec::with_capacity(n * 4);

    for r in responses {
        let vals = [r.too_cheap, r.cheap, r.expensive, r.too_expensive];
        if vals.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(Error::invalid(
                "All Van Westendorp prices must be finite and strictly positive.",
            ));
        }
        if !(r.too_cheap <= r.cheap && r.cheap <= r.expensive && r.expensive <= r.too_expensive) {
            return Err(Error::invalid(
                "Each respondent must satisfy too_cheap <= cheap <= expensive <= too_expensive.",
            ));
        }
        tc_sorted.push(r.too_cheap);
        ch_sorted.push(r.cheap);
        ex_sorted.push(r.expensive);
        te_sorted.push(r.too_expensive);
        all_prices.extend_from_slice(&vals);
    }

    tc_sorted.sort_by(f64::total_cmp);
    ch_sorted.sort_by(f64::total_cmp);
    ex_sorted.sort_by(f64::total_cmp);
    te_sorted.sort_by(f64::total_cmp);
    all_prices.sort_by(f64::total_cmp);
    all_prices.dedup();

    let n_f = n as f64;
    let mut curves = Vec::with_capacity(all_prices.len());
    for &p in &all_prices {
        let tc_c = n - tc_sorted.partition_point(|&v| v < p);
        let ch_c = n - ch_sorted.partition_point(|&v| v < p);
        let nc_c = ch_sorted.partition_point(|&v| v <= p);
        let ex_c = ex_sorted.partition_point(|&v| v <= p);
        let ne_c = n - ex_sorted.partition_point(|&v| v < p);
        let te_c = te_sorted.partition_point(|&v| v <= p);
        curves.push(VanWestendorpCurvePoint {
            price: p,
            too_cheap: (tc_c as f64) / n_f,
            cheap: (ch_c as f64) / n_f,
            not_cheap: (nc_c as f64) / n_f,
            expensive: (ex_c as f64) / n_f,
            not_expensive: (ne_c as f64) / n_f,
            too_expensive: (te_c as f64) / n_f,
        });
    }

    // Pairs of curves from Kloss and Kunter (2016), on each pair's own 2-curve knot grid:
    //   PMC = too_cheap ∩ not_cheap       (P(too_cheap >= p) vs P(cheap <= p))
    //   PME = not_expensive ∩ too_expensive (P(expensive >= p) vs P(too_expensive <= p))
    //   OPP = too_cheap ∩ too_expensive   (P(too_cheap >= p) vs P(too_expensive <= p))
    //   IDP = cheap ∩ expensive           (P(cheap >= p) vs P(expensive <= p))
    let pmc = vw_intersect_pair(&tc_sorted, &ch_sorted);
    let pme = vw_intersect_pair(&ex_sorted, &te_sorted);
    let opp = vw_intersect_pair(&tc_sorted, &te_sorted);
    let idp = vw_intersect_pair(&ch_sorted, &ex_sorted);

    let in_order = [&opp, &idp]
        .iter()
        .all(|middle| !pmc.is_above(middle) && !middle.is_above(&pme));
    let (pmc, pme, opp, idp) = if in_order {
        (pmc.price, pme.price, opp.price, idp.price)
    } else {
        // Between thresholds the count difference is n minus the
        // number of pooled thresholds already crossed. The two central
        // order statistics bracket zero, including coincident jumps.
        // Moving either column right can only move this interval right.
        let midpoint = |upper: &[f64], lower: &[f64]| {
            let mut prices = [upper, lower].concat();
            let (left, hi, _) = prices.select_nth_unstable_by(n, f64::total_cmp);
            let lo = left.iter().copied().fold(0.0_f64, f64::max);
            lo + 0.5 * (*hi - lo)
        };
        (
            midpoint(&tc_sorted, &ch_sorted),
            midpoint(&ex_sorted, &te_sorted),
            midpoint(&tc_sorted, &te_sorted),
            midpoint(&ch_sorted, &ex_sorted),
        )
    };
    Ok(VanWestendorpResult {
        pmc,
        pme,
        opp,
        idp,
        acceptable_price_range: (pmc, pme),
        n_respondents: n,
        curves,
    })
}

/// Where two curves cross: a price between two answers, each with a whole weight.
struct Crossing {
    price: f64,
    ends: [f64; 2],
    weights: [f64; 2],
}

impl Crossing {
    fn new(price: f64, ends: [f64; 2], weights: [f64; 2]) -> Self {
        Self {
            price,
            ends,
            weights,
        }
    }

    /// Whether this price is the higher one, from the answers and their weights before any division. Typed answers
    /// count in whole steps, exactly. Others count with their rounding.
    fn is_above(&self, other: &Self) -> bool {
        let [[a, b], [c, d]] = [self.ends, other.ends];
        let ends = [a, b, c, d];
        if let Some(steps) = whole_steps([&ends]) {
            let part = |at: usize, from: &Self, of: &Self| {
                let sum: i128 = (from.weights.iter().enumerate())
                    .map(|(i, &w)| steps.lists[0][at + i] as i128 * w as i128)
                    .sum();
                sum * (of.weights[0] + of.weights[1]) as i128
            };
            return part(0, self, other) > part(2, other, self);
        }
        let part = |ends: &[f64], from: &Self, of: &Self| {
            let sum = Own::of(ends[0]) * Own::of(from.weights[0])
                + Own::of(ends[1]) * Own::of(from.weights[1]);
            sum * Own::of(of.weights[0] + of.weights[1])
        };
        (part(&ends[2..], other, self) - part(&ends[..2], self, other)).is_below_zero()
    }
}

/// Exact piecewise-linear intersection of `P(upper_sorted >= p)` (non-increasing) and
/// `P(lower_sorted <= p)` (non-decreasing) evaluated strictly on the sorted unique knot grid
/// of ONLY those two columns.
fn vw_intersect_pair(upper_sorted: &[f64], lower_sorted: &[f64]) -> Crossing {
    let n = upper_sorted.len();
    let mut grid = Vec::with_capacity(n * 2);
    grid.extend_from_slice(upper_sorted);
    grid.extend_from_slice(lower_sorted);
    grid.sort_by(f64::total_cmp);
    grid.dedup();

    let k = grid.len();
    let mut diffs = Vec::with_capacity(k);
    let mut first_zero: Option<usize> = None;
    let mut last_zero: Option<usize> = None;

    for (i, &p) in grid.iter().enumerate() {
        let upper_c = n - upper_sorted.partition_point(|&v| v < p);
        let lower_c = lower_sorted.partition_point(|&v| v <= p);
        let diff = (upper_c as i128) - (lower_c as i128);
        if diff == 0 {
            if first_zero.is_none() {
                first_zero = Some(i);
            }
            last_zero = Some(i);
        }
        diffs.push(diff);
    }

    if let (Some(lo), Some(hi)) = (first_zero, last_zero) {
        let ends = [grid[lo], grid[hi]];
        return Crossing::new(ends[0] + 0.5 * (ends[1] - ends[0]), ends, [1.0; 2]);
    }

    for i in 0..(k - 1) {
        let d0 = diffs[i];
        let d1 = diffs[i + 1];
        if d0 > 0 && d1 < 0 {
            let ends = [grid[i], grid[i + 1]];
            let t = (d0 as f64) / ((d0 - d1) as f64);
            let price = (ends[0] + (ends[1] - ends[0]) * t).clamp(ends[0], ends[1]);
            return Crossing::new(price, ends, [-d1 as f64, d0 as f64]);
        }
    }

    // Unreachable for valid monotonic inputs because diffs[0] >= 0 and diffs[k - 1] <= 0.
    Crossing::new(grid[k - 1], [grid[k - 1]; 2], [1.0; 2])
}

// ---------------------------------------------------------------------------
// 3. Gabor-Granger Price-Demand & Revenue Optimization
// ---------------------------------------------------------------------------

/// Per-rung demand, expected revenue, and optional expected gross profit for [`gabor_granger`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaborGrangerPoint {
    /// Price rung `p`.
    pub price: f64,
    /// Empirical purchase probability `D(p)` in `[0, 1]`.
    pub demand: f64,
    /// Expected revenue per respondent `R(p) = p * D(p)`.
    pub expected_revenue: f64,
    /// Expected gross profit per respondent `(p - c) * D(p)`, when `unit_cost` is supplied.
    pub expected_profit: Option<f64>,
}

/// Midpoint arc price elasticity between two consecutive price rungs in [`gabor_granger`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaborGrangerArc {
    /// Lower price rung `p_i`.
    pub price_low: f64,
    /// Upper price rung `p_{i+1}`.
    pub price_high: f64,
    /// Midpoint arc price elasticity
    /// `((D_{i+1} - D_i) / (D_{i+1} + D_i)) / ((p_{i+1} - p_i) / (p_{i+1} + p_i))`,
    /// or `None` when demand is zero at both rungs.
    pub elasticity: Option<f64>,
}

/// Output of the price-demand analysis of a Gabor-Granger price ladder ([`gabor_granger`]).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaborGrangerResult {
    /// Per-rung demand, expected revenue, and optional expected gross profit.
    pub points: Vec<GaborGrangerPoint>,
    /// Midpoint arc price elasticities between consecutive price rungs (length `prices.len() - 1`).
    pub arc_elasticities: Vec<GaborGrangerArc>,
    /// Index of the rung with the largest computed revenue `p * D(p)` (lowest price when
    /// computed values are equal).
    pub revenue_maximizing_index: usize,
    /// Price maximizing expected revenue `R(p) = p * D(p)`.
    pub revenue_maximizing_price: f64,
    /// Maximum expected revenue `R(p*)`.
    pub max_expected_revenue: f64,
    /// Index of the rung with the largest computed profit `(p - c) * D(p)` when `unit_cost` is
    /// provided (lowest price when computed values are equal).
    pub profit_maximizing_index: Option<usize>,
    /// Price maximizing expected gross profit `(p - c) * D(p)` when `unit_cost` is provided.
    pub profit_maximizing_price: Option<f64>,
    /// Maximum expected gross profit when `unit_cost` is provided.
    pub max_expected_profit: Option<f64>,
    /// `true` when empirical demand is monotonically non-increasing (`D(p_i) <= D(p_{i-1})`).
    pub is_monotone_non_increasing: bool,
    /// Indices `i >= 1` where `D(p_i) > D(p_{i-1})` (empty when monotone non-increasing).
    pub non_monotone_steps: Vec<usize>,
    /// Unit-weighted non-increasing isotonic projection (PAVA) of `demand`.
    /// Equals `demand` identically when `is_monotone_non_increasing` is `true`.
    pub isotonic_demand: Vec<f64>,
}

/// Evaluates empirical demand on a Gabor-Granger price ladder, with expected revenue, optional
/// expected gross profit, midpoint arc price elasticities, and demand monotonicity diagnostics.
///
/// The demand is the buy-response of Gabor and Granger (1966): the share who would buy at each
/// price (pp. 46-47). Revenue, profit, elasticity and the isotonic projection are choices of this
/// crate and are not in the paper.
///
/// Revenues and profits are compared [as stored](crate#numbers-as-stored). When two prices earn the same on
/// paper, the last digit can decide which one is returned.
///
/// With few answers for each price, chance can pick the best price and make it look better than it is:
/// see [A method that picks always picks something](crate#a-method-that-picks-always-picks-something).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `prices` and
///   `purchase_probabilities` differ in length, have fewer than 2 rungs, contain any non-finite
///   or non-positive price, are not strictly increasing (unsorted prices, or duplicates,
///   also when [only rounding](crate::panel#predictor-precision) makes them differ), contain
///   any probability outside `[0.0, 1.0]`, or if `unit_cost` is `Some(c)` with `c` non-finite or
///   negative.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if an expected revenue, expected
///   profit, or arc elasticity overflows finite binary64 arithmetic.
pub fn gabor_granger(
    prices: &[f64],
    purchase_probabilities: &[f64],
    unit_cost: Option<f64>,
) -> Result<GaborGrangerResult, Error> {
    let m = prices.len();
    if m != purchase_probabilities.len() {
        return Err(Error::invalid(
            "Prices and purchase probabilities must have the same length.",
        ));
    }
    if m < 2 {
        return Err(Error::invalid(
            "Gabor-Granger analysis requires at least 2 price rungs.",
        ));
    }
    if let Some(c) = unit_cost
        && (!c.is_finite() || c < 0.0)
    {
        return Err(Error::invalid("Unit cost must be finite and non-negative."));
    }

    for i in 0..m {
        let p = prices[i];
        let d = purchase_probabilities[i];
        if !p.is_finite() || p <= 0.0 {
            return Err(Error::invalid(
                "All prices must be finite and strictly positive.",
            ));
        }
        if i > 0 && (p <= prices[i - 1] || crate::close_fit::same(prices[i - 1], p)) {
            return Err(Error::invalid(
                "Gabor-Granger prices must each be above the one before by more than rounding.",
            ));
        }
        if !d.is_finite() || !(0.0..=1.0).contains(&d) {
            return Err(Error::invalid(
                "All purchase probabilities must be finite and lie in [0, 1].",
            ));
        }
    }

    let mut points = Vec::with_capacity(m);
    let mut rev_idx = 0usize;
    let mut best_rev = f64::NEG_INFINITY;
    let mut prof_idx = unit_cost.map(|_| 0usize);
    let mut best_prof = f64::NEG_INFINITY;

    for i in 0..m {
        let p = prices[i];
        let d = purchase_probabilities[i];
        let rev = p * d;
        if !rev.is_finite() {
            return Err(Error::out_of_range("Expected revenue is not finite."));
        }
        if i == 0 || rev > best_rev {
            best_rev = rev;
            rev_idx = i;
        }
        let prof = match unit_cost {
            Some(c) => {
                let pr = (p - c) * d;
                if !pr.is_finite() {
                    return Err(Error::out_of_range("Expected profit is not finite."));
                }
                if i == 0 || pr > best_prof {
                    best_prof = pr;
                    prof_idx = Some(i);
                }
                Some(pr)
            }
            None => None,
        };
        points.push(GaborGrangerPoint {
            price: p,
            demand: d,
            expected_revenue: rev,
            expected_profit: prof,
        });
    }

    let mut arc_elasticities = Vec::with_capacity(m - 1);
    for i in 0..(m - 1) {
        let p1 = prices[i];
        let p2 = prices[i + 1];
        let d1 = purchase_probabilities[i];
        let d2 = purchase_probabilities[i + 1];
        let d_sum = d1 + d2;
        let elasticity = if d_sum == 0.0 {
            None
        } else {
            // Compute (p2 - p1) / (p2 + p1) = ((p2 - p1) / p2) / (1 + p1 / p2) to avoid
            // p1 + p2 overflow near f64::MAX while preserving Sterbenz accuracy when p1 ~= p2.
            let p_diff = p2 - p1;
            let p_factor = (p_diff / p2) / (1.0 + p1 / p2);
            if !p_factor.is_finite() || p_factor <= 0.0 {
                return Err(Error::out_of_range(
                    "Price ladder arithmetic overflowed while computing arc elasticity.",
                ));
            }
            let e = ((d2 - d1) / d_sum) / p_factor;
            if !e.is_finite() {
                return Err(Error::out_of_range("Arc price elasticity is not finite."));
            }
            Some(e)
        };
        arc_elasticities.push(GaborGrangerArc {
            price_low: p1,
            price_high: p2,
            elasticity,
        });
    }

    let mut non_monotone_steps = Vec::new();
    for i in 1..m {
        if purchase_probabilities[i] > purchase_probabilities[i - 1] {
            non_monotone_steps.push(i);
        }
    }
    let is_monotone_non_increasing = non_monotone_steps.is_empty();
    let isotonic_demand = pava_non_increasing(purchase_probabilities);

    Ok(GaborGrangerResult {
        points,
        arc_elasticities,
        revenue_maximizing_index: rev_idx,
        revenue_maximizing_price: prices[rev_idx],
        max_expected_revenue: best_rev,
        profit_maximizing_index: prof_idx,
        profit_maximizing_price: prof_idx.map(|idx| prices[idx]),
        max_expected_profit: prof_idx.map(|_| best_prof),
        is_monotone_non_increasing,
        non_monotone_steps,
        isotonic_demand,
    })
}

/// Evaluates [`gabor_granger`] from buyer and respondent counts at each price rung.
///
/// Converts each rung's purchase probability to `buyers[i] as f64 / respondents[i] as f64`
/// and delegates to [`gabor_granger`].
///
/// `respondents[i]` is the number of people asked about price `i`. It can differ between prices, as
/// in the survey of Gabor and Granger (1966, pp. 69-70), where each person was asked about six
/// prices of a longer list.
///
/// Revenues and profits are compared [as stored](crate#numbers-as-stored). When two prices earn the same on
/// paper, the last digit can decide which one is returned.
///
/// With few answers for each price, chance can pick the best price and make it look better than it is:
/// see [A method that picks always picks something](crate#a-method-that-picks-always-picks-something).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `prices`, `buyers`, and
///   `respondents` differ in length, if any `respondents[i] == 0`, if any
///   `buyers[i] > respondents[i]`, or if [`gabor_granger`] rejects the prices or `unit_cost`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if [`gabor_granger`] encounters
///   binary64 overflow.
pub fn gabor_granger_from_counts(
    prices: &[f64],
    buyers: &[usize],
    respondents: &[usize],
    unit_cost: Option<f64>,
) -> Result<GaborGrangerResult, Error> {
    if prices.len() != buyers.len() || prices.len() != respondents.len() {
        return Err(Error::invalid(
            "Prices, buyers, and respondents must have the same length.",
        ));
    }
    let mut probs = Vec::with_capacity(prices.len());
    for (&b, &n) in buyers.iter().zip(respondents.iter()) {
        if n == 0 {
            return Err(Error::invalid(
                "Respondent count at every price rung must be strictly positive.",
            ));
        }
        if b > n {
            return Err(Error::invalid(
                "Buyer count cannot exceed respondent count at any price rung.",
            ));
        }
        probs.push((b as f64) / (n as f64));
    }
    gabor_granger(prices, &probs, unit_cost)
}

/// Unit-weighted Pool Adjacent Violators Algorithm (PAVA) projecting onto the cone of
/// monotonically non-increasing vectors `d_0 >= d_1 >= ... >= d_{m-1}`.
fn pava_non_increasing(values: &[f64]) -> Vec<f64> {
    let mut blocks: Vec<(f64, usize)> = Vec::with_capacity(values.len());
    for &v in values {
        blocks.push((v, 1));
        while blocks.len() >= 2 {
            let len = blocks.len();
            let (prev_sum, prev_cnt) = blocks[len - 2];
            let (curr_sum, curr_cnt) = blocks[len - 1];
            if prev_sum / (prev_cnt as f64) < curr_sum / (curr_cnt as f64) {
                blocks.pop();
                blocks[len - 2] = (prev_sum + curr_sum, prev_cnt + curr_cnt);
            } else {
                break;
            }
        }
    }
    let mut out = Vec::with_capacity(values.len());
    for (sum, cnt) in blocks {
        let val = if cnt == 1 { sum } else { sum / (cnt as f64) };
        for _ in 0..cnt {
            out.push(val);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Internal OLS & pure-Rust Student's t two-sided p-value helpers
// ---------------------------------------------------------------------------

/// The numbers behind a centered column, for a fit that is worked out again with about 32 digits.
#[derive(Clone, Copy)]
enum Values<'a> {
    Plain(&'a [f64]),
    Logs(&'a [f64]),
}

impl Values<'_> {
    fn anchor(self) -> Dd {
        match self {
            Self::Plain(v) => Dd::from_f64(v.iter().copied().fold(f64::INFINITY, f64::min)),
            Self::Logs(v) => dd::ln(Dd::from_f64(
                v.iter().copied().fold(f64::INFINITY, f64::min),
            )),
        }
    }

    /// Every value less the column minimum, in units of `unit`.
    fn steps(self, unit: f64) -> Vec<Dd> {
        let unit = Dd::from_f64(unit);
        match self {
            Self::Plain(v) => {
                let base = self.anchor().hi;
                v.iter()
                    .map(|&x| dd::div(dd::two_diff(x, base), unit))
                    .collect()
            }
            Self::Logs(v) => {
                let first = v.iter().copied().fold(f64::INFINITY, f64::min);
                // Repeated prices and sales need only one precise logarithm
                // per value while it remains in this small table.
                let mut recent = [(0., dd::ZERO); 64];
                v.iter()
                    .map(|&x| {
                        let slot = (x.to_bits().wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize;
                        if recent[slot].0 != x {
                            recent[slot] =
                                (x, dd::div(crate::close_fit::log_ratio(x, first), unit));
                        }
                        recent[slot].1
                    })
                    .collect()
            }
        }
    }
}

struct SimpleOls {
    intercept: f64,
    slope: f64,
    intercept_se: f64,
    slope_se: f64,
    intercept_t_stat: f64,
    slope_t_stat: f64,
    intercept_p_value: f64,
    slope_p_value: f64,
    r_squared: f64,
    residual_std_error: f64,
    n_obs: usize,
    df: usize,
}

fn shifted_log_center(xs: &[f64]) -> Result<(f64, Vec<f64>), Error> {
    let n = xs.len();
    let anchor = xs[0];
    let ln_anchor = anchor.ln();
    let mut deltas = Vec::with_capacity(n);
    for &x in xs {
        let ratio = x / anchor;
        let d = if (0.5..=2.0).contains(&ratio) {
            ((x - anchor) / anchor).ln_1p()
        } else {
            x.ln() - ln_anchor
        };
        if !d.is_finite() {
            return Err(Error::out_of_range("Log-deviation is not finite."));
        }
        deltas.push(d);
    }
    let sum_delta = products::mapped_sum(&deltas, |d| d);
    if !sum_delta.is_finite() {
        return Err(Error::out_of_range("Sample mean computation overflowed."));
    }
    let mean_delta = sum_delta / (n as f64);
    let mean = ln_anchor + mean_delta;
    if !mean.is_finite() {
        return Err(Error::out_of_range("Sample mean is not finite."));
    }
    for d in &mut deltas {
        *d -= mean_delta;
        if !d.is_finite() {
            return Err(Error::out_of_range("Centered observation is not finite."));
        }
    }
    Ok((mean, deltas))
}

fn ratio_t_stat(coef: f64, se: f64) -> f64 {
    if se > 0.0 {
        coef / se
    } else if coef == 0.0 {
        0.0
    } else if coef > 0.0 {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    }
}

// A shift by the smallest observation keeps the products well scaled even
// when all prices are large and differ by only a few cents. The unit is a
// power of two, so conversion to it loses no digits in ordinary arithmetic.
struct Shifted<'a> {
    rows: std::borrow::Cow<'a, [f64]>,
    base: f64,
    unit: f64,
    origin: Dd,
}

impl<'a> Shifted<'a> {
    fn new(column: Values<'a>) -> Self {
        let (rows, base, origin) = match column {
            Values::Plain(v) => {
                let origin = column.anchor();
                (std::borrow::Cow::Borrowed(v), origin.hi, origin)
            }
            Values::Logs(v) => {
                let low = v.iter().copied().fold(f64::INFINITY, f64::min);
                let origin = dd::ln(Dd::from_f64(low));
                let logs = v
                    .iter()
                    .map(|&x| {
                        if x <= 2. * low {
                            ((x - low) / low).ln_1p()
                        } else {
                            let ratio = x / low;
                            if ratio.is_finite() {
                                ratio.ln()
                            } else {
                                x.ln() - origin.hi
                            }
                        }
                    })
                    .collect();
                (std::borrow::Cow::Owned(logs), 0., origin)
            }
        };
        let span = rows.iter().copied().fold(base, f64::max) - base;
        let unit = if span == 0. {
            1.
        } else {
            crate::exact_sum::power_of_two_below(span).max(f64::MIN_POSITIVE)
        };
        Self {
            rows,
            base,
            unit,
            origin,
        }
    }

    fn rows(&self) -> impl ExactSizeIterator<Item = Dd> + '_ {
        let scale = self.unit.recip();
        self.rows.iter().map(move |&value| {
            let d = dd::two_diff(value, self.base);
            Dd {
                hi: d.hi * scale,
                lo: d.lo * scale,
            }
        })
    }

    fn mean(&self, shifted: Dd) -> Dd {
        dd::add(self.origin, dd::mul_f64(shifted, self.unit))
    }
}

fn simple_ols(values: [Values<'_>; 2]) -> Result<SimpleOls, Error> {
    let [x, y] = values.map(Shifted::new);
    let n = x.rows.len();
    let df = n - 2;
    let (sx, sy) = (x.unit, y.unit);
    let mut sums = if matches!(values[0], Values::Logs(_)) {
        // Log ratios already have their origin removed.
        let (ix, iy) = (sx.recip(), sy.recip());
        products::moments(
            x.rows
                .iter()
                .zip(y.rows.iter())
                .map(|(&u, &v)| [Dd::from_f64(u * ix), Dd::from_f64(v * iy)]),
        )
    } else {
        products::moments(x.rows().zip(y.rows()).map(|(u, v)| [u, v]))
    };
    let mut precise = None;
    if matches!(values[0], Values::Logs(_)) && sums.xx.hi > 0. && sums.yy.hi > 0. {
        // The sizes of the projected and residual parts, relative to the
        // centered log sales, are |r| and sqrt(1 - r²). Recompute the logarithms
        // when cancellation can magnify their errors by four decimal places.
        // Check the intercept and the distance to unit elasticity as well.
        const REFINE_SHARE: f64 = 1e-4;
        let r = sums.xy.hi / (sums.xx.hi * sums.yy.hi).sqrt();
        let slope = (sums.xy.hi / sums.xx.hi) * (sy / sx);
        let fitted = slope * x.mean(sums.means[0]).hi;
        let level = y.mean(sums.means[1]).hi;
        if r.abs() <= REFINE_SHARE
            || 1. - r * r <= REFINE_SHARE * REFINE_SHARE
            || (level - fitted).abs() <= REFINE_SHARE * level.abs()
            || (1. + slope).abs() * r.abs() <= REFINE_SHARE * slope.abs()
        {
            let steps = [values[0].steps(sx), values[1].steps(sy)];
            sums = products::moments(steps[0].iter().zip(&steps[1]).map(|(&u, &v)| [u, v]));
            precise = Some(steps);
        }
    }
    let x_bar = x.mean(sums.means[0]);
    let y_bar = y.mean(sums.means[1]);
    let x_mean = x_bar.hi;
    let [sxx_scaled, sxy_scaled, syy_scaled] = [sums.xx, sums.xy, sums.yy].map(|v| v.hi);
    if !sxx_scaled.is_finite() || !sxy_scaled.is_finite() || !syy_scaled.is_finite() {
        return Err(Error::out_of_range(
            "Scaled sum of squares overflowed finite binary64 range.",
        ));
    }
    if sxx_scaled <= 0.0 {
        return Err(Error::not_identified(
            "Prices must differ by more than rounding.",
        ));
    }

    let cancels = match values {
        [Values::Plain(x), Values::Plain(y)] => cancels_on_paper(x, y),
        _ => false,
    };
    let coefficient = if cancels {
        dd::ZERO
    } else {
        dd::div(sums.xy, sums.xx)
    };
    let mut slope_scaled = coefficient.hi;
    let mut rss_scaled = dd::sub(sums.yy, dd::mul(coefficient, sums.xy)).hi.max(0.);
    if !rss_scaled.is_finite() {
        return Err(Error::out_of_range(
            "Residual sum of squares is not finite.",
        ));
    }

    let mut close = None;
    if syy_scaled > 0.0 && rss_scaled.sqrt() <= NEARLY_PERFECT * (1.0 + slope_scaled.abs()) {
        let gram = [sxx_scaled];
        let steps = precise.unwrap_or_else(|| [values[0].steps(sx), values[1].steps(sy)]);
        let columns = Columns {
            removed: 0.,
            n_obs: n,
            n_predictors: 1,
            step: |j: usize, t: usize| steps[j][t],
            centered: |_, t: usize| steps[0][t].hi - sums.means[0].hi,
            gram: &gram,
            solver: &cholesky::solver(1, &gram)?,
        };
        let raw = |t: usize, j: usize| match values[j] {
            Values::Plain(v) => v[t],
            _ => unreachable!(),
        };
        close = Some(close_fit(
            &columns,
            &[slope_scaled],
            if matches!(values[0], Values::Plain(_)) {
                Some((&raw, Numbers::AsStored))
            } else {
                None
            },
        )?);
    }
    if let Some(fit) = &close {
        slope_scaled = fit.slopes[0];
        rss_scaled = fit.rss;
    }
    let slope = slope_scaled * (sy / sx);
    let mut intercept = dd::sub(y_bar, dd::mul(x_bar, dd::mul_f64(coefficient, sy / sx))).hi;
    if let Some(fit) = &close {
        let units = [sx, sy];
        let precise = fit.intercept(|j| dd::div(values[j].anchor(), Dd::from_f64(units[j])))? * sy;
        if precise.is_finite() {
            intercept = precise;
        }
    }
    if slope_scaled != 0. && slope == 0. {
        return Err(Error::out_of_range(
            "The fitted slope is too small for binary64.",
        ));
    }
    if !slope.is_finite() || !intercept.is_finite() {
        return Err(Error::out_of_range(
            "Estimated regression coefficients are not finite.",
        ));
    }

    let rse_scaled = (rss_scaled / (df as f64)).sqrt();
    let rse = sy * rse_scaled;
    let sqrt_sxx = sx * sxx_scaled.sqrt();
    if !rse.is_finite() || !sqrt_sxx.is_finite() || sqrt_sxx <= 0.0 {
        return Err(Error::out_of_range(
            "Regression scale statistics overflowed finite binary64 range.",
        ));
    }

    let slope_se = if rse == 0.0 { 0.0 } else { rse / sqrt_sxx };
    let intercept_se = if rse == 0.0 {
        0.0
    } else {
        rse * (1.0 / (n as f64)).sqrt().hypot(x_mean / sqrt_sxx)
    };
    if !slope_se.is_finite() || !intercept_se.is_finite() {
        return Err(Error::out_of_range(
            "Coefficient standard error is not finite.",
        ));
    }

    if rss_scaled > 0. && (slope_se == 0. || intercept_se == 0.) {
        return Err(Error::out_of_range(
            "A fitted standard error is too small for binary64.",
        ));
    }
    let slope_t = ratio_t_stat(slope, slope_se);
    let intercept_t = ratio_t_stat(intercept, intercept_se);
    let slope_p = student_t_two_sided_p_value(slope_t, df)?;
    let intercept_p = student_t_two_sided_p_value(intercept_t, df)?;
    let r_squared = if syy_scaled > 0.0 {
        // With an intercept and one predictor R² is the squared correlation.
        // Subtracting residual and total variation would lose a small effect.
        if close.is_some() {
            (1.0 - rss_scaled / syy_scaled).clamp(0.0, 1.0)
        } else {
            (slope_scaled * sxy_scaled / syy_scaled).clamp(0.0, 1.0)
        }
    } else {
        0.0
    };

    Ok(SimpleOls {
        intercept,
        slope,
        intercept_se,
        slope_se,
        intercept_t_stat: intercept_t,
        slope_t_stat: slope_t,
        intercept_p_value: intercept_p,
        slope_p_value: slope_p,
        r_squared,
        residual_std_error: rse,
        n_obs: n,
        df,
    })
}

/// Computes `ln B(df / 2, 1 / 2)` without cancellation across all `df >= 1`.
fn ln_beta_half(df: usize) -> f64 {
    if df <= 200 {
        let (mut val, mut k) = if (df & 1) == 1 {
            (PI.ln(), 1usize)
        } else {
            (2.0_f64.ln(), 2usize)
        };
        while k < df {
            val += ((k as f64) / ((k + 1) as f64)).ln();
            k += 2;
        }
        return val;
    }

    // Cancellation-free Stirling difference for ln(Gamma(a) / Gamma(a + 0.5)) + 0.5 * ln(pi):
    // ln Gamma(a) - ln Gamma(a + 0.5)
    //   = -0.5 ln(a) + a * (x - ln(1 + x)) + (R(a) - R(a + 0.5)), where x = 0.5 / a.
    let a = 0.5 * (df as f64);
    let x = 0.5 / a;
    let x_minus_ln1p = x
        * x
        * (0.5
            - x * (1.0 / 3.0
                - x * (0.25 - x * (0.2 - x * (1.0 / 6.0 - x * (1.0 / 7.0 - x * 0.125))))));
    let stirling_rem = |z: f64| -> f64 {
        let inv = 1.0 / z;
        let inv2 = inv * inv;
        inv * (1.0 / 12.0
            + inv2
                * (-1.0 / 360.0 + inv2 * (1.0 / 1260.0 + inv2 * (-1.0 / 1680.0 + inv2 / 1188.0))))
    };
    0.5 * PI.ln() - 0.5 * a.ln() + a * x_minus_ln1p + (stirling_rem(a) - stirling_rem(a + 0.5))
}

/// Evaluates the regularized incomplete beta `I_x(a, b)` via modified Lentz continued fraction
/// (NIST DLMF 8.17(v); Thompson and Barnett 1986, not opened), given `x`, `one_minus_x = 1 - x`, and
/// `ln_b = ln B(a, b)`. Caller must choose the convergent side `x <= (a + 1) / (a + b + 2)`.
fn beta_reg_cf(a: f64, b: f64, x: f64, one_minus_x: f64, ln_b: f64) -> Result<f64, Error> {
    let ln_x = if x < 0.5 {
        x.ln()
    } else {
        (-one_minus_x).ln_1p()
    };
    let ln_1mx = if one_minus_x < 0.5 {
        one_minus_x.ln()
    } else {
        (-x).ln_1p()
    };
    let log_front = a * ln_x + b * ln_1mx - ln_b;
    if !log_front.is_finite() {
        return Err(Error::precision(
            "Student's t p-value log-prefactor is not finite.",
        ));
    }
    // Underflow below binary64 subnormal range: exact tail probability rounds to 0.0.
    if log_front < -745.0 {
        return Ok(0.0);
    }

    let mut c = 1.0;
    let d0 = 1.0 - ((a + b) / (a + 1.0)) * x;
    if d0 == 0.0 || !d0.is_finite() {
        return Err(Error::precision(
            "Student's t p-value continued fraction hit a zero denominator.",
        ));
    }
    let mut d = 1.0 / d0;
    let mut h = d;
    let mut converged = 0u32;

    for step in 1..=10_000u32 {
        let m = f64::from(step);
        let even = (m / (a + 2.0 * m - 1.0)) * ((b - m) / (a + 2.0 * m)) * x;
        let odd = -((a + m) / (a + 2.0 * m)) * ((a + b + m) / (a + 2.0 * m + 1.0)) * x;
        let mut change = 0.0_f64;
        for term in [even, odd] {
            let denom = 1.0 + term * d;
            c = 1.0 + term / c;
            if denom == 0.0 || c == 0.0 {
                return Err(Error::precision(
                    "Student's t p-value continued fraction hit a zero divisor.",
                ));
            }
            d = 1.0 / denom;
            let delta = c * d;
            h *= delta;
            change = change.max((delta - 1.0).abs());
        }
        if !h.is_finite() || h <= 0.0 {
            return Err(Error::precision(
                "Student's t p-value continued fraction diverged.",
            ));
        }
        if change <= 4.0 * f64::EPSILON {
            converged += 1;
            if converged >= 3 {
                let val = (log_front + h.ln() - a.ln()).exp();
                if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                    return Err(Error::precision("Student's t p-value lies outside [0, 1]."));
                }
                return Ok(val);
            }
        } else {
            converged = 0;
        }
    }

    Err(Error::precision(
        "Student's t p-value continued fraction did not converge.",
    ))
}

/// Evaluates the two-sided Student's t p-value `P(|T_df| >= |t|)` in pure Rust.
fn student_t_two_sided_p_value(t: f64, df: usize) -> Result<f64, Error> {
    if df == 0 {
        return Err(Error::invalid(
            "Student's t degrees of freedom must be positive.",
        ));
    }
    if t.is_nan() {
        return Err(Error::invalid("Student's t statistic must not be NaN."));
    }
    if t == 0.0 {
        return Ok(1.0);
    }
    if t.is_infinite() {
        return Ok(0.0);
    }

    let t_abs = t.abs();
    if df == 1 {
        let p = if t_abs >= 1.0 {
            (2.0 / PI) * (1.0 / t_abs).atan()
        } else {
            1.0 - (2.0 / PI) * t_abs.atan()
        };
        return Ok(p.clamp(0.0, 1.0));
    }

    let r = t_abs / (df as f64).sqrt();
    let (u, one_minus_u) = if r <= 1.0 {
        let r2 = r * r;
        (1.0 / (1.0 + r2), r2 / (1.0 + r2))
    } else {
        let inv = 1.0 / r;
        let inv2 = inv * inv;
        (inv2 / (1.0 + inv2), 1.0 / (1.0 + inv2))
    };

    if u == 0.0 {
        return Ok(0.0);
    }
    if one_minus_u == 0.0 {
        return Ok(1.0);
    }

    if df == 2 {
        let s = one_minus_u.sqrt();
        let p = if one_minus_u <= 0.5 {
            1.0 - s
        } else {
            u / (1.0 + s)
        };
        return Ok(p.clamp(0.0, 1.0));
    }

    let a = 0.5 * (df as f64);
    let b = 0.5;
    let ln_b = ln_beta_half(df);
    if u <= (a + 1.0) / (a + b + 2.0) {
        beta_reg_cf(a, b, u, one_minus_u, ln_b)
    } else {
        let comp = beta_reg_cf(b, a, one_minus_u, u, ln_b)?;
        Ok((1.0 - comp).clamp(0.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_step_between_two_crossings_decides() {
        // The products of these prices, in cents, with their weights have more digits than a stored number.
        let below = Crossing::new(0.0, [1e13, 1e13 + 0.02], [999.0, 1001.0]);
        let above = Crossing::new(0.0, [1e13, 1e13 + 0.02], [998.0, 1002.0]);
        assert!(above.is_above(&below));
        assert!(!below.is_above(&above) && !below.is_above(&below));
    }

    #[test]
    fn ln_beta_half_boundary_agreement() {
        // Verify exact recurrence at df = 200 matches Stirling expansion at df = 201..204 smoothly.
        let b200 = ln_beta_half(200);
        let b202_direct = b200 + (200.0_f64 / 201.0).ln();
        let b202_stirling = ln_beta_half(202);
        assert!(
            (b202_direct - b202_stirling).abs() < 1e-14,
            "b202_direct={b202_direct}, b202_stirling={b202_stirling}"
        );

        let b199 = ln_beta_half(199);
        let b201_direct = b199 + (199.0_f64 / 200.0).ln();
        let b201_stirling = ln_beta_half(201);
        assert!(
            (b201_direct - b201_stirling).abs() < 1e-14,
            "b201_direct={b201_direct}, b201_stirling={b201_stirling}"
        );
    }

    #[test]
    fn student_t_known_values() {
        // df = 1 (Cauchy): P(|T_1| >= 1) = 0.5
        assert!((student_t_two_sided_p_value(1.0, 1).unwrap() - 0.5).abs() < 1e-15);
        // df = 2: P(|T_2| >= sqrt(2)) = 1 - 1/sqrt(2)
        let expected_df2 = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            (student_t_two_sided_p_value(2.0_f64.sqrt(), 2).unwrap() - expected_df2).abs() < 1e-15
        );
        // df = 1000, t = 1.9623390808264074 -> p ~= 0.05
        let p_large_df = student_t_two_sided_p_value(1.962_339_080_826_407_4, 1000).unwrap();
        assert!((p_large_df - 0.05).abs() < 1e-12);
    }
}
