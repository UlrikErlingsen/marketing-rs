// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use crate::close_fit::has_no_sign_after_search;
use crate::exact_sum::ExactSum;
use crate::{Error, cholesky, logistic};

/// Maximum number of historical quotes admitted by [`fit_bid_response`].
pub const MAX_BID_QUOTES: usize = 500_000;

/// Maximum number of candidate prices admitted by [`evaluate_bid_grid`].
pub const MAX_BID_GRID_POINTS: usize = 1_000_000;

/// Fitted B2B logistic bid-response model
/// `P(win | p, x) = 1 / (1 + exp(-(intercept + price_slope * p + covariate_slopes' x)))`
/// (Agrawal and Ferguson 2007, Sec. 3.1–3.2).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BidResponseFit {
    /// Fitted logit intercept `a`.
    pub intercept: f64,
    /// Fitted signed price coefficient `b_p` (negative when higher prices reduce win odds).
    pub price_slope: f64,
    /// Price sensitivity `-b_p` (Agrawal and Ferguson's `b` in `1 / (1 + exp(a_AF + b * p))`).
    /// Positive when higher prices reduce win odds.
    pub price_sensitivity: f64,
    /// Fitted coefficients on additional deal covariates `x` in column order.
    pub covariate_slopes: Vec<f64>,
    /// Inverse-Fisher Wald standard errors in `[intercept, price_slope, covariate_slopes...]` order.
    pub standard_errors: Vec<f64>,
    /// Maximized Bernoulli log-likelihood.
    pub log_likelihood: f64,
    /// Number of historical quotes fitted.
    pub n_bids: usize,
    /// Number of won quotes in the sample.
    pub n_wins: usize,
}

/// Profit-maximizing quote under a logistic bid-response curve
/// (Agrawal and Ferguson 2007, Sec. 3.5).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OptimalBid {
    /// Profit-maximizing unit bid price `p* = c + (1 + W_0(exp(eta_0 - k * c - 1))) / k`.
    pub price: f64,
    /// Unit margin `p* - unit_cost = (1 + W_0(...)) / k`.
    pub unit_margin: f64,
    /// Win probability `rho(p*)` at [`Self::price`].
    pub win_probability: f64,
    /// Expected contribution `quantity * (p* - unit_cost) * rho(p*)`.
    pub expected_contribution: f64,
    /// Bid-response price elasticity `k * p* * (1 - rho(p*))` (equals `p* / (p* - c)` at optimum).
    pub price_elasticity: f64,
}

/// Single evaluated quote rung returned by [`evaluate_bid_grid`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BidGridPoint {
    /// Candidate unit price `p`.
    pub price: f64,
    /// Unit margin `p - unit_cost`.
    pub unit_margin: f64,
    /// Predicted win probability `rho(p)`.
    pub win_probability: f64,
    /// Bid-response price elasticity `k * p * (1 - rho(p))`.
    pub price_elasticity: f64,
    /// Expected deal contribution `quantity * (p - unit_cost) * rho(p)`.
    pub expected_contribution: f64,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn stable_sigmoid(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

/// Solves `u + ln(u) = z` for the unique `u > 0` (`u = W_0(exp(z))`, the principal
/// Lambert W branch evaluated overflow-safely in log space).
///
/// Newton's method converges from every start used here. `u + ln(u)` rises and is concave, so
/// every step after the first ends at or below the root, and the steps then climb towards it.
/// A step leads to `u * (1 + z - ln(u)) / (1 + u)`, which is positive because every start has
/// `ln(u) < 1 + z`. A search that has not met its tolerance after 64 steps is refused all the
/// same, so no unfinished value can leave.
fn lambert_w0_exp(z: f64) -> Result<f64, Error> {
    if !z.is_finite() {
        return Err(Error::out_of_range(
            "Bid optimization exponent overflowed binary64.",
        ));
    }
    if z < -40.0 {
        let ez = z.exp();
        // Series: W_0(e^z) = e^z - e^{2z} + 1.5 e^{3z} - ...
        return Ok(ez * (1.0 - ez * (1.0 - 1.5 * ez)));
    }
    let mut u = if z > 3.0 {
        let lz = z.ln();
        z - lz + lz / z
    } else if z > 0.0 {
        z.max(0.5)
    } else {
        z.exp().max(1e-18)
    };
    for _ in 0..64 {
        let lu = u.ln();
        let f = u + lu - z;
        let fp = 1.0 + 1.0 / u;
        let step = f / fp;
        let next = u - step;
        if next <= 0.0 || !next.is_finite() {
            u *= 0.5;
            continue;
        }
        u = next;
        if step.abs() <= 1e-15 * u.max(1.0) {
            return Ok(u);
        }
    }
    Err(Error::search_failed(
        "Bid optimization did not converge within 64 Newton steps.",
    ))
}

/// Named inputs for [`BidResponseFit::expected_contribution`].
///
/// Naming `price`, `unit_cost`, and `quantity` prevents swapping three `f64` scalars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BidQuote<'a> {
    /// Candidate quoted unit price `p` (currency per unit).
    pub price: f64,
    /// Marginal unit cost `c` (currency per unit).
    pub unit_cost: f64,
    /// Strictly positive deal volume (units).
    pub quantity: f64,
    /// Deal covariate values in the same units and column order used during fitting.
    pub covariates: &'a [f64],
}

/// Named inputs for [`BidResponseFit::optimal_bid`].
///
/// Naming `unit_cost` and `quantity` prevents swapping cost and deal volume.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BidDeal<'a> {
    /// Marginal unit cost `c` (currency per unit).
    pub unit_cost: f64,
    /// Strictly positive deal volume (units).
    pub quantity: f64,
    /// Deal covariate values in the same units and column order used during fitting.
    pub covariates: &'a [f64],
}

impl BidResponseFit {
    /// Refuses a fit, changed or read from a file, that [`fit_bid_response`] cannot return.
    fn check_terms(&self) -> Result<(), Error> {
        if 2 + self.covariate_slopes.len() > cholesky::MAX_ORDER {
            return Err(Error::work_limit(
                "Fitted term count exceeds the limit of 64 (2 + covariates).",
            ));
        }
        if !self.intercept.is_finite() {
            return Err(Error::invalid("The fitted intercept must be finite."));
        }
        if self.standard_errors.len() != 2 + self.covariate_slopes.len() {
            return Err(Error::invalid(
                "The fit must hold one standard error per fitted term.",
            ));
        }
        if self
            .standard_errors
            .iter()
            .any(|se| !(se.is_finite() && *se >= 0.0))
        {
            return Err(Error::invalid(
                "The standard errors of the fit must be finite and nonnegative.",
            ));
        }
        if self.price_sensitivity != -self.price_slope {
            return Err(Error::invalid(
                "The fitted price sensitivity must be the price slope with the opposite sign.",
            ));
        }
        Ok(())
    }

    /// Evaluates the linear predictor `eta_0 = intercept + covariate_slopes' x` excluding price.
    fn base_linear_predictor(&self, covariates: &[f64]) -> Result<f64, Error> {
        self.check_terms()?;
        if covariates.len() != self.covariate_slopes.len() {
            return Err(Error::invalid(
                "Covariate slice length must match the fitted model.",
            ));
        }
        if covariates.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("All covariate values must be finite."));
        }
        let mut eta0_acc = ExactSum::new();
        eta0_acc.add(self.intercept);
        for (&b, &x) in self.covariate_slopes.iter().zip(covariates.iter()) {
            let term = b * x;
            if !term.is_finite() {
                return Err(Error::out_of_range(
                    "Bid linear predictor overflowed binary64.",
                ));
            }
            eta0_acc.add(term);
        }
        let eta0 = eta0_acc.sum("Bid-response sum overflowed binary64.")?;
        if !eta0.is_finite() {
            return Err(Error::out_of_range(
                "Bid linear predictor overflowed binary64.",
            ));
        }
        Ok(eta0)
    }

    /// Predicts win probability `rho(p | x)` at `price` and deal `covariates`.
    ///
    /// # Units
    ///
    /// - `price`: currency per unit in the same currency scale used during fitting.
    /// - `covariates`: deal covariates in the same units and column order used during fitting.
    /// - Return value: dimensionless probability in `[0, 1]`.
    ///
    /// # Limits
    ///
    /// `O(covariates.len())` scalar dot product (at most `62` covariates).
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): non-finite price,
    ///   covariates or fitted intercept, mismatched covariate length, or a fit, changed or read from
    ///   a file, whose slopes do not match its price sensitivity and standard errors.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): the fit, changed or read from a
    ///   file, has more than `62` covariate slopes.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): linear predictor overflows
    ///   `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::pricing::{BidResponseFitInput, fit_bid_response};
    ///
    /// let fit = fit_bid_response(&BidResponseFitInput {
    ///     prices: &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
    ///     covariates: &[],
    ///     won: &[true, true, false, true, false, false],
    /// })?;
    /// let p = fit.win_probability(1.5, &[])?;
    /// assert!((p - 0.5).abs() < 1e-10);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn win_probability(&self, price: f64, covariates: &[f64]) -> Result<f64, Error> {
        if !price.is_finite() {
            return Err(Error::invalid("Candidate bid price must be finite."));
        }
        let mut eta_acc = ExactSum::new();
        eta_acc.add(self.base_linear_predictor(covariates)?);
        let p_term = self.price_slope * price;
        if !p_term.is_finite() {
            return Err(Error::out_of_range(
                "Bid linear predictor overflowed binary64.",
            ));
        }
        eta_acc.add(p_term);
        let eta = eta_acc.sum("Bid-response sum overflowed binary64.")?;
        if !eta.is_finite() {
            return Err(Error::out_of_range(
                "Bid linear predictor overflowed binary64.",
            ));
        }
        Ok(normalize_zero(stable_sigmoid(eta)))
    }

    /// Computes expected contribution `quantity * (price - unit_cost) * rho(price | x)`.
    ///
    /// # Units
    ///
    /// - `price` and `unit_cost`: currency per unit matching the fitted model.
    /// - `quantity`: strictly positive deal volume (units).
    /// - Return value: expected total contribution in currency units (`currency/unit * units`).
    ///
    /// # Limits
    ///
    /// `O(covariates.len())` scalar evaluation (at most `62` covariates).
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): non-finite inputs or
    ///   fitted intercept, non-positive `quantity`, mismatched covariate length, or a fit, changed or
    ///   read from a file, whose slopes do not match its price sensitivity and standard errors.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): the fit, changed or read from a
    ///   file, has more than `62` covariate slopes.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): linear predictor or
    ///   contribution overflows `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::pricing::{BidQuote, BidResponseFitInput, fit_bid_response};
    ///
    /// let fit = fit_bid_response(&BidResponseFitInput {
    ///     prices: &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
    ///     covariates: &[],
    ///     won: &[true, true, false, true, false, false],
    /// })?;
    /// let contrib = fit.expected_contribution(&BidQuote {
    ///     price: 1.5,
    ///     unit_cost: 0.5,
    ///     quantity: 10.0,
    ///     covariates: &[],
    /// })?;
    /// assert!((contrib - 5.0).abs() < 1e-10);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    ///
    /// Positional scalar arguments are rejected at compile time:
    ///
    /// ```compile_fail
    /// use marketing::pricing::{BidResponseFitInput, fit_bid_response};
    ///
    /// let fit = fit_bid_response(&BidResponseFitInput {
    ///     prices: &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
    ///     covariates: &[],
    ///     won: &[true, true, false, true, false, false],
    /// }).unwrap();
    /// let _ = fit.expected_contribution(0.5, 1.5, 10.0, &[]);
    /// ```
    pub fn expected_contribution(&self, quote: &BidQuote<'_>) -> Result<f64, Error> {
        let BidQuote {
            price,
            unit_cost,
            quantity,
            covariates,
        } = *quote;
        if !unit_cost.is_finite() || !quantity.is_finite() || quantity <= 0.0 {
            return Err(Error::invalid(
                "Unit cost must be finite and quantity must be finite and strictly positive.",
            ));
        }
        let prob = self.win_probability(price, covariates)?;
        let contrib = quantity * (price - unit_cost) * prob;
        if !contrib.is_finite() {
            return Err(Error::out_of_range(
                "Expected bid contribution overflowed binary64.",
            ));
        }
        Ok(normalize_zero(contrib))
    }

    /// Computes the profit-maximizing unit bid price `p*` for a deal with
    /// `unit_cost`, `quantity`, and deal `covariates` (Agrawal and Ferguson 2007, Sec. 3.5).
    ///
    /// # Units
    ///
    /// - `unit_cost`: currency per unit matching the fitted model; `quantity`: positive units.
    /// - Returned `price` and `unit_margin`: currency per unit; `expected_contribution`: total
    ///   currency; `win_probability` and `price_elasticity`: dimensionless.
    ///
    /// # Limits
    ///
    /// `O(covariates.len())` scalar optimization (at most `62` covariates), with no heap allocation for ordinary inputs.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): non-finite inputs or
    ///   fitted intercept, `quantity <= 0`, mismatched covariate length, or a fit, changed or read
    ///   from a file, whose slopes do not match its price sensitivity and standard errors.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): the fit, changed or read from a
    ///   file, has more than `62` covariate slopes.
    /// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): fitted `price_slope` not below zero by
    ///   more than a millionth of its standard error. The search that finds it can stop beside zero.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): arithmetic overflow.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::pricing::{BidDeal, BidResponseFitInput, fit_bid_response};
    ///
    /// let fit = fit_bid_response(&BidResponseFitInput {
    ///     prices: &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
    ///     covariates: &[],
    ///     won: &[true, true, false, true, false, false],
    /// })?;
    /// let opt = fit.optimal_bid(&BidDeal {
    ///     unit_cost: 0.5,
    ///     quantity: 10.0,
    ///     covariates: &[],
    /// })?;
    /// assert!(opt.price > 0.5 && opt.expected_contribution > 0.0);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    ///
    /// Positional scalar arguments are rejected at compile time:
    ///
    /// ```compile_fail
    /// use marketing::pricing::{BidResponseFitInput, fit_bid_response};
    ///
    /// let fit = fit_bid_response(&BidResponseFitInput {
    ///     prices: &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
    ///     covariates: &[],
    ///     won: &[true, true, false, true, false, false],
    /// }).unwrap();
    /// let _ = fit.optimal_bid(10.0, 0.5, &[]);
    /// ```
    pub fn optimal_bid(&self, deal: &BidDeal<'_>) -> Result<OptimalBid, Error> {
        let eta0 = self.base_linear_predictor(deal.covariates)?;
        if has_no_sign_after_search(self.price_slope, self.standard_errors[1]) {
            return Err(Error::not_identified(
                "The fitted price slope is too uncertain for a best bid price.",
            ));
        }
        optimal_bid_price(&OptimalBidInput {
            base_logit: eta0,
            price_slope: self.price_slope,
            unit_cost: deal.unit_cost,
            quantity: deal.quantity,
        })
    }

    /// Predicts win probabilities `rho(p_i | x_i)` across a batch of quotes using the same
    /// column-major `covariates` layout accepted by [`fit_bid_response`].
    ///
    /// # Units
    ///
    /// - `prices`: currency per unit matching the fitted model.
    /// - `covariates`: column-major slices matching fitted covariate units and order.
    /// - Return value: dimensionless win probabilities in `[0, 1]`.
    ///
    /// # Limits
    ///
    /// At most [`MAX_BID_QUOTES`] (`500,000`) quotes per batch.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): mismatched covariate
    ///   column count or row length, any non-finite price, covariate value or fitted intercept, or
    ///   a fit, changed or read from a file, whose slopes do not match its price sensitivity and
    ///   standard errors.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `prices.len() > MAX_BID_QUOTES`,
    ///   the fit, changed or read from a file, has more than `62` covariate slopes, or memory reservation fails.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): linear predictor overflows
    ///   `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::pricing::{BidResponseFitInput, fit_bid_response};
    ///
    /// let fit = fit_bid_response(&BidResponseFitInput {
    ///     prices: &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
    ///     covariates: &[],
    ///     won: &[true, true, false, true, false, false],
    /// })?;
    /// let probs = fit.predict_win_probabilities(&[1.0, 1.5, 2.0], &[])?;
    /// assert_eq!(probs.len(), 3);
    /// assert!(probs[0] > probs[1] && probs[1] > probs[2]);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn predict_win_probabilities(
        &self,
        prices: &[f64],
        covariates: &[&[f64]],
    ) -> Result<Vec<f64>, Error> {
        self.check_terms()?;
        let n = prices.len();
        if n > MAX_BID_QUOTES {
            return Err(Error::work_limit(
                "Quote count exceeds MAX_BID_QUOTES (500,000).",
            ));
        }
        if covariates.len() != self.covariate_slopes.len() {
            return Err(Error::invalid(
                "Covariate column count must match the fitted model.",
            ));
        }
        for col in covariates {
            if col.len() != n {
                return Err(Error::invalid(
                    "Every covariate column length must match prices.len().",
                ));
            }
        }
        let mut probs = Vec::new();
        probs
            .try_reserve_exact(n)
            .map_err(|_| Error::work_limit("Unable to allocate predicted win probabilities."))?;
        let mut row = vec![0.0_f64; covariates.len()];
        for i in 0..n {
            for (c, col) in covariates.iter().enumerate() {
                row[c] = col[i];
            }
            probs.push(self.win_probability(prices[i], &row)?);
        }
        Ok(probs)
    }
}

/// Named inputs for [`fit_bid_response`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BidResponseFitInput<'a> {
    /// Quoted unit prices across historical bids (currency per unit).
    pub prices: &'a [f64],
    /// Column-major deal covariates (each slice must match `prices.len()`).
    pub covariates: &'a [&'a [f64]],
    /// Observed binary win outcomes (`true` = quote won, `false` = lost), aligned with `prices`.
    pub won: &'a [bool],
}

/// Fits a B2B logistic bid-response model `P(win | p, x) = logit^{-1}(a + b_p * p + b_x' x)`
/// by maximum likelihood over historical won and lost quotes (Agrawal and Ferguson 2007,
/// Sec. 3.1–3.2).
///
/// Uses the crate's [`logistic`] MLE solver, including its separation
/// screening: quote histories with a confirmed complete or quasi-complete separation (such as
/// all low quotes winning and all high quotes losing) are refused with
/// [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified).
///
/// The price must have moved for reasons of its own (see [what the fits can
/// show](crate::pricing#what-the-fits-can-show)).
///
/// # Units
///
/// - `prices`: currency per unit (consistent currency across all quotes).
/// - `covariates`: column-major deal covariates in arbitrary consistent units.
/// - `won`: boolean win/loss outcomes.
/// - Returned `intercept`: dimensionless log-odds; `price_slope` and `price_sensitivity`:
///   log-odds per currency unit; `covariate_slopes`: log-odds per covariate unit;
///   `standard_errors`: matching parameter units; `log_likelihood`: nats.
///
/// # Limits
///
/// - At most [`MAX_BID_QUOTES`] (`500,000`) historical quotes.
/// - At most `64` total design terms (`2 + covariates.len() <= 64`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): mismatched lengths, no more
///   quotes than fitted terms (`2 + covariates.len()`), non-finite prices or covariates, or all
///   outcomes identical.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): total terms (`2 + covariates.len()`)
///   exceeds `64`, or `prices.len() > MAX_BID_QUOTES`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): confirmed complete or
///   quasi-complete separation, a price or covariate that is constant or varies only by rounding
///   (see [predictor precision](crate::panel#predictor-precision)), or diverging coefficients.
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed) /
///   [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): solver
///   convergence or conditioning refusal. Collinear predictors end here.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): arithmetic overflow.
///
/// # Source
///
/// V. Agrawal and M. Ferguson (2007), "Bid-Response Models for Customised Pricing,"
/// *Journal of Revenue and Pricing Management* 6, 212–228, DOI `10.1057/palgrave.rpm.5160085`
/// (Georgia Tech manuscript `https://repository.gatech.edu/server/api/core/bitstreams/9f914968-224e-4d4f-81ec-843aed8fd7da/content`,
/// Sec. 3.1–3.2 and 3.5, pp. 9–15).
///
/// # Examples
///
/// ```
/// use marketing::pricing::{BidDeal, BidResponseFitInput, fit_bid_response};
///
/// let fit = fit_bid_response(&BidResponseFitInput {
///     prices: &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
///     covariates: &[],
///     won: &[true, true, false, true, false, false],
/// })?;
/// assert!((fit.price_sensitivity - 2.0 * 2.0_f64.ln()).abs() < 1e-10);
/// let opt = fit.optimal_bid(&BidDeal {
///     unit_cost: 0.5,
///     quantity: 1.0,
///     covariates: &[],
/// })?;
/// assert!(opt.price > 0.5);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::pricing::fit_bid_response;
///
/// let _ = fit_bid_response(
///     &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
///     &[],
///     &[true, true, false, true, false, false],
/// );
/// ```
pub fn fit_bid_response(input: &BidResponseFitInput<'_>) -> Result<BidResponseFit, Error> {
    let BidResponseFitInput {
        prices,
        covariates,
        won,
    } = *input;
    let n = prices.len();
    if n < 2 {
        return Err(Error::invalid(
            "Bid-response estimation requires at least 2 historical quotes.",
        ));
    }
    if n > MAX_BID_QUOTES {
        return Err(Error::work_limit(
            "Quote count exceeds MAX_BID_QUOTES (500,000).",
        ));
    }
    if won.len() != n {
        return Err(Error::invalid(
            "Prices and won flags must have equal lengths.",
        ));
    }
    if prices.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("All quoted prices must be finite."));
    }
    let p_cov = covariates.len();
    if 2 + p_cov > 64 {
        return Err(Error::work_limit(
            "Bid-response design exceeds the 64-term logistic limit.",
        ));
    }
    for col in covariates {
        if col.len() != n || col.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "All covariate columns must match prices length and contain finite values.",
            ));
        }
    }

    let mut design = Vec::new();
    design
        .try_reserve_exact(n)
        .map_err(|_| Error::work_limit("Bid-response design allocation exceeded memory."))?;
    for i in 0..n {
        let mut row = Vec::with_capacity(2 + p_cov);
        row.push(1.0);
        row.push(prices[i]);
        for col in covariates {
            row.push(col[i]);
        }
        design.push(row);
    }
    let mut terms = Vec::with_capacity(2 + p_cov);
    terms.push("const".to_string());
    terms.push("price".to_string());
    for j in 0..p_cov {
        terms.push(format!("x_{j}"));
    }

    let prepared = logistic::Prepared::from_design(design, terms, won.to_vec())?;
    let fit = logistic::fit(&prepared)?;

    let intercept = normalize_zero(fit.coefficients[0].coefficient);
    let price_slope = normalize_zero(fit.coefficients[1].coefficient);
    let covariate_slopes = fit.coefficients[2..]
        .iter()
        .map(|c| normalize_zero(c.coefficient))
        .collect();
    let standard_errors = fit
        .coefficients
        .iter()
        .map(|c| normalize_zero(c.std_error))
        .collect();
    let n_wins = won.iter().filter(|&&w| w).count();

    Ok(BidResponseFit {
        intercept,
        price_slope,
        price_sensitivity: normalize_zero(-price_slope),
        covariate_slopes,
        standard_errors,
        log_likelihood: normalize_zero(fit.log_likelihood),
        n_bids: n,
        n_wins,
    })
}

/// Named inputs for [`optimal_bid_price`].
///
/// Naming `base_logit`, `price_slope`, `unit_cost`, and `quantity` prevents swapping four `f64`
/// scalars.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OptimalBidInput {
    /// Non-price linear predictor `eta_0 = intercept + covariate_slopes' x` (log-odds at `price = 0`).
    pub base_logit: f64,
    /// Signed price slope `b_p < 0` in log-odds per currency unit (not positive `price_sensitivity`).
    pub price_slope: f64,
    /// Marginal unit cost `c` (currency per unit).
    pub unit_cost: f64,
    /// Strictly positive deal volume (units).
    pub quantity: f64,
}

/// Computes the unit bid price `p*` maximizing
/// `quantity * (p - unit_cost) / (1 + exp(-(base_logit + price_slope * p)))`
/// for `price_slope < 0` (Agrawal and Ferguson 2007, Sec. 3.5).
///
/// Under this curve expected profit has one maximum, so `p*` is the best of all prices, given
/// the coefficients supplied. The price solves an equation by Newton steps and is rounded to
/// binary64. It inherits every error in the fitted curve.
///
/// Setting `k = -price_slope > 0`, the unique interior first-order condition
/// `k * (p - c) * (1 - rho(p)) = 1` (equivalently `eps(p) = p / (p - c)`) rearranges to
/// `u * exp(u) = exp(base_logit - k * c - 1)` with `u = k * (p - c) - 1 > 0`, solved
/// in log space via `u + ln(u) = base_logit - k * c - 1`. At the optimum,
/// `eta* = ln(u)`, so `rho(p*) = u / (1 + u)`, `1 - rho(p*) = 1 / (1 + u)`,
/// `expected_contribution = quantity * u / k`, and `price_elasticity = 1 + k * c / (1 + u)`
/// are evaluated directly without subtracting large terms.
///
/// # Units
///
/// - `base_logit`: dimensionless log-odds at `price = 0`.
/// - `price_slope`: log-odds per currency unit (must be `< 0`).
/// - `unit_cost`: currency per unit; `quantity`: strictly positive units.
/// - Returned `price` and `unit_margin`: currency per unit; `expected_contribution`: total
///   currency; `win_probability` and `price_elasticity`: dimensionless.
///
/// # Limits
///
/// `O(1)` scalar root-finding, with no heap allocation for ordinary inputs.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): non-finite inputs or
///   `quantity <= 0`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): `price_slope >= 0`
///   (non-decreasing win probability implies unbounded expected profit).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): arithmetic overflow.
///
/// # Examples
///
/// ```
/// use marketing::pricing::{OptimalBidInput, optimal_bid_price};
///
/// let opt = optimal_bid_price(&OptimalBidInput {
///     base_logit: 3.0 * 2.0_f64.ln(),
///     price_slope: -2.0 * 2.0_f64.ln(),
///     unit_cost: 0.5,
///     quantity: 1.0,
/// })?;
/// // Elasticity FOC: eps(p*) == p* / (p* - c)
/// assert!((opt.price_elasticity - opt.price / (opt.price - 0.5)).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional `f64` arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::pricing::optimal_bid_price;
///
/// let _ = optimal_bid_price(2.0, -1.0, 10.0, 0.5);
/// ```
pub fn optimal_bid_price(input: &OptimalBidInput) -> Result<OptimalBid, Error> {
    let OptimalBidInput {
        base_logit,
        price_slope,
        unit_cost,
        quantity,
    } = *input;
    if !base_logit.is_finite()
        || !price_slope.is_finite()
        || !unit_cost.is_finite()
        || !quantity.is_finite()
        || quantity <= 0.0
    {
        return Err(Error::invalid(
            "Bid parameters must be finite and quantity must be strictly positive.",
        ));
    }
    if price_slope >= 0.0 {
        return Err(Error::not_identified(
            "Bid price_slope must be strictly negative for a finite profit-maximizing quote (pass signed price_slope < 0, not positive price_sensitivity).",
        ));
    }
    let k = -price_slope;
    let kc = k * unit_cost;
    if !kc.is_finite() {
        return Err(Error::out_of_range(
            "Bid optimization exponent overflowed binary64.",
        ));
    }
    let mut z_acc = ExactSum::new();
    z_acc.add(base_logit);
    z_acc.add(-kc);
    z_acc.add(-1.0);
    let z = z_acc.sum("Bid-response sum overflowed binary64.")?;
    let u = lambert_w0_exp(z)?;
    let one_plus_u = 1.0 + u;
    let markup = one_plus_u / k;
    let price = unit_cost + markup;
    // Identities at u + ln(u) = base_logit - k * c - 1:
    // eta* = ln(u) => rho(p*) = u / (1 + u), (p* - c) * rho(p*) = u / k,
    // price_elasticity = k * p* * (1 - rho(p*)) = (k * c + 1 + u) / (1 + u) = 1 + k * c / (1 + u).
    let prob = u / one_plus_u;
    let expected_contribution = quantity * (u / k);
    let price_elasticity = 1.0 + kc / one_plus_u;

    if !price.is_finite()
        || !markup.is_finite()
        || !prob.is_finite()
        || !expected_contribution.is_finite()
        || !price_elasticity.is_finite()
    {
        return Err(Error::out_of_range(
            "Optimal bid calculation overflowed binary64.",
        ));
    }

    Ok(OptimalBid {
        price: normalize_zero(price),
        unit_margin: normalize_zero(markup),
        win_probability: normalize_zero(prob),
        expected_contribution: normalize_zero(expected_contribution),
        price_elasticity: normalize_zero(price_elasticity),
    })
}

/// Named inputs for [`evaluate_bid_grid`].
///
/// Naming `base_logit`, `price_slope`, `unit_cost`, `quantity`, and `candidate_prices` prevents
/// swapping four `f64` scalars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BidGridInput<'a> {
    /// Non-price linear predictor `eta_0` (log-odds at `price = 0`).
    pub base_logit: f64,
    /// Signed price slope `b_p < 0` in log-odds per currency unit (not positive `price_sensitivity`).
    pub price_slope: f64,
    /// Marginal unit cost `c` (currency per unit).
    pub unit_cost: f64,
    /// Strictly positive deal volume (units).
    pub quantity: f64,
    /// Candidate unit quote prices to evaluate (currency per unit).
    pub candidate_prices: &'a [f64],
}

/// Evaluates win probability, elasticity, and expected contribution across a candidate
/// bid grid given `base_logit` and `price_slope < 0`.
///
/// # Units
///
/// - `base_logit`: dimensionless log-odds; `price_slope`: log-odds per currency unit (`< 0`).
/// - `unit_cost` and `candidate_prices`: currency per unit; `quantity`: positive units.
/// - Returned `price` and `unit_margin`: currency per unit; `expected_contribution`: total
///   currency; `win_probability` and `price_elasticity`: dimensionless.
///
/// # Limits
///
/// At most [`MAX_BID_GRID_POINTS`] (`1,000,000`) candidate prices.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `candidate_prices` is empty,
///   any input is non-finite, or `quantity <= 0`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit):
///   `candidate_prices.len() > MAX_BID_GRID_POINTS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): `price_slope >= 0`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): arithmetic overflow.
///
/// # Examples
///
/// ```
/// use marketing::pricing::{BidGridInput, evaluate_bid_grid};
///
/// let grid = evaluate_bid_grid(&BidGridInput {
///     base_logit: 2.0,
///     price_slope: -1.0,
///     unit_cost: 0.5,
///     quantity: 10.0,
///     candidate_prices: &[1.0, 2.0, 3.0],
/// })?;
/// assert_eq!(grid.len(), 3);
/// assert!(grid[0].win_probability > grid[2].win_probability);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional scalar arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::pricing::evaluate_bid_grid;
///
/// let _ = evaluate_bid_grid(2.0, -1.0, 10.0, 0.5, &[1.0, 2.0, 3.0]);
/// ```
pub fn evaluate_bid_grid(input: &BidGridInput<'_>) -> Result<Vec<BidGridPoint>, Error> {
    let BidGridInput {
        base_logit,
        price_slope,
        unit_cost,
        quantity,
        candidate_prices,
    } = *input;
    if candidate_prices.is_empty() {
        return Err(Error::invalid("Candidate price grid must be non-empty."));
    }
    if candidate_prices.len() > MAX_BID_GRID_POINTS {
        return Err(Error::work_limit(
            "Candidate price grid length exceeds MAX_BID_GRID_POINTS (1,000,000).",
        ));
    }
    if !base_logit.is_finite()
        || !price_slope.is_finite()
        || !unit_cost.is_finite()
        || !quantity.is_finite()
        || quantity <= 0.0
        || candidate_prices.iter().any(|v| !v.is_finite())
    {
        return Err(Error::invalid(
            "All bid grid inputs must be finite and quantity must be strictly positive.",
        ));
    }
    if price_slope >= 0.0 {
        return Err(Error::not_identified(
            "Bid price_slope must be strictly negative (pass signed price_slope < 0, not positive price_sensitivity).",
        ));
    }
    let k = -price_slope;
    let mut out = Vec::new();
    out.try_reserve_exact(candidate_prices.len())
        .map_err(|_| Error::work_limit("Bid grid allocation exceeded available memory."))?;
    for &p in candidate_prices {
        let kp = k * p;
        let eta = base_logit - kp;
        if !kp.is_finite() || !eta.is_finite() {
            return Err(Error::out_of_range(
                "Bid grid evaluation overflowed binary64.",
            ));
        }
        let prob = stable_sigmoid(eta);
        let one_minus_prob = stable_sigmoid(-eta);
        let elast = kp * one_minus_prob;
        let unit_margin = p - unit_cost;
        let contrib = quantity * unit_margin * prob;
        if !unit_margin.is_finite()
            || !prob.is_finite()
            || !elast.is_finite()
            || !contrib.is_finite()
        {
            return Err(Error::out_of_range(
                "Bid grid evaluation overflowed binary64.",
            ));
        }
        out.push(BidGridPoint {
            price: normalize_zero(p),
            unit_margin: normalize_zero(unit_margin),
            win_probability: normalize_zero(prob),
            price_elasticity: normalize_zero(elast),
            expected_contribution: normalize_zero(contrib),
        });
    }
    Ok(out)
}
