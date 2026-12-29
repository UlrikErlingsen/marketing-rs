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

//! BG/CNBD-k customer lifetime model for regular repeat purchasing.
//!
//! The Beta-Geometric / Condensed Negative Binomial Distribution with Erlang-`k`
//! inter-purchase timing generalizes [`crate::bgnbd`] by replacing exponential
//! inter-purchase times (`k = 1`) with Erlang-`k` inter-purchase times (`k >= 1`,
//! integer regularity parameter). Larger values of `k` capture more regular
//! purchasing schedules, with inter-purchase coefficient of variation `1 / sqrt(k)`.
//! At `k = 1`, every formula in this module reduces to the BG/NBD formula of [`crate::bgnbd`]. The
//! two modules evaluate the formulas by different routes, so their values can differ in the last
//! bits.
//!
//! # Model assumptions
//!
//! - While active, a customer's inter-purchase times are independent and identically
//!   distributed `Erlang(k, lambda)` with integer shape `k >= 1` shared across the
//!   cohort and individual rate `lambda > 0`.
//! - Purchase rates `lambda` vary across customers according to `Gamma(r, alpha)`
//!   with shape `r > 0` and rate `alpha > 0` (in the time unit of the histories).
//! - After each repeat purchase (`x = 1, 2, ...`), the customer becomes permanently
//!   inactive with probability `p`, where `p` varies across customers according to
//!   `Beta(a, b)` independently of `lambda`. Customers cannot drop out prior to
//!   their first repeat purchase, so `P(alive | x = 0, tx = 0, t) = 1`.
//!
//! # Summary-data log-likelihood convention
//!
//! Each customer is summarized by `(x, tx, t)`: repeat purchase count `x`, age at
//! the last repeat purchase `tx` measured from acquisition, and observation age `t`
//! measured from acquisition (`t > 0`, `0 <= tx <= t`, `tx == 0` when `x == 0`,
//! and `tx > 0` when `x > 0`).
//!
//! For `x = 0`, the exact probability mass is
//! `(alpha / (alpha + t))^r * S_k(r, t / (alpha + t))`, where
//! `S_k(s, u) = sum_{j=0}^{k-1} ((s)_j / j!) u^j` and `(s)_j` is the rising factorial.
//! For `x >= 1`, the marginal density of `(x, tx)` given `t` carries the Erlang-`kx`
//! timing factor `tx^(k*x - 1) / (k*x - 1)!`. Dividing every history by the
//! `k`-independent factor `tx^(x - 1) / (x - 1)!` yields the normalized prefactor
//! `(k - 1) * x * ln(tx) + ln((x - 1)!) - ln((k*x - 1)!)` in log space. This
//! normalization equals `0` identically at `k = 1` (so at `k = 1` [`customer_log_likelihood`]
//! agrees with [`crate::bgnbd::log_likelihood`] up to rounding). The dividing factor does not
//! depend on `k`, so in real arithmetic the likelihood ratios between values of `k` are those of
//! the unnormalized likelihood, and they do not depend on the time unit. Computed values agree
//! with that up to rounding.
//!
//! [`fit_selecting_k`] instead compares the observed paths, following Reutterer,
//! Platzer and Schröder (2021), equations (2) and (4). Its log timing factor is
//! `(k - 1) * sum(ln(gap)) - x * ln((k - 1)!)`. Both factors are constant in
//! the four continuous parameters, so the fixed-`k` optimizer is unchanged.
//!
//! Reutterer, Platzer & Schröder (2021) write the likelihood for the full purchase path
//! (Eq. (4), p. 199, with the path factor of Eq. (2)), which needs the sum of the log
//! inter-purchase times; [`CustomerHistory`] does not carry it, so [`fit_selecting_k`] takes
//! it as a separate input. [`fit`] at a fixed `k` uses the summary likelihood. The two
//! likelihoods differ by a factor free of `(r, alpha, a, b)`, so both are maximized by the
//! same parameters at a fixed `k`, but their log-likelihood values differ and only the path
//! likelihood may be compared across `k`.
//!
//! # Numerical evaluation
//!
//! - **Survival sum and phase weights:** `S_k(r + k*x, (t - tx) / (alpha + t))` and
//!   the posterior Erlang phase weights `w_0, ..., w_{k-1}` are evaluated in log
//!   space with max-shifting so large `r`, `x`, or `k` do not overflow.
//! - **Posterior activity probability:** [`p_alive`] forms the log-odds using
//!   `b + (x - 1)` and `ln_1p((t - tx) / (alpha + tx))` to preserve accuracy for
//!   small `b` at `x = 1` and for large `alpha`.
//! - **Conditional expected purchases:** Conditioning on activity and on the
//!   unobserved Erlang phase `j` in `0..k` at time `t`, the posterior of `lambda`
//!   is `Gamma(r + k*x + j, alpha + t)` and the posterior of `p` is `Beta(a, b + x)`.
//!   Each phase expectation `E_j` is evaluated by one of two numerical routes:
//!   1. For small and moderate expected phase counts, a strictly positive
//!      Negative-Binomial series with compensated summation and an analytical
//!      geometric tail bound (free of cancellation and smooth across `a = 1`).
//!   2. For long horizons or large shape parameters where the series would need
//!      many terms, adaptive tanh-sinh quadrature of the exact pole-free 1D Beta
//!      integral obtained via the `k`-th roots of unity filter, with power
//!      substitutions removing endpoint singularities at `p = 0` and `p = 1`.
//! - **Estimation ([`fit`] and [`fit_selecting_k`]):** Multi-start bounded
//!   Nelder-Mead optimization in `(ln r, ln alpha, ln a, ln b)` over `[-12, 16]^4`
//!   after rescaling observation times by the pooled repeat-purchase gap
//!   `sum(tx) / sum(x)` for time-unit stability, from fixed starts and again from
//!   fixed starts near the limits of the model. Information criteria `aic` and
//!   `bic` count the `4` continuous parameters `(r, alpha, a, b)` for fixed `k`.
//!
//! # Sources
//!
//! - T. Reutterer, M. Platzer, and N. Schröder (2021), "Leveraging Purchase
//!   Regularity for Predicting Customer Behavior the Easy Way", *International
//!   Journal of Research in Marketing* 38(1), 194–215.
//!   <https://doi.org/10.1016/j.ijresmar.2020.09.002>. Assumptions: p. 198. Likelihood:
//!   Eqs. (1), (2) and (4), pp. 198–199, and Appendix A, pp. 211–212. [`p_alive`] is the
//!   ratio of the two terms of Eq. (4) (Appendix B, p. 212); Eq. (6), p. 200, and its repeat
//!   on p. 212 print `Gamma(r)` where that ratio gives `Gamma(r + k*x)`, and only the ratio
//!   reduces to BG/NBD at `k = 1`. [`expected_purchases`] evaluates the phase mixture numerically; the paper's
//!   Eqs. (11)–(15), p. 201, are an approximation with a cohort-level correction and are
//!   not used.
//! - M. Platzer and T. Reutterer (2016), "Ticking Away the Moments: Timing
//!   Regularity Helps to Better Predict Customer Activity", *Marketing Science*
//!   35(5), 779–799. <https://doi.org/10.1287/mksc.2015.0963>. Background on regular
//!   purchase timing (`k > 1` regular, `k = 1` random, `k < 1` clumpy, p. 783). Its Pareto/GGG
//!   model lets `k` vary between customers and is a different model from the one in this module.
//! - P. S. Fader, B. G. S. Hardie, and K. L. Lee (2005), "'Counting Your Customers'
//!   the Easy Way: An Alternative to the Pareto/NBD Model", *Marketing Science*
//!   24(2), 275–284. <https://doi.org/10.1287/mksc.1040.0098>.
//!
//! ```
//! use marketing::bgcnbdk::{BgCnbdKParams, CustomerHistory, expected_purchases, log_likelihood, p_alive};
//!
//! let params = BgCnbdKParams::new(3, 1.5, 3.0, 0.8, 3.0)?;
//! let customer = CustomerHistory::new(2, 8.5, 10.0)?;
//! let ll = log_likelihood(&params, &[customer])?;
//! let alive = p_alive(&params, customer.x, customer.tx, customer.t)?;
//! let future = expected_purchases(&params, customer.x, customer.tx, customer.t, 10.0)?;
//! assert!(ll.is_finite());
//! assert!((0.0..=1.0).contains(&alive));
//! assert!(future > 0.0);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::{Error, parallel};
use statrs::function::gamma::ln_gamma;
use std::f64::consts::PI;

/// Largest admitted Erlang regularity parameter `k`.
pub const MAX_K: u32 = 20;

/// Largest admitted number of customer histories in [`fit`] and [`fit_selecting_k`].
pub const MAX_CUSTOMERS: usize = 1_000_000;

const SEARCH_BOUNDS: (f64, f64) = (-12.0, 16.0);
/// The second search counts only when its mean log likelihood is higher by more than this, relative to one plus its size,
/// so an equal end changes no answer.
const KEEP_MARGIN: f64 = 1e-10;
const NB_SERIES_MAX_TERMS: usize = 12_000;
const SMALL_Q_THRESHOLD: f64 = 0.05;

const INVALID_K_ZERO: Error = Error::invalid("bgcnbdk: regularity parameter k must be at least 1");
const K_EXCEEDS_MAX: Error = Error::work_limit("bgcnbdk: regularity parameter k exceeds MAX_K");
const INVALID_R: Error = Error::invalid("bgcnbdk: Gamma shape r must be finite and positive");
const INVALID_ALPHA: Error =
    Error::invalid("bgcnbdk: Gamma rate alpha must be finite and positive");
const INVALID_A: Error = Error::invalid("bgcnbdk: Beta shape a must be finite and positive");
const INVALID_B: Error = Error::invalid("bgcnbdk: Beta shape b must be finite and positive");
const INVALID_AB_SUM: Error =
    Error::out_of_range("bgcnbdk: dropout-shape sum a + b exceeds the largest finite number");
const INVALID_T: Error = Error::invalid("bgcnbdk: observation age t must be finite and positive");
const INVALID_TX_RANGE: Error =
    Error::invalid("bgcnbdk: last repeat age tx must be finite with 0 <= tx <= t");
const INVALID_TX_ZERO_X: Error = Error::invalid("bgcnbdk: tx must be 0 when x is 0");
const INVALID_TX_POS_X: Error = Error::invalid("bgcnbdk: tx must be positive when x > 0");
const INVALID_HORIZON: Error =
    Error::invalid("bgcnbdk: forecast horizon must be finite and nonnegative");
const TIME_OVERFLOW: Error =
    Error::out_of_range("bgcnbdk: time combination exceeds the largest finite number");
const LIKELIHOOD_OVERFLOW: Error =
    Error::out_of_range("bgcnbdk: log-likelihood exceeds the finite numerical range");
const FORECAST_OVERFLOW: Error =
    Error::out_of_range("bgcnbdk: expected purchases exceed the finite numerical range");
const FORECAST_PRECISION: Error =
    Error::precision("bgcnbdk: expected purchases could not be evaluated to target precision");
const EMPTY_CUSTOMERS: Error = Error::invalid("bgcnbdk: customer slice must not be empty");
const TOO_MANY_CUSTOMERS: Error =
    Error::work_limit("bgcnbdk: customer count exceeds MAX_CUSTOMERS");
const EMPTY_K_CANDIDATES: Error = Error::invalid("bgcnbdk: k_candidates must not be empty");
const NO_REPEATS_NOT_IDENTIFIED: Error =
    Error::not_identified("bgcnbdk: fit requires at least one customer with x >= 1");
const DROPOUT_NOT_IDENTIFIED: Error = Error::not_identified(
    "bgcnbdk: no customer has three or more repeat purchases, or two with the last before the end of the observation, so \
     the likelihood depends on a and b at most through a / b; other values of a + b fit equally well and forecast \
     something else",
);
const FIT_LIKELIHOOD_FAILED: Error =
    Error::likelihood("bgcnbdk: optimizer found no finite cohort log-likelihood");

/// Parameters of the BG/CNBD-k customer lifetime model.
///
/// The model has an integer Erlang regularity parameter `k` (`1 <= k <= MAX_K`),
/// Gamma purchase-rate heterogeneity `(r, alpha)`, and Beta dropout-probability
/// heterogeneity `(a, b)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BgCnbdKParams {
    /// Erlang regularity shape parameter (`1 <= k <= MAX_K`). At `k = 1`, the model
    /// reduces identically to BG/NBD.
    pub k: u32,
    /// Gamma shape of the active purchase-rate distribution (`r > 0`).
    pub r: f64,
    /// Gamma rate of the active purchase-rate distribution (`alpha > 0`), in the
    /// same time unit as customer histories.
    pub alpha: f64,
    /// First shape of the Beta dropout-probability distribution (`a > 0`).
    pub a: f64,
    /// Second shape of the Beta dropout-probability distribution (`b > 0`).
    pub b: f64,
}

impl BgCnbdKParams {
    /// Construct and validate BG/CNBD-k parameters.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `k == 0`
    /// or any continuous parameter is non-positive or non-finite,
    /// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `k > MAX_K`, and
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if `a + b` overflows.
    pub fn new(k: u32, r: f64, alpha: f64, a: f64, b: f64) -> Result<Self, Error> {
        let params = Self { k, r, alpha, a, b };
        params.validate()?;
        Ok(params)
    }

    /// Validate that `1 <= k <= MAX_K`, all continuous parameters are finite and
    /// positive, and `a + b` is finite.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput),
    /// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit), or
    /// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on invalid parameters.
    pub fn validate(&self) -> Result<(), Error> {
        validate_k(self.k)?;
        if !self.r.is_finite() || self.r <= 0.0 {
            return Err(INVALID_R);
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(INVALID_ALPHA);
        }
        if !self.a.is_finite() || self.a <= 0.0 {
            return Err(INVALID_A);
        }
        if !self.b.is_finite() || self.b <= 0.0 {
            return Err(INVALID_B);
        }
        if !(self.a + self.b).is_finite() {
            return Err(INVALID_AB_SUM);
        }
        Ok(())
    }
}

/// Summary purchase history `(x, tx, t)` for one customer.
///
/// Both `tx` and `t` are measured from customer acquisition in the same time unit
/// as `params.alpha` and the forecast horizon. `tx` is not the time since the last
/// purchase.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CustomerHistory {
    /// Number of repeat purchases after acquisition (`x >= 0`).
    pub x: u32,
    /// Age at the last repeat purchase measured from acquisition (`0 <= tx <= t`;
    /// `tx == 0` when `x == 0`, `tx > 0` when `x > 0`).
    pub tx: f64,
    /// Observation age measured from acquisition (`t > 0`).
    pub t: f64,
}

impl CustomerHistory {
    /// Construct and validate a customer summary history.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `t <= 0`,
    /// `tx` or `t` is non-finite, `tx < 0`, `tx > t`, `x == 0 && tx != 0`, or
    /// `x > 0 && tx == 0`.
    pub fn new(x: u32, tx: f64, t: f64) -> Result<Self, Error> {
        let history = Self { x, tx, t };
        history.validate()?;
        Ok(history)
    }

    /// Validate history dimensions, ordering, and finite bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) when any
    /// history invariant is violated.
    pub fn validate(&self) -> Result<(), Error> {
        if !self.t.is_finite() || self.t <= 0.0 {
            return Err(INVALID_T);
        }
        if !self.tx.is_finite() || self.tx < 0.0 || self.tx > self.t {
            return Err(INVALID_TX_RANGE);
        }
        if self.x == 0 && self.tx != 0.0 {
            return Err(INVALID_TX_ZERO_X);
        }
        if self.x > 0 && self.tx == 0.0 {
            return Err(INVALID_TX_POS_X);
        }
        Ok(())
    }
}

/// Fitted BG/CNBD-k model returned by [`fit`] and [`fit_selecting_k`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BgCnbdKFit {
    /// Maximum-likelihood parameters `(k, r, alpha, a, b)`.
    pub params: BgCnbdKParams,
    /// Maximized cohort log-likelihood. [`fit`] reports the summary likelihood
    /// and [`fit_selecting_k`] reports the path likelihood. AIC and BIC use
    /// the same convention as this field.
    pub log_likelihood: f64,
    /// Akaike information criterion `2 * 4 - 2 * log_likelihood`.
    pub aic: f64,
    /// Bayesian information criterion `4 * ln(n) - 2 * log_likelihood`.
    pub bic: f64,
    /// Whether the Nelder-Mead optimizer met its stopping tolerance.
    ///
    /// It does not say that the data identify every parameter. The search ends at `exp(-12)`, about 0.000006, and `exp(16)`, about 8.9 million
    /// (`alpha` in units of the mean time between purchases), and a parameter there is no estimate. That is common
    /// with a few hundred customers, and three customers with two repeat purchases each can also give `true`. The likelihood
    /// hardly changes there, and this field can change with the order of the rows, the unit of time or the operating system.
    ///
    /// Fit [`bgnbd::fit`](crate::bgnbd::fit) first and read its [`status`](crate::bgnbd::Fit::status). Without an
    /// interior maximum there, this larger model has less to go on.
    pub converged: bool,
}

impl BgCnbdKFit {
    /// Posterior probability `P(alive | x, tx, t)` using the fitted parameters.
    ///
    /// # Errors
    ///
    /// Propagates validation or numerical errors from [`p_alive`].
    pub fn p_alive(&self, x: u32, tx: f64, t: f64) -> Result<f64, Error> {
        p_alive(&self.params, x, tx, t)
    }

    /// Conditional expected repeat purchases in `(t, t + horizon]` using the fitted
    /// parameters.
    ///
    /// # Errors
    ///
    /// Propagates validation or numerical errors from [`expected_purchases`].
    pub fn expected_purchases(&self, x: u32, tx: f64, t: f64, horizon: f64) -> Result<f64, Error> {
        expected_purchases(&self.params, x, tx, t, horizon)
    }

    /// Expected repeat purchases in `(t, t + horizon]` conditional on being active at
    /// time `t`, using the fitted parameters.
    ///
    /// # Errors
    ///
    /// Propagates validation or numerical errors from [`expected_purchases_if_active`].
    pub fn expected_purchases_if_active(
        &self,
        x: u32,
        tx: f64,
        t: f64,
        horizon: f64,
    ) -> Result<f64, Error> {
        expected_purchases_if_active(&self.params, x, tx, t, horizon)
    }

    /// Evaluate the summary log-likelihood, even after [`fit_selecting_k`].
    /// For that fit this can differ from the stored path likelihood.
    ///
    /// # Errors
    ///
    /// Propagates validation or numerical errors from [`log_likelihood`].
    pub fn log_likelihood_on(&self, customers: &[CustomerHistory]) -> Result<f64, Error> {
        log_likelihood(&self.params, customers)
    }
}

fn validate_k(k: u32) -> Result<(), Error> {
    if k == 0 {
        return Err(INVALID_K_ZERO);
    }
    if k > MAX_K {
        return Err(K_EXCEEDS_MAX);
    }
    Ok(())
}

fn validate_customers(customers: &[CustomerHistory]) -> Result<(), Error> {
    if customers.is_empty() {
        return Err(EMPTY_CUSTOMERS);
    }
    if customers.len() > MAX_CUSTOMERS {
        return Err(TOO_MANY_CUSTOMERS);
    }
    for customer in customers {
        customer.validate()?;
    }
    Ok(())
}

/// Compute `ln(den / (den + num)) = -ln(1 + num / den)` without overflow or cancellation.
fn neg_ln_one_plus_ratio(num: f64, den: f64) -> f64 {
    let ratio = num / den;
    if ratio.is_finite() {
        -ratio.ln_1p()
    } else {
        den.ln() - (den + num).ln()
    }
}

/// Compute `ln(1 + num / den)` without overflow or cancellation.
fn ln_one_plus_ratio(num: f64, den: f64) -> f64 {
    let ratio = num / den;
    if ratio.is_finite() {
        ratio.ln_1p()
    } else {
        (den + num).ln() - den.ln()
    }
}

/// Compute `ln(exp(a) + exp(b))` without overflow.
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let hi = a.max(b);
    let lo = a.min(b);
    hi + (lo - hi).exp().ln_1p()
}

/// Compute `ln S_k(shape, u)` and normalized Erlang phase weights `w_0, ..., w_{k-1}`
/// for `S_k(shape, u) = sum_{j=0}^{k-1} ((shape)_j / j!) u^j` with `0 <= u < 1`.
fn erlang_survival_log_and_weights(k: u32, shape: f64, u: f64) -> (f64, [f64; MAX_K as usize]) {
    let k_usize = k as usize;
    let mut weights = [0.0; MAX_K as usize];
    if k == 1 || u == 0.0 {
        weights[0] = 1.0;
        return (0.0, weights);
    }
    let ln_u = u.ln();
    let mut log_terms = [f64::NEG_INFINITY; MAX_K as usize];
    log_terms[0] = 0.0;
    let mut max_log = 0.0_f64;
    for j in 1..k_usize {
        let jf = j as f64;
        let next = log_terms[j - 1] + (shape + (jf - 1.0)).ln() - jf.ln() + ln_u;
        log_terms[j] = next;
        if next > max_log {
            max_log = next;
        }
    }
    let mut sum_exp = 0.0;
    for j in 0..k_usize {
        let e = (log_terms[j] - max_log).exp();
        weights[j] = e;
        sum_exp += e;
    }
    for w in &mut weights[..k_usize] {
        *w /= sum_exp;
    }
    (max_log + sum_exp.ln(), weights)
}

/// Compute `ln S_k(shape, u)` without allocating or normalizing weights.
fn erlang_survival_log(k: u32, shape: f64, u: f64) -> f64 {
    if k == 1 || u == 0.0 {
        return 0.0;
    }
    if k == 2 {
        let su = shape * u;
        if su.is_finite() && su < 1e150 {
            return su.ln_1p();
        }
    }
    let k_usize = k as usize;
    // Direct recurrence fast path when every polynomial term stays well below overflow.
    let first = shape * u;
    if first.is_finite() && first < 1e15 {
        let mut term = 1.0_f64;
        let mut tail_sum = 0.0_f64;
        let mut ok = true;
        for j in 1..k_usize {
            let jf = j as f64;
            term *= (shape + (jf - 1.0)) * u / jf;
            if !term.is_finite() || term > 1e150 {
                ok = false;
                break;
            }
            tail_sum += term;
        }
        if ok && tail_sum.is_finite() {
            return tail_sum.ln_1p();
        }
    }
    let ln_u = u.ln();
    let mut log_terms = [f64::NEG_INFINITY; MAX_K as usize];
    log_terms[0] = 0.0;
    let mut max_log = 0.0_f64;
    for j in 1..k_usize {
        let jf = j as f64;
        let next = log_terms[j - 1] + (shape + (jf - 1.0)).ln() - jf.ln() + ln_u;
        log_terms[j] = next;
        if next > max_log {
            max_log = next;
        }
    }
    let mut sum_exp = 0.0;
    for &lt in &log_terms[..k_usize] {
        sum_exp += (lt - max_log).exp();
    }
    max_log + sum_exp.ln()
}

/// Compute `ln(Gamma(r + m) / Gamma(r))` directly for small `m` and via `ln_gamma` otherwise.
fn ln_rising_factorial(r: f64, m: u64) -> f64 {
    if m == 0 {
        return 0.0;
    }
    if m <= 256 {
        let mut acc = 0.0;
        for i in 0..m {
            acc += (r + i as f64).ln();
        }
        acc
    } else {
        ln_gamma(r + m as f64) - ln_gamma(r)
    }
}

/// Compute `ln(B(a, b + x) / B(a, b))` directly for small `x` and via `ln_gamma` otherwise.
fn ln_beta_dropout_ratio(a: f64, b: f64, x: u32) -> f64 {
    if x == 0 {
        return 0.0;
    }
    let ab = a + b;
    if x <= 256 {
        let mut acc = 0.0;
        for i in 0..x {
            let fi = f64::from(i);
            acc += (b + fi).ln() - (ab + fi).ln();
        }
        acc
    } else {
        let xf = f64::from(x);
        ln_gamma(ab) + ln_gamma(b + xf) - ln_gamma(b) - ln_gamma(ab + xf)
    }
}

/// Data-only `k`-normalization term in log space: `((k - 1) * x) * ln(tx) + ln((x - 1)!) - ln((k * x - 1)!)`.
///
/// Equals `0.0` identically when `k == 1` or `x == 0`.
fn ln_k_data_prefactor(k: u32, x: u32, tx: f64) -> f64 {
    if k == 1 || x == 0 {
        return 0.0;
    }
    let kx = u64::from(k) * u64::from(x);
    let x_u64 = u64::from(x);
    ((k - 1) as f64) * (x as f64) * tx.ln() + ln_gamma(x_u64 as f64) - ln_gamma(kx as f64)
}

/// Log-likelihood for one customer history `(x, tx, t)` under BG/CNBD-k.
///
/// Normalized by the `k`-independent factor `tx^(x - 1) / (x - 1)!` for `x >= 1`
/// so that at `k = 1` this function agrees with [`crate::bgnbd::log_likelihood`] up to
/// rounding. The factor does not depend on `k`, so likelihood ratios between values of `k`
/// are unchanged in real arithmetic.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params`
/// or `customer` fails validation, [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit)
/// if `params.k > MAX_K`, and [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange)
/// if `alpha + t` overflows or the resulting log-likelihood is not finite.
pub fn customer_log_likelihood(
    params: &BgCnbdKParams,
    customer: &CustomerHistory,
) -> Result<f64, Error> {
    params.validate()?;
    customer.validate()?;
    customer_log_likelihood_unchecked(params, customer, None)
}

fn customer_log_likelihood_unchecked(
    params: &BgCnbdKParams,
    customer: &CustomerHistory,
    sum_log_gaps: Option<f64>,
) -> Result<f64, Error> {
    let alpha_plus_t = params.alpha + customer.t;
    if !alpha_plus_t.is_finite() {
        return Err(TIME_OVERFLOW);
    }
    if customer.x == 0 {
        let u = customer.t / alpha_plus_t;
        let ln_sk = erlang_survival_log(params.k, params.r, u);
        let value = params.r * neg_ln_one_plus_ratio(customer.t, params.alpha) + ln_sk;
        return if value.is_finite() {
            Ok(value)
        } else {
            Err(LIKELIHOOD_OVERFLOW)
        };
    }

    let kx = u64::from(params.k) * u64::from(customer.x);
    let kx_f = kx as f64;
    let r_plus_kx = params.r + kx_f;
    let alpha_plus_tx = params.alpha + customer.tx;
    if !r_plus_kx.is_finite() || !alpha_plus_tx.is_finite() {
        return Err(TIME_OVERFLOW);
    }

    let pref = match sum_log_gaps {
        Some(_) if params.k == 1 => 0.0,
        Some(logs) => {
            f64::from(params.k - 1) * logs - f64::from(customer.x) * ln_gamma(f64::from(params.k))
        }
        None => ln_k_data_prefactor(params.k, customer.x, customer.tx),
    };
    let ln_gamma_ratio = ln_rising_factorial(params.r, kx);
    let ln_beta_ratio = ln_beta_dropout_ratio(params.a, params.b, customer.x);
    let time_common =
        params.r * neg_ln_one_plus_ratio(customer.tx, params.alpha) - kx_f * alpha_plus_tx.ln();

    let u = (customer.t - customer.tx) / alpha_plus_t;
    let ln_sk = erlang_survival_log(params.k, r_plus_kx, u);
    let t_alive = -r_plus_kx * ln_one_plus_ratio(customer.t - customer.tx, alpha_plus_tx) + ln_sk;
    let xm1 = f64::from(customer.x - 1);
    let t_dead = params.a.ln() - (params.b + xm1).ln();

    let value = pref + ln_gamma_ratio + ln_beta_ratio + time_common + log_add_exp(t_alive, t_dead);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(LIKELIHOOD_OVERFLOW)
    }
}

/// Cohort log-likelihood summed over all customers in `customers`.
///
/// The last purchase is [compared as stored](crate#numbers-as-stored) with the end of the
/// observation.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `customers`
/// is empty or any parameter or customer history is invalid,
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `k > MAX_K`, and
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if any term or the sum
/// overflows.
pub fn log_likelihood(params: &BgCnbdKParams, customers: &[CustomerHistory]) -> Result<f64, Error> {
    params.validate()?;
    if customers.is_empty() {
        return Err(EMPTY_CUSTOMERS);
    }
    cohort_likelihood(params, customers, None)
}

fn cohort_likelihood(
    params: &BgCnbdKParams,
    customers: &[CustomerHistory],
    logs: Option<&[f64]>,
) -> Result<f64, Error> {
    let mut sum = 0.0;
    let mut comp = 0.0;
    for (i, customer) in customers.iter().enumerate() {
        customer.validate()?;
        let term =
            customer_log_likelihood_unchecked(params, customer, logs.map(|values| values[i]))?;
        let y = term - comp;
        let next = sum + y;
        comp = (next - sum) - y;
        sum = next;
        if !sum.is_finite() {
            return Err(LIKELIHOOD_OVERFLOW);
        }
    }
    Ok(sum)
}

/// Posterior probability `P(alive | x, tx, t)` that a customer with history
/// `(x, tx, t)` is still active at observation age `t`.
///
/// At `x = 0`, returns `1.0`. At `k = 1`, the model gives the same probability as
/// [`crate::bgnbd::predict`]'s `probability_active`, up to numerical error.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params`
/// or `(x, tx, t)` is invalid, [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit)
/// if `k > MAX_K`, and [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if
/// `alpha + t` overflows.
pub fn p_alive(params: &BgCnbdKParams, x: u32, tx: f64, t: f64) -> Result<f64, Error> {
    params.validate()?;
    let h = CustomerHistory::new(x, tx, t)?;
    p_alive_unchecked(params, &h).map(|(alive, _)| alive)
}

/// The probability of being active, and ln of the odds of having left.
fn p_alive_unchecked(params: &BgCnbdKParams, h: &CustomerHistory) -> Result<(f64, f64), Error> {
    let alpha_plus_t = params.alpha + h.t;
    if !alpha_plus_t.is_finite() {
        return Err(TIME_OVERFLOW);
    }
    if h.x == 0 {
        return Ok((1.0, f64::NEG_INFINITY));
    }
    let kx = (u64::from(params.k) * u64::from(h.x)) as f64;
    let r_plus_kx = params.r + kx;
    let alpha_plus_tx = params.alpha + h.tx;
    if !r_plus_kx.is_finite() || !alpha_plus_tx.is_finite() {
        return Err(TIME_OVERFLOW);
    }
    let u = (h.t - h.tx) / alpha_plus_t;
    let ln_sk = erlang_survival_log(params.k, r_plus_kx, u);
    let xm1 = f64::from(h.x - 1);
    let delta = params.a.ln() - (params.b + xm1).ln()
        + r_plus_kx * ln_one_plus_ratio(h.t - h.tx, alpha_plus_tx)
        - ln_sk;
    let alive = if delta > 0.0 {
        let e = (-delta).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + delta.exp())
    };
    if alive.is_finite() {
        Ok((alive, delta))
    } else {
        Err(FORECAST_OVERFLOW)
    }
}

/// Expected repeat purchases in `(t, t + horizon]` conditional on being active at
/// time `t`, averaged over the posterior Erlang-`k` phase distribution at time `t`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params`,
/// `(x, tx, t)`, or `horizon` is invalid,
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `params.k > MAX_K`,
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if time combinations or
/// intermediate values overflow, and
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if
/// the series or quadrature cannot achieve target precision.
pub fn expected_purchases_if_active(
    params: &BgCnbdKParams,
    x: u32,
    tx: f64,
    t: f64,
    horizon: f64,
) -> Result<f64, Error> {
    params.validate()?;
    let h = CustomerHistory::new(x, tx, t)?;
    if !horizon.is_finite() || horizon < 0.0 {
        return Err(INVALID_HORIZON);
    }
    expected_if_active_unchecked(params, &h, horizon)
}

/// Conditional expected repeat purchases `E[Y(horizon) | x, tx, t]` in
/// `(t, t + horizon]`.
///
/// Equals `p_alive(params, x, tx, t) * expected_purchases_if_active(params, x, tx, t, horizon)`.
/// At `horizon == 0.0`, returns `0.0`. At `k = 1`, agrees with [`crate::bgnbd::predict`]'s
/// `expected_purchases` up to rounding.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `params`,
/// `(x, tx, t)`, or `horizon` is invalid,
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `params.k > MAX_K`,
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if time combinations or
/// the product overflow, and
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if
/// numerical evaluation cannot reach target precision.
pub fn expected_purchases(
    params: &BgCnbdKParams,
    x: u32,
    tx: f64,
    t: f64,
    horizon: f64,
) -> Result<f64, Error> {
    params.validate()?;
    let h = CustomerHistory::new(x, tx, t)?;
    if !horizon.is_finite() || horizon < 0.0 {
        return Err(INVALID_HORIZON);
    }
    let (alive, ln_odds_left) = p_alive_unchecked(params, &h)?;
    if horizon == 0.0 {
        return Ok(0.0);
    }
    let e_active = expected_if_active_unchecked(params, &h, horizon)?;
    // The probability can be too small for a normal number while the product is not. Its ln is then minus that of the odds.
    let prod = if alive < f64::MIN_POSITIVE && e_active > 0.0 {
        (e_active.ln() - ln_odds_left).exp()
    } else {
        alive * e_active
    };
    if prod.is_finite() {
        Ok(prod)
    } else {
        Err(FORECAST_OVERFLOW)
    }
}

fn expected_if_active_unchecked(
    params: &BgCnbdKParams,
    h: &CustomerHistory,
    horizon: f64,
) -> Result<f64, Error> {
    let alpha_plus_t = params.alpha + h.t;
    let alpha_plus_t_plus_h = alpha_plus_t + horizon;
    if !alpha_plus_t.is_finite() || !alpha_plus_t_plus_h.is_finite() {
        return Err(TIME_OVERFLOW);
    }
    if horizon == 0.0 {
        return Ok(0.0);
    }

    let kx = (u64::from(params.k) * u64::from(h.x)) as f64;
    let r_plus_kx = params.r + kx;
    let bx = params.b + f64::from(h.x);
    if !r_plus_kx.is_finite() || !bx.is_finite() || !(params.a + bx).is_finite() {
        return Err(FORECAST_OVERFLOW);
    }

    let u_obs = (h.t - h.tx) / alpha_plus_t;
    let (_, weights) = erlang_survival_log_and_weights(params.k, r_plus_kx, u_obs);

    let u = horizon / alpha_plus_t;
    let z = horizon / alpha_plus_t_plus_h;
    let k_usize = params.k as usize;

    let mut total = 0.0;
    for (j, &wj) in weights[..k_usize].iter().enumerate() {
        if wj == 0.0 {
            continue;
        }
        let s = r_plus_kx + j as f64;
        if !s.is_finite() {
            return Err(FORECAST_OVERFLOW);
        }
        let ej = expected_phase_j(params.k, j as u32, s, u, z, params.a, bx)?;
        total += wj * ej;
    }

    if total.is_finite() {
        Ok(total)
    } else {
        Err(FORECAST_OVERFLOW)
    }
}

/// Evaluate `E_j = E[Y(horizon) | alive at t, phase = j]` for phase `j in 0..k`.
///
/// Chooses Route 1 (strictly positive Negative-Binomial series with exact geometric
/// tail bound) for small and moderate expected phase counts, and Route 2 (adaptive
/// tanh-sinh quadrature of the pole-free 1D Beta integral) for long horizons or large
/// shapes where the series would need many terms.
fn expected_phase_j(k: u32, j: u32, s: f64, u: f64, z: f64, a: f64, bx: f64) -> Result<f64, Error> {
    let mean = s * u;
    let log_p0 = -s * u.ln_1p();
    let std_dev = (mean * (1.0 + u)).sqrt();
    if mean.is_finite()
        && std_dev.is_finite()
        && log_p0 > -500.0
        && mean <= 2000.0
        && mean + 12.0 * std_dev <= 8000.0
        && let Some(val) = expected_phase_j_nb_series(k, j, s, z, log_p0, a, bx)
    {
        return Ok(val);
    }
    expected_phase_j_quadrature(k, j, s, u, a, bx)
}

/// Route 1: Direct positive Negative-Binomial series `sum_{m >= k - j} P_NB(m; s, z) * W_{(m+j)/k}`
/// with Kahan summation and an exact geometric upper bound on the omitted tail.
fn expected_phase_j_nb_series(
    k: u32,
    j: u32,
    s: f64,
    z: f64,
    log_p0: f64,
    a: f64,
    bx: f64,
) -> Option<f64> {
    let k_usize = k as usize;
    let j_usize = j as usize;
    let abx = a + bx;
    let mut pmf = log_p0.exp();
    let mut w_sum = 0.0;
    let mut w_comp = 0.0;
    let mut beta_term = 1.0;
    let mut n_cur: usize = 0;

    let mut total = 0.0;
    let mut total_comp = 0.0;
    let mean = s * z / (1.0 - z);

    for m in 0..NB_SERIES_MAX_TERMS {
        let n_target = (m + j_usize) / k_usize;
        while n_cur < n_target {
            let y = beta_term - w_comp;
            let next_w = w_sum + y;
            w_comp = (next_w - w_sum) - y;
            w_sum = next_w;
            beta_term *= (bx + n_cur as f64) / (abx + n_cur as f64);
            n_cur += 1;
        }
        let contrib = pmf * w_sum;
        if !contrib.is_finite() {
            return None;
        }
        let y = contrib - total_comp;
        let next_tot = total + y;
        total_comp = (next_tot - total) - y;
        total = next_tot;

        let mf = m as f64;
        let ratio = (s + mf) / (mf + 1.0) * z;
        if m + j_usize >= k_usize && mf > mean {
            if pmf == 0.0 {
                return Some(total);
            }
            let q_tail = ratio.max(z);
            if q_tail < 1.0 {
                let one_minus_q = 1.0 - q_tail;
                let k_f = f64::from(k);
                // floor((m + d + j) / k) - floor((m + j) / k) <= (d + k - 1) / k for all d >= 1.
                let w_upper = w_sum + beta_term * f64::from(k - 1) / k_f;
                let tail_bound = pmf
                    * (w_upper * (q_tail / one_minus_q)
                        + (beta_term / k_f) * (q_tail / (one_minus_q * one_minus_q)));
                if tail_bound <= 1e-15 * total.abs() {
                    return Some(total);
                }
            }
        }
        pmf *= ratio;
    }
    None
}

// --- Minimal pure-std complex arithmetic for Route 2 (k-th roots of unity) ---

#[inline]
fn c_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn c_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    if b.0.abs() >= b.1.abs() {
        let r = b.1 / b.0;
        let denom = b.0 + b.1 * r;
        ((a.0 + a.1 * r) / denom, (a.1 - a.0 * r) / denom)
    } else {
        let r = b.0 / b.1;
        let denom = b.1 + b.0 * r;
        ((a.0 * r + a.1) / denom, (a.1 * r - a.0) / denom)
    }
}

#[inline]
fn c_pow_u32(mut base: (f64, f64), mut exp: u32) -> (f64, f64) {
    let mut acc = (1.0, 0.0);
    while exp > 0 {
        if exp & 1 == 1 {
            acc = c_mul(acc, base);
        }
        exp >>= 1;
        if exp > 0 {
            base = c_mul(base, base);
        }
    }
    acc
}

/// Compute `1 - (1 + u * (1 - zw))^(-s)` with `re_w = 1 + u * (1 - zw.0) > 0`.
#[inline]
fn one_minus_complex_power(u: f64, omzw: (f64, f64), s: f64) -> (f64, f64) {
    let d_re = u * omzw.0;
    let im = u * omzw.1;
    let re = 1.0 + d_re;
    let ln_r = if d_re.abs() < 0.25 && im.abs() < 0.25 {
        0.5 * (2.0 * d_re + d_re * d_re + im * im).ln_1p()
    } else {
        re.hypot(im).ln()
    };
    let phi = im.atan2(re);
    let mag = (-s * ln_r).exp();
    let ang = -s * phi;
    (1.0 - mag * ang.cos(), -mag * ang.sin())
}

/// Evaluate `f_j(1 - q)` accurately for small `q < SMALL_Q_THRESHOLD` without
/// `q^((j+1)/k - 1)` cancellation in the roots-of-unity sum.
fn f_j_small_q(k: u32, j: u32, s: f64, u: f64, q: f64) -> f64 {
    let k_f = f64::from(k);
    let k_usize = k as usize;
    let j_usize = j as usize;
    let one_minus_q = 1.0 - q;
    let log_1mz = -u.ln_1p();
    let log_z = u.ln() + log_1mz;
    let z = u / (1.0 + u);

    if q > 0.0 {
        let log_q = q.ln();
        let dz = -(log_q / k_f).exp_m1();
        let upper_log = -(f64::from(k - 1 - j) / k_f) * log_q - s * (u * dz).ln_1p();
        if upper_log < -45.0 {
            return 1.0 / one_minus_q;
        }
    } else {
        // q == 0: sum only m = 0..(k - j)
        let mut log_p = s * log_1mz;
        let mut acc = 0.0;
        for m in 0..(k_usize - j_usize) {
            if log_p > -745.0 {
                acc += log_p.exp();
            }
            let mf = m as f64;
            log_p += (s + mf).ln() - (mf + 1.0).ln() + log_z;
        }
        return 1.0 - acc;
    }

    let log_q = q.ln();
    let zeta = (log_q / k_f).exp();
    let z_eff = z * zeta;
    let mode = if s > 1.0 && z_eff < 1.0 {
        (((s - 1.0) * z_eff / (1.0 - z_eff)).floor().max(0.0)) as usize
    } else {
        0
    };

    let eval_term = |m: usize| -> f64 {
        let mf = m as f64;
        let log_p = ln_gamma(s + mf) - ln_gamma(s) - ln_gamma(mf + 1.0) + s * log_1mz + mf * log_z;
        let n = (m + j_usize) / k_usize;
        let lp = log_p + (n as f64) * log_q;
        if lp > -745.0 { lp.exp() } else { 0.0 }
    };

    let mut acc = 0.0;
    // Sum downward from mode
    let mut m = mode;
    loop {
        let term = eval_term(m);
        acc += term;
        if m == 0 || (mode - m > 10 && term <= 1e-17 * acc.max(1.0)) {
            break;
        }
        m -= 1;
    }
    // Sum upward from mode + 1
    let mut m_up = mode + 1;
    while m_up < mode + 50_000 {
        let term = eval_term(m_up);
        acc += term;
        let mf = m_up as f64;
        if m_up - mode > 10 && term <= 1e-17 * acc.max(1.0) && (s + mf) / (mf + 1.0) * z_eff < 0.95
        {
            break;
        }
        m_up += 1;
    }
    (1.0 - acc) / one_minus_q
}

/// Stirling remainder `R(z) = ln Gamma(z) - ((z - 0.5) ln z - z + 0.5 ln(2 pi))`
/// for `z >= 20`, with series truncation error below `5e-13` at `z = 20` and below `1e-16` for
/// `z >= 60`.
#[inline]
fn stirling_remainder(z: f64) -> f64 {
    let inv = 1.0 / z;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0 + inv2 * (-1.0 / 360.0 + inv2 * (1.0 / 1260.0 - inv2 / 1680.0)))
}

/// Compute `ln B(a, b)` without catastrophic cancellation for large or strongly
/// imbalanced shapes `(a, b)`.
fn ln_beta_accurate(a: f64, b: f64) -> f64 {
    let (u, v) = if a <= b { (a, b) } else { (b, a) };
    if v >= 50.0 && u < 0.1 * v {
        let t = u / v;
        let v_diff = if t < 1e-3 {
            -v * t * t * (0.5 - t * (1.0 / 3.0 - t * (0.25 - t * (0.2 - t / 6.0))))
        } else {
            v * (t.ln_1p() - t)
        };
        let vp = v + u;
        let v3 = v * v * v;
        let vp3 = vp * vp * vp;
        let dr = u / (12.0 * v * vp) - u * (3.0 * v * v + 3.0 * v * u + u * u) / (360.0 * v3 * vp3);
        return ln_gamma(u) - u * v.ln() - (u - 0.5) * t.ln_1p() - v_diff + dr;
    }
    if u >= 20.0 {
        let ab = a + b;
        let half_ln_2pi = 0.5 * (2.0 * PI).ln();
        return half_ln_2pi + (a - 0.5) * (a / ab).ln() + (b - 0.5) * (b / ab).ln() - 0.5 * ab.ln()
            + stirling_remainder(a)
            + stirling_remainder(b)
            - stirling_remainder(ab);
    }
    ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b)
}

/// Adaptive tanh-sinh quadrature of `f(v, 1 - v)` on `(0, 1)` with nested step halving.
///
/// `scale_floor` is a nonnegative global scale from already-evaluated dominant
/// intervals, allowing negligible tail intervals to converge relative to the total
/// integral rather than requiring relative precision on `1e-35` tails. Never stops
/// early while the running sum is zero.
fn adaptive_tanh_sinh_01(
    mut f: impl FnMut(f64, f64) -> f64,
    scale_floor: f64,
) -> Result<f64, Error> {
    const HALF_PI: f64 = 0.5 * PI;
    let mut h = 0.125;
    let eval_pair = |t: f64, f: &mut dyn FnMut(f64, f64) -> f64| -> Option<f64> {
        let sh = t.sinh();
        let ch = t.cosh();
        let y = HALF_PI * sh;
        if y > 350.0 {
            return None;
        }
        let e2 = (-2.0 * y).exp();
        let denom = 1.0 + e2;
        let w = 2.0 * HALF_PI * ch * e2 / (denom * denom);
        if w == 0.0 {
            return None;
        }
        let v_neg = e2 / denom;
        let omv_neg = 1.0 / denom;
        let val = w * (f(v_neg, omv_neg) + f(omv_neg, v_neg));
        Some(val)
    };

    // Level 0: h = 0.125
    let mut sum = f(0.5, 0.5) * (0.5 * HALF_PI);
    if !sum.is_finite() {
        return Err(FORECAST_OVERFLOW);
    }
    let mut m = 1usize;
    while m <= 64 {
        let Some(term) = eval_pair(m as f64 * h, &mut f) else {
            break;
        };
        if !term.is_finite() {
            return Err(FORECAST_OVERFLOW);
        }
        sum += term;
        if sum > 0.0 && m > 8 && term.abs() <= 1e-16 * sum.abs() {
            break;
        }
        m += 1;
    }
    let mut prev = sum * h;

    // Refine up to 4 halvings (h = 0.0625, 0.03125, 0.015625, 0.0078125)
    for level in 0..4 {
        h *= 0.5;
        let mut odd_sum = 0.0;
        let mut idx = 1usize;
        while idx <= 1024 {
            let Some(term) = eval_pair(idx as f64 * h, &mut f) else {
                break;
            };
            if !term.is_finite() {
                return Err(FORECAST_OVERFLOW);
            }
            odd_sum += term;
            let tot_est = sum.abs() + odd_sum.abs();
            if tot_est > 0.0 && idx as f64 * h > 1.0 && term.abs() <= 1e-16 * tot_est {
                break;
            }
            idx += 2;
        }
        sum += odd_sum;
        let cur = sum * h;
        if !cur.is_finite() {
            return Err(FORECAST_OVERFLOW);
        }
        let ref_scale = cur.abs().max(scale_floor);
        if ref_scale > 0.0 && (cur - prev).abs() <= 1e-12 * ref_scale {
            return Ok(cur);
        }
        if cur == 0.0 && prev == 0.0 && level == 3 {
            return Ok(0.0);
        }
        prev = cur;
    }
    Err(FORECAST_PRECISION)
}

#[derive(Clone, Copy)]
enum QuadInterval {
    LeftLin(f64),
    LeftPow(f64),
    RightLin(f64),
    RightPow(f64),
    RightLogQ(f64, f64),
    Mid(f64, f64),
}

impl QuadInterval {
    fn midpoint_p(self) -> f64 {
        match self {
            Self::LeftLin(x1) | Self::LeftPow(x1) => 0.5 * x1,
            Self::RightLin(qm) | Self::RightPow(qm) => 1.0 - 0.5 * qm,
            Self::RightLogQ(q0, qm) => 1.0 - 0.5 * (q0 + qm),
            Self::Mid(l, r) => 0.5 * (l + r),
        }
    }
}

/// Route 2: Pole-free 1D Beta integral over dropout probability `p in (0, 1)`.
///
/// Partitions `(0, 1)` at both the `f_j` transition scale `p_f = k / (s * u)` and
/// the Beta distribution's active support (`mu +/- c * sd` for concentrated unimodal
/// densities, `1 / bx` and `20 / bx` for `a <= 2`, and `1 - 1 / a` and `1 - 20 / a`
/// for `bx <= 2`). For `a < 1` or `bx < 1`, integrates the asymptotic endpoint cap
/// analytically and the remaining interval in log space; for wide interior intervals
/// (`R / L > 4`), integrates in `ln p`; for narrow intervals, integrates linearly.
fn expected_phase_j_quadrature(
    k: u32,
    j: u32,
    s: f64,
    u: f64,
    a: f64,
    bx: f64,
) -> Result<f64, Error> {
    let k_f = f64::from(k);
    let abx = a + bx;
    let mu = a / abx;
    let one_minus_mu = bx / abx;
    let sd = (mu * one_minus_mu / (abx + 1.0)).sqrt();
    let log_norm = ln_beta_accurate(a, bx);

    // Precompute analytical peak constant when both shapes >= 20 so (a-1)*ln(p) + (bx-1)*ln(q) - log_norm
    // avoids subtracting large O(a + bx) terms near the Beta mode.
    let c_peak_stirling = if a >= 20.0 && bx >= 20.0 {
        let half_ln_2pi = 0.5 * (2.0 * PI).ln();
        Some(
            -half_ln_2pi + 0.5 * abx.ln()
                - 0.5 * mu.ln()
                - 0.5 * one_minus_mu.ln()
                - (stirling_remainder(a) + stirling_remainder(bx) - stirling_remainder(abx)),
        )
    } else {
        None
    };

    let log_beta_pdf = |p: f64, q: f64, log_p: f64, log_q: f64| -> f64 {
        if let Some(c_peak) = c_peak_stirling {
            let dp = (p - mu) / mu;
            let dq = (q - one_minus_mu) / one_minus_mu;
            let ln_p_over_mu = if dp.abs() < 0.25 {
                dp.ln_1p()
            } else {
                log_p - mu.ln()
            };
            let ln_q_over_omu = if dq.abs() < 0.25 {
                dq.ln_1p()
            } else {
                log_q - one_minus_mu.ln()
            };
            c_peak + (a - 1.0) * ln_p_over_mu + (bx - 1.0) * ln_q_over_omu
        } else {
            (a - 1.0) * log_p + (bx - 1.0) * log_q - log_norm
        }
    };

    // Precompute conjugate-paired roots of unity for ell = 1..=k/2.
    let half_k = (k / 2) as usize;
    let mut angles = [(0.0_f64, 0.0_f64, 0.0_f64); (MAX_K / 2) as usize];
    for ell in 1..=half_k {
        let theta = 2.0 * PI * (ell as f64) / k_f;
        let mult = if k & 1 == 0 && ell == half_k {
            1.0
        } else {
            2.0
        };
        angles[ell - 1] = (theta.cos(), theta.sin(), mult);
    }

    let f_j = |p: f64, q: f64| -> f64 {
        if k == 1 {
            if p == 0.0 {
                return s * u;
            }
            return -(-s * (u * p).ln_1p()).exp_m1() / p;
        }
        if p == 0.0 {
            let mut acc = s * u / k_f;
            for &(cth, sth, mult) in &angles[..half_k] {
                let w = (cth, sth);
                let omw = (1.0 - cth, -sth);
                let num = c_mul(c_pow_u32(w, j + 1), one_minus_complex_power(u, omw, s));
                let val = c_div(num, (k_f * omw.0, k_f * omw.1));
                acc += mult * val.0;
            }
            return acc;
        }
        if q < SMALL_Q_THRESHOLD {
            return f_j_small_q(k, j, s, u, q);
        }
        let log_q = if p < 0.5 { (-p).ln_1p() } else { q.ln() };
        let zeta = (log_q / k_f).exp();
        let dz = -(log_q / k_f).exp_m1();
        let term0 =
            (zeta.powi((j + 1) as i32) / (k_f * q)) * (-(-s * (u * dz).ln_1p()).exp_m1()) / dz;
        let mut acc = term0;
        for &(cth, sth, mult) in &angles[..half_k] {
            let zw = (zeta * cth, zeta * sth);
            let omzw = (1.0 - zw.0, -zw.1);
            let num = c_mul(c_pow_u32(zw, j + 1), one_minus_complex_power(u, omzw, s));
            let den = (k_f * q * omzw.0, k_f * q * omzw.1);
            let val = c_div(num, den);
            acc += mult * val.0;
        }
        acc
    };

    // Build sorted breakpoints in (0, 1).
    let mut raw_pts = Vec::with_capacity(16);
    raw_pts.push(0.5);
    let pf = k_f / (s * u).max(1.0);
    // Resolve the change of scale at one expected dropout. A fixed
    // minimum breakpoint can hide the entire transition inside the
    // constant endpoint approximation.
    if !pf.is_normal() {
        return Err(FORECAST_PRECISION);
    }
    if pf < 1.0 - 1e-15 {
        raw_pts.push(pf);
        // Keep the transition visible to the coarsest quadrature nodes
        // even when a log interval spans hundreds of decades.
        let mut next = pf * 1e16;
        while next < 0.5 {
            raw_pts.push(next);
            next *= 1e16;
        }
    }
    if a <= 2.0 {
        for mult in [1.0, 20.0] {
            let v = mult / bx;
            if v > 1e-280 && v < 0.5 {
                raw_pts.push(v);
            }
        }
    }
    if bx <= 2.0 {
        for mult in [1.0, 20.0] {
            let q_pt = mult / a;
            if q_pt > 1e-15 && q_pt < 0.5 {
                raw_pts.push(1.0 - q_pt);
            }
        }
    }
    if a > 1.0 && bx > 1.0 {
        for c in [-12.0, -4.0, 0.0, 4.0, 12.0] {
            let v = mu + c * sd;
            if v > 1e-280 && v < 1.0 - 1e-15 {
                raw_pts.push(v);
            }
        }
    }
    raw_pts.sort_unstable_by(f64::total_cmp);
    let mut pts = Vec::with_capacity(raw_pts.len());
    for pt in raw_pts {
        if pts
            .last()
            .is_none_or(|&prev| pt - prev > 1e-12 * pt.max(1e-300))
        {
            pts.push(pt);
        }
    }

    let mut total = 0.0;
    let mut intervals = Vec::with_capacity(pts.len() + 2);

    // Left endpoint [0, pts[0]]: analytical cap when a < 1, linear when a >= 1.
    let x1 = pts[0];
    if a < 1.0 {
        let p0 = (0.25 * x1).min(1e-16 / bx.max(s * u / k_f).max(1.0));
        if p0 == 0.0 {
            return Err(FORECAST_PRECISION);
        }
        if p0 < x1 {
            let wl0 = a * p0.ln() - a.ln() - log_norm;
            if wl0 > -745.0 {
                let cap = f_j(0.0, 1.0) * wl0.exp();
                if !cap.is_finite() {
                    return Err(FORECAST_OVERFLOW);
                }
                total += cap;
            }
            intervals.push(QuadInterval::Mid(p0, x1));
        } else {
            intervals.push(QuadInterval::LeftPow(x1));
        }
    } else {
        intervals.push(QuadInterval::LeftLin(x1));
    }

    for pair in pts.windows(2) {
        intervals.push(QuadInterval::Mid(pair[0], pair[1]));
    }

    // Right endpoint [pts[last], 1]: analytical cap when bx < 1, linear when bx >= 1.
    let qm = 1.0 - *pts.last().unwrap();
    if bx < 1.0 {
        let q0 = (0.25 * qm).min(1e-16 / a.max(1.0)).max(1e-290);
        if q0 < qm {
            let wl0 = bx * q0.ln() - bx.ln() - log_norm;
            if wl0 > -745.0 {
                let cap = f_j(1.0, 0.0) * wl0.exp();
                if !cap.is_finite() {
                    return Err(FORECAST_OVERFLOW);
                }
                total += cap;
            }
            intervals.push(QuadInterval::RightLogQ(q0, qm));
        } else {
            intervals.push(QuadInterval::RightPow(qm));
        }
    } else {
        intervals.push(QuadInterval::RightLin(qm));
    }

    // Evaluate intervals nearest the Beta mean first so `total` provides `scale_floor`
    // for negligible distant tails.
    intervals.sort_by(|lhs, rhs| {
        (lhs.midpoint_p() - mu)
            .abs()
            .total_cmp(&(rhs.midpoint_p() - mu).abs())
    });

    for interval in intervals {
        let piece = match interval {
            QuadInterval::LeftLin(x1) => adaptive_tanh_sinh_01(
                |v, _omv| {
                    let p = x1 * v;
                    if p == 0.0 {
                        return 0.0;
                    }
                    let q = 1.0 - p;
                    let log_q = if p < 0.5 { (-p).ln_1p() } else { q.ln() };
                    let wl = log_beta_pdf(p, q, p.ln(), log_q);
                    if wl < -745.0 {
                        0.0
                    } else {
                        f_j(p, q) * wl.exp() * x1
                    }
                },
                total,
            )?,
            QuadInterval::LeftPow(x1) => {
                let ln_x1 = x1.ln();
                let c_left = a * ln_x1 - a.ln() - log_norm;
                adaptive_tanh_sinh_01(
                    |v, omv| {
                        let log_v = if v < 0.5 { v.ln() } else { (-omv).ln_1p() };
                        let log_p = ln_x1 + log_v / a;
                        let (p, q, log_q) = if log_p < -740.0 {
                            (0.0, 1.0, 0.0)
                        } else {
                            let p = log_p.exp();
                            let q = 1.0 - p;
                            let log_q = if p < 0.5 { (-p).ln_1p() } else { q.ln() };
                            (p, q, log_q)
                        };
                        let wl = c_left + (bx - 1.0) * log_q;
                        if wl < -745.0 {
                            0.0
                        } else {
                            f_j(p, q) * wl.exp()
                        }
                    },
                    total,
                )?
            }
            QuadInterval::RightLin(qm) => adaptive_tanh_sinh_01(
                |v, _omv| {
                    let q = qm * v;
                    if q == 0.0 {
                        return 0.0;
                    }
                    let p = 1.0 - q;
                    let log_p = if q < 0.5 { (-q).ln_1p() } else { p.ln() };
                    let wl = log_beta_pdf(p, q, log_p, q.ln());
                    if wl < -745.0 {
                        0.0
                    } else {
                        f_j(p, q) * wl.exp() * qm
                    }
                },
                total,
            )?,
            QuadInterval::RightPow(qm) => {
                let ln_qm = qm.ln();
                let c_right = bx * ln_qm - bx.ln() - log_norm;
                adaptive_tanh_sinh_01(
                    |v, omv| {
                        let log_v = if v < 0.5 { v.ln() } else { (-omv).ln_1p() };
                        let log_q = ln_qm + log_v / bx;
                        let (p, q, log_p) = if log_q < -700.0 {
                            (1.0, 0.0, 0.0)
                        } else {
                            let q = log_q.exp();
                            let p = 1.0 - q;
                            let log_p = if q < 0.5 { (-q).ln_1p() } else { p.ln() };
                            (p, q, log_p)
                        };
                        let wl = c_right + (a - 1.0) * log_p;
                        if wl < -745.0 {
                            0.0
                        } else {
                            f_j(p, q) * wl.exp()
                        }
                    },
                    total,
                )?
            }
            QuadInterval::RightLogQ(q0, qm) => {
                let ln_q0 = q0.ln();
                let ln_ratio = (qm / q0).ln();
                adaptive_tanh_sinh_01(
                    |v, _omv| {
                        let log_q = ln_q0 + v * ln_ratio;
                        let q = log_q.exp();
                        let p = 1.0 - q;
                        let log_p = if q < 0.5 { (-q).ln_1p() } else { p.ln() };
                        let wl = bx * log_q + (a - 1.0) * log_p - log_norm;
                        if wl < -745.0 {
                            0.0
                        } else {
                            f_j(p, q) * wl.exp() * ln_ratio
                        }
                    },
                    total,
                )?
            }
            QuadInterval::Mid(l, r) => {
                if r / l > 4.0 {
                    let ln_l = l.ln();
                    let ln_ratio = r.ln() - ln_l;
                    adaptive_tanh_sinh_01(
                        |v, _omv| {
                            let log_p = ln_l + v * ln_ratio;
                            let p = log_p.exp();
                            let q = 1.0 - p;
                            let log_q = if p < 0.5 { (-p).ln_1p() } else { q.ln() };
                            let wl = log_beta_pdf(p, q, log_p, log_q) + log_p;
                            if wl < -745.0 {
                                0.0
                            } else {
                                f_j(p, q) * wl.exp() * ln_ratio
                            }
                        },
                        total,
                    )?
                } else {
                    let width = r - l;
                    let one_minus_r = 1.0 - r;
                    adaptive_tanh_sinh_01(
                        |v, omv| {
                            let p = l + width * v;
                            let q = one_minus_r + width * omv;
                            let log_p = if p < 0.5 { p.ln() } else { (-q).ln_1p() };
                            let log_q = if p < 0.5 { (-p).ln_1p() } else { q.ln() };
                            let wl = log_beta_pdf(p, q, log_p, log_q);
                            if wl < -745.0 {
                                0.0
                            } else {
                                f_j(p, q) * wl.exp() * width
                            }
                        },
                        total,
                    )?
                }
            }
        };
        total += piece;
        if !total.is_finite() {
            return Err(FORECAST_OVERFLOW);
        }
    }

    if total > 0.0 && total.is_finite() {
        Ok(total)
    } else if !total.is_finite() {
        Err(FORECAST_OVERFLOW)
    } else {
        Err(FORECAST_PRECISION)
    }
}

/// Deduplicated scaled history with `x == 0` for fast Nelder-Mead evaluation.
struct PooledZero {
    t: f64,
    weight: f64,
}

/// Deduplicated scaled history with `x > 0` for fast Nelder-Mead evaluation.
struct PooledPositive {
    x: u32,
    tx: f64,
    t: f64,
    dt: f64,
    weight: f64,
}

struct PooledScaled {
    zeros: Vec<PooledZero>,
    positives: Vec<PooledPositive>,
    inv_n: f64,
}

fn pool_scaled(scaled: &[CustomerHistory]) -> PooledScaled {
    let mut keys: Vec<(u32, u64, u64, f64, f64)> = scaled
        .iter()
        .map(|h| (h.x, h.tx.to_bits(), h.t.to_bits(), h.tx, h.t))
        .collect();
    keys.sort_unstable_by_key(|&(x, txb, tb, _, _)| (x, txb, tb));

    let mut zeros = Vec::new();
    let mut positives = Vec::new();
    let mut i = 0;
    while i < keys.len() {
        let (x, txb, tb, tx, t) = keys[i];
        let mut count = 1usize;
        i += 1;
        while i < keys.len() && keys[i].0 == x && keys[i].1 == txb && keys[i].2 == tb {
            count += 1;
            i += 1;
        }
        let weight = count as f64;
        if x == 0 {
            zeros.push(PooledZero { t, weight });
        } else {
            positives.push(PooledPositive {
                x,
                tx,
                t,
                dt: t - tx,
                weight,
            });
        }
    }

    PooledScaled {
        zeros,
        positives,
        inv_n: 1.0 / (scaled.len() as f64),
    }
}

/// Rough times of one history of [`mean_neg_ll_scaled`] in nanoseconds, for `k = 1` and with the survival of an
/// Erlang gap for larger `k`. They only decide how many threads a sum starts.
const ROW_COST: u64 = 50;
const SURVIVAL_ROW_COST: u64 = 150;

/// Evaluate mean negative log-likelihood (excluding the `params`-independent
/// data prefactor) on pooled time-rescaled histories for fast optimization.
fn mean_neg_ll_scaled(
    k: u32,
    pooled: &PooledScaled,
    params_log: [f64; 4],
    max_x: usize,
    r_cache: &mut [f64],
    beta_cache: &mut [f64],
    ln_b_cache: &mut [f64],
) -> f64 {
    let r = params_log[0].exp();
    let alpha = params_log[1].exp();
    let a = params_log[2].exp();
    let b = params_log[3].exp();
    let ab = a + b;
    if !r.is_finite() || !alpha.is_finite() || !a.is_finite() || !b.is_finite() || !ab.is_finite() {
        return f64::INFINITY;
    }

    // Populate caches for x = 0..=max_x
    r_cache[0] = 0.0;
    beta_cache[0] = 0.0;
    ln_b_cache[0] = 0.0;
    let k_u64 = u64::from(k);
    for x in 1..=max_x {
        let mut step_r = 0.0;
        let base_kx = (x as u64 - 1) * k_u64;
        for m in 0..k_u64 {
            step_r += (r + (base_kx + m) as f64).ln();
        }
        r_cache[x] = r_cache[x - 1] + step_r;
        let xm1 = (x - 1) as f64;
        let ln_b_xm1 = (b + xm1).ln();
        ln_b_cache[x] = ln_b_xm1;
        beta_cache[x] = beta_cache[x - 1] + ln_b_xm1 - (ab + xm1).ln();
    }

    let (r_cache, beta_cache, ln_b_cache) = (&*r_cache, &*beta_cache, &*ln_b_cache);
    let ln_a = a.ln();
    let mut sum = 0.0;
    if k == 1 {
        let rows = &pooled.zeros;
        let value = |i: usize| {
            let h = &rows[i];
            let alpha_plus_t = alpha + h.t;
            if !alpha_plus_t.is_finite() {
                return Err(());
            }
            let ll = r * neg_ln_one_plus_ratio(h.t, alpha);
            if !ll.is_finite() {
                return Err(());
            }
            Ok(ll)
        };
        if parallel::try_fold(rows.len(), ROW_COST, value, |i, ll| {
            sum += rows[i].weight * ll
        })
        .is_err()
        {
            return f64::INFINITY;
        }
        let rows = &pooled.positives;
        let value = |i: usize| {
            let h = &rows[i];
            let alpha_plus_t = alpha + h.t;
            if !alpha_plus_t.is_finite() {
                return Err(());
            }
            let x_usize = h.x as usize;
            let kx_f = f64::from(h.x);
            let r_plus_kx = r + kx_f;
            let alpha_plus_tx = alpha + h.tx;
            let (ln_r_ratio, ln_b_ratio, ln_b_xm1) = if x_usize <= max_x {
                (r_cache[x_usize], beta_cache[x_usize], ln_b_cache[x_usize])
            } else {
                (
                    ln_rising_factorial(r, u64::from(h.x)),
                    ln_beta_dropout_ratio(a, b, h.x),
                    (b + f64::from(h.x - 1)).ln(),
                )
            };
            let time_common = r * neg_ln_one_plus_ratio(h.tx, alpha) - kx_f * alpha_plus_tx.ln();
            let t_alive = -r_plus_kx * ln_one_plus_ratio(h.dt, alpha_plus_tx);
            let t_dead = ln_a - ln_b_xm1;
            let ll = ln_r_ratio + ln_b_ratio + time_common + log_add_exp(t_alive, t_dead);
            if !ll.is_finite() {
                return Err(());
            }
            Ok(ll)
        };
        if parallel::try_fold(rows.len(), ROW_COST, value, |i, ll| {
            sum += rows[i].weight * ll
        })
        .is_err()
        {
            return f64::INFINITY;
        }
    } else {
        let rows = &pooled.zeros;
        let value = |i: usize| {
            let h = &rows[i];
            let alpha_plus_t = alpha + h.t;
            if !alpha_plus_t.is_finite() {
                return Err(());
            }
            let u = h.t / alpha_plus_t;
            let ln_sk = erlang_survival_log(k, r, u);
            let ll = r * neg_ln_one_plus_ratio(h.t, alpha) + ln_sk;
            if !ll.is_finite() {
                return Err(());
            }
            Ok(ll)
        };
        if parallel::try_fold(rows.len(), SURVIVAL_ROW_COST, value, |i, ll| {
            sum += rows[i].weight * ll
        })
        .is_err()
        {
            return f64::INFINITY;
        }
        let rows = &pooled.positives;
        let value = |i: usize| {
            let h = &rows[i];
            let alpha_plus_t = alpha + h.t;
            if !alpha_plus_t.is_finite() {
                return Err(());
            }
            let x_usize = h.x as usize;
            let kx = k_u64 * u64::from(h.x);
            let kx_f = kx as f64;
            let r_plus_kx = r + kx_f;
            let alpha_plus_tx = alpha + h.tx;
            let (ln_r_ratio, ln_b_ratio, ln_b_xm1) = if x_usize <= max_x {
                (r_cache[x_usize], beta_cache[x_usize], ln_b_cache[x_usize])
            } else {
                (
                    ln_rising_factorial(r, kx),
                    ln_beta_dropout_ratio(a, b, h.x),
                    (b + f64::from(h.x - 1)).ln(),
                )
            };
            let time_common = r * neg_ln_one_plus_ratio(h.tx, alpha) - kx_f * alpha_plus_tx.ln();
            let u = h.dt / alpha_plus_t;
            let ln_sk = erlang_survival_log(k, r_plus_kx, u);
            let t_alive = -r_plus_kx * ln_one_plus_ratio(h.dt, alpha_plus_tx) + ln_sk;
            let t_dead = ln_a - ln_b_xm1;
            let ll = ln_r_ratio + ln_b_ratio + time_common + log_add_exp(t_alive, t_dead);
            if !ll.is_finite() {
                return Err(());
            }
            Ok(ll)
        };
        if parallel::try_fold(rows.len(), SURVIVAL_ROW_COST, value, |i, ll| {
            sum += rows[i].weight * ll
        })
        .is_err()
        {
            return f64::INFINITY;
        }
    }
    -(sum * pooled.inv_n)
}

/// Fit the BG/CNBD-k model to `customers` for a fixed Erlang regularity `k` by
/// maximum likelihood estimation.
///
/// Rescales observation times by the pooled repeat-purchase gap `sum(tx) / sum(x)`
/// before running multi-start bounded Nelder-Mead in `(ln r, ln alpha, ln a, ln b)`
/// over `[-12, 16]^4`. A second search starts near the limits of the model: customers who all buy alike or hardly at
/// all, and dropout that never comes, is alike for all, or takes some customers at once. The higher end wins. A still
/// higher point can remain, mostly near such a limit. The fit then maps `alpha` back to the caller's time unit and
/// evaluates the cohort log-likelihood on `customers`.
///
/// The last purchase is [compared as stored](crate#numbers-as-stored) with the end of the
/// observation.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `k == 0`,
/// `customers` is empty, or any customer history is invalid;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `k > MAX_K` or
/// `customers.len() > MAX_CUSTOMERS`;
/// [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if no customer has three or more
/// repeat purchases, or two with the last before the end of the observation (the likelihood then depends on `a` and `b`
/// at most through `a / b`, and the forecast on both); and
/// [`ErrorKind::LikelihoodNotComputable`](crate::ErrorKind::LikelihoodNotComputable)
/// or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the optimizer
/// finds no finite likelihood or the final parameters overflow.
pub fn fit(customers: &[CustomerHistory], k: u32) -> Result<BgCnbdKFit, Error> {
    validate_k(k)?;
    validate_customers(customers)?;

    let mut sum_tx = 0.0;
    let mut sum_x: u64 = 0;
    let mut max_x: u32 = 0;
    for h in customers {
        if h.x > 0 {
            sum_tx += h.tx;
            sum_x = sum_x.saturating_add(u64::from(h.x));
            if h.x > max_x {
                max_x = h.x;
            }
        }
    }
    if sum_x == 0 {
        return Err(NO_REPEATS_NOT_IDENTIFIED);
    }

    if !identifies_dropout(customers) {
        return Err(DROPOUT_NOT_IDENTIFIED);
    }

    let raw_scale = sum_tx / (sum_x as f64);
    let scale = if raw_scale.is_finite() && raw_scale > 0.0 {
        let candidate_scaled_ok = customers.iter().all(|h| {
            let st = h.t / raw_scale;
            let stx = h.tx / raw_scale;
            st.is_finite() && st > 0.0 && stx.is_finite() && stx <= st && (h.x == 0 || stx > 0.0)
        });
        if candidate_scaled_ok
            && (SEARCH_BOUNDS.0.exp() * raw_scale).is_normal()
            && (SEARCH_BOUNDS.1.exp() * raw_scale).is_normal()
        {
            raw_scale
        } else {
            1.0
        }
    } else {
        1.0
    };

    let scaled: Vec<CustomerHistory> = if scale == 1.0 {
        customers.to_vec()
    } else {
        customers
            .iter()
            .map(|h| CustomerHistory {
                x: h.x,
                tx: h.tx / scale,
                t: h.t / scale,
            })
            .collect()
    };

    let mut obs_ages: Vec<f64> = scaled.iter().map(|h| h.t).collect();
    obs_ages.sort_unstable_by(f64::total_cmp);
    let med_t = if obs_ages.len() % 2 == 1 {
        obs_ages[obs_ages.len() / 2]
    } else {
        0.5 * (obs_ages[obs_ages.len() / 2 - 1] + obs_ages[obs_ages.len() / 2])
    };

    let pooled = pool_scaled(&scaled);

    let ln_k = f64::from(k).ln();
    let ln_med = med_t.ln().clamp(-8.0, 12.0);
    let clamp_start = |v: [f64; 4]| v.map(|c| c.clamp(-11.0, 15.0));

    let starts: [[f64; 4]; 8] = [
        clamp_start([0.0, -ln_k, 0.0, 0.0]),
        clamp_start([-0.7, -0.7 - ln_k, -0.5, 0.7]),
        clamp_start([0.7, 0.7 - ln_k, 0.0, 1.1]),
        clamp_start([-1.4, ln_med - ln_k, -0.2, 0.9]),
        clamp_start([1.4, 1.4 - ln_k, -1.0, 1.5]),
        clamp_start([0.0, ln_med - ln_k, 0.7, 0.7]),
        clamp_start([-0.3, -0.3 - ln_k, -2.5, 2.5]),
        clamp_start([2.3, 2.3 - ln_k, 0.5, 2.0]),
    ];

    let cache_max_x = (max_x as usize).min(512);
    let caches = || std::array::from_fn::<_, 3, _>(|_| vec![0.0; cache_max_x + 1]);
    let row_cost = if k == 1 { ROW_COST } else { SURVIVAL_ROW_COST };
    let search = |starts: &[[f64; 4]]| {
        parallel::minimize(
            starts,
            SEARCH_BOUNDS,
            row_cost.saturating_mul(200 * (pooled.zeros.len() + pooled.positives.len()) as u64),
            caches,
            |[r_cache, beta_cache, ln_b_cache], z| {
                mean_neg_ll_scaled(k, &pooled, z, cache_max_x, r_cache, beta_cache, ln_b_cache)
            },
        )
        .solution
    };
    let first = search(&starts);
    // In the scaled time a gap between purchases is 1 on average, and it has `k` phases.
    let second = search(&limit_starts(ln_k - (raw_scale / scale).ln()));
    let solution = if second.cost < first.cost - KEEP_MARGIN * (1.0 + first.cost.abs()) {
        second
    } else {
        first
    };

    if !solution.cost.is_finite() {
        return Err(FIT_LIKELIHOOD_FAILED);
    }

    let r = solution.x[0].exp();
    let alpha = solution.x[1].exp() * scale;
    let a = solution.x[2].exp();
    let b = solution.x[3].exp();
    let params = BgCnbdKParams::new(k, r, alpha, a, b)?;
    let ll = log_likelihood(&params, customers)?;
    fit_result(params, ll, customers.len(), solution.converged)
}

/// Whether the likelihood depends on the dropout shapes other than through `a / b`.
///
/// `a` and `b` enter the likelihood of a customer as in [`crate::bgnbd`], for every `k`: through the mean over
/// `p ~ Beta(a, b)` of `(1 - p)^x`, active, and of `p (1 - p)^(x - 1)`, lost at the last purchase. Without a repeat
/// purchase neither enters. For `x = 1` they are `b / (a + b)` and `a / (a + b)`. For `x = 2` and `tx = t` the time
/// factors of the two are the same, since the survival sum `S_k(s, 0)` is 1, and they add up to the mean of `1 - p`.
/// Any other customer brings in a mean of a second power of `p`, which changes with `a + b` at the same `a / b`.
fn identifies_dropout(customers: &[CustomerHistory]) -> bool {
    customers
        .iter()
        .any(|h| h.x >= 3 || (h.x == 2 && h.tx < h.t))
}

/// Starts of the second search, for a mean purchase rate `e^ln_rate`: each limit of the purchase rates (alike, or most
/// customers hardly buying) with each limit of the dropout (nobody quits, everybody alike, a large or small share that quits at once,
/// nearly all quit).
fn limit_starts(ln_rate: f64) -> [[f64; 4]; 15] {
    const SPREADS: [f64; 3] = [-1.5, 1.0, 5.0];
    const DROPOUTS: [[f64; 2]; 5] = [
        [-4.0, 1.0],
        [3.0, 4.0],
        [-3.0, -2.5],
        [-6.0, -4.0],
        [2.0, -1.0],
    ];
    std::array::from_fn(|i| {
        let (ln_r, [ln_a, ln_b]) = (SPREADS[i / 5], DROPOUTS[i % 5]);
        [ln_r, ln_r - ln_rate, ln_a, ln_b].map(|v| v.clamp(-11.0, 15.0))
    })
}

fn fit_result(
    params: BgCnbdKParams,
    ll: f64,
    count: usize,
    converged: bool,
) -> Result<BgCnbdKFit, Error> {
    let n = count as f64;
    let aic = 8.0 - 2.0 * ll;
    let bic = 4.0 * n.ln() - 2.0 * ll;
    if !aic.is_finite() || !bic.is_finite() {
        return Err(LIKELIHOOD_OVERFLOW);
    }

    Ok(BgCnbdKFit {
        params,
        log_likelihood: ll,
        aic,
        bic,
        converged,
    })
}

/// Fit the BG/CNBD-k model across every regularity candidate in `k_candidates` and
/// return the fit with the highest observed path log-likelihood (equivalently lowest AIC
/// and lowest BIC).
///
/// Pass one `sum_log_gaps` per customer in the same order. Sum natural logs
/// of the `x` positive gaps from acquisition through the last repeat, in the
/// units of `tx`. Exclude the censored time after the last purchase. Use 0
/// for no repeats. For example, purchases at ages 0, 2, 5 give `ln(2) + ln(3)`.
/// The reported likelihood, AIC and BIC use these paths. Compare only with
/// other path fits on the same data.
///
/// Duplicate values in `k_candidates` are fitted once. Ties in log-likelihood are
/// broken in favor of the smaller `k` (preferring the simpler timing law).
///
/// The last purchase is [compared as stored](crate#numbers-as-stored) with the end of the
/// observation.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
/// `k_candidates` or `customers` is empty, if any candidate is `0`, or if any
/// customer history is invalid, or the log sums are missing, nonfinite or
/// inconsistent with the counts and ages; [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit)
/// if any candidate exceeds `MAX_K` or `customers.len() > MAX_CUSTOMERS`; and
/// propagates any estimation error from [`fit`].
pub fn fit_selecting_k(
    customers: &[CustomerHistory],
    k_candidates: &[u32],
    sum_log_gaps: &[f64],
) -> Result<BgCnbdKFit, Error> {
    if k_candidates.is_empty() {
        return Err(EMPTY_K_CANDIDATES);
    }
    for &k in k_candidates {
        validate_k(k)?;
    }
    validate_customers(customers)?;

    if sum_log_gaps.len() != customers.len() {
        return Err(Error::invalid(
            "bgcnbdk: expected one log gap sum per customer",
        ));
    }
    for (h, &logs) in customers.iter().zip(sum_log_gaps) {
        let x = f64::from(h.x);
        // AM-GM bounds the product at fixed tx. Allow rounding of the sum.
        let upper = if h.x == 0 {
            0.0
        } else {
            x * (h.tx.ln() - x.ln())
        };
        let slack = 1e-12 * (x + upper.abs());
        if !logs.is_finite()
            || logs > upper + slack
            || (h.x <= 1 && logs < upper - slack)
            || logs < x * f64::from_bits(1).ln() - slack
        {
            return Err(Error::invalid("bgcnbdk: invalid sum of log purchase gaps"));
        }
    }

    let mut unique_k: Vec<u32> = k_candidates.to_vec();
    unique_k.sort_unstable();
    unique_k.dedup();

    let mut best: Option<BgCnbdKFit> = None;
    for k in unique_k {
        let fixed = fit(customers, k)?;
        let ll = cohort_likelihood(&fixed.params, customers, Some(sum_log_gaps))?;
        let candidate = fit_result(fixed.params, ll, customers.len(), fixed.converged)?;
        let replace = match best {
            None => true,
            Some(ref current) => candidate.log_likelihood > current.log_likelihood,
        };
        if replace {
            best = Some(candidate);
        }
    }

    best.ok_or(FIT_LIKELIHOOD_FAILED)
}

#[test]
fn refinement_continues_past_an_interior_zero() {
    // At the first odd refinement point, both evaluations of this
    // polynomial vanish. Its integral is 1/30 - c/3 + c² because
    // the integrals of x(1-x) and x²(1-x)² are 1/6 and 1/30.
    let t = 1.0_f64 / 16.0;
    let e = (-PI * t.sinh()).exp();
    let c = e / (1. + e).powi(2);
    let value = adaptive_tanh_sinh_01(|x, complement| (x * complement - c).powi(2), 0.).unwrap();
    let integral = 1. / 30. - c / 3. + c * c;
    assert!((value - integral).abs() < 1e-13, "{value} vs {integral}");
}
