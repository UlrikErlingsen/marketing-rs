// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Conditional logit discrete-choice estimation, marginal willingness to pay (WTP),
//! Good/Better/Best price-tier evaluation, and aggregate Choice-Based Conjoint (CBC).
//!
//! Implements McFadden's (1974) conditional logit maximum-likelihood model over `N` choice
//! tasks with variable alternative sets `B_n` (`J_n >= 2`), supporting both individual
//! choice tasks (`R_n = 1`) and aggregated repeated choice counts (`R_n = sum_j S_{jn} > 0`):
//!
//! `P_{jn}(theta) = exp(z_{jn}' theta) / sum_{l = 1}^{J_n} exp(z_{ln}' theta)` (eq. 16),
//!
//! maximizing the concave multinomial kernel log-likelihood
//! `L(theta) = sum_{n=1}^N sum_{j=1}^{J_n} S_{jn} ln P_{jn}(theta)` (eq. 18) via damped
//! Newton-Raphson steps using the analytical score (eq. 19) and Fisher information matrix
//! (eq. 20), factored with the crate's checked Cholesky solver.
//!
//! From a linear-in-price specification `V_j = x_j' beta + gamma * p_j` (`gamma < 0`),
//! marginal willingness to pay for feature `k` is `WTP_k = -beta_k / gamma`, and a
//! candidate menu of price tiers (such as Good/Better/Best alongside a no-purchase outside
//! option) yields expected contribution `sum_j (p_j - c_j) P_j`.
//!
//! # Source
//!
//! D. McFadden (1974), "Conditional Logit Analysis of Qualitative Choice Behavior," in
//! P. Zarembka (ed.), *Frontiers in Econometrics*, Academic Press, pp. 105–142
//! (author reprint `https://eml.berkeley.edu/reprints/mcfadden/zarembka.pdf`, eq. 12 p. 110;
//! eq. 16 p. 113; footnote 6 p. 114; eqs. 17–20 p. 115).
//!
//! # Examples
//!
//! ```
//! use marketing::discrete_choice::{
//!     ChoiceAlternative, ChoiceTask, MarginalWtpInput, PriceTiersInput, TierSpec,
//!     evaluate_price_tiers, fit_conditional_logit, marginal_wtp,
//! };
//!
//! assert!(
//!     (marginal_wtp(&MarginalWtpInput {
//!         feature_coef: 2.0,
//!         price_coef: -0.5,
//!     })? - 4.0)
//!         .abs()
//!         < 1e-12
//! );
//!
//! let menu = evaluate_price_tiers(&PriceTiersInput {
//!     tiers: &[
//!         TierSpec { utility: 0.0, price: 5.0, unit_cost: 3.0 },
//!         TierSpec { utility: 2.0_f64.ln(), price: 8.0, unit_cost: 5.0 },
//!         TierSpec { utility: 4.0_f64.ln(), price: 11.0, unit_cost: 7.0 },
//!     ],
//!     outside_utility: Some(0.0),
//! })?;
//! assert!((menu.expected_contribution - 3.0).abs() < 1e-12);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::bgbb::dd::{self, Dd};
use crate::close_fit::has_no_sign_after_search;
use crate::exact_sum::{ExactSum, exact_mean};
use crate::products::Products;
use crate::saved::{ROUNDING, agrees, probability, ratio_agrees};
use crate::{Error, cholesky};
use statrs::function::erf::erfc;

/// Maximum number of utility parameters `K` supported by [`fit_conditional_logit`].
pub const MAX_CHOICE_FEATURES: usize = cholesky::MAX_ORDER;

/// Maximum total number of alternatives across all choice tasks supported by
/// [`fit_conditional_logit`].
pub const MAX_CHOICE_ALTERNATIVES: usize = 500_000;

/// Maximum number of price tiers supported by [`evaluate_price_tiers`].
pub const MAX_PRICE_TIERS: usize = 100_000;

/// One alternative inside a [`ChoiceTask`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChoiceAlternative {
    /// Alternative attribute vector `z_{jn}` of length `K`.
    pub features: Vec<f64>,
    /// Observed choice count `S_{jn} >= 0` (`1.0` for chosen / `0.0` otherwise in individual
    /// tasks, or non-negative aggregate counts in CBC choice sets).
    pub chosen_count: f64,
}

/// One choice task (occasion or aggregated choice set) containing `J_n >= 2` alternatives.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChoiceTask {
    /// Alternatives available in this choice set (must contain at least 2 alternatives and
    /// strictly positive total choice count `R_n = sum_j chosen_count > 0`).
    pub alternatives: Vec<ChoiceAlternative>,
}

/// Marginal willingness-to-pay estimate `-beta_k / beta_price` with Delta-method uncertainty.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WtpEstimate {
    /// Point estimate `WTP_k = -beta_k / beta_price`.
    pub wtp: f64,
    /// Delta-method asymptotic standard error computed from `Cov(beta_k, beta_price)`.
    pub standard_error: f64,
}

/// Converged McFadden (1974) conditional logit MLE fit.
///
/// Prediction and willingness to pay check the lengths and finiteness of
/// the coefficient statistics and covariance. A coefficient or standard
/// error must be zero or at least [`f64::MIN_POSITIVE`] in size. Errors
/// must be nonnegative and agree with the square roots of the diagonal
/// entries. The z-statistics follow
/// the [same ratio rule as demand](crate::pricing::LinearCrossDemandFit).
/// Normal tail probabilities must be in `[0, 1]` and match the z-statistics
/// to `1e-9` relative plus the smallest positive normal number.
///
/// The tolerance on standard errors is `1e-9` relative. Symmetric
/// covariance entries must agree to `1e-9` times the geometric mean
/// of the two variances, and cannot exceed that mean by more than `1e-9`
/// of it. The minimum scale is the smallest normal number.
/// The checks do not test whether the whole covariance is positive
/// semidefinite. They do not verify the likelihood or fit diagnostics.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConditionalLogitFit {
    /// Maximum-likelihood utility coefficients `theta_hat` (length `K`).
    pub coefficients: Vec<f64>,
    /// Asymptotic standard errors from `diag(I(theta_hat)^{-1})` (length `K`).
    pub standard_errors: Vec<f64>,
    /// Wald z-statistics `theta_hat_k / standard_error_k` (length `K`).
    pub z_statistics: Vec<f64>,
    /// Two-sided normal Wald p-values (length `K`).
    pub p_values: Vec<f64>,
    /// Row-major `K x K` inverse Fisher information covariance matrix `I(theta_hat)^{-1}`.
    pub covariance: Vec<f64>,
    /// Maximized kernel log-likelihood `sum_n sum_j S_{jn} ln P_{jn}(theta_hat)`.
    pub log_likelihood: f64,
    /// Equiprobable null log-likelihood `-sum_n R_n ln(J_n)`.
    pub null_log_likelihood: f64,
    /// Likelihood-ratio test statistic `2 * (log_likelihood - null_log_likelihood)` (`>= 0`).
    /// Computed from the gain in each task. The two rounded totals may lose a small gain.
    pub lr_statistic: f64,
    /// Upper-tail chi-squared p-value (`df = K`) for testing all coefficients equal to zero.
    pub lr_p_value: f64,
    /// McFadden pseudo-`R^2 = 1 - log_likelihood / null_log_likelihood`.
    pub mcfadden_r_squared: f64,
    /// Number of choice tasks `N`.
    pub n_tasks: usize,
    /// Total choice count `sum_n R_n`.
    pub total_choices: f64,
    /// Number of Newton iterations taken.
    pub iterations: usize,
}

/// One tier in a candidate Good/Better/Best (or general `J`-tier) price menu.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TierSpec {
    /// Deterministic representative utility `V_j` (e.g. `x_j' beta + gamma * price`).
    pub utility: f64,
    /// Offered price `p_j`.
    pub price: f64,
    /// Marginal unit cost `c_j`.
    pub unit_cost: f64,
}

/// Evaluation of a candidate price-tier menu under conditional logit choice shares.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TierMenuEvaluation {
    /// Choice probability `P_j` for each offered tier.
    pub tier_shares: Vec<f64>,
    /// No-purchase outside share `P_0` (`0.0` when `outside_utility` is `None`).
    pub outside_share: f64,
    /// Total inside capture probability `sum_j P_j = 1 - P_0`.
    pub capture_rate: f64,
    /// Per-tier unit contribution margins `p_j - c_j` (length `tiers.len()`).
    pub tier_margins: Vec<f64>,
    /// Per-tier expected revenue `p_j * P_j` (length `tiers.len()`).
    pub tier_revenues: Vec<f64>,
    /// Total expected revenue `sum_j p_j * P_j` across all tiers.
    pub expected_revenue: f64,
    /// Expected contribution `(p_j - c_j) * P_j` from each tier.
    pub tier_contributions: Vec<f64>,
    /// Total expected contribution `sum_j (p_j - c_j) * P_j` across all tiers.
    pub expected_contribution: f64,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

struct FlatCenteredTasks {
    k: usize,
    task_offsets: Vec<usize>,
    r_n_norm: Vec<f64>,
    counts_norm: Vec<f64>,
    z_std: Vec<f64>,
}

struct ChoiceScratch {
    grad_acc: Vec<ExactSum>,
    info: Products,
    utils: Vec<f64>,
    probs: Vec<f64>,
    z_bar: Vec<f64>,
    dz: Vec<f64>,
    u_acc: ExactSum,
    sum_exp: ExactSum,
}

impl ChoiceScratch {
    fn new(k: usize) -> Self {
        Self {
            grad_acc: (0..k).map(|_| ExactSum::new()).collect(),
            info: Products::new(k),
            utils: Vec::new(),
            probs: Vec::new(),
            z_bar: vec![0.0_f64; k],
            dz: vec![0.0_f64; k],
            u_acc: ExactSum::new(),
            sum_exp: ExactSum::new(),
        }
    }
}

/// At equal shares the score uses each count less the mean count of its task.
/// Subtract before dividing by the total, so one extra choice survives even
/// when this is the only Newton step. The common power of two rounds no count.
fn null_score(
    tasks: &[ChoiceTask],
    data: &FlatCenteredTasks,
    total: f64,
) -> Result<Vec<f64>, Error> {
    let overflow = "Conditional logit score overflowed binary64.";
    let unit = crate::exact_sum::power_of_two_below(total);
    let mut sums = vec![ExactSum::new(); data.k];
    let mut rows = data.z_std.chunks_exact(data.k);
    for task in tasks {
        let count = |alt: &ChoiceAlternative| alt.chosen_count / unit;
        let size = Dd::from_f64(task.alternatives.len() as f64);
        let counts = task
            .alternatives
            .iter()
            .map(count)
            .fold(dd::ZERO, dd::add_f64);
        let mean = dd::div(counts, size);
        for (c, row) in task.alternatives.iter().map(count).zip(&mut rows) {
            let diff = dd::sub_f64(mean, c);
            for (sum, &v) in sums.iter_mut().zip(row) {
                sum.add_product(-diff.hi, v);
                sum.add_product(-diff.lo, v);
            }
        }
    }
    sums.iter()
        .map(|s| s.div_by(total / unit, overflow))
        .collect()
}

/// The log likelihood and its gain over equal shares at the final coefficients.
/// For utilities v measured from their maximum, ln(J P_j) = v_j - ln(mean(exp(v))).
/// Keep both parts of each gain until the choices for and against have canceled.
fn fitted_likelihood(
    tasks: &[ChoiceTask],
    data: &FlatCenteredTasks,
    gamma: &[f64],
) -> Result<(f64, f64), Error> {
    let overflow = "Conditional logit log-likelihood overflowed binary64.";
    let mut total = ExactSum::new();
    let mut gain = ExactSum::new();
    let mut utilities = Vec::new();
    let mut rows = data.z_std.chunks_exact(data.k);
    for task in tasks {
        utilities.clear();
        let mut largest = f64::NEG_INFINITY;
        for row in rows.by_ref().take(task.alternatives.len()) {
            let v = row
                .iter()
                .zip(gamma)
                .fold(dd::ZERO, |sum, (&z, &g)| dd::add(sum, dd::two_prod(z, g)));
            largest = largest.max(v.hi);
            utilities.push(v);
        }
        let count = Dd::from_f64(utilities.len() as f64);
        let mut changes = dd::ZERO;
        for v in &mut utilities {
            *v = dd::sub_f64(*v, largest);
            // Near equal shares even the quadratic term matters. Evaluate
            // exp(v) - 1 - v through v^9/9! (remainder below 3e-23 v²).
            let change = if v.hi.abs() <= 0.01 {
                let x = v.hi;
                let mut rest = 1.0;
                for k in (3..=9).rev() {
                    rest = 1.0 + x * rest / f64::from(k);
                }
                dd::add_f64(*v, 0.5 * x * x * rest)
            } else {
                dd::sub_f64(dd::exp(*v), 1.0)
            };
            changes = dd::add(changes, change);
        }
        let log_mean = dd::ln_1p(dd::div(changes, count));
        let log_sum = dd::add(log_mean, dd::ln(count));
        for (alt, &v) in task.alternatives.iter().zip(&utilities) {
            let c = alt.chosen_count;
            if c > 0.0 {
                let diff = dd::sub(v, log_mean);
                if !total.add_product(c, dd::sub(v, log_sum).hi)
                    || !gain.add_product(c, diff.hi)
                    || !gain.add_product(c, diff.lo)
                {
                    return Err(Error::out_of_range(overflow));
                }
            }
        }
    }
    Ok((total.sum(overflow)?, gain.sum(overflow)?.max(0.0)))
}

/// Evaluates normalized conditional logit kernel log-likelihood only (for backtracking line search).
fn eval_ll_only(
    tasks: &FlatCenteredTasks,
    gamma: &[f64],
    scratch: &mut ChoiceScratch,
) -> Result<f64, Error> {
    let k = tasks.k;
    let n_tasks = tasks.r_n_norm.len();
    let mut ll_acc = ExactSum::new();

    for t in 0..n_tasks {
        let start = tasks.task_offsets[t];
        let end = tasks.task_offsets[t + 1];
        scratch.utils.clear();

        let mut max_u = f64::NEG_INFINITY;
        for row in start..end {
            let z_vec = &tasks.z_std[row * k..(row + 1) * k];
            scratch.u_acc.clear();
            for (&z, &g) in z_vec.iter().zip(gamma) {
                let term = z * g;
                if !term.is_finite() {
                    return Err(Error::out_of_range(
                        "Conditional logit utility overflowed binary64.",
                    ));
                }
                scratch.u_acc.add(term);
            }
            let u = scratch
                .u_acc
                .sum("Conditional logit sum overflowed binary64.")?;
            if !u.is_finite() {
                return Err(Error::out_of_range(
                    "Conditional logit utility overflowed binary64.",
                ));
            }
            if u > max_u {
                max_u = u;
            }
            scratch.utils.push(u);
        }

        scratch.sum_exp.clear();
        for &u in &scratch.utils {
            scratch.sum_exp.add((u - max_u).exp());
        }
        let total_exp = scratch
            .sum_exp
            .sum("Conditional logit sum overflowed binary64.")?;
        let log_total_exp = total_exp.ln();

        for (j, &u) in scratch.utils.iter().enumerate() {
            let c_norm = tasks.counts_norm[start + j];
            if c_norm > 0.0 {
                ll_acc.add(c_norm * ((u - max_u) - log_total_exp));
            }
        }
    }

    let ll = ll_acc.sum("Conditional logit sum overflowed binary64.")?;
    if !ll.is_finite() {
        return Err(Error::out_of_range(
            "Conditional logit log-likelihood overflowed binary64.",
        ));
    }
    Ok(ll)
}

/// Evaluates normalized conditional logit kernel log-likelihood, score (eq. 19), and Fisher
/// information (eq. 20) in task-centered, standardized feature coordinates with total weight `1`.
fn eval_ll_grad_info(
    tasks: &FlatCenteredTasks,
    gamma: &[f64],
    scratch: &mut ChoiceScratch,
) -> Result<(f64, Vec<f64>, Vec<Dd>), Error> {
    let k = tasks.k;
    let n_tasks = tasks.r_n_norm.len();
    let mut ll_acc = ExactSum::new();
    for acc in &mut scratch.grad_acc {
        acc.clear();
    }
    scratch.info = Products::new(k);

    for t in 0..n_tasks {
        let start = tasks.task_offsets[t];
        let end = tasks.task_offsets[t + 1];
        let r_n_norm = tasks.r_n_norm[t];
        scratch.utils.clear();
        scratch.probs.clear();

        let mut max_u = f64::NEG_INFINITY;
        for row in start..end {
            let z_vec = &tasks.z_std[row * k..(row + 1) * k];
            scratch.u_acc.clear();
            for (&z, &g) in z_vec.iter().zip(gamma) {
                let term = z * g;
                if !term.is_finite() {
                    return Err(Error::out_of_range(
                        "Conditional logit utility overflowed binary64.",
                    ));
                }
                scratch.u_acc.add(term);
            }
            let u = scratch
                .u_acc
                .sum("Conditional logit sum overflowed binary64.")?;
            if !u.is_finite() {
                return Err(Error::out_of_range(
                    "Conditional logit utility overflowed binary64.",
                ));
            }
            if u > max_u {
                max_u = u;
            }
            scratch.utils.push(u);
        }

        scratch.sum_exp.clear();
        for &u in &scratch.utils {
            let e = (u - max_u).exp();
            scratch.sum_exp.add(e);
            scratch.probs.push(e);
        }
        let total_exp = scratch
            .sum_exp
            .sum("Conditional logit sum overflowed binary64.")?;
        let log_total_exp = total_exp.ln();
        for p in &mut scratch.probs {
            *p /= total_exp;
        }

        scratch.z_bar.fill(0.0);
        for (j, (&u, &p)) in scratch.utils.iter().zip(&scratch.probs).enumerate() {
            let row = start + j;
            let z_vec = &tasks.z_std[row * k..(row + 1) * k];
            let c_norm = tasks.counts_norm[row];
            if c_norm > 0.0 {
                ll_acc.add(c_norm * ((u - max_u) - log_total_exp));
            }
            let diff = c_norm - r_n_norm * p;
            for ((&z, acc), zb) in z_vec
                .iter()
                .zip(&mut scratch.grad_acc)
                .zip(&mut scratch.z_bar)
            {
                acc.add(diff * z);
                *zb += p * z;
            }
        }

        for (j, &p) in scratch.probs.iter().enumerate() {
            let row = start + j;
            let z_vec = &tasks.z_std[row * k..(row + 1) * k];
            let w = r_n_norm * p;
            for ((dst, &z), &zb) in scratch.dz.iter_mut().zip(z_vec).zip(&scratch.z_bar) {
                *dst = z - zb;
            }
            scratch.info.add(w, &scratch.dz);
        }
    }

    let ll = ll_acc.sum("Conditional logit sum overflowed binary64.")?;
    let mut grad = Vec::with_capacity(k);
    for acc in &scratch.grad_acc {
        grad.push(acc.sum("Conditional logit sum overflowed binary64.")?);
    }
    let info = scratch.info.matrix();

    if !ll.is_finite()
        || grad.iter().any(|v| !v.is_finite())
        || info.iter().any(|v| !v.hi.is_finite())
    {
        return Err(Error::out_of_range(
            "Conditional logit likelihood derivatives overflowed binary64.",
        ));
    }

    Ok((ll, grad, info))
}

impl ConditionalLogitFit {
    /// Predicts conditional logit choice probabilities `P_j = exp(z_j' theta) / sum_l exp(z_l' theta)`
    /// across a candidate choice set (McFadden 1974, eq. 16).
    ///
    /// Differences each alternative against the first alternative's feature vector before
    /// multiplying by `coefficients`, so constants shared by all alternatives cancel up to rounding.
    ///
    /// # Units
    ///
    /// - `alternatives[j]`: feature vector in the same units and column order used during fitting.
    /// - Return value: dimensionless choice probabilities summing to `1.0` up to rounding.
    ///
    /// # Limits
    ///
    /// Runs in `O(alternatives.len() * K + K^2)` where `K <= MAX_CHOICE_FEATURES` (`64`). The `K^2` is for a check of the
    /// fit, which reads its whole covariance.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty choice set,
    ///   feature length mismatch, non-finite feature, or failure of the
    ///   [fit checks](ConditionalLogitFit).
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `self.coefficients`, changed or
    ///   read from a file, holds more than [`MAX_CHOICE_FEATURES`] values.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): utility inner product overflows
    ///   `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::discrete_choice::{ChoiceAlternative, ChoiceTask, fit_conditional_logit};
    ///
    /// let tasks = vec![
    ///     ChoiceTask {
    ///         alternatives: vec![
    ///             ChoiceAlternative { features: vec![0.0, 0.0], chosen_count: 10.0 },
    ///             ChoiceAlternative { features: vec![1.0, 2.0], chosen_count: 20.0 },
    ///             ChoiceAlternative { features: vec![2.0, 5.0], chosen_count: 10.0 },
    ///         ],
    ///     },
    ///     ChoiceTask {
    ///         alternatives: vec![
    ///             ChoiceAlternative { features: vec![0.0, 0.0], chosen_count: 15.0 },
    ///             ChoiceAlternative { features: vec![1.0, 3.0], chosen_count: 10.0 },
    ///             ChoiceAlternative { features: vec![2.0, 2.5], chosen_count: 25.0 },
    ///         ],
    ///     },
    /// ];
    /// let fit = fit_conditional_logit(&tasks)?;
    /// let shares = fit.predict_shares(&[&[0.0, 0.0], &[1.0, 2.0]])?;
    /// assert_eq!(shares.len(), 2);
    /// assert!((shares[0] + shares[1] - 1.0).abs() < 1e-12);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn predict_shares(&self, alternatives: &[&[f64]]) -> Result<Vec<f64>, Error> {
        if alternatives.is_empty() {
            return Err(Error::invalid(
                "Choice set must contain at least one alternative.",
            ));
        }
        let k = self.coefficients.len();
        if k > MAX_CHOICE_FEATURES {
            return Err(Error::work_limit(
                "Fitted coefficient count exceeds MAX_CHOICE_FEATURES (64).",
            ));
        }
        if k == 0 {
            return Err(Error::invalid(
                "The fit must hold at least one coefficient.",
            ));
        }
        self.check_statistics()?;
        if alternatives[0].len() != k || alternatives[0].iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "Each alternative must have length equal to coefficients.len() with finite values.",
            ));
        }
        let anchor = alternatives[0];
        let mut utils = Vec::with_capacity(alternatives.len());
        let mut max_u = f64::NEG_INFINITY;
        for &feats in alternatives {
            if feats.len() != k || feats.iter().any(|v| !v.is_finite()) {
                return Err(Error::invalid(
                    "Each alternative must have length equal to coefficients.len() with finite values.",
                ));
            }
            let mut u_acc = ExactSum::new();
            for ((&z, &z0), &b) in feats.iter().zip(anchor).zip(self.coefficients.iter()) {
                let diff = z - z0;
                let term = diff * b;
                if !diff.is_finite() || !term.is_finite() {
                    return Err(Error::out_of_range(
                        "Predicted utility overflowed binary64.",
                    ));
                }
                u_acc.add(term);
            }
            let u = u_acc.sum("Conditional logit sum overflowed binary64.")?;
            if !u.is_finite() {
                return Err(Error::out_of_range(
                    "Predicted utility overflowed binary64.",
                ));
            }
            if u > max_u {
                max_u = u;
            }
            utils.push(u);
        }
        let mut sum_exp = ExactSum::new();
        for &u in &utils {
            sum_exp.add((u - max_u).exp());
        }
        let total_exp = sum_exp.sum("Conditional logit sum overflowed binary64.")?;
        Ok(utils
            .into_iter()
            .map(|u| normalize_zero((u - max_u).exp() / total_exp))
            .collect())
    }

    /// Computes marginal willingness to pay `WTP = -beta[feature_index] / beta[price_index]`
    /// together with its Delta-method asymptotic standard error.
    ///
    /// Look at the price first. While `coefficients[price_index]` is within about two of its
    /// `standard_errors` of zero, the data do not show that the price matters, and the ratio means nothing.
    /// Without any effect of the price, about half of all fits still give one.
    ///
    /// Every choice counts as independent: see [Rows that belong together](crate#rows-that-belong-together).
    ///
    /// # Units
    ///
    /// - Return value `wtp` and `standard_error`: currency (the units of the price attribute) per
    ///   one-unit increase in the feature at `feature_index`.
    ///
    /// # Limits
    ///
    /// Every call checks the fit, in `O(K^2)` time with no heap allocation, where `K <= MAX_CHOICE_FEATURES` (`64`).
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): out-of-bounds index,
    ///   `feature_index == price_index`, or failure of the [fit checks](ConditionalLogitFit).
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `self.coefficients`, changed or
    ///   read from a file, holds more than [`MAX_CHOICE_FEATURES`] values.
    /// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): `coefficients[price_index]` is not below zero by
    ///   more than a millionth of its standard error. The search that finds it can stop beside zero.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): WTP or standard error overflows
    ///   `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::discrete_choice::{
    ///     ChoiceAlternative, ChoiceTask, WtpIndices, fit_conditional_logit,
    /// };
    ///
    /// let tasks = vec![
    ///     ChoiceTask {
    ///         alternatives: vec![
    ///             ChoiceAlternative { features: vec![0.0, 0.0], chosen_count: 10.0 },
    ///             ChoiceAlternative { features: vec![1.0, 2.0], chosen_count: 20.0 },
    ///             ChoiceAlternative { features: vec![2.0, 5.0], chosen_count: 10.0 },
    ///         ],
    ///     },
    ///     ChoiceTask {
    ///         alternatives: vec![
    ///             ChoiceAlternative { features: vec![0.0, 0.0], chosen_count: 15.0 },
    ///             ChoiceAlternative { features: vec![1.0, 3.0], chosen_count: 10.0 },
    ///             ChoiceAlternative { features: vec![2.0, 2.5], chosen_count: 25.0 },
    ///         ],
    ///     },
    /// ];
    /// let fit = fit_conditional_logit(&tasks)?;
    /// let wtp = fit.marginal_wtp(WtpIndices {
    ///     feature_index: 0,
    ///     price_index: 1,
    /// })?;
    /// assert!(wtp.wtp > 0.0 && wtp.standard_error > 0.0);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    ///
    /// Positional `usize` arguments are rejected at compile time:
    ///
    /// ```compile_fail
    /// use marketing::discrete_choice::{ChoiceAlternative, ChoiceTask, fit_conditional_logit};
    ///
    /// let tasks = vec![
    ///     ChoiceTask {
    ///         alternatives: vec![
    ///             ChoiceAlternative { features: vec![0.0, 0.0], chosen_count: 10.0 },
    ///             ChoiceAlternative { features: vec![1.0, 2.0], chosen_count: 20.0 },
    ///             ChoiceAlternative { features: vec![2.0, 5.0], chosen_count: 10.0 },
    ///         ],
    ///     },
    ///     ChoiceTask {
    ///         alternatives: vec![
    ///             ChoiceAlternative { features: vec![0.0, 0.0], chosen_count: 15.0 },
    ///             ChoiceAlternative { features: vec![1.0, 3.0], chosen_count: 10.0 },
    ///             ChoiceAlternative { features: vec![2.0, 2.5], chosen_count: 25.0 },
    ///         ],
    ///     },
    /// ];
    /// let fit = fit_conditional_logit(&tasks).unwrap();
    /// let _ = fit.marginal_wtp(1, 0);
    /// ```
    pub fn marginal_wtp(&self, indices: WtpIndices) -> Result<WtpEstimate, Error> {
        let WtpIndices {
            feature_index,
            price_index,
        } = indices;
        let k = self.coefficients.len();
        if k > MAX_CHOICE_FEATURES {
            return Err(Error::work_limit(
                "Fitted coefficient count exceeds MAX_CHOICE_FEATURES (64).",
            ));
        }
        if feature_index >= k || price_index >= k || feature_index == price_index {
            return Err(Error::invalid(
                "Feature and price indices must be distinct and within bounds.",
            ));
        }
        self.check_statistics()?;
        let bk = self.coefficients[feature_index];
        let bp = self.coefficients[price_index];
        if has_no_sign_after_search(bp, self.standard_errors[price_index]) {
            return Err(Error::not_identified(
                "The fitted price coefficient is too uncertain for a willingness to pay.",
            ));
        }
        let wtp = marginal_wtp(&MarginalWtpInput {
            feature_coef: bk,
            price_coef: bp,
        })?;
        let v_kk = self.covariance[feature_index * k + feature_index];
        let v_kp = self.covariance[feature_index * k + price_index];
        let v_pp = self.covariance[price_index * k + price_index];

        // Var(WTP) = (v_kk + 2 wtp v_kp + wtp^2 v_pp) / bp^2 = f^2 + 2 r f g + g^2, where `f` and `g` are what the
        // standard errors of the two coefficients add and `r` is their correlation. The products of the variances could
        // leave the range of binary64 where the error itself does not.
        let (s_k, s_p) = (v_kk.max(0.0).sqrt(), v_pp.max(0.0).sqrt());
        let f = s_k / bp.abs();
        let g = (s_p / bp.abs()) * wtp;
        let largest = f.max(g.abs());
        let se = if largest == 0.0 {
            0.0
        } else {
            let r = if s_k > 0.0 && s_p > 0.0 {
                ((v_kp / s_k) / s_p).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let (f, g) = (f / largest, g / largest);
            (f * f + 2.0 * r * f * g + g * g).max(0.0).sqrt() * largest
        };
        if !se.is_finite() {
            return Err(Error::out_of_range(
                "Delta-method WTP standard error overflowed binary64.",
            ));
        }
        Ok(WtpEstimate {
            wtp,
            standard_error: normalize_zero(se),
        })
    }

    /// Refuses coefficients, changed or read from a file, that the statistics beside them contradict.
    fn check_statistics(&self) -> Result<(), Error> {
        let k = self.coefficients.len();
        let covariance = &self.covariance[..];
        let (errors, ratios) = (&self.standard_errors, &self.z_statistics);
        let lists = [errors, ratios, &self.p_values];
        if covariance.len() != k * k || lists.iter().any(|list| list.len() != k) {
            return Err(Error::invalid(
                "The fit must have a standard error, a z-statistic and a p-value per coefficient, and a covariance per pair of them.",
            ));
        }
        for ((&b, &se), &z) in self.coefficients.iter().zip(errors).zip(ratios) {
            if !ratio_agrees(b, se, z) {
                return Err(Error::invalid(
                    "Each z-statistic must be its coefficient divided by its standard error.",
                ));
            }
        }
        for (&z, &p) in ratios.iter().zip(&self.p_values) {
            let expected = erfc(z.abs() / std::f64::consts::SQRT_2);
            // As in the fit, evaluate the tail at the stored z. At
            // underflow the last digits can differ across platforms.
            let slack = ROUNDING * expected + f64::MIN_POSITIVE;
            if !probability(p) || (p - expected).abs() > slack {
                return Err(Error::invalid(
                    "Each p-value must follow from its z-statistic.",
                ));
            }
        }
        if covariance.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "Conditional logit covariance entries must be finite.",
            ));
        }
        for (a, &se) in errors.iter().enumerate() {
            // The rounded error can square to infinity even though
            // the stored variance is finite. Stay in error units.
            let sd = covariance[a * k + a].sqrt();
            if !agrees(se, sd, sd) {
                return Err(Error::invalid(
                    "Each standard error must be the square root of its variance in the covariance.",
                ));
            }
            for b in 0..a {
                // Both entries start with the same inverse element.
                // The two feature scales are divided out in opposite orders.
                let scale = sd * covariance[b * k + b].sqrt();
                let (ab, ba) = (covariance[a * k + b], covariance[b * k + a]);
                // The limit on the condition number of the information
                // keeps the correlations of a fit about 2e-10 inside
                // -1 and 1. Rounding moves correlations that close to
                // the limit by far less.
                let is_possible = ab.abs() <= scale || agrees(ab.abs(), scale, scale);
                if !is_possible || !agrees(ab, ba, scale) {
                    return Err(Error::invalid(
                        "Conditional logit covariance must be symmetric, with correlations between -1 and 1.",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Named coefficient indices for [`ConditionalLogitFit::marginal_wtp`].
///
/// Naming `feature_index` and `price_index` prevents swapping two `usize` column positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WtpIndices {
    /// Zero-based index of the feature coefficient `beta_k` in [`ConditionalLogitFit::coefficients`].
    pub feature_index: usize,
    /// Zero-based index of the price coefficient `gamma < 0` in [`ConditionalLogitFit::coefficients`].
    pub price_index: usize,
}

/// Fits McFadden's (1974) conditional logit model by maximum likelihood on individual
/// choice tasks (`chosen_count in {0, 1}`) or aggregated choice-based conjoint (CBC) counts.
///
/// Checks that every feature varies across alternatives in at least one task (McFadden 1974,
/// footnote 6, p. 114), pre-centers each task's features so that task-level constants
/// cancel, standardizes each feature by its within-task RMS spread, normalizes total choice
/// counts during Newton-Raphson optimization, and verifies Fisher information with the crate's
/// checked Cholesky solver.
///
/// Under complete or quasi-complete separation no finite estimate exists. A screen looks for it
/// when the pairs of a chosen and another alternative number at most `200,000`, and a confirmed
/// separation is refused with [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified). The
/// screen can miss one. The fit then stops on diverging coefficients, singular information or a
/// failed search, and the error can be of another kind.
///
/// Every choice counts as independent. With ten choices of each of 10 persons, who all had a taste of
/// their own, a feature that nobody cares for on average had a coefficient beyond 1.96
/// `standard_errors` in 28 of 100 simulated samples: see
/// [Rows that belong together](crate#rows-that-belong-together).
///
/// With ten choices between two offers and no effect, `lr_p_value` was below 0.05 in 7 of 100 simulated samples. When
/// the two offers differ in one yes/no feature alone, it is below 0.05 in 11 of 100 samples: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample).
///
/// # Units
///
/// - `tasks[t].alternatives[j].features`: arbitrary attribute units (consistent across tasks);
///   `chosen_count`: non-negative choice count or frequency weight.
/// - Returned `coefficients` and `standard_errors`: dimensionless log-odds (utility) per unit
///   of the corresponding feature; `log_likelihood` and `null_log_likelihood`: nats;
///   `lr_statistic`: dimensionless chi-squared statistic; `lr_p_value` and `mcfadden_r_squared`:
///   dimensionless values in `[0, 1]`, up to rounding.
///
/// # Limits
///
/// - At most [`MAX_CHOICE_FEATURES`] (`64`) feature columns per alternative.
/// - At most [`MAX_CHOICE_ALTERNATIVES`] (`500,000`) total alternatives summed across all tasks.
/// - Newton solver capped at `200` iterations.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `tasks`, any task
///   with fewer than `2` alternatives or zero total choices, negative/non-finite counts or
///   features, zero features, or mismatched feature lengths.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `K > MAX_CHOICE_FEATURES` (`64`)
///   or total alternatives across all tasks exceeds [`MAX_CHOICE_ALTERNATIVES`] (`500,000`).
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): a feature that is constant
///   within every task or varies there only by rounding (see
///   [predictor precision](crate::panel#predictor-precision)), collinear within-task features,
///   confirmed complete or quasi-complete separation, or diverging coefficients.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): Fisher
///   information exceeds the Cholesky scaled condition bound (`1e10`). Collinear features can
///   also end here, when rounding hides that they are collinear.
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed): Newton optimization fails
///   to meet its gradient/step tolerance within `200` iterations, or its line search finds no
///   acceptable step. Separation that the screen misses can also end here.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): counts, log-likelihood,
///   unstandardized coefficients, or covariance entries overflow `binary64`, or a feature has values so large that the
///   variance of its coefficient falls below the smallest normal number.
///
/// # Source
///
/// D. McFadden (1974), "Conditional Logit Analysis of Qualitative Choice Behavior," in
/// *Frontiers in Econometrics*, Academic Press, pp. 105–142
/// (`https://eml.berkeley.edu/reprints/mcfadden/zarembka.pdf`, eqs. 16–20, pp. 113–115).
///
/// # Examples
///
/// ```
/// use marketing::discrete_choice::{ChoiceAlternative, ChoiceTask, fit_conditional_logit};
///
/// let tasks = vec![
///     ChoiceTask {
///         alternatives: vec![
///             ChoiceAlternative { features: vec![0.0, 0.0], chosen_count: 10.0 },
///             ChoiceAlternative { features: vec![1.0, 2.0], chosen_count: 20.0 },
///             ChoiceAlternative { features: vec![2.0, 5.0], chosen_count: 10.0 },
///         ],
///     },
///     ChoiceTask {
///         alternatives: vec![
///             ChoiceAlternative { features: vec![0.0, 0.0], chosen_count: 15.0 },
///             ChoiceAlternative { features: vec![1.0, 3.0], chosen_count: 10.0 },
///             ChoiceAlternative { features: vec![2.0, 2.5], chosen_count: 25.0 },
///         ],
///     },
/// ];
/// let fit = fit_conditional_logit(&tasks)?;
/// assert!(fit.coefficients[0] > 0.0);
/// assert!(fit.coefficients[1] < 0.0);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Passing raw parallel feature/count slices instead of structured [`ChoiceTask`]s is rejected
/// at compile time:
///
/// ```compile_fail
/// use marketing::discrete_choice::fit_conditional_logit;
///
/// let _ = fit_conditional_logit(&[vec![0.0, 1.0]], &[10.0, 20.0]);
/// ```
pub fn fit_conditional_logit(tasks: &[ChoiceTask]) -> Result<ConditionalLogitFit, Error> {
    if tasks.is_empty() {
        return Err(Error::invalid(
            "Conditional logit estimation requires at least one choice task.",
        ));
    }
    let first_alts = &tasks[0].alternatives;
    if first_alts.len() < 2 {
        return Err(Error::invalid(
            "Every choice task must contain at least 2 alternatives.",
        ));
    }
    let k = first_alts[0].features.len();
    if k == 0 {
        return Err(Error::invalid(
            "Conditional logit alternatives must have at least one feature.",
        ));
    }
    if k > MAX_CHOICE_FEATURES {
        return Err(Error::work_limit(
            "Feature count exceeds MAX_CHOICE_FEATURES (64).",
        ));
    }

    let mut total_alts = 0_usize;
    for task in tasks {
        if task.alternatives.len() < 2 {
            return Err(Error::invalid(
                "Every choice task must contain at least 2 alternatives.",
            ));
        }
        total_alts = total_alts
            .checked_add(task.alternatives.len())
            .ok_or_else(|| {
                Error::work_limit("Total alternatives exceed MAX_CHOICE_ALTERNATIVES (500,000).")
            })?;
        if total_alts > MAX_CHOICE_ALTERNATIVES {
            return Err(Error::work_limit(
                "Total alternatives across tasks exceed MAX_CHOICE_ALTERNATIVES (500,000).",
            ));
        }
    }

    let mut total_choices_acc = ExactSum::new();
    let mut null_ll_acc = ExactSum::new();
    let mut task_offsets = Vec::new();
    task_offsets
        .try_reserve_exact(tasks.len() + 1)
        .map_err(|_| Error::work_limit("Choice task buffer allocation exceeded memory."))?;
    task_offsets.push(0_usize);
    let mut r_n_buf = Vec::new();
    r_n_buf
        .try_reserve_exact(tasks.len())
        .map_err(|_| Error::work_limit("Choice task buffer allocation exceeded memory."))?;
    let mut counts_buf = Vec::new();
    counts_buf
        .try_reserve_exact(total_alts)
        .map_err(|_| Error::work_limit("Choice task buffer allocation exceeded memory."))?;
    let z_len = total_alts
        .checked_mul(k)
        .ok_or_else(|| Error::work_limit("Choice feature buffer size overflowed usize."))?;
    let mut z_std = Vec::new();
    z_std
        .try_reserve_exact(z_len)
        .map_err(|_| Error::work_limit("Choice feature buffer allocation exceeded memory."))?;
    let mut max_dev = vec![0.0_f64; k];
    let mut task_means = vec![0.0_f64; k];
    let mut col_buf: Vec<f64> = Vec::new();
    let mut r_n_acc = ExactSum::new();

    for task in tasks {
        let j_len = task.alternatives.len();
        let j_f = j_len as f64;
        r_n_acc.clear();
        for alt in &task.alternatives {
            if alt.features.len() != k {
                return Err(Error::invalid(
                    "All alternatives across all tasks must share the same feature dimension.",
                ));
            }
            if alt.features.iter().any(|v| !v.is_finite()) {
                return Err(Error::invalid("All alternative features must be finite."));
            }
            if !alt.chosen_count.is_finite() || alt.chosen_count < 0.0 {
                return Err(Error::invalid(
                    "All chosen counts must be finite and non-negative.",
                ));
            }
            r_n_acc.add(alt.chosen_count);
        }
        let r_n = r_n_acc.sum("Conditional logit sum overflowed binary64.")?;
        if !r_n.is_finite() || r_n <= 0.0 {
            return Err(Error::invalid(
                "Every choice task must have strictly positive total chosen count.",
            ));
        }

        for (a, tm) in task_means.iter_mut().enumerate() {
            col_buf.clear();
            col_buf.extend(task.alternatives.iter().map(|alt| alt.features[a]));
            *tm = exact_mean(&col_buf, "Conditional logit sum overflowed binary64.")?;
        }

        for alt in &task.alternatives {
            counts_buf.push(alt.chosen_count);
            for a in 0..k {
                let d = alt.features[a] - task_means[a];
                if !d.is_finite() {
                    return Err(Error::out_of_range(
                        "Within-task feature deviation overflowed binary64.",
                    ));
                }
                max_dev[a] = max_dev[a].max(d.abs());
                z_std.push(d);
            }
        }

        task_offsets.push(counts_buf.len());
        r_n_buf.push(r_n);
        total_choices_acc.add(r_n);
        let null_term = r_n * j_f.ln();
        if !null_term.is_finite() {
            return Err(Error::out_of_range(
                "Null log-likelihood overflowed binary64.",
            ));
        }
        null_ll_acc.add(-null_term);
    }

    let total_choices = total_choices_acc.sum("Conditional logit sum overflowed binary64.")?;
    let null_log_likelihood = null_ll_acc.sum("Conditional logit sum overflowed binary64.")?;
    if !total_choices.is_finite() || !null_log_likelihood.is_finite() {
        return Err(Error::out_of_range(
            "Conditional logit total choices or null log-likelihood overflowed binary64.",
        ));
    }

    let constant_in_tasks = |a: usize| {
        let of = move |alt: &ChoiceAlternative| alt.features[a];
        crate::close_fit::constant_within(
            tasks.len(),
            |t| tasks[t].alternatives.iter().map(of),
            tasks.iter().flat_map(|t| &t.alternatives).map(of),
        )
    };
    if (0..k).any(constant_in_tasks) {
        return Err(Error::not_identified(
            "At least one feature is constant within every choice task up to rounding and is not identified.",
        ));
    }

    // Compute scale-safe within-task RMS spread for each feature.
    let mut spread_unit: Vec<ExactSum> = (0..k).map(|_| ExactSum::new()).collect();
    for row in z_std.chunks_exact(k) {
        for a in 0..k {
            if max_dev[a] > 0.0 {
                let u = row[a] / max_dev[a];
                spread_unit[a].add(u * u);
            }
        }
    }
    let mut scales = Vec::with_capacity(k);
    for (a, acc) in spread_unit.into_iter().enumerate() {
        let rms_unit =
            (acc.sum("Conditional logit sum overflowed binary64.")? / (total_alts as f64)).sqrt();
        let rms = max_dev[a] * rms_unit;
        if !rms.is_finite() || rms <= 0.0 {
            return Err(Error::not_identified(
                "At least one feature is constant within every choice task up to rounding and is not identified.",
            ));
        }
        scales.push(rms);
    }

    // Standardize features and normalize choice counts in-place for solver stability across
    // extreme offsets, feature scales, and count scales.
    for v in &mut r_n_buf {
        *v /= total_choices;
    }
    for v in &mut counts_buf {
        *v /= total_choices;
    }
    for row in z_std.chunks_exact_mut(k) {
        for (val, &s) in row.iter_mut().zip(&scales) {
            *val /= s;
        }
    }
    let std_tasks = FlatCenteredTasks {
        k,
        task_offsets,
        r_n_norm: r_n_buf,
        counts_norm: counts_buf,
        z_std,
    };

    // Albert-Anderson / McFadden separation screening. It works on rounded differences and can
    // miss a separation; a direction that it finds is confirmed. A finite unique MLE exists
    // only if no nonzero direction `v` satisfies `v' (z_{jn} - z_{ln}) >= 0` for every
    // chosen alternative `j` (`S_{jn} > 0`) and every alternative `l != j` in task `n`,
    // with strict inequality for at least one pair.
    const MAX_EXACT_SEP_PAIRS: usize = 200_000;
    let total_sep_pairs: usize = tasks
        .iter()
        .map(|task| {
            let n_chosen = task
                .alternatives
                .iter()
                .filter(|a| a.chosen_count > 0.0)
                .count();
            n_chosen.saturating_mul(task.alternatives.len().saturating_sub(1))
        })
        .fold(0_usize, |acc, v| acc.saturating_add(v));

    if total_sep_pairs <= MAX_EXACT_SEP_PAIRS {
        let mut diff_std: Vec<Vec<f64>> = Vec::with_capacity(total_sep_pairs);
        for t in 0..tasks.len() {
            let start = std_tasks.task_offsets[t];
            let end = std_tasks.task_offsets[t + 1];
            for row_j in start..end {
                if std_tasks.counts_norm[row_j] <= 0.0 {
                    continue;
                }
                let zj = &std_tasks.z_std[row_j * k..(row_j + 1) * k];
                for row_l in start..end {
                    if row_l == row_j {
                        continue;
                    }
                    let zl = &std_tasks.z_std[row_l * k..(row_l + 1) * k];
                    let mut row_s = Vec::with_capacity(k);
                    let mut any_nonzero = false;
                    for a in 0..k {
                        let d = zj[a] - zl[a];
                        if d != 0.0 {
                            any_nonzero = true;
                        }
                        row_s.push(d);
                    }
                    if any_nonzero {
                        diff_std.push(row_s);
                    }
                }
            }
        }
        if !diff_std.is_empty() {
            let y_all_pos = vec![true; diff_std.len()];
            let zero_means = vec![0.0_f64; k];
            let unit_scales = vec![1.0_f64; k];
            if crate::separation::find_separating_direction(
                &diff_std,
                &diff_std,
                &y_all_pos,
                &zero_means,
                &unit_scales,
            )
            .is_some()
            {
                return Err(Error::not_identified(
                    "Conditional logit choices are completely or quasi-completely separated; no finite MLE exists.",
                ));
            }
        }
    }

    const MAX_ITERS: usize = 200;
    const MAX_STD_COEF: f64 = 1e3;

    let mut gamma = vec![0.0_f64; k];
    let mut cand = vec![0.0_f64; k];
    let mut scratch = ChoiceScratch::new(k);
    let mut converged_iter = None;
    let mut final_inv_norm = Vec::new();
    let mut initial_info_diag = vec![0.0_f64; k];

    let map_chol_err = |e: Error| {
        if e == cholesky::NOT_POSITIVE_DEFINITE || e == cholesky::NOT_POSITIVE_DIAGONAL {
            Error::not_identified(
                "Conditional logit Fisher information is singular (collinear features or separation).",
            )
        } else {
            e
        }
    };

    for iter in 0..MAX_ITERS {
        let (ll, grad, info) = eval_ll_grad_info(&std_tasks, &gamma, &mut scratch)?;
        if iter == 0 {
            for a in 0..k {
                initial_info_diag[a] = info[a * k + a].hi;
            }
        }
        let solver = cholesky::precise_solver(k, &info).map_err(map_chol_err)?;
        let step = solver.solve(&grad)?;
        let max_step = step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let max_grad = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));

        if max_step <= 1e-10 && max_grad <= 1e-9 {
            let inv = solver.inverse().to_vec();
            let max_gamma = gamma.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let collapsed = (0..k).any(|a| inv[a * k + a] * initial_info_diag[a] > 1e14);
            if max_gamma > 25.0 && collapsed {
                return Err(Error::not_identified(
                    "Conditional logit Fisher information collapsed under diverging coefficients (separation).",
                ));
            }
            // The last step is known, so the answer takes it. It is too small to change the information.
            let step = if iter == 0 {
                solver.solve(&null_score(tasks, &std_tasks, total_choices)?)?
            } else {
                step
            };
            for (g, d) in gamma.iter_mut().zip(&step) {
                *g += d;
            }
            converged_iter = Some(iter);
            final_inv_norm = inv;
            break;
        }

        // Backtracking Armijo / monotone ascent line search (objective-only evaluation).
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..40 {
            for a in 0..k {
                cand[a] = gamma[a] + alpha * step[a];
            }
            if let Ok(ll_c) = eval_ll_only(&std_tasks, &cand, &mut scratch)
                && ll_c >= ll - 1e-12 * (1.0 + ll.abs())
            {
                gamma.copy_from_slice(&cand);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            return Err(Error::search_failed(
                "Conditional logit line search could not find an improving step.",
            ));
        }

        let max_gamma = gamma.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if max_gamma > MAX_STD_COEF {
            return Err(Error::not_identified(
                "Standardized conditional logit coefficients diverged, indicating complete or quasi-complete separation.",
            ));
        }
    }

    let Some(iterations) = converged_iter else {
        return Err(Error::search_failed(
            "Conditional logit Newton solver did not converge within 200 iterations.",
        ));
    };

    let (final_ll, gain) = fitted_likelihood(tasks, &std_tasks, &gamma)?;

    let mut coefficients = Vec::with_capacity(k);
    for a in 0..k {
        let coef = gamma[a] / scales[a];
        if !coef.is_finite() {
            return Err(Error::out_of_range(
                "Unstandardized conditional logit coefficient overflowed binary64.",
            ));
        }
        // Below the smallest normal number the digits are lost.
        coefficients.push(if coef.is_normal() { coef } else { 0.0 });
    }

    let mut covariance = vec![0.0_f64; k * k];
    let mut standard_errors = Vec::with_capacity(k);
    let mut z_statistics = Vec::with_capacity(k);
    let mut p_values = Vec::with_capacity(k);
    let sqrt_total = total_choices.sqrt();
    for a in 0..k {
        for b in 0..k {
            let v_std = final_inv_norm[a * k + b] / total_choices;
            let c_ab = (v_std / scales[a]) / scales[b];
            if !c_ab.is_finite() {
                return Err(Error::out_of_range(
                    "Conditional logit covariance overflowed binary64.",
                ));
            }
            covariance[a * k + b] = normalize_zero(c_ab);
        }
        let se_norm = final_inv_norm[a * k + a].max(0.0).sqrt();
        let se = (se_norm / sqrt_total) / scales[a];
        if !se.is_finite() {
            return Err(Error::out_of_range(
                "Conditional logit standard error overflowed binary64.",
            ));
        }
        // A variance below the smallest normal number loses digits that its standard error and covariances still have.
        if se_norm > 0.0 && covariance[a * k + a] < f64::MIN_POSITIVE {
            return Err(Error::out_of_range(
                "The variance of a conditional logit coefficient is too small for binary64. Use a larger unit for its feature, so that the values are smaller.",
            ));
        }
        let z = if se_norm > 0.0 && coefficients[a] != 0.0 {
            (gamma[a] * sqrt_total) / se_norm
        } else {
            0.0
        };
        let p = erfc(z.abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0);
        standard_errors.push(normalize_zero(se));
        z_statistics.push(normalize_zero(z));
        p_values.push(normalize_zero(p));
    }

    let mcfadden_r_squared = if null_log_likelihood < 0.0 {
        gain / -null_log_likelihood
    } else {
        0.0
    };
    let lr_statistic = 2.0 * gain;
    if !lr_statistic.is_finite() {
        return Err(Error::out_of_range(
            "Conditional logit likelihood-ratio statistic overflowed binary64.",
        ));
    }
    let lr_p_value = crate::experiment::chi_square_survival(lr_statistic, k)?;

    Ok(ConditionalLogitFit {
        coefficients,
        standard_errors,
        z_statistics,
        p_values,
        covariance,
        log_likelihood: normalize_zero(final_ll),
        null_log_likelihood: normalize_zero(null_log_likelihood),
        lr_statistic: normalize_zero(lr_statistic),
        lr_p_value: normalize_zero(lr_p_value),
        mcfadden_r_squared: normalize_zero(mcfadden_r_squared),
        n_tasks: tasks.len(),
        total_choices: normalize_zero(total_choices),
        iterations,
    })
}

impl ConditionalLogitFit {
    /// Predicts choice probabilities `P_{jn}(theta_hat)` for all alternatives in a single
    /// [`ChoiceTask`] (McFadden 1974, eq. 16).
    ///
    /// # Units
    ///
    /// - `task.alternatives[j].features`: same units and column order used during fitting.
    /// - Return value: dimensionless choice probabilities summing to `1.0` up to rounding.
    ///
    /// # Limits
    ///
    /// Runs in `O(task.alternatives.len() * K + K^2)` where `K <= MAX_CHOICE_FEATURES` (`64`). The `K^2` is for a check of
    /// the fit, which reads its whole covariance.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `task.alternatives` is
    ///   empty, any alternative's feature vector length mismatches `self.coefficients.len()`,
    ///   any feature is non-finite, or the [fit checks](ConditionalLogitFit) fail.
    /// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `self.coefficients` holds more
    ///   than [`MAX_CHOICE_FEATURES`] values.
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): utility inner product or
    ///   softmax normalization overflows `binary64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::discrete_choice::{ChoiceAlternative, ChoiceTask, fit_conditional_logit};
    ///
    /// let tasks = vec![
    ///     ChoiceTask {
    ///         alternatives: vec![
    ///             ChoiceAlternative { features: vec![0.0, 0.0], chosen_count: 10.0 },
    ///             ChoiceAlternative { features: vec![1.0, 2.0], chosen_count: 20.0 },
    ///             ChoiceAlternative { features: vec![2.0, 5.0], chosen_count: 10.0 },
    ///         ],
    ///     },
    ///     ChoiceTask {
    ///         alternatives: vec![
    ///             ChoiceAlternative { features: vec![0.0, 0.0], chosen_count: 15.0 },
    ///             ChoiceAlternative { features: vec![1.0, 3.0], chosen_count: 10.0 },
    ///             ChoiceAlternative { features: vec![2.0, 2.5], chosen_count: 25.0 },
    ///         ],
    ///     },
    /// ];
    /// let fit = fit_conditional_logit(&tasks)?;
    /// let probs = fit.predict_task_probabilities(&tasks[0])?;
    /// assert_eq!(probs.len(), 3);
    /// assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn predict_task_probabilities(&self, task: &ChoiceTask) -> Result<Vec<f64>, Error> {
        let k = self.coefficients.len();
        if k > MAX_CHOICE_FEATURES {
            return Err(Error::work_limit(
                "Fitted coefficient count exceeds MAX_CHOICE_FEATURES (64).",
            ));
        }
        if task.alternatives.is_empty() {
            return Err(Error::invalid(
                "Choice task must contain at least one alternative.",
            ));
        }
        let features: Vec<&[f64]> = task
            .alternatives
            .iter()
            .map(|alternative| &alternative.features[..])
            .collect();
        self.predict_shares(&features)
    }
}

/// Named inputs for [`marginal_wtp`].
///
/// Naming `feature_coef` and `price_coef` prevents swapping two `f64` utility coefficients.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MarginalWtpInput {
    /// Utility coefficient `beta_k` for the non-price feature.
    pub feature_coef: f64,
    /// Strictly negative utility coefficient `gamma < 0` for price (utility per currency unit).
    pub price_coef: f64,
}

/// Computes marginal willingness to pay `WTP = -feature_coef / price_coef` from linear-in-price
/// conditional logit utility parameters, refusing non-negative price slopes (`price_coef >= 0`).
///
/// The ratio means nothing while the data do not show that `price_coef` differs from zero. Look at its
/// standard error first.
///
/// # Units
///
/// - `feature_coef`: utility per unit of the feature.
/// - `price_coef`: utility per currency unit (must be `< 0.0`).
/// - Return value: currency units per one-unit increase in the feature.
///
/// # Limits
///
/// `O(1)` scalar operation with no heap allocation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): non-finite inputs.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): `price_coef >= 0.0`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): ratio overflows `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::discrete_choice::{MarginalWtpInput, marginal_wtp};
///
/// let wtp = marginal_wtp(&MarginalWtpInput {
///     feature_coef: 1.5,
///     price_coef: -0.5,
/// })?;
/// assert!((wtp - 3.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional `f64` arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::discrete_choice::marginal_wtp;
///
/// let _ = marginal_wtp(-0.5, 1.5);
/// ```
pub fn marginal_wtp(input: &MarginalWtpInput) -> Result<f64, Error> {
    let MarginalWtpInput {
        feature_coef,
        price_coef,
    } = *input;
    if !feature_coef.is_finite() || !price_coef.is_finite() {
        return Err(Error::invalid("Utility coefficients must be finite."));
    }
    if price_coef >= 0.0 {
        return Err(Error::not_identified(
            "price_coef must be strictly negative to identify willingness to pay (check that feature_coef and price_coef were not swapped).",
        ));
    }
    let wtp = -feature_coef / price_coef;
    if !wtp.is_finite() {
        return Err(Error::out_of_range(
            "Willingness-to-pay ratio overflowed binary64.",
        ));
    }
    Ok(normalize_zero(wtp))
}

/// Named inputs for [`evaluate_price_tiers`].
///
/// Naming `tiers` and `outside_utility` makes the optional no-purchase utility benchmark
/// explicit at the call site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PriceTiersInput<'a> {
    /// Candidate price tiers in the offered menu.
    pub tiers: &'a [TierSpec],
    /// Optional deterministic utility `V_0` of the no-purchase outside option (`None` = forced choice).
    pub outside_utility: Option<f64>,
}

/// Evaluates conditional logit choice shares and expected contribution for a candidate
/// Good/Better/Best (or general `J`-tier) price menu, with optional no-purchase outside
/// option utility `outside_utility` (zero contribution for the outside option).
///
/// # Units
///
/// - `tiers[j].utility` and `outside_utility`: dimensionless log-scale utilities (additive up
///   to a common constant).
/// - `tiers[j].price` and `tiers[j].unit_cost`: currency per unit (same currency across tiers).
/// - Returned `tier_shares`, `outside_share`, and `capture_rate`: dimensionless probabilities in
///   `[0, 1]`; `tier_margins`: currency per unit; `tier_revenues`, `tier_contributions`,
///   `expected_revenue`, and `expected_contribution`: currency per arrival in the same currency
///   units as `price`.
///
/// # Limits
///
/// At most [`MAX_PRICE_TIERS`] (`100,000`) offered tiers.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `tiers` or any
///   non-finite utility, price, cost, or outside utility.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `tiers.len() > MAX_PRICE_TIERS`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): contribution arithmetic
///   overflows `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::discrete_choice::{PriceTiersInput, TierSpec, evaluate_price_tiers};
///
/// let tiers = [
///     TierSpec { utility: 0.5, price: 10.0, unit_cost: 4.0 },
///     TierSpec { utility: 1.0, price: 20.0, unit_cost: 8.0 },
/// ];
/// let eval = evaluate_price_tiers(&PriceTiersInput {
///     tiers: &tiers,
///     outside_utility: Some(0.0),
/// })?;
/// assert!((eval.capture_rate + eval.outside_share - 1.0).abs() < 1e-12);
/// assert!(eval.expected_contribution > 0.0);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::discrete_choice::{TierSpec, evaluate_price_tiers};
///
/// let tiers = [TierSpec { utility: 0.5, price: 10.0, unit_cost: 4.0 }];
/// let _ = evaluate_price_tiers(&tiers, Some(0.0));
/// ```
pub fn evaluate_price_tiers(input: &PriceTiersInput<'_>) -> Result<TierMenuEvaluation, Error> {
    let PriceTiersInput {
        tiers,
        outside_utility,
    } = *input;
    if tiers.is_empty() {
        return Err(Error::invalid(
            "Price-tier evaluation requires at least one offered tier.",
        ));
    }
    if tiers.len() > MAX_PRICE_TIERS {
        return Err(Error::work_limit(
            "Tier count exceeds MAX_PRICE_TIERS (100,000).",
        ));
    }
    if let Some(u0) = outside_utility
        && !u0.is_finite()
    {
        return Err(Error::invalid("Outside option utility must be finite."));
    }
    let mut max_u = outside_utility.unwrap_or(f64::NEG_INFINITY);
    for t in tiers {
        if !t.utility.is_finite() || !t.price.is_finite() || !t.unit_cost.is_finite() {
            return Err(Error::invalid(
                "All tier utilities, prices, and unit costs must be finite.",
            ));
        }
        if t.utility > max_u {
            max_u = t.utility;
        }
    }

    let mut inside_exp_acc = ExactSum::new();
    for t in tiers {
        inside_exp_acc.add((t.utility - max_u).exp());
    }
    let inside_exp = inside_exp_acc.sum("Conditional logit sum overflowed binary64.")?;
    let out_exp = outside_utility.map_or(0.0, |u0| (u0 - max_u).exp());
    let total_exp = out_exp + inside_exp;

    let outside_share = normalize_zero(out_exp / total_exp);
    let capture_rate = normalize_zero(inside_exp / total_exp);
    let mut tier_shares = Vec::new();
    let mut tier_margins = Vec::new();
    let mut tier_revenues = Vec::new();
    let mut tier_contributions = Vec::new();
    tier_shares
        .try_reserve_exact(tiers.len())
        .map_err(|_| Error::work_limit("Tier shares buffer allocation exceeded memory."))?;
    tier_margins
        .try_reserve_exact(tiers.len())
        .map_err(|_| Error::work_limit("Tier margins buffer allocation exceeded memory."))?;
    tier_revenues
        .try_reserve_exact(tiers.len())
        .map_err(|_| Error::work_limit("Tier revenues buffer allocation exceeded memory."))?;
    tier_contributions
        .try_reserve_exact(tiers.len())
        .map_err(|_| Error::work_limit("Tier contributions buffer allocation exceeded memory."))?;
    let mut expected_revenue_acc = ExactSum::new();
    let mut expected_contribution_acc = ExactSum::new();

    for t in tiers {
        let share = (t.utility - max_u).exp() / total_exp;
        let margin = t.price - t.unit_cost;
        let rev = t.price * share;
        let contrib = margin * share;
        if !margin.is_finite() || !rev.is_finite() || !contrib.is_finite() {
            return Err(Error::out_of_range(
                "Tier margin, revenue, or expected contribution overflowed binary64.",
            ));
        }
        expected_revenue_acc.add(rev);
        expected_contribution_acc.add(contrib);
        tier_shares.push(normalize_zero(share));
        tier_margins.push(normalize_zero(margin));
        tier_revenues.push(normalize_zero(rev));
        tier_contributions.push(normalize_zero(contrib));
    }
    let expected_revenue =
        expected_revenue_acc.sum("Conditional logit sum overflowed binary64.")?;
    let expected_contribution =
        expected_contribution_acc.sum("Conditional logit sum overflowed binary64.")?;
    if !expected_revenue.is_finite() || !expected_contribution.is_finite() {
        return Err(Error::out_of_range(
            "Total expected revenue or contribution overflowed binary64.",
        ));
    }

    Ok(TierMenuEvaluation {
        tier_shares,
        outside_share,
        capture_rate,
        tier_margins,
        tier_revenues,
        expected_revenue: normalize_zero(expected_revenue),
        tier_contributions,
        expected_contribution: normalize_zero(expected_contribution),
    })
}
