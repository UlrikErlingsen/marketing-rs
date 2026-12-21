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

//! Bayesian decision analysis and economic Value of Information (EVPI, EVSI, ENGS).
//!
//! This module implements finite-state Bayesian decision theory for marketing research and
//! test-market sizing:
//!
//! - **Prior decision analysis and Expected Opportunity Loss** ([`prior_analysis`], [`evpi`]):
//!   computes expected monetary value (EMV) and expected opportunity loss (EOL / regret) across
//!   candidate actions, identifies the Bayes-optimal prior action, and calculates the Expected
//!   Value of Perfect Information (`EVPI = min_a EOL(a) >= 0`).
//! - **Discrete Bayesian updating** ([`bayes_update`]): computes marginal signal
//!   probabilities `P(z_k)` and posterior state distributions `P(s_j | z_k)` from prior state
//!   probabilities and a row-stochastic signal likelihood matrix `P(z_k | s_j)`.
//! - **Expected Value of Sample Information and Expected Net Gain of Sampling** ([`evsi`]):
//!   evaluates the pre-posterior expected payoff of an imperfect marketing research signal, its
//!   `EVSI` (`0 <= EVSI <= EVPI`), `ENGS = EVSI - sample_cost`, information efficiency
//!   `EVSI / EVPI`, and the optimal signal-contingent decision rule.
//! - **Binomial test-market EVSI and sample size search** ([`binomial_evsi`],
//!   [`optimal_test_sample_size`]): computes the `n`-trial binomial likelihood table
//!   `P(k | s_j)` in log space and searches for the test-market sample size `n*`
//!   maximizing `ENGS(n) = EVSI(n) - (fixed_cost + variable_cost_per_unit * n)`.
//!
//! All payoffs and research costs are dimensionless floating-point scalars in a single
//! caller-chosen monetary unit.
//!
//! # Sources and conventions
//!
//! - H. Raiffa and R. Schlaifer (1961), *Applied Statistical Decision Theory*, Boston: terminal opportunity
//!   loss, eq. (4-14), p. 84; EVPI, eqs. (4-28)-(4-32), p. 88; conditional and expected value of sample
//!   information and ENGS, eqs. (4-33)-(4-38), pp. 89-91; the bound on optimal sample size, eq. (4-26), p. 87.
//! - R. A. Howard (1966), "Information Value Theory", *IEEE Transactions on Systems Science and
//!   Cybernetics* 2(1), 22-26. <https://doi.org/10.1109/TSSC.1966.300074>. The value of clairvoyance is the
//!   expected value with clairvoyance less the expected value without it, eqs. (13), (14) and (17), pp. 24-25.
//!
//! Conventions of this crate:
//!
//! - Payoffs are treated as utilities that are linear in the monetary unit (a risk-neutral decision
//!   maker), and the research cost is subtracted from them. This is the additive case in which Raiffa and
//!   Schlaifer (1961) define EVPI, EVSI and ENGS (Section 4.2, eqs. (4-1) and (4-12), pp. 79-84).
//! - Payoff matrices are action-major: `payoffs[action][state]` is the payoff of choosing
//!   `action` when `state` occurs.
//! - Likelihood matrices are state-major: `likelihood_matrix[state][signal] = P(signal | state)`,
//!   with each row summing to `1.0` within `1e-9`.
//! - Prior probabilities must be nonnegative and sum to `1.0` within `1e-9`.
//! - The optimal action has the largest computed expected payoff, and the smallest action index
//!   wins when computed payoffs are equal. Mathematically equal payoffs, such as the same
//!   payoffs in another state order, can compute to different values.
//! - Zero-probability signals (`P(z_k) == 0.0`) record `None` for their posterior distribution,
//!   optimal action, and posterior expected payoff, contributing `0.0` to the pre-posterior sum.
//! - [`binomial_evsi`] and [`optimal_test_sample_size`] enforce
//!   [`MAX_BINOMIAL_SAMPLE_SIZE`] (`100_000`) before allocation.
//!
//! ```
//! use marketing::decision::{
//!     DecisionProblem, binomial_evsi, evsi, optimal_test_sample_size, prior_analysis,
//! };
//!
//! // Two-action launch decision under High (40%) vs Low (60%) demand states.
//! let problem = DecisionProblem::new(
//!     vec![0.40, 0.60],
//!     vec![
//!         vec![200_000.0, -100_000.0], // Action 0: Launch
//!         vec![0.0, 0.0],              // Action 1: Do not launch
//!     ],
//! )?;
//! let prior = prior_analysis(&problem)?;
//! assert_eq!(prior.optimal_action, 0);
//! assert!((prior.optimal_expected_payoff - 20_000.0).abs() < 1e-9);
//! assert!((prior.evpi - 60_000.0).abs() < 1e-9);
//!
//! // Survey with 80% accuracy in each state, costing 10,000.
//! let likelihood = vec![vec![0.80, 0.20], vec![0.20, 0.80]];
//! let res = evsi(&problem, &likelihood, 10_000.0)?;
//! assert!(res.evsi > 0.0 && res.evsi <= res.evpi + 1e-9);
//! assert!((res.engs - (res.evsi - 10_000.0)).abs() < 1e-9);
//!
//! // Binomial test market where response rate is 35% in High state and 15% in Low state.
//! let test = binomial_evsi(&problem, &[0.35, 0.15], 30, 5_000.0)?;
//! assert!(test.evsi > 0.0 && test.evsi <= prior.evpi + 1e-9);
//! let opt_n = optimal_test_sample_size(&problem, &[0.35, 0.15], 2_000.0, 150.0, 80)?;
//! assert!(opt_n.engs >= 0.0);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::Error;
use statrs::function::gamma::ln_gamma;

/// Maximum binomial sample size admitted by [`binomial_evsi`] and [`optimal_test_sample_size`].
pub const MAX_BINOMIAL_SAMPLE_SIZE: u32 = 100_000;

const PROB_SUM_TOL: f64 = 1e-9;

/// Finite-state Bayesian decision problem with prior state probabilities and an action-by-state
/// payoff table.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DecisionProblem {
    /// Prior probabilities `[P(s_0), ..., P(s_{S-1})]`, nonnegative and summing to `1.0` within `1e-9`.
    pub priors: Vec<f64>,
    /// Payoff matrix `payoffs[action][state]` of shape `(num_actions, num_states)`.
    pub payoffs: Vec<Vec<f64>>,
}

impl DecisionProblem {
    /// Construct and validate a [`DecisionProblem`].
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `priors` or
    /// `payoffs` is empty, any payoff row length does not match `priors.len()`, any probability is
    /// negative or nonfinite, `priors` do not sum to `1.0` within `1e-9`, or any payoff is
    /// nonfinite.
    pub fn new(priors: Vec<f64>, payoffs: Vec<Vec<f64>>) -> Result<Self, Error> {
        let problem = Self { priors, payoffs };
        problem.validate()?;
        Ok(problem)
    }

    /// Validate priors and payoff table.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for an invalid probability vector, an empty table,
    /// a row with the wrong number of states or a nonfinite payoff.
    pub fn validate(&self) -> Result<(), Error> {
        validate_prob_vector(&self.priors, "prior probabilities")?;
        if self.payoffs.is_empty() {
            return Err(Error::invalid("payoffs must contain at least one action"));
        }
        let n_states = self.priors.len();
        for row in &self.payoffs {
            if row.len() != n_states {
                return Err(Error::invalid(
                    "every payoff row must have length equal to priors.len()",
                ));
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(Error::invalid("all payoffs must be finite"));
            }
        }
        Ok(())
    }
}

/// Prior decision analysis and Expected Value of Perfect Information (Raiffa & Schlaifer 1961, eqs.
/// (4-27)-(4-32), p. 88).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PriorAnalysis {
    /// Expected monetary value `EMV(a) = sum_s P(s) * U(a, s)` for each action `a`.
    pub expected_payoffs: Vec<f64>,
    /// Expected opportunity loss `EOL(a) = sum_s P(s) * (max_{a'} U(a', s) - U(a, s))` for each
    /// action `a`.
    pub expected_opportunity_losses: Vec<f64>,
    /// Index of the action with the largest computed prior expected payoff (smallest index when
    /// computed payoffs are equal).
    pub optimal_action: usize,
    /// Maximum prior expected payoff `max_a EMV(a)`.
    pub optimal_expected_payoff: f64,
    /// Expected payoff with perfect information `EVwPI = sum_s P(s) * max_a U(a, s)`.
    pub expected_value_with_perfect_info: f64,
    /// Expected opportunity loss of the action with highest computed expected payoff.
    /// In the model this equals both `min_a EOL(a)` and `EVwPI - optimal_expected_payoff`.
    /// Rounding can affect the action selected and both identities.
    pub evpi: f64,
}

/// Discrete Bayesian update from priors and a signal likelihood matrix.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BayesUpdateResult {
    /// Marginal probability `P(z_k) = sum_s P(s) * P(z_k | s)` for each signal `k`.
    pub signal_probabilities: Vec<f64>,
    /// Posterior state distribution `P(s | z_k)` for each signal `k`, or `None` when
    /// `P(z_k) == 0.0`.
    pub posteriors: Vec<Option<Vec<f64>>>,
}

/// Pre-posterior analysis of an imperfect information source (EVSI and ENGS).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EvsiResult {
    /// Bayes-optimal action under the prior alone.
    pub prior_optimal_action: usize,
    /// Optimal expected payoff under the prior alone.
    pub prior_expected_payoff: f64,
    /// Pre-posterior expected payoff with sample information `EVwSI`.
    pub expected_value_with_sample_info: f64,
    /// Expected Value of Perfect Information (`EVPI >= EVSI >= 0`).
    pub evpi: f64,
    /// Expected Value of Sample Information `EVSI = EVwSI - prior_expected_payoff >= 0`.
    pub evsi: f64,
    /// Cost of obtaining the sample / research signal.
    pub sample_cost: f64,
    /// Expected Net Gain of Sampling `ENGS = EVSI - sample_cost`.
    pub engs: f64,
    /// Information efficiency `EVSI / EVPI` in `[0, 1]`, or `None` when `EVPI == 0`.
    pub information_efficiency: Option<f64>,
    /// Marginal probability `P(z_k)` of each signal outcome `k`.
    pub signal_probabilities: Vec<f64>,
    /// Optimal action conditional on observing signal `k` (`None` when `P(z_k) == 0`).
    pub optimal_action_by_signal: Vec<Option<usize>>,
    /// Posterior expected payoff conditional on observing signal `k` (`None` when `P(z_k) == 0`).
    pub posterior_expected_payoff_by_signal: Vec<Option<f64>>,
}

/// Result of the binomial test-market sample size search.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OptimalSampleSizeResult {
    /// Selected sample size `n*` in `0..=max_sample_size` (`0` means skip research and act on the
    /// prior).
    pub optimal_sample_size: u32,
    /// Expected Value of Sample Information at `n*` (`0.0` when `n* == 0`).
    pub evsi: f64,
    /// Total research cost at `n*` (`0.0` when `n* == 0`; `fixed_cost + variable_cost * n*` when
    /// `n* >= 1`).
    pub sample_cost: f64,
    /// Selected Expected Net Gain of Sampling `ENGS(n*) >= 0`.
    pub engs: f64,
    /// Expected Value of Perfect Information upper bound.
    pub evpi: f64,
    /// Prior optimal expected payoff without research.
    pub prior_expected_payoff: f64,
    /// Information efficiency `EVSI(n*) / EVPI`, or `None` when `EVPI == 0`.
    pub information_efficiency: Option<f64>,
}

fn validate_prob_vector(probs: &[f64], label: &'static str) -> Result<(), Error> {
    if probs.is_empty() {
        return Err(Error::invalid(label));
    }
    let mut sum = 0.0;
    for &p in probs {
        if !p.is_finite() || p < 0.0 {
            return Err(Error::invalid(label));
        }
        sum += p;
    }
    if !sum.is_finite() || (sum - 1.0).abs() > PROB_SUM_TOL {
        return Err(Error::invalid(label));
    }
    Ok(())
}

fn validate_likelihood_matrix(
    n_states: usize,
    likelihood_matrix: &[Vec<f64>],
) -> Result<usize, Error> {
    if likelihood_matrix.len() != n_states {
        return Err(Error::invalid(
            "likelihood_matrix must have one row per state",
        ));
    }
    let n_signals = likelihood_matrix[0].len();
    if n_signals == 0 {
        return Err(Error::invalid(
            "likelihood_matrix must have at least one signal column",
        ));
    }
    for row in likelihood_matrix {
        if row.len() != n_signals {
            return Err(Error::invalid(
                "all rows of likelihood_matrix must have equal length",
            ));
        }
        validate_prob_vector(
            row,
            "each row of likelihood_matrix must be nonnegative and sum to 1",
        )?;
    }
    Ok(n_signals)
}

/// Perform prior Bayesian decision analysis and compute Expected Opportunity Loss and EVPI
/// (Raiffa & Schlaifer 1961, eqs. (4-14) and (4-29)-(4-32), pp. 84-88; Howard 1966, eqs. (13), (14) and
/// (17), pp. 24-25).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `problem` is invalid or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on numerical overflow.
pub fn prior_analysis(problem: &DecisionProblem) -> Result<PriorAnalysis, Error> {
    problem.validate()?;
    let n_actions = problem.payoffs.len();
    let n_states = problem.priors.len();

    let mut expected_payoffs = Vec::with_capacity(n_actions);
    let mut best_action = 0usize;
    let mut best_emv = f64::NEG_INFINITY;

    for (a, row) in problem.payoffs.iter().enumerate() {
        let mut emv = 0.0;
        for (&p, &u) in problem.priors.iter().zip(row.iter()) {
            emv += p * u;
        }
        if !emv.is_finite() {
            return Err(Error::out_of_range("expected payoff overflowed"));
        }
        expected_payoffs.push(emv);
        if emv > best_emv {
            best_emv = emv;
            best_action = a;
        }
    }

    // Best payoff achievable in each state under perfect information.
    let mut best_in_state = vec![f64::NEG_INFINITY; n_states];
    for row in &problem.payoffs {
        for (s, &u) in row.iter().enumerate() {
            if u > best_in_state[s] {
                best_in_state[s] = u;
            }
        }
    }

    let mut evwpi = 0.0;
    for (&p, &u_best) in problem.priors.iter().zip(best_in_state.iter()) {
        evwpi += p * u_best;
    }
    if !evwpi.is_finite() {
        return Err(Error::out_of_range(
            "expected value with perfect information overflowed",
        ));
    }

    let mut eols = Vec::with_capacity(n_actions);
    for row in &problem.payoffs {
        let mut eol = 0.0;
        for s in 0..n_states {
            let regret = (best_in_state[s] - row[s]).max(0.0);
            eol += problem.priors[s] * regret;
        }
        if !eol.is_finite() {
            return Err(Error::out_of_range("expected opportunity loss overflowed"));
        }
        eols.push(eol);
    }

    // Computing EVPI via the selected action's EOL avoids subtractive cancellation when EVwPI and EMV*
    // are both large and close!
    let evpi = eols[best_action].max(0.0);

    Ok(PriorAnalysis {
        expected_payoffs,
        expected_opportunity_losses: eols,
        optimal_action: best_action,
        optimal_expected_payoff: best_emv,
        expected_value_with_perfect_info: evwpi,
        evpi,
    })
}

/// Compute the Expected Value of Perfect Information `EVPI >= 0` for a [`DecisionProblem`].
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) under the same conditions as
/// [`prior_analysis`].
pub fn evpi(problem: &DecisionProblem) -> Result<f64, Error> {
    Ok(prior_analysis(problem)?.evpi)
}

/// Compute marginal signal probabilities and posterior state distributions from prior
/// probabilities and a row-stochastic signal likelihood matrix `likelihood_matrix[state][signal]`.
/// The marginal likelihood and the posterior follow Raiffa & Schlaifer (1961, eqs. (2-1) and (2-2), p. 29),
/// where the posterior is defined only for a signal with positive marginal probability.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `priors` or
/// `likelihood_matrix` are invalid or have mismatched dimensions.
pub fn bayes_update(
    priors: &[f64],
    likelihood_matrix: &[Vec<f64>],
) -> Result<BayesUpdateResult, Error> {
    validate_prob_vector(
        priors,
        "prior probabilities must be nonnegative and sum to 1",
    )?;
    let n_states = priors.len();
    let n_signals = validate_likelihood_matrix(n_states, likelihood_matrix)?;

    let mut signal_probabilities = vec![0.0; n_signals];
    let mut posteriors = Vec::with_capacity(n_signals);

    for (k, sig_p) in signal_probabilities.iter_mut().enumerate() {
        let mut marg = 0.0;
        for s in 0..n_states {
            marg += priors[s] * likelihood_matrix[s][k];
        }
        *sig_p = marg;
        if marg > 0.0 {
            let mut post = Vec::with_capacity(n_states);
            for s in 0..n_states {
                post.push((priors[s] * likelihood_matrix[s][k]) / marg);
            }
            posteriors.push(Some(post));
        } else {
            posteriors.push(None);
        }
    }

    Ok(BayesUpdateResult {
        signal_probabilities,
        posteriors,
    })
}

/// Compute Expected Value of Sample Information (`EVSI`) and Expected Net Gain of Sampling
/// (`ENGS = EVSI - sample_cost`) for an arbitrary discrete signal likelihood matrix
/// `likelihood_matrix[state][signal] = P(signal | state)`. EVSI is the expectation of the conditional
/// value of sample information against the prior-optimal action, and ENGS subtracts the expected cost
/// (Raiffa & Schlaifer 1961, eqs. (4-33)-(4-38), pp. 89-91). Howard (1966, p. 25) bounds the value of any
/// information by the value of clairvoyance.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `problem` or
/// `likelihood_matrix` are invalid or `sample_cost` is negative or nonfinite, or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn evsi(
    problem: &DecisionProblem,
    likelihood_matrix: &[Vec<f64>],
    sample_cost: f64,
) -> Result<EvsiResult, Error> {
    if !sample_cost.is_finite() || sample_cost < 0.0 {
        return Err(Error::invalid("sample_cost must be finite and nonnegative"));
    }
    let prior = prior_analysis(problem)?;
    let bayes = bayes_update(&problem.priors, likelihood_matrix)?;
    let n_states = problem.priors.len();
    let n_signals = bayes.signal_probabilities.len();

    let mut evwsi = 0.0;
    let mut evsi_direct = 0.0;
    let mut opt_action_by_sig = Vec::with_capacity(n_signals);
    let mut post_emv_by_sig = Vec::with_capacity(n_signals);

    for k in 0..n_signals {
        let pz = bayes.signal_probabilities[k];
        let Some(post) = &bayes.posteriors[k] else {
            opt_action_by_sig.push(None);
            post_emv_by_sig.push(None);
            continue;
        };

        let mut best_a = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        let mut prior_action_post_val = 0.0;
        for (a, row) in problem.payoffs.iter().enumerate() {
            let mut val = 0.0;
            for s in 0..n_states {
                val += post[s] * row[s];
            }
            if !val.is_finite() {
                return Err(Error::out_of_range("posterior expected payoff overflowed"));
            }
            if a == prior.optimal_action {
                prior_action_post_val = val;
            }
            if val > best_val {
                best_val = val;
                best_a = a;
            }
        }

        evwsi += pz * best_val;
        // Cancellation-free EVSI = sum_k P(z_k) * (max_a E[U(a)|z_k] - E[U(a_prior*)|z_k]) >= 0!
        evsi_direct += pz * (best_val - prior_action_post_val).max(0.0);
        opt_action_by_sig.push(Some(best_a));
        post_emv_by_sig.push(Some(best_val));
    }

    if !evwsi.is_finite() || !evsi_direct.is_finite() {
        return Err(Error::out_of_range("EVSI calculation overflowed"));
    }

    // Clamp tiny floating-point overshoot against EVPI to preserve 0 <= EVSI <= EVPI.
    let evsi_val = evsi_direct.clamp(0.0, prior.evpi);
    let engs = evsi_val - sample_cost;
    let efficiency = if prior.evpi > 0.0 {
        Some((evsi_val / prior.evpi).clamp(0.0, 1.0))
    } else {
        None
    };

    Ok(EvsiResult {
        prior_optimal_action: prior.optimal_action,
        prior_expected_payoff: prior.optimal_expected_payoff,
        expected_value_with_sample_info: evwsi,
        evpi: prior.evpi,
        evsi: evsi_val,
        sample_cost,
        engs,
        information_efficiency: efficiency,
        signal_probabilities: bayes.signal_probabilities,
        optimal_action_by_signal: opt_action_by_sig,
        posterior_expected_payoff_by_signal: post_emv_by_sig,
    })
}

/// Exact binomial PMF `P(K = k | n, p)` evaluated in log space via `ln_gamma`.
#[inline]
fn binomial_pmf(n: u32, k: u32, p: f64, ln_n_fact: f64) -> f64 {
    if p == 0.0 {
        return if k == 0 { 1.0 } else { 0.0 };
    }
    if p == 1.0 {
        return if k == n { 1.0 } else { 0.0 };
    }
    if n == 1 {
        return if k == 1 { p } else { 1.0 - p };
    }
    if n == 2 {
        return match k {
            0 => (1.0 - p) * (1.0 - p),
            1 => 2.0 * p * (1.0 - p),
            _ => p * p,
        };
    }
    let nf = f64::from(n);
    let kf = f64::from(k);
    let log_comb = ln_n_fact - ln_gamma(kf + 1.0) - ln_gamma(nf - kf + 1.0);
    let log_p = log_comb + kf * p.ln() + (nf - kf) * (-p).ln_1p();
    if log_p < -745.0 { 0.0 } else { log_p.exp() }
}

fn validate_binomial_probs(n_states: usize, probs: &[f64]) -> Result<(), Error> {
    if probs.len() != n_states {
        return Err(Error::invalid(
            "state_success_probs must have length equal to priors.len()",
        ));
    }
    for &p in probs {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(Error::invalid(
                "each state success probability must be finite and in [0, 1]",
            ));
        }
    }
    Ok(())
}

/// Fast allocation-light binomial EVSI scalar evaluation using precomputed `ln(k!)` and
/// per-state Bernstein tail bounds so out-of-support `k` values are skipped without `ln_gamma`.
#[allow(clippy::too_many_arguments)]
fn eval_binomial_evsi_fast(
    problem: &DecisionProblem,
    prior: &PriorAnalysis,
    state_success_probs: &[f64],
    ln_p: &[f64],
    ln_q: &[f64],
    ln_fact: &[f64],
    sample_size: u32,
    cache: &mut [f64],
    joint: &mut [f64],
    k_lo_state: &mut [u32],
    k_hi_state: &mut [u32],
) -> Result<f64, Error> {
    if sample_size == 0 {
        return Ok(0.0);
    }
    let idx = sample_size as usize;
    if !cache[idx].is_nan() {
        return Ok(cache[idx]);
    }

    let n_states = problem.priors.len();
    let nf = f64::from(sample_size);
    let ln_n_fact = ln_fact[idx];

    let mut global_k_lo = sample_size;
    let mut global_k_hi = 0u32;
    for s in 0..n_states {
        let p = state_success_probs[s];
        let (lo, hi) = if p == 0.0 {
            (0, 0)
        } else if p == 1.0 {
            (sample_size, sample_size)
        } else {
            // Bernstein inequality guarantees P(|K - np| >= t) <= 2 exp(-t^2 / (2np(1-p) + 2t/3)).
            // Choosing t >= sqrt(1520 np(1-p)) + 1000 ensures exponent < -760 (< 2^-1075 = 0.0 in f64).
            let var = nf * p * (1.0 - p);
            let delta = (1520.0 * var).sqrt() + 1000.0;
            let mean = nf * p;
            let lo = (mean - delta).floor().max(0.0) as u32;
            let hi = (mean + delta).ceil().min(nf) as u32;
            (lo, hi)
        };
        k_lo_state[s] = lo;
        k_hi_state[s] = hi;
        if lo < global_k_lo {
            global_k_lo = lo;
        }
        if hi > global_k_hi {
            global_k_hi = hi;
        }
    }

    let mut evsi_direct = 0.0;
    for k in global_k_lo..=global_k_hi {
        let mut pz = 0.0;
        let k_usize = k as usize;
        let n_minus_k_usize = idx - k_usize;
        let kf = f64::from(k);
        let nmkf = f64::from(sample_size - k);
        for s in 0..n_states {
            if k < k_lo_state[s] || k > k_hi_state[s] {
                joint[s] = 0.0;
                continue;
            }
            let p = state_success_probs[s];
            let pmf = if sample_size <= 2 || p == 0.0 || p == 1.0 {
                binomial_pmf(sample_size, k, p, ln_n_fact)
            } else {
                let log_comb = ln_n_fact - ln_fact[k_usize] - ln_fact[n_minus_k_usize];
                let log_p = log_comb + kf * ln_p[s] + nmkf * ln_q[s];
                if log_p < -745.0 { 0.0 } else { log_p.exp() }
            };
            let j = problem.priors[s] * pmf;
            joint[s] = j;
            pz += j;
        }
        if pz <= 0.0 {
            continue;
        }
        let mut best_unnorm = f64::NEG_INFINITY;
        let mut prior_unnorm = 0.0;
        for (a, row) in problem.payoffs.iter().enumerate() {
            let mut sum = 0.0;
            for s in 0..n_states {
                sum += joint[s] * row[s];
            }
            if !sum.is_finite() {
                return Err(Error::out_of_range("binomial EVSI overflowed"));
            }
            if a == prior.optimal_action {
                prior_unnorm = sum;
            }
            if sum > best_unnorm {
                best_unnorm = sum;
            }
        }
        evsi_direct += (best_unnorm - prior_unnorm).max(0.0);
    }

    let result = evsi_direct.clamp(0.0, prior.evpi);
    cache[idx] = result;
    Ok(result)
}

/// Compute Expected Value of Sample Information (`EVSI`) for an `n`-trial binomial test
/// market or survey where state `s_j` generates positive responses with probability
/// `state_success_probs[j]`.
///
/// Signal `k` (`0..=sample_size`) corresponds to observing `k` positive responses out of
/// `sample_size` independent Bernoulli trials.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `problem` is invalid,
/// `state_success_probs` does not match `priors.len()` or contains values outside `[0, 1]`, or
/// `sample_cost < 0`; [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if
/// `sample_size > MAX_BINOMIAL_SAMPLE_SIZE`; or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn binomial_evsi(
    problem: &DecisionProblem,
    state_success_probs: &[f64],
    sample_size: u32,
    sample_cost: f64,
) -> Result<EvsiResult, Error> {
    problem.validate()?;
    validate_binomial_probs(problem.priors.len(), state_success_probs)?;
    if sample_size > MAX_BINOMIAL_SAMPLE_SIZE {
        return Err(Error::work_limit(
            "sample_size exceeds MAX_BINOMIAL_SAMPLE_SIZE",
        ));
    }
    let n_states = problem.priors.len();
    let n_signals = (sample_size as usize) + 1;
    let ln_n_fact = ln_gamma(f64::from(sample_size) + 1.0);
    let mut likelihood_matrix = Vec::with_capacity(n_states);
    for &p in state_success_probs {
        let mut row = Vec::with_capacity(n_signals);
        let mut row_sum = 0.0;
        for k in 0..=sample_size {
            let pmf = binomial_pmf(sample_size, k, p, ln_n_fact);
            row_sum += pmf;
            row.push(pmf);
        }
        // Normalize tiny rounding drift on large n so row sums to 1.0 cleanly.
        if row_sum > 0.0 {
            for v in &mut row {
                *v /= row_sum;
            }
        }
        likelihood_matrix.push(row);
    }
    evsi(problem, &likelihood_matrix, sample_cost)
}

/// Search for a sample size `n*` in `0..=max_sample_size` for a binomial test market or
/// survey maximizing Expected Net Gain of Sampling:
///
/// - For `n = 0`: `EVSI(0) = 0`, `cost(0) = 0`, `ENGS(0) = 0` (act directly on prior).
/// - For `n >= 1`: `cost(n) = fixed_cost + variable_cost_per_unit * n`, `ENGS(n) = EVSI(n) - cost(n)`.
///   The fixed cost is paid only when a sample is taken (Raiffa & Schlaifer 1961, Section 5.5.6,
///   pp. 123-124). In the model a cost at least as high as EVPI cannot beat no sampling.
///
/// The search prunes intervals using the monotonicity of EVSI in the model. The
/// bounds use floating-point estimates. At zero variable cost it can skip later
/// sizes whose upper bound is within `1e-11 * (1 + EVPI + |best ENGS|)` of a positive
/// incumbent. Rounding and pruning can change which size wins.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `problem` or
/// `state_success_probs` are invalid or either cost is negative/nonfinite;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if
/// `max_sample_size > MAX_BINOMIAL_SAMPLE_SIZE`; or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on overflow.
pub fn optimal_test_sample_size(
    problem: &DecisionProblem,
    state_success_probs: &[f64],
    fixed_cost: f64,
    variable_cost_per_unit: f64,
    max_sample_size: u32,
) -> Result<OptimalSampleSizeResult, Error> {
    let prior = prior_analysis(problem)?;
    validate_binomial_probs(problem.priors.len(), state_success_probs)?;
    if !fixed_cost.is_finite() || fixed_cost < 0.0 {
        return Err(Error::invalid("fixed_cost must be finite and nonnegative"));
    }
    if !variable_cost_per_unit.is_finite() || variable_cost_per_unit < 0.0 {
        return Err(Error::invalid(
            "variable_cost_per_unit must be finite and nonnegative",
        ));
    }
    if max_sample_size > MAX_BINOMIAL_SAMPLE_SIZE {
        return Err(Error::work_limit(
            "max_sample_size exceeds MAX_BINOMIAL_SAMPLE_SIZE",
        ));
    }

    let mut best_n = 0u32;
    let mut best_evsi = 0.0;
    let mut best_cost = 0.0;
    let mut best_engs = 0.0;

    if max_sample_size >= 1 {
        let cost_1 = fixed_cost + variable_cost_per_unit;
        if !cost_1.is_finite() {
            return Err(Error::out_of_range("sample cost overflowed"));
        }
        if prior.evpi - cost_1 > best_engs {
            let effective_max = if variable_cost_per_unit == 0.0 {
                max_sample_size
            } else {
                let raw_limit = (prior.evpi - fixed_cost) / variable_cost_per_unit;
                let cap = if !raw_limit.is_finite() || raw_limit >= f64::from(max_sample_size) {
                    max_sample_size
                } else {
                    raw_limit.ceil().max(1.0) as u32
                };
                let mut valid_hi = cap;
                for n in cap..=max_sample_size {
                    let cost_n = fixed_cost + variable_cost_per_unit * f64::from(n);
                    if !cost_n.is_finite() {
                        return Err(Error::out_of_range("sample cost overflowed"));
                    }
                    if prior.evpi - cost_n <= best_engs {
                        valid_hi = n.saturating_sub(1);
                        break;
                    }
                    valid_hi = n;
                }
                if valid_hi == max_sample_size {
                    let cost_hi = fixed_cost + variable_cost_per_unit * f64::from(valid_hi);
                    if !cost_hi.is_finite() {
                        return Err(Error::out_of_range("sample cost overflowed"));
                    }
                }
                valid_hi.clamp(1, max_sample_size)
            };

            let n_states = problem.priors.len();
            let max_idx = effective_max as usize;
            let ln_fact: Vec<f64> = (0..=max_idx).map(|k| ln_gamma((k as f64) + 1.0)).collect();
            let ln_p: Vec<f64> = state_success_probs
                .iter()
                .map(|&p| if p == 0.0 { f64::NEG_INFINITY } else { p.ln() })
                .collect();
            let ln_q: Vec<f64> = state_success_probs
                .iter()
                .map(|&p| {
                    if p == 1.0 {
                        f64::NEG_INFINITY
                    } else {
                        (-p).ln_1p()
                    }
                })
                .collect();
            let mut cache = vec![f64::NAN; max_idx + 1];
            let mut joint = vec![0.0_f64; n_states];
            let mut k_lo_state = vec![0u32; n_states];
            let mut k_hi_state = vec![0u32; n_states];

            let mut best = (best_n, best_evsi, best_cost, best_engs);
            let consider_n = |n: u32,
                              best: &mut (u32, f64, f64, f64),
                              cache: &mut [f64],
                              joint: &mut [f64],
                              k_lo_state: &mut [u32],
                              k_hi_state: &mut [u32]|
             -> Result<f64, Error> {
                let cost = fixed_cost + variable_cost_per_unit * f64::from(n);
                if !cost.is_finite() {
                    return Err(Error::out_of_range("sample cost overflowed"));
                }
                let evsi_n = eval_binomial_evsi_fast(
                    problem,
                    &prior,
                    state_success_probs,
                    &ln_p,
                    &ln_q,
                    &ln_fact,
                    n,
                    cache,
                    joint,
                    k_lo_state,
                    k_hi_state,
                )?;
                let engs_n = evsi_n - cost;
                if engs_n > best.3 || (engs_n == best.3 && best.0 > 0 && n < best.0) {
                    *best = (n, evsi_n, cost, engs_n);
                }
                Ok(evsi_n)
            };

            if effective_max <= 64 {
                for n in 1..=effective_max {
                    consider_n(
                        n,
                        &mut best,
                        &mut cache,
                        &mut joint,
                        &mut k_lo_state,
                        &mut k_hi_state,
                    )?;
                }
            } else {
                let _ = consider_n(
                    1,
                    &mut best,
                    &mut cache,
                    &mut joint,
                    &mut k_lo_state,
                    &mut k_hi_state,
                )?;
                let evsi_max = consider_n(
                    effective_max,
                    &mut best,
                    &mut cache,
                    &mut joint,
                    &mut k_lo_state,
                    &mut k_hi_state,
                )?;
                if effective_max > 2 {
                    // Explicit stack holds `(lo, hi, evsi_at_hi)` intervals processed left-first.
                    let mut stack = vec![(2u32, effective_max - 1, evsi_max)];
                    while let Some((lo, hi, evsi_hi)) = stack.pop() {
                        if lo > hi {
                            continue;
                        }
                        let cost_lo = fixed_cost + variable_cost_per_unit * f64::from(lo);
                        let ub = evsi_hi - cost_lo;
                        let tol = 1e-11 * (1.0 + prior.evpi + best.3.abs());
                        if ub + tol < best.3
                            || (variable_cost_per_unit == 0.0
                                && best.0 > 0
                                && lo > best.0
                                && ub <= best.3 + tol)
                        {
                            continue;
                        }
                        if hi - lo <= 8 {
                            for n in lo..=hi {
                                let cost_n = fixed_cost + variable_cost_per_unit * f64::from(n);
                                if evsi_hi - cost_n + tol < best.3 {
                                    break;
                                }
                                consider_n(
                                    n,
                                    &mut best,
                                    &mut cache,
                                    &mut joint,
                                    &mut k_lo_state,
                                    &mut k_hi_state,
                                )?;
                            }
                        } else {
                            let mid = lo + (hi - lo) / 2;
                            let evsi_mid = consider_n(
                                mid,
                                &mut best,
                                &mut cache,
                                &mut joint,
                                &mut k_lo_state,
                                &mut k_hi_state,
                            )?;
                            // Push right child first so left child is popped and explored first.
                            if mid < hi {
                                stack.push((mid + 1, hi, evsi_hi));
                            }
                            if lo < mid {
                                stack.push((lo, mid - 1, evsi_mid));
                            }
                        }
                    }
                }
            }
            (best_n, best_evsi, best_cost, best_engs) = best;
        }
    }

    let efficiency = if prior.evpi > 0.0 {
        Some((best_evsi / prior.evpi).clamp(0.0, 1.0))
    } else {
        None
    };

    Ok(OptimalSampleSizeResult {
        optimal_sample_size: best_n,
        evsi: best_evsi,
        sample_cost: best_cost,
        engs: best_engs,
        evpi: prior.evpi,
        prior_expected_payoff: prior.optimal_expected_payoff,
        information_efficiency: efficiency,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn perfect_and_uninformative_signal_bounds() {
        let problem =
            DecisionProblem::new(vec![0.4, 0.6], vec![vec![200.0, -100.0], vec![0.0, 0.0]])
                .unwrap();

        // Identity likelihood -> EVSI == EVPI exactly.
        let perfect = evsi(&problem, &[vec![1.0, 0.0], vec![0.0, 1.0]], 0.0).unwrap();
        assert!((perfect.evsi - perfect.evpi).abs() < 1e-12);
        assert!((perfect.information_efficiency.unwrap() - 1.0).abs() < 1e-12);

        // Identical rows -> uninformative signal -> EVSI == 0.
        let noise = evsi(&problem, &[vec![0.7, 0.3], vec![0.7, 0.3]], 0.0).unwrap();
        assert!(noise.evsi.abs() < 1e-12);
        assert!(noise.information_efficiency.unwrap().abs() < 1e-12);
    }

    #[test]
    fn refusals_cover_invalid_priors_likelihoods_and_work_limit() {
        assert_eq!(
            DecisionProblem::new(vec![0.3, 0.3], vec![vec![1.0, 2.0]])
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        let p =
            DecisionProblem::new(vec![0.5, 0.5], vec![vec![10.0, -5.0], vec![0.0, 0.0]]).unwrap();
        assert_eq!(
            evsi(&p, &[vec![0.5, 0.6], vec![0.5, 0.5]], 0.0)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            binomial_evsi(&p, &[0.6, 0.4], MAX_BINOMIAL_SAMPLE_SIZE + 1, 0.0)
                .unwrap_err()
                .kind(),
            ErrorKind::WorkLimit
        );
    }
}
