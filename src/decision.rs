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
//!   `EVSI / EVPI` where `EVPI > 0`, and the optimal signal-contingent decision rule.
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
//! - Probabilities that miss 1 within that tolerance count as shares of their total: the priors as one list, and each
//!   row of a likelihood matrix by itself. Every result is worked out from the same shares, rounded to doubles.
//! - The optimal action has the largest expected payoff, and the smallest action index wins when two are
//!   equal. The sums of probabilities times payoffs are compared exactly, from the numbers
//!   [as stored](crate#numbers-as-stored). So the order of the states does not matter, and neither does a high
//!   level that all payoffs share.
//! - [`optimal_test_sample_size`] adds up what a sample gains with about 32 digits, and exactly only where the rounding
//!   could change which action is better. So the order of the states can change the last digits of its `evsi` and `engs`.
//! - A signal with a probability of 0, or one too small to store as a double, records `None` for its
//!   posterior distribution, optimal action, and posterior expected payoff, contributing `0.0` to the
//!   pre-posterior sum.
//! - A signal with a probability below `1e-250` adds nothing to `EVwSI` and `EVSI`. Its action, payoff and posterior
//!   distribution are still given.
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
use crate::bgbb::dd::{self, Dd};
use crate::close_fit::add_up_to_one;
use crate::exact_sum::ExactSum;
use crate::whole::shares_out;
use statrs::function::gamma::ln_gamma;
use std::ops::RangeInclusive;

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
    /// Index of the action with the largest prior expected payoff (smallest index when two are equal). Two
    /// payoffs that differ can still round to the same number in `expected_payoffs`.
    pub optimal_action: usize,
    /// Maximum prior expected payoff `max_a EMV(a)`.
    pub optimal_expected_payoff: f64,
    /// Expected payoff with perfect information `EVwPI = sum_s P(s) * max_a U(a, s)`.
    pub expected_value_with_perfect_info: f64,
    /// Expected opportunity loss of the optimal action, the smallest of `expected_opportunity_losses`.
    /// In the model this is also `EVwPI - optimal_expected_payoff`. That difference of two rounded numbers can
    /// be off in its last digits.
    pub evpi: f64,
}

/// Discrete Bayesian update from priors and a signal likelihood matrix.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BayesUpdateResult {
    /// Marginal probability `P(z_k) = sum_s P(s) * P(z_k | s)` for each signal `k`, divided by the total over all
    /// signals. That total is 1 but for rounding, or as far from 1 as the priors are.
    /// The probabilities are accepted as the priors of a [`DecisionProblem`].
    pub signal_probabilities: Vec<f64>,
    /// Posterior state distribution `P(s | z_k)` for each signal `k`, or `None` when
    /// `P(z_k)` is 0 or too small to store as a double.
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
    /// Optimal action conditional on observing signal `k` (`None` when `P(z_k)` is 0 or too small to
    /// store as a double).
    pub optimal_action_by_signal: Vec<Option<usize>>,
    /// Posterior expected payoff conditional on observing signal `k` (`None` when `P(z_k)` is 0
    /// or too small to store as a double).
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
    if probs.iter().any(|&p| !p.is_finite() || p < 0.0) || !add_up_to_one(probs, PROB_SUM_TOL) {
        return Err(Error::invalid(label));
    }
    Ok(())
}

/// The probabilities of the signals: one row of shares for each state.
///
/// A row becomes shares of its exact total once, on the way in, and every sum behind it uses those numbers. Otherwise a
/// row that misses 1 would shift the weight of its state between one result and the next. With payoffs of both signs
/// such a shift can be large next to what the signal is worth.
struct Likelihood {
    rows: Vec<Vec<f64>>,
}

impl Likelihood {
    fn of(n_states: usize, likelihood_matrix: &[Vec<f64>]) -> Result<Self, Error> {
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
        let mut rows = likelihood_matrix.to_vec();
        for row in &mut rows {
            shares_out(row);
        }
        Ok(Self { rows })
    }

    fn signals(&self) -> usize {
        self.rows[0].len()
    }

    /// The probability of one signal in each state.
    fn signal(&self, k: usize) -> impl Iterator<Item = f64> {
        self.rows.iter().map(move |row| row[k])
    }
}

fn validate_cost(sample_cost: f64) -> Result<(), Error> {
    if !sample_cost.is_finite() || sample_cost < 0.0 {
        return Err(Error::invalid("sample_cost must be finite and nonnegative"));
    }
    Ok(())
}

/// Perform prior Bayesian decision analysis and compute Expected Opportunity Loss and EVPI
/// (Raiffa & Schlaifer 1961, eqs. (4-14) and (4-29)-(4-32), pp. 84-88; Howard 1966, eqs. (13), (14) and
/// (17), pp. 24-25).
///
/// Expected payoffs are compared exactly, from the numbers [as stored](crate#numbers-as-stored). When two actions
/// are worth the same on paper, either is a right answer, and the last digit of a stored number can decide which one
/// is returned.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `problem` is invalid or
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) on numerical overflow.
pub fn prior_analysis(problem: &DecisionProblem) -> Result<PriorAnalysis, Error> {
    problem.validate()?;
    let n_states = problem.priors.len();

    // Best payoff achievable in each state under perfect information.
    let mut best_in_state = vec![f64::NEG_INFINITY; n_states];
    for row in &problem.payoffs {
        for (s, &u) in row.iter().enumerate() {
            if u > best_in_state[s] {
                best_in_state[s] = u;
            }
        }
    }

    // Every sum is exact. So neither the order of the states nor a high level that all actions share can hide a
    // difference between them.
    const OVERFLOW: &str = "expected payoff overflowed";
    let total = total_of(&problem.priors);
    let sums: Vec<ExactSum> = (problem.payoffs.iter())
        .map(|row| weighted_sum(&problem.priors, row, OVERFLOW))
        .collect::<Result<_, _>>()?;
    let expected_payoffs: Vec<f64> = (sums.iter())
        .map(|sum| sum.over(&total, OVERFLOW))
        .collect::<Result<_, _>>()?;
    let optimal_action = largest(&sums);

    const PERFECT_OVERFLOW: &str = "expected value with perfect information overflowed";
    let perfect = weighted_sum(&problem.priors, &best_in_state, PERFECT_OVERFLOW)?;
    let expected_value_with_perfect_info = perfect.over(&total, PERFECT_OVERFLOW)?;

    // The largest expected payoff leaves the smallest loss, because each loss is the exact difference.
    let expected_opportunity_losses: Vec<f64> = (sums.iter())
        .map(|sum| {
            let mut loss = perfect.clone();
            loss.sub_assign(sum);
            loss.over(&total, "expected opportunity loss overflowed")
        })
        .collect::<Result<_, _>>()?;

    Ok(PriorAnalysis {
        optimal_action,
        optimal_expected_payoff: expected_payoffs[optimal_action],
        evpi: expected_opportunity_losses[optimal_action],
        expected_payoffs,
        expected_opportunity_losses,
        expected_value_with_perfect_info,
    })
}

/// The exact sum of the probabilities, which divides every sum over the states.
fn total_of(priors: &[f64]) -> ExactSum {
    let mut total = ExactSum::new();
    priors.iter().for_each(|&p| total.add(p));
    total
}

/// The exact sum of `weights[s] * values[s]`.
fn weighted_sum(
    weights: &[f64],
    values: &[f64],
    overflow_msg: &'static str,
) -> Result<ExactSum, Error> {
    let mut sum = ExactSum::new();
    for (&w, &v) in weights.iter().zip(values) {
        if !sum.add_product(w, v) {
            return Err(Error::out_of_range(overflow_msg));
        }
    }
    Ok(sum)
}

/// The place of the largest sum, the first of equal ones.
fn largest(sums: &[ExactSum]) -> usize {
    let mut best = 0;
    for a in 1..sums.len() {
        if sums[a].is_above(&sums[best]) {
            best = a;
        }
    }
    best
}

/// Below this probability a signal adds nothing to a sum over signals, and what holds after it is worked out from products
/// on a larger scale. Its products with the payoffs can be too small to keep their digits.
const RARE: f64 = 1e-250;
/// `2^300`. Both factors of the probability of a rare signal are multiplied by it for what holds after that signal,
/// where the scale divides out.
const RARE_SCALE: f64 = f64::from_bits((1023_u64 + 300) << 52);

/// One signal: the probability of each state together with it. The probability of the signal, the distribution of the
/// states after it and the payoffs after it all come from these products.
struct Signal<'a> {
    priors: &'a [f64],
    joint: Vec<Dd>,
}

/// The totals of the products of one signal.
struct Totals {
    /// The probability of the signal.
    probability: ExactSum,
    /// The total of the products as they stand, which are on a larger scale for a rare signal.
    joint: ExactSum,
    rare: bool,
}

impl<'a> Signal<'a> {
    fn new(priors: &'a [f64]) -> Self {
        Self {
            priors,
            joint: vec![dd::ZERO; priors.len()],
        }
    }

    /// Forms the products for signal `k` without rounding. Both factors are multiplied by `scale`.
    fn observe(&mut self, likelihood: &Likelihood, k: usize, scale: f64) {
        for ((joint, &p), l) in (self.joint.iter_mut().zip(self.priors)).zip(likelihood.signal(k)) {
            *joint = dd::two_prod(p * scale, l * scale);
        }
    }

    /// The exact total of the products.
    fn total(&self) -> ExactSum {
        let mut sum = ExactSum::new();
        for joint in &self.joint {
            sum.add(joint.hi);
            sum.add(joint.lo);
        }
        sum
    }

    /// Takes signal `k`. The products of a rare signal are left on the larger scale.
    fn take(&mut self, likelihood: &Likelihood, k: usize) -> Totals {
        self.observe(likelihood, k, 1.0);
        let probability = self.total();
        let rare = probability.sum("").is_ok_and(|sum| sum < RARE);
        let joint = if rare && !probability.is_exact_zero() {
            self.observe(likelihood, k, RARE_SCALE);
            self.total()
        } else {
            probability.clone()
        };
        Totals {
            probability,
            joint,
            rare,
        }
    }

    /// The distribution of the states after the signal.
    fn posterior(&self, totals: &Totals) -> Result<Vec<f64>, Error> {
        const OVERFLOW: &str = "posterior overflowed";
        let total = totals.joint.divisor(OVERFLOW)?;
        let mut part = ExactSum::new();
        (self.joint.iter())
            .map(|joint| {
                part.clear();
                part.add(joint.hi);
                part.add(joint.lo);
                part.over_divisor(&total, OVERFLOW)
            })
            .collect()
    }
}

/// The probabilities of all signals, each divided by their exact total.
fn shown(probabilities: &[ExactSum]) -> Result<(Vec<f64>, ExactSum), Error> {
    const OVERFLOW: &str = "signal probabilities overflowed";
    let mut total = ExactSum::new();
    for probability in probabilities {
        total.add_assign(probability);
    }
    let divisor = total.divisor(OVERFLOW)?;
    let shares = (probabilities.iter())
        .map(|probability| probability.over_divisor(&divisor, OVERFLOW))
        .collect::<Result<_, _>>()?;
    Ok((shares, total))
}

/// The actions after one signal: each payoff times the probability of its state together with the signal. The probability
/// of the signal is not divided out, because that would round, and it changes no choice.
struct AfterSignal<'a> {
    problem: &'a DecisionProblem,
    prior_action: usize,
    signal: Signal<'a>,
    /// The payoff of each action.
    payoffs: Vec<ExactSum>,
}

impl<'a> AfterSignal<'a> {
    fn new(problem: &'a DecisionProblem, prior_action: usize) -> Self {
        Self {
            problem,
            prior_action,
            signal: Signal::new(&problem.priors),
            payoffs: vec![ExactSum::new(); problem.payoffs.len()],
        }
    }

    /// The best action, by exact sums.
    fn best(&mut self, overflow_msg: &'static str) -> Result<usize, Error> {
        for (sum, row) in self.payoffs.iter_mut().zip(&self.problem.payoffs) {
            sum.clear();
            for (joint, &u) in self.signal.joint.iter().zip(row) {
                if joint.hi != 0.0
                    && !(sum.add_product(joint.hi, u)
                        && (joint.lo == 0.0 || sum.add_product(joint.lo, u)))
                {
                    return Err(Error::out_of_range(overflow_msg));
                }
            }
        }
        Ok(largest(&self.payoffs))
    }

    /// How much more the best action earns than the prior choice: exactly 0 when that choice is best. `more` holds the
    /// exact difference of each action from the prior choice in each state, and `total` the gain of the signals before.
    ///
    /// The sums carry about 32 digits. Where their error could change a sign, exact sums decide, unless the
    /// amount in question is far too small to change `total`.
    fn gain(
        &mut self,
        more: &[Vec<Dd>],
        total: Dd,
        overflow_msg: &'static str,
    ) -> Result<Dd, Error> {
        // Each product and each step of a sum rounds by less than 2^-102 of the sizes added up.
        const STEP: f64 = 1.0 / (1_u128 << 102) as f64;
        // Below this size a product can lose digits.
        const SMALL: f64 = 1e-250;
        let (mut best, mut doubt) = (dd::ZERO, 0.0_f64);
        for row in more {
            let (mut sum, mut size) = (dd::ZERO, 0.0);
            for (&joint, &m) in self.signal.joint.iter().zip(row) {
                let product = dd::mul(joint, m);
                sum = dd::add(sum, product);
                size += product.hi.abs();
            }
            let error = if !size.is_finite() {
                f64::INFINITY
            } else if size < SMALL {
                size
            } else {
                STEP * (row.len() + 2) as f64 * size
            };
            if sum.hi > error {
                if (sum.hi, sum.lo) > (best.hi, best.lo) {
                    best = sum;
                }
            } else if error > 0.0 && (sum.hi >= -error || sum.hi.is_nan()) {
                doubt = doubt.max(error);
            }
        }
        if best.hi > doubt || doubt < 1e-40 * total.hi {
            return Ok(best);
        }
        if doubt == 0.0 {
            return Ok(dd::ZERO);
        }
        let action = self.best(overflow_msg)?;
        let mut gain = self.payoffs[action].clone();
        gain.sub_assign(&self.payoffs[self.prior_action]);
        match gain.double_or_zero() {
            Some(gain) => Ok(gain),
            None => Ok(Dd::from_f64(gain.sum(overflow_msg)?)),
        }
    }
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
/// A row of `likelihood_matrix` that misses 1 within `1e-9` is divided by its total first, as in [`evsi`].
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
    let likelihood = Likelihood::of(priors.len(), likelihood_matrix)?;
    let mut signal = Signal::new(priors);
    let mut probabilities = Vec::with_capacity(likelihood.signals());
    let mut posteriors = Vec::with_capacity(likelihood.signals());
    for k in 0..likelihood.signals() {
        let totals = signal.take(&likelihood, k);
        posteriors.push(if totals.probability.is_exact_zero() {
            None
        } else {
            Some(signal.posterior(&totals)?)
        });
        probabilities.push(totals.probability);
    }
    let (signal_probabilities, _) = shown(&probabilities)?;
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
/// A row of `likelihood_matrix` that misses 1 within `1e-9` is divided by its total first, as in [`bayes_update`].
/// When all rows are equal, the test says nothing, and the EVSI is exactly 0.
///
/// Expected payoffs are compared exactly, from the numbers [as stored](crate#numbers-as-stored). When two actions
/// are worth the same on paper, either is a right answer, and the last digit of a stored number can decide which one
/// is returned.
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
    validate_cost(sample_cost)?;
    let prior = prior_analysis(problem)?;
    let likelihood = Likelihood::of(problem.priors.len(), likelihood_matrix)?;
    evsi_of(problem, prior, &likelihood, sample_cost)
}

fn evsi_of(
    problem: &DecisionProblem,
    prior: PriorAnalysis,
    likelihood: &Likelihood,
    sample_cost: f64,
) -> Result<EvsiResult, Error> {
    const OVERFLOW: &str = "posterior expected payoff overflowed";
    let n_signals = likelihood.signals();
    let mut after = AfterSignal::new(problem, prior.optimal_action);
    // Over all signals but the rare ones: the best action for each, and the prior choice for each.
    let (mut informed, mut uninformed) = (ExactSum::new(), ExactSum::new());
    let mut probabilities = Vec::with_capacity(n_signals);
    let mut opt_action_by_sig = Vec::with_capacity(n_signals);
    let mut post_emv_by_sig = Vec::with_capacity(n_signals);

    for k in 0..n_signals {
        let totals = after.signal.take(likelihood, k);
        if totals.probability.is_exact_zero() {
            opt_action_by_sig.push(None);
            post_emv_by_sig.push(None);
        } else {
            let best = after.best(OVERFLOW)?;
            if !totals.rare {
                informed.add_assign(&after.payoffs[best]);
                uninformed.add_assign(&after.payoffs[prior.optimal_action]);
            }
            opt_action_by_sig.push(Some(best));
            post_emv_by_sig.push(Some(after.payoffs[best].over(&totals.joint, OVERFLOW)?));
        }
        probabilities.push(totals.probability);
    }

    // The total is that of the priors, but for the rounding of the shares.
    let (signal_probabilities, total_probability) = shown(&probabilities)?;
    let evwsi = informed.over(&total_probability, "EVSI calculation overflowed")?;
    // Never negative, and exactly 0 when the prior choice is best for each signal.
    let mut gain = informed;
    gain.sub_assign(&uninformed);
    let evsi_direct = gain.over(&total_probability, "EVSI calculation overflowed")?;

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
        signal_probabilities,
        optimal_action_by_signal: opt_action_by_sig,
        posterior_expected_payoff_by_signal: post_emv_by_sig,
    })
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

/// The binomial distributions of all states, for samples up to a size.
struct Binomial<'a> {
    probs: &'a [f64],
    ln_p: Vec<f64>,
    ln_q: Vec<f64>,
    ln_fact: Vec<f64>,
}

impl<'a> Binomial<'a> {
    fn new(probs: &'a [f64], max_sample_size: u32) -> Self {
        Self {
            probs,
            ln_p: probs.iter().map(|p| p.ln()).collect(),
            ln_q: probs.iter().map(|p| (-p).ln_1p()).collect(),
            ln_fact: (0..=max_sample_size)
                .map(|k| ln_gamma(f64::from(k) + 1.0))
                .collect(),
        }
    }

    /// The counts of positive responses that can have a probability above zero in state `s`.
    fn support(&self, s: usize, n: u32) -> RangeInclusive<u32> {
        let p = self.probs[s];
        if p == 0.0 {
            return 0..=0;
        }
        if p == 1.0 {
            return n..=n;
        }
        // Bernstein inequality guarantees P(|K - np| >= t) <= 2 exp(-t^2 / (2np(1-p) + 2t/3)).
        // Choosing t >= sqrt(1520 np(1-p)) + 1000 ensures exponent < -760 (< 2^-1075 = 0.0 in f64).
        let nf = f64::from(n);
        let mean = nf * p;
        let delta = (1520.0 * (mean * (1.0 - p))).sqrt() + 1000.0;
        (mean - delta).floor().max(0.0) as u32..=(mean + delta).ceil().min(nf) as u32
    }

    /// The counts that can have a probability above zero in any state.
    fn joint_support(&self, n: u32) -> RangeInclusive<u32> {
        let (mut low, mut high) = (n, 0);
        for s in 0..self.probs.len() {
            let support = self.support(s, n);
            low = low.min(*support.start());
            high = high.max(*support.end());
        }
        low..=high
    }

    /// `P(K = k | n, p)`, in log space from three trials on.
    #[inline]
    fn pmf(&self, s: usize, n: u32, k: u32) -> f64 {
        let p = self.probs[s];
        if p == 0.0 {
            return if k == 0 { 1.0 } else { 0.0 };
        }
        if p == 1.0 {
            return if k == n { 1.0 } else { 0.0 };
        }
        match (n, k) {
            (0, _) => return 1.0,
            (1, 0) => return 1.0 - p,
            (1, _) => return p,
            (2, 0) => return (1.0 - p) * (1.0 - p),
            (2, 1) => return 2.0 * p * (1.0 - p),
            (2, _) => return p * p,
            _ => {}
        }
        let ln_fact = |i: u32| self.ln_fact[i as usize];
        let log_comb = ln_fact(n) - ln_fact(k) - ln_fact(n - k);
        let log_p = log_comb + f64::from(k) * self.ln_p[s] + f64::from(n - k) * self.ln_q[s];
        if log_p < -745.0 { 0.0 } else { log_p.exp() }
    }

    /// Fills in the probabilities of `counts` positive responses among `n`. The counts must hold the joint support.
    ///
    /// The logarithms round, more so for a large `n`. So each row is divided by its total, like a row that is given.
    fn fill(&self, n: u32, counts: RangeInclusive<u32>, likelihood: &mut Likelihood) {
        likelihood.rows.resize_with(self.probs.len(), Vec::new);
        for (s, row) in likelihood.rows.iter_mut().enumerate() {
            let support = self.support(s, n);
            let first = (support.start() - counts.start()) as usize;
            row.clear();
            row.resize(first, 0.0);
            row.extend(support.map(|k| self.pmf(s, n, k)));
            shares_out(&mut row[first..]);
            row.resize((counts.end() - counts.start()) as usize + 1, 0.0);
        }
    }
}

/// The EVSI of a binomial sample, from the difference `more` of each other action from the prior choice.
fn binomial_gain(
    after: &mut AfterSignal<'_>,
    more: &[Vec<Dd>],
    evpi: f64,
    likelihood: &Likelihood,
) -> Result<f64, Error> {
    const OVERFLOW: &str = "binomial EVSI overflowed";
    let mut total = dd::ZERO;
    for k in 0..likelihood.signals() {
        after.signal.observe(likelihood, k, 1.0);
        // A single product above the limit settles it.
        let joint = &after.signal.joint;
        if joint.iter().all(|joint| joint.hi < RARE) && after.signal.total().sum(OVERFLOW)? < RARE {
            continue;
        }
        total = dd::add(total, after.gain(more, total, OVERFLOW)?);
        if !total.hi.is_finite() {
            return Err(Error::out_of_range(OVERFLOW));
        }
    }

    // Per unit of prior probability, as EVPI is. The priors add up to nearly 1, so their total has 32 digits.
    let priors = total_of(&after.problem.priors).double();
    let result = dd::div(total, priors.unwrap_or(Dd::from_f64(1.0))).hi;
    Ok(result.clamp(0.0, evpi))
}

/// Compute Expected Value of Sample Information (`EVSI`) for an `n`-trial binomial test
/// market or survey where state `s_j` generates positive responses with probability
/// `state_success_probs[j]`.
///
/// Signal `k` (`0..=sample_size`) corresponds to observing `k` positive responses out of
/// `sample_size` independent Bernoulli trials.
///
/// Expected payoffs are compared exactly, from the numbers [as stored](crate#numbers-as-stored). When two actions
/// are worth the same on paper, either is a right answer, and the last digit of a stored number can decide which one
/// is returned.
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
    validate_cost(sample_cost)?;
    let prior = prior_analysis(problem)?;
    let mut likelihood = Likelihood { rows: Vec::new() };
    Binomial::new(state_success_probs, sample_size).fill(
        sample_size,
        0..=sample_size,
        &mut likelihood,
    );
    evsi_of(problem, prior, &likelihood, sample_cost)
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
/// Net gains are rounded, and compared [as stored](crate#numbers-as-stored). When two sample sizes are worth the same on
/// paper, either is a right answer, and the last digit can decide which one is returned.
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

            let binomial = Binomial::new(state_success_probs, effective_max);
            let mut cache = vec![f64::NAN; effective_max as usize + 1];
            let mut likelihood = Likelihood { rows: Vec::new() };

            let mut best = (best_n, best_evsi, best_cost, best_engs);
            let mut after = AfterSignal::new(problem, prior.optimal_action);
            let usual = &problem.payoffs[prior.optimal_action];
            let more: Vec<Vec<Dd>> = (problem.payoffs.iter().enumerate())
                .filter(|&(a, _)| a != prior.optimal_action)
                .map(|(_, row)| {
                    row.iter()
                        .zip(usual)
                        .map(|(&u, &v)| dd::two_diff(u, v))
                        .collect()
                })
                .collect();
            let mut consider_n = |n: u32, best: &mut (u32, f64, f64, f64)| -> Result<f64, Error> {
                let cost = fixed_cost + variable_cost_per_unit * f64::from(n);
                if !cost.is_finite() {
                    return Err(Error::out_of_range("sample cost overflowed"));
                }
                let known = &mut cache[n as usize];
                if known.is_nan() {
                    binomial.fill(n, binomial.joint_support(n), &mut likelihood);
                    *known = binomial_gain(&mut after, &more, prior.evpi, &likelihood)?;
                }
                let evsi_n = *known;
                let engs_n = evsi_n - cost;
                if engs_n > best.3 || (engs_n == best.3 && best.0 > 0 && n < best.0) {
                    *best = (n, evsi_n, cost, engs_n);
                }
                Ok(evsi_n)
            };

            if effective_max <= 64 {
                for n in 1..=effective_max {
                    consider_n(n, &mut best)?;
                }
            } else {
                let _ = consider_n(1, &mut best)?;
                let evsi_max = consider_n(effective_max, &mut best)?;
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
                                consider_n(n, &mut best)?;
                            }
                        } else {
                            let mid = lo + (hi - lo) / 2;
                            let evsi_mid = consider_n(mid, &mut best)?;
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
