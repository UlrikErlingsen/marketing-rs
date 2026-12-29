//! Markov-chain customer lifetime value and multi-cohort customer equity.
//!
//! This module implements:
//!
//! - Validated row-stochastic transition matrices ([`TransitionMatrix`]) and maximum-likelihood
//!   estimation from observed transition counts ([`estimate_transition_matrix`],
//!   [`estimate_transition_matrix_from_pairs`]).
//! - Infinite-horizon and finite-horizon Markov-chain customer lifetime value under both
//!   beginning-of-period and end-of-period cash-flow timing ([`Timing`], [`clv_infinite`],
//!   [`clv_horizon`]).
//! - Multi-step state distributions ([`state_distribution`]) and unique stationary distributions
//!   with balance-residual and conditioning diagnostics ([`stationary_distribution`],
//!   [`StationaryDistribution`]).
//! - Multi-cohort discounted customer equity with per-cohort breakdowns and analytical CLV,
//!   acquisition-cost, future-acquisition, and Markov retention elasticities ([`CohortValue`],
//!   [`CohortAcquisition`], [`CohortEquityBreakdown`], [`EquityElasticities`], [`CustomerEquity`],
//!   [`customer_equity`], [`customer_equity_markov`]).
//!
//! # Sources and conventions
//!
//! - P. E. Pfeifer and R. L. Carraway (2000), "Modeling Customer Relationships as Markov Chains",
//!   *Journal of Interactive Marketing* 14(2), 43-55.
//!   <https://doi.org/10.1002/(SICI)1520-6653(200021)14:2%3C43::AID-DIR4%3E3.0.CO;2-H>.
//!   This module takes a transition matrix `P`,
//!   a state net contribution vector `R`, and a per-period discount rate `d`. Under
//!   [`Timing::BeginningOfPeriod`], the infinite-horizon expected value vector satisfies
//!   `V = (I - (1 + d)^{-1} P)^{-1} R` (the paper's equation (2), p. 46). For finite horizons, this
//!   crate's [`clv_horizon`] sums `T` periods: `V_T = sum_{t=0}^{T-1} (1 + d)^{-t} P^t R` under
//!   [`Timing::BeginningOfPeriod`]. The paper's equation (1), p. 46, sums `t = 0..=T`, so its `V^T`
//!   is `clv_horizon` with `T + 1` periods (its four-period example on p. 47 is five periods here).
//!   The paper uses only this timing. As a crate convention, under [`Timing::EndOfPeriod`] the
//!   customer transitions before receiving contribution at the end of each period, giving
//!   `V = (1 + d)^{-1} P (I - (1 + d)^{-1} P)^{-1} R` and
//!   `V_T = sum_{t=1}^{T} (1 + d)^{-t} P^t R`.
//! - S. Gupta, D. R. Lehmann, and J. A. Stuart (2004; read in the authors' version of February 2003), "Valuing Customers", *Journal of Marketing
//!   Research* 41(1), 7-18. <https://doi.org/10.1509/jmkr.41.1.7.25084>.
//! - R. T. Rust, K. N. Lemon, and V. A. Zeithaml (2004, not opened), "Return on Marketing: Using Customer
//!   Equity to Focus Marketing Strategy", *Journal of Marketing* 68(1), 109-127.
//!   <https://doi.org/10.1509/jmkg.68.1.109.24030>.
//!
//! # Numerical formulation
//!
//! - **Rows that miss 1:** The rows of a [`TransitionMatrix`] can miss 1 by up to
//!   [`ROW_SUM_TOLERANCE`]. The functions here that take steps with a matrix or solve with it use the
//!   chain with each row divided by its exact total, rounded once. A row whose exact total rounds to 1
//!   keeps its bits. A sum worked out by hand from a row that misses 1 therefore differs in the last
//!   digits that the row misses.
//! - **Small-discount factoring in [`clv_infinite`]:** For `0 < d <= 1`, the system
//!   `(I - (1 + d)^{-1} P) V = R` is solved in the algebraically equivalent form
//!   `(d I + (I - P)) V = (1 + d) R`. A row of `P` adds up to 1, so that `1 - p_{ii}` is the sum of the
//!   other entries of the row, and the diagonal is that sum plus `d`. For `d > 1` the system is
//!   `(I - (1 + d)^{-1} P) V = R`, whose diagonal is the sum of the other entries plus `d / (1 + d)`,
//!   without risking overflow in `(1 + d) R`.
//! - **No subtraction in [`clv_infinite`]:** Its systems are eliminated in the way of W. K. Grassmann,
//!   M. I. Taksar, and D. P. Heyman (1985, not opened), "Regenerative Analysis and Steady State
//!   Distributions for Markov Chains", *Operations Research* 33(5), 1107-1116.
//!   <https://doi.org/10.1287/opre.33.5.1107>. Each diagonal entry is added up again from the rest of
//!   its row, so that rewards of one sign are only added, multiplied and divided. The values keep
//!   their digits when `d` is small and when customers rarely leave a state.
//! - **Zero discount on chains with zero-reward closed classes:** When `d = 0`, [`clv_infinite`]
//!   admits chains in which every state belonging to a closed communicating (recurrent) class —
//!   whether an absorbing state (`p_{ii} = 1`) or a closed recurrent cycle — has zero reward
//!   (`R_i = 0`). Every remaining state is strictly transient, so the transient submatrix `Q`
//!   satisfies `rho(Q) < 1`, and `(I - Q) V_T = R_T` is solved directly with `V_recurrent = 0`.
//!   Chains with any nonzero reward in a closed communicating class refuse with
//!   [`crate::ErrorKind::NotConvergent`].
//! - **Conditioning and singularity checks (this crate's choice):** Stationary systems are solved by
//!   row-equilibrated Gaussian elimination with partial pivoting. Every system has a deterministic
//!   1-norm reciprocal condition estimate (`rcond`) after row equilibration. Exact zero pivots refuse with
//!   [`crate::ErrorKind::NotConvergent`] (or [`crate::ErrorKind::InsufficientPrecision`] in
//!   stationary solves), and systems with `rcond < 1e-9` refuse with
//!   [`crate::ErrorKind::InsufficientPrecision`].
//! - **Analytical Markov retention elasticity (derived here):** For an absorbing Markov chain,
//!   [`customer_equity_markov`] differentiates the CLV system with respect to a uniform
//!   proportional scaling of non-absorbing retention probabilities `r_i = sum_{j not absorbing} p_{ij}`
//!   (for states with `0 < r_i < 1`, taking probability mass proportionally from transitions into
//!   absorbing states). For the two-state constant-retention model `P = [[r, 1 - r], [0, 1]]` with
//!   end-of-period margin `m`, the infinite-horizon model with `0 < r < 1` gives the retention elasticity
//!   `(1 + d) / (1 + d - r)` of CLV and scales it by `G / CE` for customer equity.
//!
//! ```
//! use marketing::markov::{Timing, TransitionMatrix, clv_horizon, clv_infinite};
//!
//! // An active customer earns a margin only after renewing. Churn is permanent.
//! let p = TransitionMatrix::from_rows(&[[0.763, 0.237], [0.0, 1.0]])?;
//! let rewards = [47.36, 0.0];
//! let v_inf = clv_infinite(&p, &rewards, 0.083, Timing::EndOfPeriod)?;
//! // The discounted margins sum to 47.36 * 0.763 / (1.083 - 0.763) = 112.924.
//! assert!((v_inf[0] - 112.924).abs() < 1e-12);
//! assert_eq!(v_inf[1], 0.0);
//!
//! let v_10 = clv_horizon(&p, &rewards, 0.083, 10, Timing::EndOfPeriod)?;
//! assert!(v_10[0] < v_inf[0]);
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
use crate::close_fit::{SHARE, add_up_to_one};
use crate::exact_sum::ExactSum;
use crate::recommend::square_row;
use crate::whole::{self, shares_out};
use std::borrow::Cow;

/// Largest admitted number of states in a [`TransitionMatrix`].
pub const MAX_STATES: usize = 512;
/// Largest admitted step count or finite horizon in [`clv_horizon`], [`state_distribution`], and
/// [`customer_equity_markov`].
pub const MAX_HORIZON: usize = 1_000_000;
/// Largest admitted number of cohorts in [`customer_equity`] and [`customer_equity_markov`].
pub const MAX_COHORTS: usize = 1_000_000;
/// Maximum allowed deviation from `1.0` for row sums of a [`TransitionMatrix`] or probability
/// vectors.
pub const ROW_SUM_TOLERANCE: f64 = 1e-9;

/// Minimum accepted reciprocal 1-norm condition number for row-equilibrated linear solves.
const RCOND_MIN: f64 = 1e-9;
/// Maximum balance residual accepted as converged in [`stationary_distribution`].
const STATIONARY_RESIDUAL_TOL: f64 = 1e-12;
/// Largest negative rounding artifact clamped to zero in [`stationary_distribution`].
const STATIONARY_NEG_TOL: f64 = 1e-12;

const EMPTY_MATRIX: Error =
    Error::invalid("markov: transition matrix must have at least one state");
const TOO_MANY_STATES: Error = Error::work_limit("markov: state count exceeds MAX_STATES");
const NON_SQUARE_MATRIX: Error = Error::invalid("markov: transition matrix must be square");
const INVALID_PROBABILITY: Error =
    Error::invalid("markov: transition probabilities must be finite and in [0, 1]");
const INVALID_ROW_SUM: Error =
    Error::invalid("markov: each row of transition matrix must sum to 1 within ROW_SUM_TOLERANCE");
const REWARD_LEN_MISMATCH: Error =
    Error::invalid("markov: reward vector length must equal the number of states");
const INVALID_REWARD: Error = Error::invalid("markov: state rewards must be finite");
const INVALID_DISCOUNT: Error =
    Error::invalid("markov: discount rate must be finite and nonnegative");
const HORIZON_LIMIT: Error = Error::work_limit("markov: horizon exceeds MAX_HORIZON");
const INVALID_DISTRIBUTION_LEN: Error =
    Error::invalid("markov: state distribution length must equal the number of states");
const INVALID_DISTRIBUTION_PROB: Error =
    Error::invalid("markov: state distribution entries must be finite and nonnegative");
const INVALID_DISTRIBUTION_SUM: Error =
    Error::invalid("markov: state distribution must sum to 1 within ROW_SUM_TOLERANCE");
const NON_CONVERGENT_ZERO_DISCOUNT: Error = Error::not_convergent(
    "markov: infinite-horizon CLV with zero discount is computed only for zero rewards in every closed communicating class",
);
const SINGULAR_CLV_SYSTEM: Error =
    Error::not_convergent("markov: (I - beta P) is singular for these inputs");
const ILL_CONDITIONED_SYSTEM: Error = Error::precision(
    "markov: linear system is too ill-conditioned to solve to the stated precision",
);
const VALUE_OVERFLOW: Error =
    Error::out_of_range("markov: computed value exceeds the largest finite number");
const MULTIPLE_CLOSED_CLASSES: Error = Error::not_identified(
    "markov: transition matrix has multiple closed communicating classes; stationary distribution is not unique",
);
const STATIONARY_PRECISION: Error = Error::precision(
    "markov: stationary linear system could not be solved to the required precision",
);
const EMPTY_COUNTS: Error = Error::invalid("markov: transition count matrix must not be empty");
const NON_SQUARE_COUNTS: Error = Error::invalid("markov: transition count matrix must be square");
const ZERO_COUNT_ROW: Error = Error::not_identified(
    "markov: transition count row has zero observations; transition probabilities are not identified",
);
const STATE_OUT_OF_BOUNDS: Error = Error::invalid("markov: state index out of bounds");
const EMPTY_COHORTS: Error = Error::invalid("markov: customer equity requires at least one cohort");
const TOO_MANY_COHORTS: Error = Error::work_limit("markov: cohort count exceeds MAX_COHORTS");
const INVALID_COHORT_COUNT: Error =
    Error::invalid("markov: cohort customer count must be finite and nonnegative");
const INVALID_ACQUISITION_COST: Error =
    Error::invalid("markov: acquisition cost must be finite and nonnegative");
const INVALID_CLV: Error = Error::invalid("markov: per-customer CLV must be finite");
const MISSING_STATE_CLV: Error = Error::invalid(
    "markov: cohort references a Markov state or distribution without a state CLV vector",
);
const EMPTY_STATE_CLV: Error = Error::invalid("markov: state CLV vector must not be empty");
const ALLOCATION_FAILED: Error = Error::work_limit("markov: could not reserve memory for output");

/// Cash-flow timing convention within each period.
///
/// [`Timing::BeginningOfPeriod`] is the timing of Pfeifer and Carraway (2000), equations (1) and (2),
/// p. 46: the reward of the state occupied at `t` is received at `t`, and the `t = 0` term is not
/// discounted. [`Timing::EndOfPeriod`] is a crate convention that the paper does not use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Timing {
    /// Net contribution `R` is received at the start of each period (`t = 0, 1, ...`).
    ///
    /// - Infinite horizon: `V = (I - (1 + d)^{-1} P)^{-1} R`.
    /// - Finite `T`-period horizon: `V_T = sum_{t=0}^{T-1} (1 + d)^{-t} P^t R`.
    BeginningOfPeriod,
    /// Customer transitions first via `P` and net contribution is received at the end of each
    /// period (`t = 1, 2, ...`).
    ///
    /// - Infinite horizon: `V = (1 + d)^{-1} P (I - (1 + d)^{-1} P)^{-1} R`.
    /// - Finite `T`-period horizon: `V_T = sum_{t=1}^{T} (1 + d)^{-t} P^t R`.
    EndOfPeriod,
}

/// A validated `S x S` row-stochastic Markov transition matrix stored in row-major order.
///
/// Every entry lies in `[0, 1]` and every row sums to `1.0` within [`ROW_SUM_TOLERANCE`].
/// The functions of this module and [`validate`](Self::validate) check a deserialized matrix again. The other
/// methods read what is stored, without that check.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TransitionMatrix {
    states: usize,
    entries: Vec<f64>,
}

impl TransitionMatrix {
    /// Constructs a validated transition matrix from row slices.
    ///
    /// Refuses if `rows` is empty, exceeds [`MAX_STATES`], is not square, contains non-finite or
    /// out-of-`[0, 1]` entries, or has any row whose sum differs from `1.0` by more than
    /// [`ROW_SUM_TOLERANCE`].
    /// See [`TransitionMatrix::validate`] for the error kinds. Failure to allocate
    /// the matrix also gives `WorkLimit`.
    pub fn from_rows<R: AsRef<[f64]>>(rows: &[R]) -> Result<Self, Error> {
        let s = rows.len();
        if s == 0 {
            return Err(EMPTY_MATRIX);
        }
        if s > MAX_STATES {
            return Err(TOO_MANY_STATES);
        }
        for row in rows {
            if row.as_ref().len() != s {
                return Err(NON_SQUARE_MATRIX);
            }
        }
        let total = s.checked_mul(s).ok_or(TOO_MANY_STATES)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(total)
            .map_err(|_| ALLOCATION_FAILED)?;
        for row in rows {
            for &val in row.as_ref() {
                entries.push(normalize_zero(val));
            }
        }
        let matrix = Self { states: s, entries };
        matrix.validate()?;
        Ok(matrix)
    }

    /// Constructs a validated transition matrix from a flat row-major vector of length
    /// `states * states`.
    ///
    /// Refuses under the same validation rules as [`TransitionMatrix::from_rows`].
    pub fn from_flat(states: usize, mut entries: Vec<f64>) -> Result<Self, Error> {
        if states == 0 {
            return Err(EMPTY_MATRIX);
        }
        if states > MAX_STATES {
            return Err(TOO_MANY_STATES);
        }
        let expected = states.checked_mul(states).ok_or(TOO_MANY_STATES)?;
        if entries.len() != expected {
            return Err(NON_SQUARE_MATRIX);
        }
        for val in &mut entries {
            *val = normalize_zero(*val);
        }
        let matrix = Self { states, entries };
        matrix.validate()?;
        Ok(matrix)
    }

    /// Validates matrix dimensions, probability bounds, and row sums.
    ///
    /// # Errors
    ///
    /// Returns `WorkLimit` for too many states and `InvalidInput` for other invalid
    /// dimensions, a nonfinite entry, an entry outside `[0, 1]` or a row sum outside
    /// the tolerance.
    pub fn validate(&self) -> Result<(), Error> {
        let s = self.states;
        if s == 0 {
            return Err(EMPTY_MATRIX);
        }
        if s > MAX_STATES {
            return Err(TOO_MANY_STATES);
        }
        let expected = s.checked_mul(s).ok_or(TOO_MANY_STATES)?;
        if self.entries.len() != expected {
            return Err(NON_SQUARE_MATRIX);
        }
        for i in 0..s {
            let row = &self.entries[i * s..(i + 1) * s];
            if row.iter().any(|p| !(0.0..=1.0).contains(p)) {
                return Err(INVALID_PROBABILITY);
            }
            if !add_up_to_one(row, ROW_SUM_TOLERANCE) {
                return Err(INVALID_ROW_SUM);
            }
        }
        Ok(())
    }

    /// Number of states `S`.
    pub fn states(&self) -> usize {
        self.states
    }

    /// Flat row-major transition probabilities of length `S * S`.
    pub fn entries(&self) -> &[f64] {
        &self.entries
    }

    /// Transition probability `P[from, to]`, or `None` if an index is out of bounds or the stored
    /// entries do not make a square of [`Self::states`] rows.
    pub fn get(&self, from: usize, to: usize) -> Option<f64> {
        self.row(from)?.get(to).copied()
    }

    /// Row `from` of the transition matrix, or `None` if `from >= self.states()` or the stored
    /// entries do not make a square of [`Self::states`] rows.
    pub fn row(&self, from: usize) -> Option<&[f64]> {
        square_row(&self.entries, self.states, from)
    }

    /// Returns the sorted indices of absorbing states (states `i` with `P[i, j] == 0.0` for all
    /// `j != i` and `|P[i, i] - 1.0| <= ROW_SUM_TOLERANCE`).
    pub fn absorbing_states(&self) -> Vec<usize> {
        let s = self.states;
        if s == 0 || s.checked_mul(s) != Some(self.entries.len()) {
            return Vec::new();
        }
        let mut out = Vec::new();
        for i in 0..s {
            if is_absorbing_row(self.entries.as_slice(), s, i) {
                out.push(i);
            }
        }
        out
    }
}

/// Stationary distribution and convergence diagnostics returned by [`stationary_distribution`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StationaryDistribution {
    /// Unique stationary probability vector `pi` satisfying `pi P = pi` and `sum(pi) = 1`.
    pub distribution: Vec<f64>,
    /// Maximum absolute balance residual `max_j |(pi P)_j - pi_j|` with the matrix as it is stored. A row that misses
    /// 1 shows here.
    pub residual: f64,
    /// Estimated reciprocal 1-norm condition number of the row-equilibrated stationary linear
    /// system.
    pub rcond: f64,
    /// Whether `residual <= 1e-12`.
    pub converged: bool,
    /// Sorted indices of absorbing states (`P[i, j] == 0` for `j != i`).
    pub absorbing_states: Vec<usize>,
    /// Number of transient states outside the unique closed communicating class.
    pub transient_count: usize,
}

/// Specification of a cohort's per-customer gross lifetime value (present value at cohort entry).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CohortValue {
    /// Directly supplied per-customer gross CLV (present value at cohort entry).
    DirectClv(f64),
    /// Index of the starting state in a Markov CLV vector.
    State(usize),
    /// Probability distribution across starting states in a Markov CLV vector (entries in `[0, 1]`
    /// summing to `1.0` within [`ROW_SUM_TOLERANCE`]). A list that misses 1 is divided by its exact total first, like
    /// the rows of a matrix. A list whose exact total rounds to 1 keeps its bits.
    StateDistribution(Vec<f64>),
}

/// A customer cohort used in [`customer_equity`] and [`customer_equity_markov`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CohortAcquisition {
    /// Cohort entry period `t_c >= 0` (`0` for the current customer base).
    pub period: usize,
    /// Number of customers in the cohort (finite and nonnegative).
    pub count: f64,
    /// Acquisition cost per customer at `period` (finite and nonnegative; typically `0.0` for
    /// existing cohorts at `period == 0`).
    pub acquisition_cost: f64,
    /// Source of per-customer gross CLV at cohort entry.
    pub value: CohortValue,
}

/// Per-cohort valuation breakdown within [`CustomerEquity`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CohortEquityBreakdown {
    /// Cohort entry period `t_c`.
    pub period: usize,
    /// Number of customers in the cohort.
    pub count: f64,
    /// Resolved per-customer gross CLV at cohort entry.
    pub per_customer_clv: f64,
    /// Acquisition cost per customer at cohort entry.
    pub acquisition_cost: f64,
    /// Discount factor `(1 + d)^{-t_c}` applied to this cohort.
    pub discount_factor: f64,
    /// Discounted gross cohort value `count * per_customer_clv / (1 + d)^{t_c}`.
    pub discounted_gross_value: f64,
    /// Discounted cohort acquisition spend `count * acquisition_cost / (1 + d)^{t_c}`.
    pub discounted_acquisition_cost: f64,
    /// Discounted net cohort equity `count * (per_customer_clv - acquisition_cost) / (1 + d)^{t_c}`.
    pub discounted_equity: f64,
}

/// Elasticity diagnostics for [`CustomerEquity`] (Gupta, Lehmann, and Stuart, 2004).
///
/// Each elasticity is a local proportional sensitivity, evaluated analytically at the
/// current inputs. An entry is `None` for zero equity or a nonfinite quotient. Retention
/// also requires an applicable Markov derivative.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EquityElasticities {
    /// Elasticity of customer equity with respect to a uniform proportional increase in
    /// per-customer gross CLV: `total_discounted_gross_value / total_equity`.
    pub clv_elasticity: Option<f64>,
    /// Elasticity of customer equity with respect to a uniform proportional increase in
    /// acquisition costs: `-total_discounted_acquisition_cost / total_equity`.
    pub acquisition_cost_elasticity: Option<f64>,
    /// Elasticity of customer equity with respect to a uniform proportional increase in the size
    /// of future cohorts (`period > 0`): `future_discounted_equity / total_equity`.
    pub future_acquisition_elasticity: Option<f64>,
    /// Analytical elasticity of customer equity with respect to a uniform proportional
    /// increase in non-absorbing state retention probabilities (`r_i = sum_{j not absorbing} p_{ij}`
    /// for states with `0 < r_i < 1`). Populated by [`customer_equity_markov`] for absorbing
    /// chains with an applicable derivative, nonzero equity and a finite quotient.
    pub retention_elasticity: Option<f64>,
}

/// Multi-cohort discounted customer equity result returned by [`customer_equity`] and
/// [`customer_equity_markov`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CustomerEquity {
    /// Total discounted customer equity across all cohorts.
    pub total_equity: f64,
    /// Sum of discounted gross lifetime values across all cohorts before acquisition costs.
    pub total_discounted_gross_value: f64,
    /// Sum of discounted acquisition costs across all cohorts.
    pub total_discounted_acquisition_cost: f64,
    /// Per-cohort discounted breakdown in input order.
    pub cohorts: Vec<CohortEquityBreakdown>,
    /// Analytical retention, CLV, and acquisition elasticities.
    pub elasticities: EquityElasticities,
}

/// Computes the infinite-horizon Markov-chain customer lifetime value vector `V` (Pfeifer and
/// Carraway, 2000, equation (2), p. 46).
///
/// Given a validated `S x S` transition matrix `p`, a length-`S` state net contribution vector
/// `rewards`, a per-period discount rate `discount_rate >= 0.0`, and a cash-flow [`Timing`]:
///
/// - Under [`Timing::BeginningOfPeriod`], solves `(I - (1 + d)^{-1} P) V = R`.
/// - Under [`Timing::EndOfPeriod`], returns `V_end = (1 + d)^{-1} P V_beg`.
///
/// When `discount_rate == 0.0`, this function admits chains in which every state in every closed
/// communicating (recurrent) class — whether an absorbing state or a closed recurrent cycle — has
/// `rewards[i] == 0.0`. Every remaining state is strictly transient (`rho(Q) < 1`), and
/// `(I - Q) V_T = R_T` is solved directly with `V_recurrent = 0`.
///
/// A row that misses 1 within [`ROW_SUM_TOLERANCE`] is divided by its total first, as in [`clv_horizon`] and
/// [`state_distribution`].
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `p` is invalid, `rewards` has wrong length or
///   non-finite entries, or `discount_rate` is negative or non-finite.
/// - [`crate::ErrorKind::WorkLimit`] if `p.states() > MAX_STATES`.
/// - [`crate::ErrorKind::NotConvergent`] if `discount_rate == 0.0` and any closed communicating
///   class contains a state with nonzero reward, or if a computed pivot is zero.
/// - [`crate::ErrorKind::InsufficientPrecision`] if the row-equilibrated linear system has
///   estimated reciprocal 1-norm condition number below `1e-9`.
/// - [`crate::ErrorKind::OutOfRange`] if any resulting value overflows `f64`.
pub fn clv_infinite(
    p: &TransitionMatrix,
    rewards: &[f64],
    discount_rate: f64,
    timing: Timing,
) -> Result<Vec<f64>, Error> {
    p.validate()?;
    validate_rewards_and_discount(p.states, rewards, discount_rate)?;

    clv_infinite_of(&Chain::of(p), rewards, discount_rate, timing)
}

fn clv_infinite_of(
    chain: &Chain,
    rewards: &[f64],
    discount_rate: f64,
    timing: Timing,
) -> Result<Vec<f64>, Error> {
    let s = chain.states;
    let v_beg = if discount_rate == 0.0 {
        solve_clv_infinite_zero_discount(chain, rewards)?
    } else {
        solve_clv_infinite_positive_discount(chain, rewards, discount_rate)?
    };

    match timing {
        Timing::BeginningOfPeriod => Ok(v_beg),
        Timing::EndOfPeriod => {
            let mut v_end = mat_vec(&chain.entries, s, &v_beg)?;
            if discount_rate > 0.0 {
                let denom = 1.0 + discount_rate;
                for val in &mut v_end {
                    *val = normalize_zero(*val / denom);
                    if !val.is_finite() {
                        return Err(VALUE_OVERFLOW);
                    }
                }
            }
            Ok(v_end)
        }
    }
}

/// Computes the finite-horizon `periods`-period Markov-chain customer lifetime value vector
/// (Pfeifer and Carraway, 2000, equation (1), p. 46).
///
/// Sums `periods` terms via the backward recurrence `V_k = R + beta * P * V_{k-1}` starting from
/// `V_0 = 0`, where `beta = (1 + discount_rate)^{-1}`. The paper's `V^T` sums `t = 0..=T`, so it
/// equals this function with `periods = T + 1` under [`Timing::BeginningOfPeriod`].
///
/// - Under [`Timing::BeginningOfPeriod`], returns `sum_{t=0}^{periods-1} beta^t P^t R`.
/// - Under [`Timing::EndOfPeriod`] (a crate convention), returns
///   `sum_{t=1}^{periods} beta^t P^t R = beta * P * V_beg`.
///
/// When `periods == 0`, returns a zero vector of length `p.states()`. A row that misses 1 within
/// [`ROW_SUM_TOLERANCE`] is divided by its total first.
///
/// The values are rounded at each period. When no reward is below zero, a value is off by at most about
/// `1.2e-16 * periods * (p.states() + 5)` of itself, with either timing. With rewards of both signs the bound is that
/// part of the value that the rewards without their signs would give. What is left of a value after a cost of almost
/// the same size therefore has fewer right digits.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `p` is invalid, `rewards` has wrong length or
///   non-finite entries, or `discount_rate` is negative or non-finite.
/// - [`crate::ErrorKind::WorkLimit`] if `p.states() > MAX_STATES` or `periods > MAX_HORIZON`.
/// - [`crate::ErrorKind::OutOfRange`] if any intermediate or final value overflows `f64`.
pub fn clv_horizon(
    p: &TransitionMatrix,
    rewards: &[f64],
    discount_rate: f64,
    periods: usize,
    timing: Timing,
) -> Result<Vec<f64>, Error> {
    p.validate()?;
    validate_rewards_and_discount(p.states, rewards, discount_rate)?;
    if periods > MAX_HORIZON {
        return Err(HORIZON_LIMIT);
    }

    let s = p.states;
    if periods == 0 {
        return Ok(vec![0.0; s]);
    }

    let chain = Chain::of(p);
    let denom = 1.0 + discount_rate;
    let mut v = rewards.to_vec();
    for x in &mut v {
        *x = normalize_zero(*x);
    }
    let mut next = vec![0.0; s];

    // Roundings per period, at most: two in each share of a row, one in its product, one less than the states in the
    // additions, two in the discount and one with the reward. That is the bound in the documentation.
    for _ in 1..periods {
        for (i, dst) in next.iter_mut().enumerate() {
            let row = &chain.entries[i * s..(i + 1) * s];
            let pv = dot(row, &v);
            let discounted = if discount_rate == 0.0 { pv } else { pv / denom };
            let val = rewards[i] + discounted;
            if !val.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            *dst = normalize_zero(val);
        }
        std::mem::swap(&mut v, &mut next);
    }

    match timing {
        Timing::BeginningOfPeriod => Ok(v),
        Timing::EndOfPeriod => {
            let mut v_end = mat_vec(&chain.entries, s, &v)?;
            if discount_rate > 0.0 {
                for val in &mut v_end {
                    *val = normalize_zero(*val / denom);
                    if !val.is_finite() {
                        return Err(VALUE_OVERFLOW);
                    }
                }
            }
            Ok(v_end)
        }
    }
}

/// Computes the Markov switching state probability distribution `initial * P^{steps}` after
/// `steps` periods (background reference: Rust, Lemon, and Zeithaml, 2004, not opened).
///
/// `initial` must be a length-`S` probability vector with finite entries in `[0, 1]` summing to
/// `1.0` within [`ROW_SUM_TOLERANCE`].
///
/// A row of `p` that misses 1 within the tolerance is divided by its total first, and the last distribution, also
/// after zero steps, by its own. It adds up to 1 but for the last digits, and it is accepted as the next `initial`,
/// as a [`CohortValue::StateDistribution`] and as the priors of a
/// [`DecisionProblem`](crate::decision::DecisionProblem).
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `p` or `initial` is invalid.
/// - [`crate::ErrorKind::WorkLimit`] if `p.states() > MAX_STATES` or `steps > MAX_HORIZON`.
/// - [`crate::ErrorKind::OutOfRange`] if an intermediate or final entry overflows `f64`.
pub fn state_distribution(
    initial: &[f64],
    p: &TransitionMatrix,
    steps: usize,
) -> Result<Vec<f64>, Error> {
    p.validate()?;
    validate_distribution(initial, p.states)?;
    if steps > MAX_HORIZON {
        return Err(HORIZON_LIMIT);
    }

    let s = p.states;
    let chain = Chain::of(p);
    let mut dist = initial.to_vec();

    // Use direct row-vector-matrix stepping when fewer flops than binary matrix exponentiation.
    if steps <= s.saturating_mul(64) {
        let mut next = vec![0.0; s];
        for _ in 0..steps {
            vec_mat(&dist, &chain.entries, s, &mut next)?;
            std::mem::swap(&mut dist, &mut next);
        }
    } else {
        let p_pow = mat_pow(&chain.entries, s, steps)?;
        let mut out = vec![0.0; s];
        vec_mat(&dist, &p_pow, s, &mut out)?;
        dist = out;
    }
    shares_out(&mut dist);
    Ok(dist)
}

/// Estimates the stationary distribution by solving for `pi P = pi` and `sum(pi) = 1`.
///
/// A finite stochastic chain has a unique stationary distribution when it has
/// one closed communicating class. The solver checks this condition and can
/// also refuse a poorly conditioned system. A matrix admitted within the row-sum
/// tolerance may only approximately satisfy the stochastic model. The distribution is that of the chain
/// with each row divided by its total.
///
/// A probability is [compared as stored](crate#numbers-as-stored) with 0. A state is left when a
/// transition to another state has a probability above 0. A row that misses 1 without such a
/// transition does not leave its state, and shows in [`StationaryDistribution::residual`].
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `p` is invalid.
/// - [`crate::ErrorKind::WorkLimit`] if `p.states() > MAX_STATES`.
/// - [`crate::ErrorKind::NotIdentified`] if `p` has more than one closed communicating class.
/// - `OutOfRange` if a linear solve exceeds finite range.
/// - [`crate::ErrorKind::InsufficientPrecision`] if the stationary linear system is singular,
///   ill-conditioned (`rcond < 1e-9`), or yields negative entries beyond `-1e-12`.
pub fn stationary_distribution(p: &TransitionMatrix) -> Result<StationaryDistribution, Error> {
    p.validate()?;
    let s = p.states;
    let absorbing_states = p.absorbing_states();

    let (sink_count, transient_count) = analyze_closed_classes(&p.entries, s);
    if sink_count != 1 {
        return Err(MULTIPLE_CLOSED_CLASSES);
    }

    // Solve (P^T - I) pi = 0 with the last row replaced by sum(pi) = 1.
    // Because 1^T (P^T - I) = 0, dropping one row never reduces rank, and the resulting S x S
    // system is nonsingular iff the chain has a unique closed communicating class.
    let chain = Chain::of(p);
    let mut a = vec![0.0; s * s];
    for row in 0..(s - 1) {
        for col in 0..s {
            a[row * s + col] = if row == col {
                -chain.leaving[col]
            } else {
                chain.entries[col * s + row]
            };
        }
    }
    for col in 0..s {
        a[(s - 1) * s + col] = 1.0;
    }
    let mut b = vec![0.0; s];
    b[s - 1] = 1.0;

    let (mut pi, rcond) = solve_linear_system(&a, &b, s).map_err(|e| match e.kind() {
        crate::ErrorKind::NotConvergent | crate::ErrorKind::InsufficientPrecision => {
            STATIONARY_PRECISION
        }
        _ => e,
    })?;

    for val in &mut pi {
        if !val.is_finite() {
            return Err(STATIONARY_PRECISION);
        }
        if *val < -STATIONARY_NEG_TOL {
            return Err(STATIONARY_PRECISION);
        }
        if *val < 0.0 {
            *val = 0.0;
        }
    }
    let sum = shares_out(&mut pi);
    if !sum.is_finite() || sum <= 0.0 {
        return Err(STATIONARY_PRECISION);
    }

    let mut pi_p = vec![0.0; s];
    vec_mat(&pi, &p.entries, s, &mut pi_p)?;
    let mut residual = 0.0_f64;
    for j in 0..s {
        let diff = (pi_p[j] - pi[j]).abs();
        if diff > residual {
            residual = diff;
        }
    }

    Ok(StationaryDistribution {
        distribution: pi,
        residual,
        rcond,
        converged: residual <= STATIONARY_RESIDUAL_TOL,
        absorbing_states,
        transient_count,
    })
}

/// Estimates a row-stochastic [`TransitionMatrix`] by maximum likelihood from an `S x S` matrix
/// of observed transition counts `counts[from_state][to_state]`.
///
/// Each row `i` is normalized by its total count `N_i = sum_j counts[i][j]`, yielding
/// `p_hat[i, j] = counts[i][j] / N_i`.
///
/// Customers must be alike. Loyal and fleeting ones in one matrix leave too few after several periods: estimate a
/// matrix for each group.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `counts` is empty or not square.
/// - [`crate::ErrorKind::WorkLimit`] if `counts.len() > MAX_STATES`.
/// - [`crate::ErrorKind::NotIdentified`] if any row has total count `0`.
pub fn estimate_transition_matrix<R: AsRef<[u64]>>(
    counts: &[R],
) -> Result<TransitionMatrix, Error> {
    let s = counts.len();
    if s == 0 {
        return Err(EMPTY_COUNTS);
    }
    if s > MAX_STATES {
        return Err(TOO_MANY_STATES);
    }
    for row in counts {
        if row.as_ref().len() != s {
            return Err(NON_SQUARE_COUNTS);
        }
    }

    let total_entries = s.checked_mul(s).ok_or(TOO_MANY_STATES)?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(total_entries)
        .map_err(|_| ALLOCATION_FAILED)?;

    for row in counts {
        let row_sum: u128 = row.as_ref().iter().map(|&c| u128::from(c)).sum();
        if row_sum == 0 {
            return Err(ZERO_COUNT_ROW);
        }
        let denom = row_sum as f64;
        for &c in row.as_ref() {
            entries.push(normalize_zero((c as f64) / denom));
        }
    }

    TransitionMatrix::from_flat(s, entries)
}

/// Estimates a [`TransitionMatrix`] by maximum likelihood from observed `(from_state, to_state)`
/// transition pairs over `states` states (`0..states`).
///
/// Tallies the pairs into an `states x states` count matrix and delegates to
/// [`estimate_transition_matrix`]. Refuses with [`crate::ErrorKind::NotIdentified`] if any state
/// has zero outgoing transitions.
///
/// Customers must be alike. Loyal and fleeting ones in one matrix leave too few after several periods: estimate a
/// matrix for each group.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `states == 0` or any state index is `>= states`.
/// - [`crate::ErrorKind::WorkLimit`] if `states > MAX_STATES`.
/// - [`crate::ErrorKind::NotIdentified`] if any state has zero outgoing transitions.
/// - `WorkLimit` if the count matrix cannot be allocated.
pub fn estimate_transition_matrix_from_pairs(
    states: usize,
    transitions: &[(usize, usize)],
) -> Result<TransitionMatrix, Error> {
    if states == 0 {
        return Err(EMPTY_COUNTS);
    }
    if states > MAX_STATES {
        return Err(TOO_MANY_STATES);
    }
    let total_entries = states.checked_mul(states).ok_or(TOO_MANY_STATES)?;
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(total_entries)
        .map_err(|_| ALLOCATION_FAILED)?;
    counts.resize(total_entries, 0_u64);

    for &(from, to) in transitions {
        if from >= states || to >= states {
            return Err(STATE_OUT_OF_BOUNDS);
        }
        let idx = from * states + to;
        counts[idx] = counts[idx].checked_add(1).ok_or(VALUE_OVERFLOW)?;
    }

    let mut rows = Vec::with_capacity(states);
    for i in 0..states {
        rows.push(&counts[i * states..(i + 1) * states]);
    }
    estimate_transition_matrix(&rows)
}

/// Computes multi-cohort discounted Customer Equity (Gupta, Lehmann, and Stuart, 2004).
///
/// For cohorts `c = 1..=C`, computes:
///
/// ```text
/// CE = sum_c (count_c * clv_c - count_c * acquisition_cost_c) / (1 + d)^{period_c}
/// ```
///
/// along with per-cohort discounted breakdowns and analytical CLV, acquisition-cost, and
/// future-acquisition elasticities. Pass `clv_by_state = Some(&v)` when any cohort uses
/// [`CohortValue::State`] or [`CohortValue::StateDistribution`], or `None` when every cohort uses
/// [`CohortValue::DirectClv`]. To also compute analytical Markov retention elasticity, call
/// [`customer_equity_markov`].
///
/// The totals add the cohorts exactly and are rounded once, and so is the value of a
/// [`CohortValue::StateDistribution`].
///
/// An equity of at most `1e-12` of the values and costs in it counts as zero, and there are no elasticities.
/// `total_equity` stays as it was worked out.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `cohorts` is empty, `discount_rate` is negative or
///   non-finite, any cohort has negative or non-finite `count` or `acquisition_cost`, any CLV is
///   non-finite, `clv_by_state` is empty or contains non-finite values, or a cohort references a
///   state or state distribution without a valid `clv_by_state`.
/// - [`crate::ErrorKind::WorkLimit`] if `cohorts.len() > MAX_COHORTS`.
/// - [`crate::ErrorKind::OutOfRange`] if any discounted value or sum overflows `f64`.
pub fn customer_equity(
    cohorts: &[CohortAcquisition],
    discount_rate: f64,
    clv_by_state: Option<&[f64]>,
) -> Result<CustomerEquity, Error> {
    let values = admit_cohorts(cohorts, discount_rate, clv_by_state)?;
    let (equity, _) =
        equity_and_divisor(cohorts, &values, discount_rate, clv_by_state, clv_by_state)?;
    Ok(equity)
}

/// The customer equity, and what its elasticities divide by. That is the equity, or zero when the equity is at
/// most [`SHARE`] of the values and costs in it and so consists of rounding.
///
/// `values` are those of the cohorts from [`admit_cohorts`]. `state_sizes` is as large as what was added and subtracted
/// to get each state value.
fn equity_and_divisor(
    cohorts: &[CohortAcquisition],
    values: &[Cow<'_, CohortValue>],
    discount_rate: f64,
    clv_by_state: Option<&[f64]>,
    state_sizes: Option<&[f64]>,
) -> Result<(CustomerEquity, f64), Error> {
    let mut breakdowns = Vec::new();
    breakdowns
        .try_reserve_exact(cohorts.len())
        .map_err(|_| ALLOCATION_FAILED)?;

    // Exact, so that the totals fit each other however many cohorts there are and however little equity is left.
    let mut total_gross = ExactSum::new();
    let mut total_acq = ExactSum::new();
    let mut total_equity = ExactSum::new();
    let mut future_equity = ExactSum::new();
    let mut rounding = 0.0;

    for (cohort, value) in cohorts.iter().zip(values) {
        let per_customer_clv = resolve_cohort_clv(value, clv_by_state)?;
        let discount_factor = discount_factor_pow(discount_rate, cohort.period);

        let (discounted_gross, discounted_acq, discounted_net) = if cohort.count == 0.0 {
            (0.0, 0.0, 0.0)
        } else {
            (
                normalize_zero(cohort.count * per_customer_clv * discount_factor),
                normalize_zero(cohort.count * cohort.acquisition_cost * discount_factor),
                normalize_zero(
                    cohort.count * (per_customer_clv - cohort.acquisition_cost) * discount_factor,
                ),
            )
        };

        if !discounted_gross.is_finite()
            || !discounted_acq.is_finite()
            || !discounted_net.is_finite()
        {
            return Err(VALUE_OVERFLOW);
        }

        total_gross.add(discounted_gross);
        total_acq.add(discounted_acq);
        total_equity.add(discounted_net);
        let size = value_size(value, state_sizes) + SHARE * cohort.acquisition_cost;
        rounding += cohort.count * size * discount_factor;
        if cohort.period > 0 {
            future_equity.add(discounted_net);
        }

        breakdowns.push(CohortEquityBreakdown {
            period: cohort.period,
            count: normalize_zero(cohort.count),
            per_customer_clv: normalize_zero(per_customer_clv),
            acquisition_cost: normalize_zero(cohort.acquisition_cost),
            discount_factor,
            discounted_gross_value: discounted_gross,
            discounted_acquisition_cost: discounted_acq,
            discounted_equity: discounted_net,
        });
    }

    // Only a total that is too large itself is refused, not one that was too large on the way.
    let nearest = |sum: ExactSum| sum.sum("").map_err(|_| VALUE_OVERFLOW);
    let total_gross = nearest(total_gross)?;
    let total_acq = nearest(total_acq)?;
    let total_equity = nearest(total_equity)?;
    let future_equity = nearest(future_equity)?;

    let divisor = if total_equity.abs() <= rounding {
        0.0
    } else {
        total_equity
    };
    let elasticities = EquityElasticities {
        clv_elasticity: safe_ratio(total_gross, divisor),
        acquisition_cost_elasticity: safe_ratio(-total_acq, divisor),
        future_acquisition_elasticity: safe_ratio(future_equity, divisor),
        retention_elasticity: None,
    };

    let equity = CustomerEquity {
        total_equity: normalize_zero(total_equity),
        total_discounted_gross_value: normalize_zero(total_gross),
        total_discounted_acquisition_cost: normalize_zero(total_acq),
        cohorts: breakdowns,
        elasticities,
    };
    Ok((equity, divisor))
}

/// Computes multi-cohort Customer Equity directly from a Markov-chain CLV model, including the
/// analytical retention elasticity for absorbing chains (state CLVs: Pfeifer and Carraway,
/// 2000, equations (1) and (2), p. 46; cohort equity: Gupta, Lehmann, and Stuart, 2004; background
/// reference: Rust, Lemon, and Zeithaml, 2004, not opened). The retention elasticity is derived here: Pfeifer and
/// Carraway (2000) give no elasticity.
///
/// - When `horizon` is `None`, state CLVs are computed with [`clv_infinite`].
/// - When `horizon` is `Some(t)`, state CLVs are computed with [`clv_horizon`].
///
/// The retention elasticity divides the derivative with respect to a proportional
/// change in retention by total equity. The derivative adds the cohorts exactly and is
/// rounded once. The elasticity is `None` if there is no absorbing state,
/// no applicable non-absorbing state with retention strictly between zero and one,
/// zero equity as in [`customer_equity`] or a nonfinite quotient. The values and costs of an equity include
/// each reward without its sign, so rewards may already hold the costs.
///
/// The state values and their derivatives are rounded before the cohorts are added, with a horizon at each period. An
/// equity that is a tiny part of the gross value therefore has fewer right digits, and so have its elasticities.
/// [`clv_horizon`] gives the bound for the state values.
///
/// # Errors
///
/// Returns any error produced by [`clv_infinite`], [`clv_horizon`], or [`customer_equity`].
///
/// Computing the retention derivative can also give `OutOfRange` on overflow.
pub fn customer_equity_markov(
    p: &TransitionMatrix,
    rewards: &[f64],
    discount_rate: f64,
    horizon: Option<usize>,
    timing: Timing,
    cohorts: &[CohortAcquisition],
) -> Result<CustomerEquity, Error> {
    let values = |rewards: &[f64]| match horizon {
        None => clv_infinite(p, rewards, discount_rate, timing),
        Some(periods) => clv_horizon(p, rewards, discount_rate, periods, timing),
    };
    let clv_vec = values(rewards)?;
    // Rewards below zero make a state value a difference. Its size is the value of the rewards without their signs.
    let sizes = if rewards.iter().any(|&r| r < 0.0) {
        let unsigned: Vec<f64> = rewards.iter().map(|r| r.abs()).collect();
        values(&unsigned).ok()
    } else {
        None
    };
    let sizes = sizes.as_ref().unwrap_or(&clv_vec);
    let admitted = admit_cohorts(cohorts, discount_rate, Some(&clv_vec))?;
    let (mut equity, divisor) = equity_and_divisor(
        cohorts,
        &admitted,
        discount_rate,
        Some(&clv_vec),
        Some(sizes),
    )?;

    if divisor != 0.0
        && let Some(dv_vec) =
            markov_retention_derivative(p, rewards, discount_rate, horizon, timing)?
    {
        // Exact, as the totals are, so that the elasticity does not depend on the order of the cohorts.
        let mut d_ce = ExactSum::new();
        for (cohort, value) in cohorts.iter().zip(&admitted) {
            let d_clv = match value.as_ref() {
                CohortValue::DirectClv(_) => 0.0,
                CohortValue::State(idx) => dv_vec[*idx],
                CohortValue::StateDistribution(dist) => expected(dist, &dv_vec)?,
            };
            let df = discount_factor_pow(discount_rate, cohort.period);
            let term = cohort.count * d_clv * df;
            if !term.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            d_ce.add(term);
        }
        let d_ce = d_ce.sum("").map_err(|_| VALUE_OVERFLOW)?;
        equity.elasticities.retention_elasticity = safe_ratio(d_ce, divisor);
    }

    Ok(equity)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// The chain that a validated matrix stands for. Every function that takes steps or solves uses this one, so that a
/// long horizon and an endless one mean the same chain, whose rows never let it grow.
struct Chain {
    states: usize,
    /// The rows, each divided by its exact total.
    entries: Vec<f64>,
    /// `1 - p_ii` of each row, added up from the other entries. The subtraction would assume a total of exactly 1
    /// and lose the digits of rare departures.
    leaving: Vec<f64>,
}

impl Chain {
    fn of(p: &TransitionMatrix) -> Self {
        let mut entries = p.entries.clone();
        let mut leaving = Vec::with_capacity(p.states);
        for (i, row) in entries.chunks_exact_mut(p.states).enumerate() {
            shares_out(row);
            let stay = std::mem::replace(&mut row[i], 0.0);
            leaving.push(whole::total(row));
            row[i] = stay;
        }
        Self {
            states: p.states,
            entries,
            leaving,
        }
    }
}

fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn safe_ratio(num: f64, den: f64) -> Option<f64> {
    if den == 0.0 {
        return None;
    }
    let q = num / den;
    if q.is_finite() {
        Some(normalize_zero(q))
    } else {
        None
    }
}

fn discount_factor_pow(discount_rate: f64, period: usize) -> f64 {
    if period == 0 || discount_rate == 0.0 {
        return 1.0;
    }
    if period == 1 && discount_rate >= 1e-4 {
        return 1.0 / (1.0 + discount_rate);
    }
    (-(period as f64) * discount_rate.ln_1p()).exp()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

fn is_absorbing_row(entries: &[f64], s: usize, i: usize) -> bool {
    let row = &entries[i * s..(i + 1) * s];
    for (j, &val) in row.iter().enumerate() {
        if j != i && val != 0.0 {
            return false;
        }
    }
    add_up_to_one(&row[i..=i], ROW_SUM_TOLERANCE)
}

fn validate_rewards_and_discount(
    states: usize,
    rewards: &[f64],
    discount_rate: f64,
) -> Result<(), Error> {
    if rewards.len() != states {
        return Err(REWARD_LEN_MISMATCH);
    }
    for &r in rewards {
        if !r.is_finite() {
            return Err(INVALID_REWARD);
        }
    }
    if !discount_rate.is_finite() || discount_rate < 0.0 {
        return Err(INVALID_DISCOUNT);
    }
    Ok(())
}

fn validate_distribution(dist: &[f64], states: usize) -> Result<(), Error> {
    if dist.len() != states {
        return Err(INVALID_DISTRIBUTION_LEN);
    }
    if dist.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(INVALID_DISTRIBUTION_PROB);
    }
    if !add_up_to_one(dist, ROW_SUM_TOLERANCE) {
        return Err(INVALID_DISTRIBUTION_SUM);
    }
    Ok(())
}

/// Checks the cohorts and returns the value of each. A distribution becomes shares of its exact total here, once, so
/// that the value, its size and its derivative use the same shares.
fn admit_cohorts<'a>(
    cohorts: &'a [CohortAcquisition],
    discount_rate: f64,
    clv_by_state: Option<&[f64]>,
) -> Result<Vec<Cow<'a, CohortValue>>, Error> {
    if cohorts.is_empty() {
        return Err(EMPTY_COHORTS);
    }
    if cohorts.len() > MAX_COHORTS {
        return Err(TOO_MANY_COHORTS);
    }
    if !discount_rate.is_finite() || discount_rate < 0.0 {
        return Err(INVALID_DISCOUNT);
    }
    if let Some(clvs) = clv_by_state {
        if clvs.is_empty() {
            return Err(EMPTY_STATE_CLV);
        }
        for &v in clvs {
            if !v.is_finite() {
                return Err(INVALID_CLV);
            }
        }
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(cohorts.len())
        .map_err(|_| ALLOCATION_FAILED)?;
    for cohort in cohorts {
        if !cohort.count.is_finite() || cohort.count < 0.0 {
            return Err(INVALID_COHORT_COUNT);
        }
        if !cohort.acquisition_cost.is_finite() || cohort.acquisition_cost < 0.0 {
            return Err(INVALID_ACQUISITION_COST);
        }
        let mut value = Cow::Borrowed(&cohort.value);
        match &cohort.value {
            CohortValue::DirectClv(v) => {
                if !v.is_finite() {
                    return Err(INVALID_CLV);
                }
            }
            CohortValue::State(idx) => {
                let clvs = clv_by_state.ok_or(MISSING_STATE_CLV)?;
                if *idx >= clvs.len() {
                    return Err(STATE_OUT_OF_BOUNDS);
                }
            }
            CohortValue::StateDistribution(dist) => {
                let clvs = clv_by_state.ok_or(MISSING_STATE_CLV)?;
                validate_distribution(dist, clvs.len())?;
                let mut shares = dist.clone();
                shares_out(&mut shares);
                value = Cow::Owned(CohortValue::StateDistribution(shares));
            }
        }
        values.push(value);
    }
    Ok(values)
}

fn resolve_cohort_clv(value: &CohortValue, clv_by_state: Option<&[f64]>) -> Result<f64, Error> {
    match value {
        CohortValue::DirectClv(v) => Ok(*v),
        CohortValue::State(idx) => {
            let clvs = clv_by_state.ok_or(MISSING_STATE_CLV)?;
            Ok(clvs[*idx])
        }
        CohortValue::StateDistribution(dist) => {
            let clvs = clv_by_state.ok_or(MISSING_STATE_CLV)?;
            expected(dist, clvs)
        }
    }
}

/// The mean of the values of the states, weighted by a distribution: an exact sum, rounded once.
fn expected(dist: &[f64], values: &[f64]) -> Result<f64, Error> {
    let mut sum = ExactSum::new();
    for (&p, &v) in dist.iter().zip(values) {
        if !sum.add_product(p, v) {
            return Err(VALUE_OVERFLOW);
        }
    }
    sum.sum("").map_err(|_| VALUE_OVERFLOW)
}

/// [`SHARE`] of what was added and subtracted to get the value of a customer.
fn value_size(value: &CohortValue, state_sizes: Option<&[f64]>) -> f64 {
    match (value, state_sizes) {
        (CohortValue::DirectClv(v), _) => SHARE * v.abs(),
        (CohortValue::State(idx), Some(sizes)) => SHARE * sizes[*idx].abs(),
        (CohortValue::StateDistribution(dist), Some(sizes)) => (dist.iter().zip(sizes))
            .map(|(p, size)| SHARE * p * size.abs())
            .sum(),
        _ => 0.0,
    }
}

fn mat_vec(a: &[f64], s: usize, x: &[f64]) -> Result<Vec<f64>, Error> {
    let mut out = vec![0.0; s];
    for (i, dst) in out.iter_mut().enumerate() {
        let val = dot(&a[i * s..(i + 1) * s], x);
        if !val.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        *dst = normalize_zero(val);
    }
    Ok(out)
}

fn vec_mat(x: &[f64], a: &[f64], s: usize, out: &mut [f64]) -> Result<(), Error> {
    out.fill(0.0);
    for (i, &xi) in x.iter().enumerate() {
        if xi == 0.0 {
            continue;
        }
        let row = &a[i * s..(i + 1) * s];
        for j in 0..s {
            out[j] += xi * row[j];
        }
    }
    for val in out.iter_mut() {
        if !val.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        *val = normalize_zero(*val);
    }
    Ok(())
}

fn mat_mul(a: &[f64], b: &[f64], s: usize, out: &mut [f64]) -> Result<(), Error> {
    out.fill(0.0);
    for i in 0..s {
        let a_row = &a[i * s..(i + 1) * s];
        let o_row = &mut out[i * s..(i + 1) * s];
        for k in 0..s {
            let aik = a_row[k];
            if aik == 0.0 {
                continue;
            }
            let b_row = &b[k * s..(k + 1) * s];
            for j in 0..s {
                o_row[j] += aik * b_row[j];
            }
        }
    }
    for val in out.iter_mut() {
        if !val.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        *val = normalize_zero(*val);
    }
    Ok(())
}

fn mat_pow(a: &[f64], s: usize, mut exp: usize) -> Result<Vec<f64>, Error> {
    let len = s * s;
    let mut result = vec![0.0; len];
    for i in 0..s {
        result[i * s + i] = 1.0;
    }
    let mut base = a.to_vec();
    let mut scratch = vec![0.0; len];
    while exp > 0 {
        if (exp & 1) == 1 {
            mat_mul(&result, &base, s, &mut scratch)?;
            std::mem::swap(&mut result, &mut scratch);
        }
        exp >>= 1;
        if exp > 0 {
            mat_mul(&base, &base, s, &mut scratch)?;
            std::mem::swap(&mut base, &mut scratch);
        }
    }
    Ok(result)
}

fn solve_clv_infinite_positive_discount(
    chain: &Chain,
    rewards: &[f64],
    discount_rate: f64,
) -> Result<Vec<f64>, Error> {
    let s = chain.states;
    // d <= 1: (d I + (I - P)) V = (1 + d) R. d > 1: (I - P / (1 + d)) V = R, where (1 + d) R could overflow.
    // Each row of I - P adds up to 0, so that the excess of a diagonal entry is the discount alone.
    let factor = 1.0 + discount_rate;
    let small = discount_rate <= 1.0;
    let mut beside = chain.entries.clone();
    for i in 0..s {
        beside[i * s + i] = 0.0;
    }
    let mut b = rewards.to_vec();
    let excess = if small {
        for bi in &mut b {
            *bi *= factor;
            if !bi.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
        }
        discount_rate
    } else {
        for v in &mut beside {
            *v /= factor;
        }
        discount_rate / factor
    };

    let mut sol = solve_dominant(&beside, &vec![excess; s], &b, s)?;
    for x in &mut sol {
        *x = normalize_zero(*x);
    }
    Ok(sol)
}

fn solve_clv_infinite_zero_discount(chain: &Chain, rewards: &[f64]) -> Result<Vec<f64>, Error> {
    let s = chain.states;
    let (_sink_count, is_recurrent) = classify_recurrent_states(&chain.entries, s);
    for (i, &rec) in is_recurrent.iter().enumerate() {
        if rec && rewards[i] != 0.0 {
            return Err(NON_CONVERGENT_ZERO_DISCOUNT);
        }
    }

    // Every non-recurrent state in a finite Markov chain is strictly transient (reaches some
    // closed communicating class with probability 1), so the transient submatrix Q satisfies
    // rho(Q) < 1 and (I - Q) V_T = R_T has a unique finite solution with V_recurrent = 0.
    let transient: Vec<usize> = (0..s).filter(|&i| !is_recurrent[i]).collect();
    if transient.is_empty() {
        return Ok(vec![0.0; s]);
    }

    // The excess of a diagonal entry is what leaves the transient states for good.
    let t = transient.len();
    let mut beside = vec![0.0; t * t];
    let mut excess = vec![0.0; t];
    let mut b = vec![0.0; t];
    for (ti, &src) in transient.iter().enumerate() {
        let row = &chain.entries[src * s..(src + 1) * s];
        b[ti] = rewards[src];
        excess[ti] = (0..s).filter(|&j| is_recurrent[j]).map(|j| row[j]).sum();
        for (tj, &dst) in transient.iter().enumerate() {
            if ti != tj {
                beside[ti * t + tj] = row[dst];
            }
        }
    }

    let sol_t = solve_dominant(&beside, &excess, &b, t)?;
    let mut out = vec![0.0; s];
    for (ti, &src) in transient.iter().enumerate() {
        out[src] = normalize_zero(sol_t[ti]);
    }
    Ok(out)
}

/// Computes `dV / d(delta)` under a uniform proportional scaling of non-absorbing retention
/// probabilities `r_i = sum_{j not absorbing} p_{ij}` (for states with `0 < r_i < 1`).
///
/// Returns `Ok(None)` when the chain has no absorbing states or no non-absorbing state with
/// `0 < r_i < 1`.
fn markov_retention_derivative(
    p: &TransitionMatrix,
    rewards: &[f64],
    discount_rate: f64,
    horizon: Option<usize>,
    timing: Timing,
) -> Result<Option<Vec<f64>>, Error> {
    let s = p.states;
    let mut is_absorbing = vec![false; s];
    let mut has_absorbing = false;
    for (i, slot) in is_absorbing.iter_mut().enumerate() {
        if is_absorbing_row(&p.entries, s, i) {
            *slot = true;
            has_absorbing = true;
        }
    }
    if !has_absorbing {
        return Ok(None);
    }

    let chain = Chain::of(p);
    // Build directional derivative matrix Delta P for proportional retention scaling.
    let mut dp = vec![0.0; s * s];
    let mut has_elastic_state = false;
    for i in 0..s {
        if is_absorbing[i] {
            continue;
        }
        let row = &chain.entries[i * s..(i + 1) * s];
        let mut r_i = 0.0;
        let mut c_i = 0.0;
        for (j, &pij) in row.iter().enumerate() {
            if is_absorbing[j] {
                c_i += pij;
            } else {
                r_i += pij;
            }
        }
        if r_i > 0.0 && c_i > 0.0 {
            has_elastic_state = true;
            for (j, &pij) in row.iter().enumerate() {
                dp[i * s + j] = if is_absorbing[j] {
                    if pij == 0.0 { 0.0 } else { -(pij / c_i) * r_i }
                } else {
                    pij
                };
            }
        }
    }
    if !has_elastic_state {
        return Ok(None);
    }

    match horizon {
        None => {
            // Since V_beg = R + V_end and R does not depend on P, dV_end / d(delta) == dV_beg / d(delta).
            let v_beg = clv_infinite_of(&chain, rewards, discount_rate, Timing::BeginningOfPeriod)?;
            let mut rhs = mat_vec(&dp, s, &v_beg)?;
            if discount_rate > 0.0 {
                let denom = 1.0 + discount_rate;
                for val in &mut rhs {
                    *val = normalize_zero(*val / denom);
                    if !val.is_finite() {
                        return Err(VALUE_OVERFLOW);
                    }
                }
            }
            let dv = clv_infinite_of(&chain, &rhs, discount_rate, Timing::BeginningOfPeriod)?;
            Ok(Some(dv))
        }
        Some(0) => Ok(Some(vec![0.0; s])),
        Some(periods) => {
            let denom = 1.0 + discount_rate;
            let mut v: Vec<f64> = rewards.iter().map(|&x| normalize_zero(x)).collect();
            let mut dv = vec![0.0; s];
            let mut next_v = vec![0.0; s];
            let mut next_dv = vec![0.0; s];

            for _ in 1..periods {
                for i in 0..s {
                    let p_row = &chain.entries[i * s..(i + 1) * s];
                    let dp_row = &dp[i * s..(i + 1) * s];

                    let pv = dot(p_row, &v);
                    let nv = rewards[i] + if discount_rate == 0.0 { pv } else { pv / denom };

                    let term = dot(dp_row, &v) + dot(p_row, &dv);
                    let ndv = if discount_rate == 0.0 {
                        term
                    } else {
                        term / denom
                    };

                    if !nv.is_finite() || !ndv.is_finite() {
                        return Err(VALUE_OVERFLOW);
                    }
                    next_v[i] = normalize_zero(nv);
                    next_dv[i] = normalize_zero(ndv);
                }
                std::mem::swap(&mut v, &mut next_v);
                std::mem::swap(&mut dv, &mut next_dv);
            }

            match timing {
                Timing::BeginningOfPeriod => Ok(Some(dv)),
                Timing::EndOfPeriod => {
                    let mut dv_end = vec![0.0; s];
                    for (i, dst) in dv_end.iter_mut().enumerate() {
                        let p_row = &chain.entries[i * s..(i + 1) * s];
                        let dp_row = &dp[i * s..(i + 1) * s];
                        let term = dot(dp_row, &v) + dot(p_row, &dv);
                        let val = if discount_rate == 0.0 {
                            term
                        } else {
                            term / denom
                        };
                        if !val.is_finite() {
                            return Err(VALUE_OVERFLOW);
                        }
                        *dst = normalize_zero(val);
                    }
                    Ok(Some(dv_end))
                }
            }
        }
    }
}

/// Counts closed communicating classes (sink strongly connected components) and transient states
/// in the positive-probability transition graph using iterative Tarjan's SCC algorithm.
fn analyze_closed_classes(entries: &[f64], s: usize) -> (usize, usize) {
    let (sink_count, is_recurrent) = classify_recurrent_states(entries, s);
    let transient = is_recurrent.iter().filter(|&&r| !r).count();
    (sink_count, transient)
}

/// Returns `(sink_count, is_recurrent)` where `is_recurrent[i]` is `true` iff state `i` belongs
/// to a closed communicating class (sink strongly connected component) of the positive-probability
/// transition graph.
fn classify_recurrent_states(entries: &[f64], s: usize) -> (usize, Vec<bool>) {
    let mut index_counter = 0usize;
    let mut indices = vec![usize::MAX; s];
    let mut lowlink = vec![0usize; s];
    let mut on_stack = vec![false; s];
    let mut stack = Vec::with_capacity(s);
    let mut comp_id = vec![usize::MAX; s];
    let mut num_comps = 0usize;

    // Iterative DFS call stack: (node, next_neighbor_index).
    let mut call_stack: Vec<(usize, usize)> = Vec::with_capacity(s);

    for start in 0..s {
        if indices[start] != usize::MAX {
            continue;
        }
        indices[start] = index_counter;
        lowlink[start] = index_counter;
        index_counter += 1;
        stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, next_w)) = call_stack.pop() {
            let mut advanced = false;
            let row = &entries[v * s..(v + 1) * s];
            for (w, &pvw) in row.iter().enumerate().skip(next_w) {
                if pvw <= 0.0 {
                    continue;
                }
                if indices[w] == usize::MAX {
                    call_stack.push((v, w + 1));
                    indices[w] = index_counter;
                    lowlink[w] = index_counter;
                    index_counter += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                    advanced = true;
                    break;
                } else if on_stack[w] && indices[w] < lowlink[v] {
                    lowlink[v] = indices[w];
                }
            }
            if advanced {
                continue;
            }
            if lowlink[v] == indices[v] {
                let cid = num_comps;
                num_comps += 1;
                while let Some(w) = stack.pop() {
                    on_stack[w] = false;
                    comp_id[w] = cid;
                    if w == v {
                        break;
                    }
                }
            }
            if let Some(&(parent, _)) = call_stack.last()
                && lowlink[v] < lowlink[parent]
            {
                lowlink[parent] = lowlink[v];
            }
        }
    }

    let mut has_outgoing = vec![false; num_comps];
    for u in 0..s {
        let cu = comp_id[u];
        if has_outgoing[cu] {
            continue;
        }
        let row = &entries[u * s..(u + 1) * s];
        for (v, &puv) in row.iter().enumerate() {
            if puv > 0.0 && comp_id[v] != cu {
                has_outgoing[cu] = true;
                break;
            }
        }
    }

    let sink_count = has_outgoing.iter().filter(|&&out| !out).count();
    let is_recurrent: Vec<bool> = comp_id.iter().map(|&cid| !has_outgoing[cid]).collect();
    (sink_count, is_recurrent)
}

/// Solves an `n x n` dense linear system `A x = b` using row-equilibrated Gaussian elimination
/// with partial pivoting and a deterministic 1-norm reciprocal condition estimator.
///
/// Returns `(x, rcond)` where `rcond` is the estimated reciprocal 1-norm condition number of the
/// row-equilibrated matrix.
fn solve_linear_system(a: &[f64], b: &[f64], n: usize) -> Result<(Vec<f64>, f64), Error> {
    if n == 0 {
        return Err(EMPTY_MATRIX);
    }

    // Row equilibration: divide each row by its infinity norm to eliminate artificial scaling
    // between absorbing states and transient states when discount rates are tiny.
    let mut a_eq = vec![0.0; n * n];
    let mut b_eq = vec![0.0; n];
    for i in 0..n {
        let row = &a[i * n..(i + 1) * n];
        let mut scale = 0.0_f64;
        for &val in row {
            if !val.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            let av = val.abs();
            if av > scale {
                scale = av;
            }
        }
        if scale == 0.0 {
            return Err(SINGULAR_CLV_SYSTEM);
        }
        for j in 0..n {
            a_eq[i * n + j] = row[j] / scale;
        }
        let bi = b[i] / scale;
        if !bi.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        b_eq[i] = bi;
    }

    // Compute 1-norm of row-equilibrated matrix A_eq (max absolute column sum).
    let mut norm_a1 = 0.0_f64;
    for j in 0..n {
        let mut col_sum = 0.0;
        for i in 0..n {
            col_sum += a_eq[i * n + j].abs();
        }
        if col_sum > norm_a1 {
            norm_a1 = col_sum;
        }
    }
    if !norm_a1.is_finite() || norm_a1 == 0.0 {
        return Err(SINGULAR_CLV_SYSTEM);
    }

    // In-place LU factorization with partial pivoting: P A_eq = L U.
    let mut lu = a_eq;
    let mut perm: Vec<usize> = (0..n).collect();

    for k in 0..n {
        let mut pivot_row = k;
        let mut pivot_abs = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let cand = lu[i * n + k].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = i;
            }
        }
        if !pivot_abs.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        if pivot_abs == 0.0 {
            return Err(SINGULAR_CLV_SYSTEM);
        }
        if pivot_row != k {
            perm.swap(k, pivot_row);
            for j in 0..n {
                lu.swap(k * n + j, pivot_row * n + j);
            }
        }
        let pivot = lu[k * n + k];
        for i in (k + 1)..n {
            let mult = lu[i * n + k] / pivot;
            if !mult.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            lu[i * n + k] = mult;
            for j in (k + 1)..n {
                let updated = lu[i * n + j] - mult * lu[k * n + j];
                if !updated.is_finite() {
                    return Err(VALUE_OVERFLOW);
                }
                lu[i * n + j] = updated;
            }
        }
    }

    let rcond = reciprocal_condition(&lu, &perm, norm_a1, n)?;
    let x = lu_solve(&lu, &perm, &b_eq, n)?;
    Ok((x, rcond))
}

/// Solves `A x = b` for a matrix with entries of at most 0 beside the diagonal, given as `beside` (the size of those
/// entries, with zeros on the diagonal) and `excess` (what each diagonal entry is above the sum of its row's
/// `beside`). Neither the elimination of Grassmann, Taksar and Heyman (1985) nor the substitution subtracts when
/// `b` has one sign, so that every part of `x` keeps its digits, however far apart the parts are. The rows keep
/// their order: with a swap, the value of one state can be the difference of two far larger ones.
fn solve_dominant(beside: &[f64], excess: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, Error> {
    let mut lu = beside.to_vec();
    let mut excess = excess.to_vec();
    let mut b_eq = b.to_vec();
    let mut columns = vec![0.0; n];
    // Divide each row by its diagonal, the largest entry of the row.
    for i in 0..n {
        let row = &mut lu[i * n..(i + 1) * n];
        let diagonal = excess[i] + row.iter().sum::<f64>();
        if !diagonal.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        if diagonal == 0.0 {
            return Err(SINGULAR_CLV_SYSTEM);
        }
        for (j, v) in row.iter_mut().enumerate() {
            *v /= diagonal;
            columns[j] += if i == j { 1.0 } else { *v };
        }
        excess[i] /= diagonal;
        b_eq[i] /= diagonal;
        if !b_eq[i].is_finite() {
            return Err(VALUE_OVERFLOW);
        }
    }

    for k in 0..n {
        let (above, below) = lu.split_at_mut((k + 1) * n);
        let row_k = &mut above[k * n..];
        let pivot = excess[k] + row_k[k + 1..].iter().sum::<f64>();
        if pivot == 0.0 {
            return Err(SINGULAR_CLV_SYSTEM);
        }
        for (row_i, i) in below.chunks_exact_mut(n).zip(k + 1..) {
            let mult = row_i[k] / pivot;
            if !mult.is_finite() {
                return Err(VALUE_OVERFLOW);
            }
            row_i[k] = -mult;
            for j in k + 1..n {
                if j != i {
                    row_i[j] += mult * row_k[j];
                }
            }
            excess[i] += mult * excess[k];
        }
        row_k[k] = pivot;
        for v in &mut row_k[k + 1..] {
            *v = -*v;
        }
    }

    let order: Vec<usize> = (0..n).collect();
    reciprocal_condition(&lu, &order, columns.into_iter().fold(0.0, f64::max), n)?;
    lu_solve(&lu, &order, &b_eq, n)
}

/// The estimated reciprocal 1-norm condition number of a factored matrix with the 1-norm `norm_a1`, refused below
/// `RCOND_MIN`.
fn reciprocal_condition(lu: &[f64], perm: &[usize], norm_a1: f64, n: usize) -> Result<f64, Error> {
    // Estimate ||A_eq^{-1}||_1 via Higham's 1-norm estimator.
    let norm_inv1 = estimate_inv_norm1(lu, perm, n)?;
    let denom = norm_a1 * norm_inv1;
    let rcond = if !denom.is_finite() || denom <= 0.0 {
        0.0
    } else {
        (1.0 / denom).min(1.0)
    };
    if !rcond.is_finite() || rcond < RCOND_MIN {
        return Err(ILL_CONDITIONED_SYSTEM);
    }
    Ok(rcond)
}

/// Solves `A_eq x = rhs` given `P A_eq = L U`.
fn lu_solve(lu: &[f64], perm: &[usize], rhs: &[f64], n: usize) -> Result<Vec<f64>, Error> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = rhs[perm[i]];
        for j in 0..i {
            sum -= lu[i * n + j] * y[j];
        }
        if !sum.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        y[i] = sum;
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= lu[i * n + j] * x[j];
        }
        let val = sum / lu[i * n + i];
        if !val.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        x[i] = val;
    }
    Ok(x)
}

/// Solves `A_eq^T x = rhs` given `P A_eq = L U` (so `A_eq^T = U^T L^T P`).
fn lu_solve_transpose(
    lu: &[f64],
    perm: &[usize],
    rhs: &[f64],
    n: usize,
) -> Result<Vec<f64>, Error> {
    // 1. Solve U^T w = rhs.
    let mut w = vec![0.0; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= lu[j * n + i] * w[j];
        }
        let val = sum / lu[i * n + i];
        if !val.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        w[i] = val;
    }
    // 2. Solve L^T u = w.
    let mut u = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = w[i];
        for j in (i + 1)..n {
            sum -= lu[j * n + i] * u[j];
        }
        if !sum.is_finite() {
            return Err(VALUE_OVERFLOW);
        }
        u[i] = sum;
    }
    // 3. Unpermute P x = u => x[perm[i]] = u[i].
    let mut x = vec![0.0; n];
    for i in 0..n {
        x[perm[i]] = u[i];
    }
    Ok(x)
}

/// A variant of Higham's (1988) Algorithm 4.1, a deterministic 1-norm estimator, for `||A_eq^{-1}||_1`.
///
/// Any overflow during the triangular solves indicates an unbounded inverse norm and returns
/// `Ok(f64::INFINITY)` so the caller classifies the matrix as ill-conditioned
/// ([`crate::ErrorKind::InsufficientPrecision`]).
fn estimate_inv_norm1(lu: &[f64], perm: &[usize], n: usize) -> Result<f64, Error> {
    let mut x = vec![1.0 / (n as f64); n];
    let mut v = match lu_solve(lu, perm, &x, n) {
        Ok(v) => v,
        Err(e) if e.kind() == crate::ErrorKind::OutOfRange => return Ok(f64::INFINITY),
        Err(e) => return Err(e),
    };
    let mut est: f64 = v.iter().map(|val| val.abs()).sum();
    if !est.is_finite() {
        return Ok(f64::INFINITY);
    }
    if n == 1 {
        return Ok(est);
    }

    let mut xi: Vec<f64> = v
        .iter()
        .map(|&val| if val >= 0.0 { 1.0 } else { -1.0 })
        .collect();
    let mut z = match lu_solve_transpose(lu, perm, &xi, n) {
        Ok(z) => z,
        Err(e) if e.kind() == crate::ErrorKind::OutOfRange => return Ok(f64::INFINITY),
        Err(e) => return Err(e),
    };

    for _ in 0..5 {
        let mut best_idx = 0usize;
        let mut best_abs = z[0].abs();
        for (i, &zi) in z.iter().enumerate().skip(1) {
            let az = zi.abs();
            if az > best_abs {
                best_abs = az;
                best_idx = i;
            }
        }
        if best_abs <= dot(&z, &x) {
            break;
        }
        x.fill(0.0);
        x[best_idx] = 1.0;
        v = match lu_solve(lu, perm, &x, n) {
            Ok(v) => v,
            Err(e) if e.kind() == crate::ErrorKind::OutOfRange => return Ok(f64::INFINITY),
            Err(e) => return Err(e),
        };
        let new_est: f64 = v.iter().map(|val| val.abs()).sum();
        if !new_est.is_finite() {
            return Ok(f64::INFINITY);
        }
        if new_est <= est {
            break;
        }
        est = new_est;
        for (xi_i, &vi) in xi.iter_mut().zip(v.iter()) {
            *xi_i = if vi >= 0.0 { 1.0 } else { -1.0 };
        }
        z = match lu_solve_transpose(lu, perm, &xi, n) {
            Ok(z) => z,
            Err(e) if e.kind() == crate::ErrorKind::OutOfRange => return Ok(f64::INFINITY),
            Err(e) => return Err(e),
        };
    }

    // Alternating test vector x_i = (-1)^i * (1 + i / (n - 1)), with ||x||_1 = 3n / 2.
    let denom_idx = (n - 1) as f64;
    for (i, xi_i) in x.iter_mut().enumerate() {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        *xi_i = sign * (1.0 + (i as f64) / denom_idx);
    }
    let v_alt = match lu_solve(lu, perm, &x, n) {
        Ok(v) => v,
        Err(e) if e.kind() == crate::ErrorKind::OutOfRange => return Ok(f64::INFINITY),
        Err(e) => return Err(e),
    };
    let alt_norm: f64 = v_alt.iter().map(|val| val.abs()).sum();
    if !alt_norm.is_finite() {
        return Ok(f64::INFINITY);
    }
    let alt_est = (2.0 * alt_norm) / (3.0 * (n as f64));
    if !alt_est.is_finite() {
        return Ok(f64::INFINITY);
    }
    if alt_est > est {
        est = alt_est;
    }
    Ok(est)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_state_nobody_leaves_does_not_change_the_value_of_others() {
        // Both 3e-17 are far below the last digit of 1. The first two states never reach the third.
        let p = TransitionMatrix::from_rows(&[
            [0.1, 0.5, 0.0, 0.0, 0.4],
            [0.25, 0.75, 0.0, 0.0, 0.0],
            [0.0, 3e-17, 1.0, 0.0, 3e-17],
            [0.0, 0.01, 0.01, 0.95, 0.03],
            [0.0, 0.0, 0.0, 0.0, 1.0],
        ])
        .unwrap();
        let rewards = [700.0, 700.0, 700.0, 400.0, 0.0];
        let v = clv_infinite(&p, &rewards, 0.0, Timing::BeginningOfPeriod).unwrap();
        // By hand: v1 = 2800 + v0 and 0.9 v0 = 700 + v1 / 2. The third state lasts 1 / 6e-17 periods.
        let third = 700.0 / 6e-17;
        for (v, right) in v.iter().zip([5250.0, 8050.0, third, 0.2 * third, 0.0]) {
            assert!((v - right).abs() <= 1e-14 * right, "{v:e} {right:e}");
        }
    }

    #[test]
    fn transpose_lu_solve_matches_direct_product_with_three_cycle_permutation() {
        // Matrix designed to trigger a 3-cycle row permutation under partial pivoting.
        let a = [
            0.1, 2.0, -1.0, // row 0
            5.0, 0.5, 1.0, // row 1
            0.2, -3.0, 4.0, // row 2
        ];
        let b = [1.0, -2.0, 3.0];
        let (x, rcond) = solve_linear_system(&a, &b, 3).unwrap();
        assert!(rcond > 1e-3);
        for i in 0..3 {
            let lhs = a[i * 3] * x[0] + a[i * 3 + 1] * x[1] + a[i * 3 + 2] * x[2];
            assert!((lhs - b[i]).abs() < 1e-13);
        }

        // Factor directly and verify lu_solve_transpose solves A^T y = c.
        let mut lu = a.to_vec();
        let mut perm = vec![0, 1, 2];
        for k in 0..3 {
            let mut pr = k;
            let mut pa = lu[k * 3 + k].abs();
            for i in (k + 1)..3 {
                if lu[i * 3 + k].abs() > pa {
                    pa = lu[i * 3 + k].abs();
                    pr = i;
                }
            }
            if pr != k {
                perm.swap(k, pr);
                for j in 0..3 {
                    lu.swap(k * 3 + j, pr * 3 + j);
                }
            }
            let piv = lu[k * 3 + k];
            for i in (k + 1)..3 {
                let m = lu[i * 3 + k] / piv;
                lu[i * 3 + k] = m;
                for j in (k + 1)..3 {
                    lu[i * 3 + j] -= m * lu[k * 3 + j];
                }
            }
        }
        let c = [2.5, -1.25, 0.75];
        let y = lu_solve_transpose(&lu, &perm, &c, 3).unwrap();
        for col in 0..3 {
            let lhs = a[col] * y[0] + a[3 + col] * y[1] + a[6 + col] * y[2];
            assert!((lhs - c[col]).abs() < 1e-13);
        }
    }

    #[test]
    fn binary_matrix_power_matches_iterative_stepping() {
        let p = TransitionMatrix::from_rows(&[[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]])
            .unwrap();
        let init = [0.5, 0.3, 0.2];
        let steps = 250; // triggers binary exponentiation since 250 > 3 * 64 = 192
        let fast = state_distribution(&init, &p, steps).unwrap();

        let mut slow = init.to_vec();
        let mut next = vec![0.0; 3];
        for _ in 0..steps {
            vec_mat(&slow, &p.entries, 3, &mut next).unwrap();
            std::mem::swap(&mut slow, &mut next);
        }
        for i in 0..3 {
            assert!((fast[i] - slow[i]).abs() < 1e-14);
        }
    }
}
