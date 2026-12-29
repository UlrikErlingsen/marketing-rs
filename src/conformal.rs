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

//! Distribution-free conformal prediction intervals and online adaptive coverage control.
//!
//! Includes:
//! - **Split conformal regression intervals** ([`split_conformal_interval`]) and
//!   **Conformalized Quantile Regression (`CQR`)** ([`cqr_interval`]): finite-sample marginal
//!   coverage intervals from the order index `ceil((n + 1) * (1 - alpha))`, without distribution
//!   assumptions beyond exchangeability of calibration and test observations.
//! - **Adaptive Conformal Inference (`ACI`)** ([`aci_step`], [`aci_trajectory`]): online
//!   miscoverage-level update under distribution shift (`alpha_{t+1} = alpha_t + gamma * (alpha - err_t)`)
//!   with the finite-horizon long-run coverage deviation bound of Gibbs and Candès (2021).
//!
//! # Sources
//!
//! - Y. Romano, E. Patterson, and E. J. Candès (2019), "Conformalized Quantile Regression,"
//!   *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*
//!   (author manuscript `https://arxiv.org/pdf/1905.03222`: Section 3, eqs. (7)–(8), p. 4;
//!   Section 4, eqs. (9)–(11), Algorithm 1, and Theorems 1–2, pp. 4–7; Appendix A Lemma 1, p. 18).
//! - J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman (2018), "Distribution-Free
//!   Predictive Inference for Regression," *Journal of the American Statistical Association*
//!   113(523), 1094–1111 (author manuscript <https://arxiv.org/pdf/1604.04173>: Section 2.2,
//!   Algorithm 2 and Theorem 2.2, pp. 9–10).
//! - I. Gibbs and E. Candès (2021), "Adaptive Conformal Inference Under Distribution Shift,"
//!   *Advances in Neural Information Processing Systems 34 (NeurIPS 2021)*, 1660–1672
//!   (author manuscript `https://arxiv.org/pdf/2106.00170`: Section 2, eq. (2), p. 3;
//!   Lemma 4.1 and Proposition 4.1, eq. (5), p. 6).

use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::close_fit::Own;
use crate::experiment::typed::whole_steps;

/// Maximum calibration sample size admitted by [`split_conformal_interval`] and [`cqr_interval`].
pub const MAX_CONFORMAL_SAMPLES: usize = 5_000_000;

/// Maximum number of time steps admitted by [`aci_trajectory`].
pub const MAX_ACI_STEPS: usize = 5_000_000;

/// Prediction-set regime implied by a working miscoverage level `alpha_t` in Adaptive Conformal
/// Inference (`ACI`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AciRegime {
    /// Working miscoverage satisfies `0.0 < alpha_t < 1.0`, indexing a finite calibration quantile.
    Interior,
    /// Working miscoverage satisfies `alpha_t <= 0.0`, corresponding to predicting all of `R` (`err_t = 0`).
    CoverAll,
    /// Working miscoverage satisfies `alpha_t >= 1.0`, corresponding to the empty set (`err_t = 1`).
    EmptySet,
}

/// Output of a single Adaptive Conformal Inference (`ACI`) step update.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AciStepResult {
    /// Working miscoverage level `alpha_t` before observing `err_t`.
    pub previous_alpha: f64,
    /// Updated working miscoverage level `alpha_{t+1} = alpha_t + gamma * (target_alpha - err_t)`.
    pub next_alpha: f64,
    /// Prediction-set regime implied by `next_alpha` for step `t + 1`.
    pub next_regime: AciRegime,
}

impl AciRegime {
    /// Classifies a working miscoverage level `alpha_t` into its Adaptive Conformal Inference
    /// boundary regime (`<= 0.0` => [`AciRegime::CoverAll`], `>= 1.0` => [`AciRegime::EmptySet`],
    /// otherwise [`AciRegime::Interior`]).
    ///
    /// # Units
    ///
    /// - `alpha_t`: dimensionless working miscoverage level (probability scale, allowed to drift
    ///   outside `[0, 1]` under online ACI updates).
    ///
    /// # Limits
    ///
    /// `O(1)` scalar operation with no heap allocation.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `alpha_t` is non-finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use marketing::conformal::AciRegime;
    ///
    /// assert_eq!(AciRegime::from_alpha(0.1)?, AciRegime::Interior);
    /// assert_eq!(AciRegime::from_alpha(0.0)?, AciRegime::CoverAll);
    /// assert_eq!(AciRegime::from_alpha(1.05)?, AciRegime::EmptySet);
    /// # Ok::<(), marketing::Error>(())
    /// ```
    pub fn from_alpha(alpha_t: f64) -> Result<Self, Error> {
        if !alpha_t.is_finite() {
            return Err(Error::invalid(
                "Working miscoverage alpha_t must be finite.",
            ));
        }
        Ok(classify_aci_regime(alpha_t))
    }
}

/// Output of an Adaptive Conformal Inference (`ACI`) trajectory across `T` time steps.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AciTrajectory {
    /// Long-run target miscoverage level `alpha` strictly in `(0, 1)`.
    pub target_alpha: f64,
    /// Fixed learning rate / step size `gamma > 0`.
    pub gamma: f64,
    /// Full sequence `[alpha_1, alpha_2, ..., alpha_{T+1}]` of length `T + 1`.
    pub levels: Vec<f64>,
    /// Final working miscoverage level `alpha_{T+1}`.
    pub final_alpha: f64,
    /// Total number of realized miscoverages (`sum_{t=1}^T err_t`).
    pub missed_count: usize,
    /// Realized empirical miscoverage `(1 / T) * sum_{t=1}^T err_t`.
    pub realized_miscoverage: f64,
    /// Number of steps `t in 1..=T` where the working level `alpha_t` was strictly inside `(0, 1)`.
    pub interior_steps: usize,
    /// Number of steps `t in 1..=T` where `alpha_t <= 0.0` ([`AciRegime::CoverAll`]).
    pub cover_all_steps: usize,
    /// Number of steps `t in 1..=T` where `alpha_t >= 1.0` ([`AciRegime::EmptySet`]).
    pub empty_set_steps: usize,
    /// Finite-horizon Proposition 4.1 deviation bound `(max{alpha_1, 1 - alpha_1} + gamma) / (T * gamma)`
    /// when `alpha_1` starts in `[0, 1]` and `missed_history` obeys the `CoverAll` / `EmptySet`
    /// boundary rules (`missed == false` whenever `alpha_t <= 0`, `missed == true` whenever
    /// `alpha_t >= 1`); `None` otherwise.
    pub long_run_bound: Option<f64>,
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn classify_aci_regime(alpha_t: f64) -> AciRegime {
    if alpha_t <= 0.0 {
        AciRegime::CoverAll
    } else if alpha_t >= 1.0 {
        AciRegime::EmptySet
    } else {
        AciRegime::Interior
    }
}

/// The next working level, with about 32 digits, so that the rounding of the steps before it seldom
/// moves a level that is exactly 0 or 1 into or out of the interval.
fn next_level(level: Dd, target_alpha: f64, gamma: f64, missed: bool) -> Result<Dd, Error> {
    let err = if missed { 1.0 } else { 0.0 };
    let delta = gamma * (target_alpha - err);
    if !delta.is_finite() {
        return Err(Error::out_of_range("ACI step update overflowed binary64."));
    }
    if delta == 0.0 || !delta.is_normal() {
        return Err(Error::below_normal(
            "ACI step update underflowed to zero or subnormal binary64.",
            delta,
        ));
    }
    let step = dd::mul_f64(dd::two_sum(target_alpha, -err), gamma);
    let next = dd::add(level, step);
    if !next.hi.is_finite() {
        return Err(Error::out_of_range("ACI next_alpha overflowed binary64."));
    }
    Ok(next)
}

/// The level after `steps` steps from `first`, where a level that is 0 or 1 on paper is that number. The rounding
/// is that of the first level, of the target added up over the steps, and of the way from the first level.
fn level_on_paper(level: Dd, first: f64, target_alpha: f64, gamma: f64, steps: usize) -> f64 {
    let level = level.hi;
    let size = first.abs() + (level - first).abs() + gamma * target_alpha * steps as f64;
    let rounding = f64::EPSILON * size;
    if level.abs() <= rounding {
        0.0
    } else if (level - 1.0).abs() <= rounding {
        1.0
    } else {
        level
    }
}

fn check_step_parameters(target_alpha: f64, gamma: f64) -> Result<(), Error> {
    if !target_alpha.is_finite() || target_alpha <= 0.0 || target_alpha >= 1.0 {
        return Err(Error::invalid(
            "Target miscoverage target_alpha must be a finite fraction strictly inside (0, 1) (for example, 0.10 for 90% coverage, not 10 or 90).",
        ));
    }
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(Error::invalid(
            "Step size gamma must be finite and strictly positive.",
        ));
    }
    Ok(())
}

/// Named inputs for [`aci_step`].
///
/// Naming `alpha_t`, `target_alpha`, and `gamma` guards against swapping the three floating-point
/// parameters at the call site.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AciStepInput {
    /// Current working miscoverage level `alpha_t` (finite real).
    pub alpha_t: f64,
    /// Target miscoverage fraction in `(0, 1)` (for example, `0.10` for 90% coverage, not `10`).
    pub target_alpha: f64,
    /// Positive online step size `gamma > 0.0`.
    pub gamma: f64,
    /// `true` if the prediction set missed the realized outcome at step `t`, `false` if covered.
    pub missed: bool,
}

/// Applies one online Adaptive Conformal Inference (`ACI`) step update without clamping.
///
/// Evaluates `alpha_{t+1} = alpha_t + gamma * (target_alpha - err_t)` where `err_t = 1` when
/// `missed` is `true` and `0` otherwise (Gibbs and Candès 2021, eq. 2, p. 3). Proposition 4.1
/// is proved for the update without clamping, so `alpha_{t+1}` is allowed to move
/// outside `[0, 1]` (specifically remaining within `[-gamma, 1 + gamma]` per Lemma 4.1 when
/// initialized in `[0, 1]` and following `CoverAll` / `EmptySet` boundary conventions). A level that is 0 or 1 within
/// the rounding of the step is that number.
///
/// The bound of Proposition 4.1 concerns the average miscoverage over many steps, under any
/// shift of the distribution. It says nothing about coverage at an individual step `t`.
///
/// # Units
///
/// - `alpha_t` and `target_alpha`: dimensionless miscoverage probabilities (`target_alpha` in
///   `(0, 1)`, `alpha_t` real-valued).
/// - `gamma`: dimensionless positive step size.
/// - `missed`: boolean miscoverage indicator (`true` = `1`, `false` = `0`).
///
/// # Limits
///
/// `O(1)` scalar operation with no heap allocation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): non-finite `alpha_t`,
///   `target_alpha` not finite or outside `(0, 1)`, or `gamma` not finite or `<= 0.0`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): the updated level overflows
///   `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): the nonzero step update
///   `gamma * (target_alpha - err_t)` underflows to `0.0` or subnormal `binary64`.
///
/// # Source
///
/// I. Gibbs and E. Candès (2021), "Adaptive Conformal Inference Under Distribution Shift,"
/// *NeurIPS 34*, 1660–1672 (`https://arxiv.org/pdf/2106.00170`: Section 2, eq. (2), p. 3;
/// Lemma 4.1 and Proposition 4.1, eq. (5), p. 6).
///
/// # Examples
///
/// ```
/// use marketing::conformal::{AciRegime, AciStepInput, aci_step};
///
/// let step1 = aci_step(&AciStepInput {
///     alpha_t: 0.10,
///     target_alpha: 0.10,
///     gamma: 0.05,
///     missed: true,
/// })?;
/// assert!((step1.next_alpha - 0.055).abs() < 1e-12);
/// assert_eq!(step1.next_regime, AciRegime::Interior);
///
/// let step2 = aci_step(&AciStepInput {
///     alpha_t: step1.next_alpha,
///     target_alpha: 0.10,
///     gamma: 0.05,
///     missed: false,
/// })?;
/// assert!((step2.next_alpha - 0.06).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments (which would allow swapping `alpha_t`, `target_alpha`, and `gamma`) are
/// rejected at compile time:
///
/// ```compile_fail
/// use marketing::conformal::aci_step;
///
/// let _ = aci_step(0.05, 0.10, 0.10, true);
/// ```
pub fn aci_step(input: &AciStepInput) -> Result<AciStepResult, Error> {
    let AciStepInput {
        alpha_t,
        target_alpha,
        gamma,
        missed,
    } = *input;
    if !alpha_t.is_finite() {
        return Err(Error::invalid(
            "Working miscoverage alpha_t must be finite.",
        ));
    }
    check_step_parameters(target_alpha, gamma)?;
    let next = next_level(Dd::from_f64(alpha_t), target_alpha, gamma, missed)?;
    let next_alpha = level_on_paper(next, alpha_t, target_alpha, gamma, 1);
    Ok(AciStepResult {
        previous_alpha: normalize_zero(alpha_t),
        next_alpha,
        next_regime: classify_aci_regime(next_alpha),
    })
}

/// Named inputs for [`aci_trajectory`].
///
/// Naming `initial_alpha`, `target_alpha`, and `gamma` guards against swapping the three
/// floating-point parameters at the call site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AciTrajectoryInput<'a> {
    /// Initial working miscoverage level `alpha_1` (finite real).
    pub initial_alpha: f64,
    /// Target miscoverage fraction in `(0, 1)` (for example, `0.10` for 90% coverage).
    pub target_alpha: f64,
    /// Positive online step size `gamma > 0.0`.
    pub gamma: f64,
    /// Chronological miscoverage indicators (`true` = missed, `false` = covered).
    pub missed_history: &'a [bool],
}

/// Simulates a trajectory of Adaptive Conformal Inference (`ACI`) miscoverage updates across
/// `T = missed_history.len()` sequential time steps.
///
/// Returns `[alpha_1, alpha_2, ..., alpha_{T+1}]` together with the realized empirical
/// miscoverage fraction and, whenever `initial_alpha` lies in `[0.0, 1.0]` and every step obeys
/// the `CoverAll` / `EmptySet` boundary rules (`missed == false` whenever `alpha_t <= 0`,
/// `missed == true` whenever `alpha_t >= 1`), the finite-horizon deviation bound of
/// Proposition 4.1 (Gibbs and Candès 2021, eq. 5, p. 6):
///
/// `|(1 / T) * sum(err_t) - target_alpha| <= (max{initial_alpha, 1 - initial_alpha} + gamma) / (T * gamma)`.
///
/// If `initial_alpha` starts outside `[0.0, 1.0]` or any step records an impossible boundary
/// observation (`missed == true` in `CoverAll` or `missed == false` in `EmptySet`),
/// `long_run_bound` is returned as `None`.
///
/// The levels carry about 32 digits from step to step and are rounded once each, so one of them can
/// differ from a chain of [`aci_step`] calls, which rounds at every step. A level that is 0 or 1
/// within the rounding of the steps is that number. With very large steps this can change the
/// regime.
///
/// # Units
///
/// - `initial_alpha` and `target_alpha`: dimensionless miscoverage probabilities.
/// - `gamma`: dimensionless positive step size.
/// - `missed_history`: one boolean per sequential step.
/// - Returned `levels`, `final_alpha`, `realized_miscoverage`, and `long_run_bound`:
///   dimensionless miscoverage-probability scale.
///
/// # Limits
///
/// At most [`MAX_ACI_STEPS`] (`5,000,000`) time steps.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `missed_history`,
///   non-finite `initial_alpha`, `target_alpha` outside `(0, 1)`, or `gamma <= 0.0`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `missed_history.len() > MAX_ACI_STEPS`
///   or memory reservation for the trajectory fails.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): any iterate or bound overflows
///   `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): a nonzero step update underflows
///   into `0.0` or subnormal `binary64`.
///
/// # Source
///
/// I. Gibbs and E. Candès (2021), *NeurIPS 34*, 1660–1672
/// (`https://arxiv.org/pdf/2106.00170`: eq. (2), p. 3; Lemma 4.1 and Proposition 4.1 eq. (5), p. 6).
///
/// # Examples
///
/// ```
/// use marketing::conformal::{AciTrajectoryInput, aci_trajectory};
///
/// let traj = aci_trajectory(&AciTrajectoryInput {
///     initial_alpha: 0.10,
///     target_alpha: 0.10,
///     gamma: 0.05,
///     missed_history: &[true, false],
/// })?;
/// assert_eq!(traj.levels.len(), 3);
/// assert!((traj.levels[1] - 0.055).abs() < 1e-12);
/// assert!((traj.levels[2] - 0.06).abs() < 1e-12);
/// assert!((traj.realized_miscoverage - 0.5).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::conformal::aci_trajectory;
///
/// let _ = aci_trajectory(0.10, 0.10, 0.05, &[true, false]);
/// ```
pub fn aci_trajectory(input: &AciTrajectoryInput<'_>) -> Result<AciTrajectory, Error> {
    let AciTrajectoryInput {
        initial_alpha,
        target_alpha,
        gamma,
        missed_history,
    } = *input;
    if missed_history.is_empty() {
        return Err(Error::invalid(
            "Missed indicator history must contain at least one time step.",
        ));
    }
    if missed_history.len() > MAX_ACI_STEPS {
        return Err(Error::work_limit(
            "Missed indicator history exceeds MAX_ACI_STEPS.",
        ));
    }
    let init_norm = if !initial_alpha.is_finite() {
        return Err(Error::invalid("initial_alpha must be finite."));
    } else {
        normalize_zero(initial_alpha)
    };

    let mut levels = Vec::new();
    let cap = missed_history
        .len()
        .checked_add(1)
        .ok_or_else(|| Error::work_limit("ACI trajectory length overflowed usize."))?;
    levels
        .try_reserve_exact(cap)
        .map_err(|_| Error::work_limit("Failed to reserve memory for ACI trajectory."))?;
    levels.push(init_norm);
    check_step_parameters(target_alpha, gamma)?;
    let mut cur = init_norm;
    let mut level = Dd::from_f64(init_norm);
    let mut missed_count = 0usize;
    let mut interior_steps = 0usize;
    let mut cover_all_steps = 0usize;
    let mut empty_set_steps = 0usize;
    let mut boundary_consistent = true;
    for (t, &missed) in missed_history.iter().enumerate() {
        match classify_aci_regime(cur) {
            AciRegime::Interior => interior_steps += 1,
            AciRegime::CoverAll => {
                cover_all_steps += 1;
                if missed {
                    boundary_consistent = false;
                }
            }
            AciRegime::EmptySet => {
                empty_set_steps += 1;
                if !missed {
                    boundary_consistent = false;
                }
            }
        }
        if missed {
            missed_count += 1;
        }
        level = next_level(level, target_alpha, gamma, missed)?;
        cur = level_on_paper(level, init_norm, target_alpha, gamma, t + 1);
        levels.push(cur);
    }

    let t_f = missed_history.len() as f64;
    let realized_miscoverage = (missed_count as f64) / t_f;

    let long_run_bound = if (0.0..=1.0).contains(&init_norm) && boundary_consistent {
        let m = init_norm.max(1.0 - init_norm);
        // Algebraically identical to `(m + gamma) / (T * gamma)` without overflowing `T * gamma`
        // when `gamma` is huge (`1e308`), which would otherwise divide finite/Inf = 0.0.
        let bound = if gamma >= 1.0 {
            (m / gamma + 1.0) / t_f
        } else {
            (m / t_f) / gamma + 1.0 / t_f
        };
        if !bound.is_finite() {
            return Err(Error::out_of_range(
                "ACI long-run bound overflowed binary64.",
            ));
        }
        Some(bound)
    } else {
        None
    };

    Ok(AciTrajectory {
        target_alpha,
        gamma,
        levels,
        final_alpha: cur,
        missed_count,
        realized_miscoverage,
        interior_steps,
        cover_all_steps,
        empty_set_steps,
        long_run_bound,
    })
}

/// Output of a symmetric split conformal regression prediction interval (Romano, Patterson,
/// and Candès 2019, eqs. 7–8; Lei et al. 2018, Algorithm 2).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SplitConformalInterval {
    /// Number of held-out calibration residuals `n`.
    pub calibration_n: usize,
    /// Target miscoverage level `alpha in (0, 1)`.
    pub alpha: f64,
    /// Finite-sample order index `k = ceil((n + 1) * (1 - alpha))` (`1 <= k <= n`).
    pub order_index: usize,
    /// Symmetric conformal radius `r_(k)` (the `k`-th smallest sorted calibration residual).
    pub radius: f64,
    /// Lower prediction endpoint: `prediction - radius`, moved outwards by rounding alone so that a tie is inside.
    pub lower: f64,
    /// Upper prediction endpoint: `prediction + radius`, moved outwards in the same way.
    pub upper: f64,
}

/// Output of a Conformalized Quantile Regression (`CQR`) prediction interval (Romano,
/// Patterson, and Candès 2019, eqs. 9–11 and Algorithm 1).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CqrInterval {
    /// Number of held-out calibration observations `n`.
    pub calibration_n: usize,
    /// Target miscoverage level `alpha in (0, 1)`.
    pub alpha: f64,
    /// Finite-sample order index `k = ceil((n + 1) * (1 - alpha))` (`1 <= k <= n`).
    pub order_index: usize,
    /// Signed conformal adjustment `Q_{1-alpha} = E_(k)` from calibration scores
    /// `E_i = max{q_lo(X_i) - Y_i, Y_i - q_hi(X_i)}` (negative when empirical quantiles over-cover).
    pub adjustment: f64,
    /// Conformalized lower prediction endpoint: `pred_lower - adjustment`, moved outwards by rounding alone so that a
    /// tie is inside.
    pub lower: f64,
    /// Conformalized upper prediction endpoint: `pred_upper + adjustment`, moved outwards in the same way.
    pub upper: f64,
}

fn exact_conformal_order_rank(n: usize, alpha: f64) -> Result<usize, Error> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(Error::invalid(
            "Target miscoverage alpha must be a finite fraction strictly inside (0, 1) (for example, 0.10 for 90% coverage, not 10 or 90).",
        ));
    }
    let bits = alpha.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits == 0 {
        return Err(Error::not_identified(
            "Calibration sample is too small for finite-sample coverage 1 - alpha: required quantile rank exceeds n.",
        ));
    }
    let mant = (1_u128 << 52) | u128::from(bits & ((1_u64 << 52) - 1));
    let shift = 1075 - exp_bits;
    let np1 = (n as u128).checked_add(1).ok_or_else(|| {
        Error::out_of_range("Calibration sample size overflowed conformal rank arithmetic.")
    })?;
    let mut floor_np1_alpha = if shift >= 128 {
        0
    } else {
        let prod = np1.checked_mul(mant).ok_or_else(|| {
            Error::out_of_range("Calibration sample size overflowed conformal rank arithmetic.")
        })?;
        prod >> (shift as u32)
    };
    // IEEE-754 decimal literals such as 0.15, 0.3, 0.35, and 0.7 round slightly below their
    // exact rational values m / (n + 1). Whenever m = floor_np1_alpha + 1 <= n + 1 has a rounded
    // binary64 quotient m / (n + 1) <= alpha (so alpha is the correctly rounded binary64
    // representation of m / (n + 1)), advance the floor to m so k = (n + 1) - m matches the
    // exact rational ceil((n + 1) * (1 - alpha)) and still never rises with alpha.
    if np1 <= (1_u128 << 53)
        && floor_np1_alpha < np1
        && ((floor_np1_alpha + 1) as f64) / (np1 as f64) <= alpha
    {
        floor_np1_alpha += 1;
    }
    let rank = np1 - floor_np1_alpha;
    let k = usize::try_from(rank)
        .map_err(|_| Error::out_of_range("Conformal rank index exceeded usize."))?;
    if k < 1 || k > n {
        return Err(Error::not_identified(
            "Calibration sample is too small for finite-sample coverage 1 - alpha: required quantile rank ceil((n+1)*(1-alpha)) exceeds n.",
        ));
    }
    Ok(k)
}

/// The smallest `y` for which `prediction - y`, rounded as the computer rounds it, is at most `score`. `None` when no
/// finite number is.
///
/// Rounding keeps the order, so `prediction - y` never rises with `y` and a search by halves over the ordered finite
/// numbers finds `y` in 64 steps. Next to `prediction - score` it can be many numbers away: where the two almost cancel,
/// numbers lie far closer together than the last digit of `score`.
fn lowest_within(prediction: f64, score: f64) -> Option<f64> {
    // The finite numbers in order, with both zeros at 0.
    let number = |place: i64| f64::copysign(f64::from_bits(place.unsigned_abs()), place as f64);
    let within = |place: i64| prediction - number(place) <= score;
    let last = f64::MAX.to_bits() as i64;
    let (mut outside, mut inside) = (-last, last);
    if within(outside) {
        return Some(number(outside));
    }
    if !within(inside) {
        return None;
    }
    // `outside + 1` cannot overflow, and the midpoint lies strictly between the two.
    while outside + 1 < inside {
        let middle = i64::midpoint(outside, inside);
        if within(middle) {
            inside = middle;
        } else {
            outside = middle;
        }
    }
    Some(normalize_zero(number(inside)))
}

/// The lowest and the highest `y` with `lower - y` and `y - upper` at most `score` as the computer works them out. The
/// first is above the second when there is none.
fn ends_as_computed(lower: f64, upper: f64, score: f64) -> Result<(f64, f64), Error> {
    const OVERFLOW: Error =
        Error::out_of_range("Conformal interval endpoints overflowed binary64.");
    if !(lower - score).is_finite() || !(upper + score).is_finite() {
        return Err(OVERFLOW);
    }
    // The difference `y - upper` is `-upper - (-y)`, rounded in the same way.
    let low = lowest_within(lower, score).ok_or(OVERFLOW)?;
    let high = lowest_within(-upper, score).ok_or(OVERFLOW)?;
    Ok((low, normalize_zero(-high)))
}

/// The same ends on paper for a score of `a - b`, when all four are typed decimals.
fn ends_on_paper(lower: f64, upper: f64, a: f64, b: f64) -> Option<(f64, f64)> {
    let steps = whole_steps([&[lower, upper, a, b]])?;
    let [lower, upper, a, b] = [0, 1, 2, 3].map(|i| steps.lists[0][i] as i64);
    let typed = |k: i64| normalize_zero(k as f64 / steps.per_unit);
    Some((typed(lower - (a - b)), typed(upper + (a - b))))
}

/// The interval that holds both. One without a point (its first end above its second) adds nothing to the other.
fn outer(one: (f64, f64), other: (f64, f64)) -> (f64, f64) {
    if other.0 > other.1 {
        one
    } else if one.0 > one.1 {
        other
    } else {
        (one.0.min(other.0), one.1.max(other.1))
    }
}

/// Named inputs for [`split_conformal_interval`].
///
/// Naming `prediction` and `alpha` guards against swapping a point prediction in `(0, 1)` with the
/// miscoverage probability `alpha` at the call site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitConformalInput<'a> {
    /// Non-negative absolute calibration residuals `|Y_i - mu_hat(X_i)|`.
    pub calibration_residuals: &'a [f64],
    /// Point prediction `mu_hat(X_new)` to center the interval around.
    pub prediction: f64,
    /// Target miscoverage fraction in `(0, 1)` (for example, `0.10` for 90% coverage).
    pub alpha: f64,
}

/// Computes a symmetric split conformal prediction interval `[prediction - r_(k), prediction + r_(k)]`
/// with finite-sample marginal coverage `>= 1 - alpha` when the calibration residuals and the
/// new one are exchangeable. The coverage is an average over calibration sets and new cases, not
/// a promise for one set or one customer.
///
/// The model must not have seen the calibration rows: its errors on rows it was trained on are mostly too small,
/// and the interval is then too narrow.
///
/// Uses the order index `k = ceil((n + 1) * (1 - alpha))`, computed in integer arithmetic from
/// the binary64 value of `alpha`. When `alpha` is the rounded form of a fraction `m / (n + 1)`,
/// such as `0.15` or `0.3`, that fraction decides the rank, so rounding does not move it by one.
/// Here `r_(k)` is
/// the `k`-th smallest sorted calibration residual `|Y_i - mu_hat(X_i)|`. Ties at the rank cutoff
/// resolve deterministically to that order statistic's value.
///
/// When `k > n` (calibration size `n < (1 - alpha) / alpha`), the distribution-free finite-sample
/// radius is unbounded (`+inf`) and this function refuses with
/// [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified).
///
/// Residuals are ranked [as stored](crate#numbers-as-stored).
///
/// The interval holds every `y` whose distance `|y - prediction|` is at most the radius, as the computer works it out or,
/// for typed decimals, on paper. A price that ties with the radius is therefore inside. For that an end can lie beyond
/// `prediction - radius` or `prediction + radius` by rounding alone: 1.9899999999999998 where the result on paper is 1.99.
///
/// The promise ends when the new cases differ from the calibration cases, for example after a change of prices.
///
/// # Units
///
/// - `calibration_residuals` and `prediction`: same response units (e.g., currency or counts).
/// - `alpha`: dimensionless target miscoverage probability in `(0, 1)`.
/// - Returned `radius`, `lower`, and `upper`: same response units as `prediction`.
///
/// # Limits
///
/// Calibration size is capped at [`MAX_CONFORMAL_SAMPLES`] (`5,000,000`).
/// Numbers count as typed decimals when, written with one number of decimals up to 22, they have at most 12 digits each.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `calibration_residuals`,
///   any non-finite or negative calibration residual, non-finite `prediction`, or `alpha` not
///   finite / outside `(0, 1)`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): calibration size `n` is too
///   small (`ceil((n + 1) * (1 - alpha)) > n`), making the split conformal interval unbounded.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit):
///   `calibration_residuals.len() > MAX_CONFORMAL_SAMPLES` or score buffer reservation fails.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): interval endpoints overflow
///   `binary64`.
///
/// # Sources
///
/// - Y. Romano, E. Patterson, and E. J. Candès (2019), "Conformalized Quantile Regression,"
///   *NeurIPS 32* (`https://arxiv.org/pdf/1905.03222`: Section 3, eqs. (7)–(8), p. 4;
///   Appendix A Lemma 1, p. 18).
/// - J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman (2018), *JASA* 113(523),
///   1094–1111 (author manuscript <https://arxiv.org/pdf/1604.04173>: Section 2.2, Algorithm 2
///   and Theorem 2.2, pp. 9–10).
///
/// # Examples
///
/// ```
/// use marketing::conformal::{SplitConformalInput, split_conformal_interval};
///
/// let interval = split_conformal_interval(&SplitConformalInput {
///     calibration_residuals: &[1.0, 2.0, 3.0, 7.0],
///     prediction: 12.0,
///     alpha: 0.4,
/// })?;
/// assert_eq!(interval.order_index, 3);
/// assert!((interval.radius - 3.0).abs() < 1e-12);
/// assert!((interval.lower - 9.0).abs() < 1e-12);
/// assert!((interval.upper - 15.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments (which would allow swapping `prediction` and `alpha`) are rejected at
/// compile time:
///
/// ```compile_fail
/// use marketing::conformal::split_conformal_interval;
///
/// let _ = split_conformal_interval(&[0.05, 0.10, 0.15, 0.20], 0.10, 0.45);
/// ```
pub fn split_conformal_interval(
    input: &SplitConformalInput<'_>,
) -> Result<SplitConformalInterval, Error> {
    let SplitConformalInput {
        calibration_residuals,
        prediction,
        alpha,
    } = *input;
    if calibration_residuals.is_empty() {
        return Err(Error::invalid(
            "Calibration residual slice must not be empty.",
        ));
    }
    if calibration_residuals.len() > MAX_CONFORMAL_SAMPLES {
        return Err(Error::work_limit(
            "Calibration residual count exceeds MAX_CONFORMAL_SAMPLES.",
        ));
    }
    if calibration_residuals
        .iter()
        .any(|&r| !r.is_finite() || r < 0.0)
    {
        return Err(Error::invalid(
            "All calibration absolute residuals must be finite and non-negative (pass |y - y_hat|, not signed errors y - y_hat).",
        ));
    }
    if !prediction.is_finite() {
        return Err(Error::invalid("Point prediction must be finite."));
    }

    let n = calibration_residuals.len();
    let order_index = exact_conformal_order_rank(n, alpha)?;

    let mut sorted = Vec::new();
    sorted
        .try_reserve_exact(n)
        .map_err(|_| Error::work_limit("Failed to reserve memory for split conformal scores."))?;
    sorted.extend(calibration_residuals.iter().map(|&v| normalize_zero(v)));
    let (_, radius_ref, _) = sorted.select_nth_unstable_by(order_index - 1, f64::total_cmp);
    let radius = *radius_ref;

    let mut ends = ends_as_computed(prediction, prediction, radius)?;
    if let Some(paper) = ends_on_paper(prediction, prediction, radius, 0.0) {
        ends = outer(ends, paper);
    }
    let (lower, upper) = ends;

    Ok(SplitConformalInterval {
        calibration_n: n,
        alpha,
        order_index,
        radius,
        lower,
        upper,
    })
}

/// Named inputs for [`cqr_interval`].
///
/// Naming the three calibration slices and three scalar parameters guards against swapping lower,
/// upper, observed calibration values, and miscoverage level `alpha` at the call site.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CqrInput<'a> {
    /// Lower quantile predictions on the calibration set (`cal_lower[i] <= cal_upper[i]`).
    pub cal_lower: &'a [f64],
    /// Upper quantile predictions on the calibration set (same length as `cal_lower`).
    pub cal_upper: &'a [f64],
    /// Observed calibration responses `Y_i` (same length as `cal_lower`).
    pub cal_y: &'a [f64],
    /// Lower quantile prediction for the new point (`pred_lower <= pred_upper`).
    pub pred_lower: f64,
    /// Upper quantile prediction for the new point.
    pub pred_upper: f64,
    /// Target miscoverage fraction in `(0, 1)` (for example, `0.10` for 90% coverage).
    pub alpha: f64,
}

/// Computes a Conformalized Quantile Regression (`CQR`) interval for a new quantile prediction
/// `[pred_lower, pred_upper]` with finite-sample marginal coverage `>= 1 - alpha`.
///
/// The model must not have seen the calibration rows: its errors on rows it was trained on are mostly too small,
/// and the interval is then too narrow.
///
/// Evaluates signed calibration conformity scores `E_i = max{cal_lower[i] - cal_y[i],
/// cal_y[i] - cal_upper[i]}` (Romano, Patterson, and Candès 2019, eq. 9), selects the `k`-th
/// smallest score `adjustment = E_(k)` at `k = ceil((n + 1) * (1 - alpha))` (eq. 11), and
/// returns `[pred_lower - adjustment, pred_upper + adjustment]` (eq. 10). Negative `adjustment`
/// values shrink an overly wide quantile band while maintaining distribution-free validity under
/// exchangeability; `lower > upper`, which is so on paper when `adjustment < -(pred_upper -
/// pred_lower) / 2`, denotes an empty prediction set per eq. (10).
///
/// The lower quantile is [compared as stored](crate#numbers-as-stored) with the upper one.
///
/// The interval holds every `y` whose score `max{pred_lower - y, y - pred_upper}` is at most the adjustment, as the
/// computer works it out or, for typed decimals, on paper. A response that ties with the adjustment is therefore inside.
/// For that an end can lie beyond the number on paper by rounding alone: 1.9899999999999998 where that is 1.99. A
/// correction that takes away the whole width leaves one point on paper, and the interval holds that point.
///
/// # Units
///
/// - `cal_lower`, `cal_upper`, `cal_y`, `pred_lower`, and `pred_upper`: same response units.
/// - `alpha`: dimensionless target miscoverage probability in `(0, 1)`.
/// - Returned `adjustment`, `lower`, and `upper`: same response units as `cal_y`.
///
/// # Limits
///
/// Calibration size is capped at [`MAX_CONFORMAL_SAMPLES`] (`5,000,000`).
/// Numbers count as typed decimals when, written with one number of decimals up to 22, they have at most 12 digits each.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty calibration arrays,
///   mismatched lengths across `(cal_lower, cal_upper, cal_y)`, non-finite values, inverted
///   quantile intervals (`lower > upper` in calibration or prediction inputs), or `alpha` outside
///   `(0, 1)`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): `ceil((n + 1) * (1 - alpha)) > n`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit):
///   `cal_lower.len() > MAX_CONFORMAL_SAMPLES` or memory reservation for calibration scores fails.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): calibration scores or adjusted
///   endpoints overflow `binary64`.
///
/// # Source
///
/// Y. Romano, E. Patterson, and E. J. Candès (2019), "Conformalized Quantile Regression,"
/// *NeurIPS 32* (`https://arxiv.org/pdf/1905.03222`: Section 4, eqs. (9)–(11), Algorithm 1,
/// and Theorems 1–2, pp. 4–7; Appendix A Lemma 1, p. 18).
///
/// # Examples
///
/// ```
/// use marketing::conformal::{CqrInput, cqr_interval};
///
/// let res = cqr_interval(&CqrInput {
///     cal_lower: &[10.0, 12.0, 14.0, 16.0, 18.0],
///     cal_upper: &[15.0, 17.0, 19.0, 21.0, 23.0],
///     cal_y: &[11.0, 18.0, 12.5, 20.0, 25.5],
///     pred_lower: 20.0,
///     pred_upper: 25.0,
///     alpha: 0.2,
/// })?;
/// assert_eq!(res.order_index, 5);
/// assert!((res.adjustment - 2.5).abs() < 1e-12);
/// assert!((res.lower - 17.5).abs() < 1e-12);
/// assert!((res.upper - 27.5).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments (which would allow swapping lower, upper, observed, and alpha inputs) are
/// rejected at compile time:
///
/// ```compile_fail
/// use marketing::conformal::cqr_interval;
///
/// let _ = cqr_interval(&[15.0], &[10.0], &[11.0], 20.0, 25.0, 0.2);
/// ```
pub fn cqr_interval(input: &CqrInput<'_>) -> Result<CqrInterval, Error> {
    let CqrInput {
        cal_lower,
        cal_upper,
        cal_y,
        pred_lower,
        pred_upper,
        alpha,
    } = *input;
    if cal_lower.is_empty() {
        return Err(Error::invalid("CQR calibration slices must not be empty."));
    }
    if cal_lower.len() != cal_upper.len() || cal_lower.len() != cal_y.len() {
        return Err(Error::invalid(
            "cal_lower, cal_upper, and cal_y must have equal lengths.",
        ));
    }
    if cal_lower.len() > MAX_CONFORMAL_SAMPLES {
        return Err(Error::work_limit(
            "CQR calibration sample size exceeds MAX_CONFORMAL_SAMPLES.",
        ));
    }
    if cal_lower
        .iter()
        .chain(cal_upper.iter())
        .chain(cal_y.iter())
        .any(|v| !v.is_finite())
        || !pred_lower.is_finite()
        || !pred_upper.is_finite()
    {
        return Err(Error::invalid(
            "All CQR quantile and response values must be finite.",
        ));
    }
    if pred_lower > pred_upper {
        return Err(Error::invalid(
            "Predicted interval must satisfy pred_lower <= pred_upper.",
        ));
    }

    let n = cal_lower.len();
    let order_index = exact_conformal_order_rank(n, alpha)?;

    let mut scores = Vec::new();
    scores
        .try_reserve_exact(n)
        .map_err(|_| Error::work_limit("Failed to reserve memory for CQR calibration scores."))?;
    for ((&lo, &hi), &y) in cal_lower.iter().zip(cal_upper.iter()).zip(cal_y.iter()) {
        if lo > hi {
            return Err(Error::invalid(
                "Each calibration interval must satisfy cal_lower[i] <= cal_upper[i].",
            ));
        }
        let d_lo = lo - y;
        let d_hi = y - hi;
        if !d_lo.is_finite() || !d_hi.is_finite() {
            return Err(Error::out_of_range(
                "CQR calibration conformity score overflowed binary64.",
            ));
        }
        scores.push(normalize_zero(d_lo.max(d_hi)));
    }
    let (_, adjustment_ref, _) = scores.select_nth_unstable_by(order_index - 1, f64::total_cmp);
    let adjustment = *adjustment_ref;

    let computed = ends_as_computed(pred_lower, pred_upper, adjustment)?;
    let mut ends = computed;
    // On paper the correction is the distance of a response from one of its bounds. Rows with the same correction can
    // stand for different numbers on paper, so each of them counts.
    let rows = cal_lower.iter().zip(cal_upper).zip(cal_y);
    let distances = rows.flat_map(|((&lo, &hi), &y)| {
        let at_rank = (lo - y).max(y - hi) == adjustment;
        [(lo, y), (y, hi)].map(|(a, b)| (at_rank && a - b == adjustment).then_some((a, b)))
    });
    let mut previous = None;
    for (a, b) in distances.flatten() {
        if previous == Some((a, b)) {
            continue;
        }
        previous = Some((a, b));
        if let Some(paper) = ends_on_paper(pred_lower, pred_upper, a, b) {
            ends = outer(ends, paper);
        } else if computed.0 > computed.1 {
            // Calculated numbers: a width that is zero within rounding leaves a point, which lies between the ends.
            let [top, bottom, a, b] = [pred_upper, pred_lower, a, b].map(Own::of);
            if (top - bottom + Own::of(2.0) * (a - b)).is_nothing() {
                ends = outer(ends, (computed.1, computed.0));
            }
        }
    }
    let (lower, upper) = ends;

    Ok(CqrInterval {
        calibration_n: n,
        alpha,
        order_index,
        adjustment,
        lower,
        upper,
    })
}
