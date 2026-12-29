// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Always-valid sequential A/B testing via the mixture Sequential Probability Ratio Test
//! (`mSPRT`) and time-uniform conjugate-mixture confidence sequences.
//!
//! # Sources
//!
//! - R. Johari, P. Koomen, L. Pekelis, and D. Walsh (2022), "Always Valid Inference:
//!   Continuous Monitoring of A/B Tests", *Operations Research* 70(3), 1806–1821,
//!   <https://doi.org/10.1287/opre.2021.2135> (`arXiv:1512.04922v3`, Defs. 1–2, Thm. 1,
//!   Prop. 1, Sec. 5.2 eqs. 7–9, Sec. 5.4/5.6, and Sec. 6.1 pp. 29–30).
//! - S. R. Howard, A. Ramdas, J. McAuliffe, and J. Sekhon (2021), "Time-Uniform,
//!   Nonparametric, Nonasymptotic Confidence Sequences", *Annals of Statistics* 49(2),
//!   1055–1080, <https://doi.org/10.1214/20-AOS1991> (`arXiv:1810.08240v10`, Sec. 3.2
//!   eq. 14, Sec. 3.5 Prop. 3 eq. 21, Sec. 5 item 1, and Sec. A.3 Prop. 5 eq. 51).

use crate::Error;
use crate::exact_sum::ExactSum;

/// Maximum sequential observation count accepted by trajectory routines in this module.
pub const MAX_SEQUENTIAL_STEPS: usize = 1_000_000;

/// Single-step evaluation of the normal-mixture SPRT (`mSPRT`) for a sample mean with known
/// observation variance (Johari et al. 2022, Sec. 5.2 eqs. 7–9, Sec. 5.4/5.6).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MsprtStepResult {
    /// Sample size `n >= 1`.
    pub n: usize,
    /// Observed sample mean (or paired mean difference).
    pub sample_mean: f64,
    /// Natural logarithm of the mixture likelihood ratio `ln(Lambda_n^H)`.
    pub log_likelihood_ratio: f64,
    /// Instantaneous always-valid p-value `min(1, exp(-ln(Lambda_n^H)))` in `[0, 1]`.
    pub p_value: f64,
    /// Instantaneous two-sided always-valid `(1 - alpha)` confidence half-width.
    pub half_width: f64,
    /// Instantaneous lower confidence bound `sample_mean - half_width`.
    pub ci_lower: f64,
    /// Instantaneous upper confidence bound `sample_mean + half_width`.
    pub ci_upper: f64,
    /// Whether `p_value <= alpha`.
    pub reject: bool,
}

/// One step in a sequential `mSPRT` monitoring trajectory.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MsprtTrajectoryStep {
    /// 1-based sample size `n`.
    pub n: usize,
    /// Running sample mean (or paired difference mean) through step `n`.
    pub sample_mean: f64,
    /// Natural logarithm of the step-`n` mixture likelihood ratio `ln(Lambda_n^H)`.
    pub log_likelihood_ratio: f64,
    /// Instantaneous p-value `min(1, 1 / Lambda_n^H)` at step `n`.
    pub instantaneous_p_value: f64,
    /// Monotone always-valid running p-value `min_{1 <= k <= n} p_k` (Johari et al. Thm. 1).
    pub running_p_value: f64,
    /// Step-`n` always-valid confidence interval half-width.
    pub half_width: f64,
    /// Intersected always-valid lower confidence bound `max_{1 <= k <= n} (mean_k - half_width_k)`.
    pub running_ci_lower: f64,
    /// Intersected always-valid upper confidence bound `min_{1 <= k <= n} (mean_k + half_width_k)`.
    pub running_ci_upper: f64,
}

/// Full sequential `mSPRT` monitoring trajectory (Johari et al. 2022, Thm. 1 & Prop. 1).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MsprtTrajectory {
    /// First 1-based step where `running_p_value <= alpha` (`T^H(alpha)` in eq. 8), if any.
    pub first_rejection_step: Option<usize>,
    /// Final monotone always-valid p-value at the end of the stream.
    pub final_p_value: f64,
    /// Final intersected always-valid lower confidence bound. It is above `final_ci_upper`, an
    /// empty interval, when the data do not fit one constant mean.
    pub final_ci_lower: f64,
    /// Final intersected always-valid upper confidence bound.
    pub final_ci_upper: f64,
    /// Per-step monitoring sequence (length equal to the input stream).
    pub steps: Vec<MsprtTrajectoryStep>,
}

/// One step in a time-uniform conjugate-mixture confidence sequence (Howard et al. 2021).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConfidenceSequenceStep {
    /// 1-based sample size `n`.
    pub n: usize,
    /// Running sample mean through step `n`.
    pub sample_mean: f64,
    /// Cumulative intrinsic variance time `V_n = sigma^2 * n`.
    pub variance_time: f64,
    /// Instantaneous boundary half-width `u(V_n) / n`.
    pub half_width: f64,
    /// Running intersected lower bound (also intersected with `[a, b]` for bounded streams). It
    /// ends above `ci_upper`, an empty interval, when the data do not fit one constant mean.
    pub ci_lower: f64,
    /// Running intersected upper bound (also intersected with `[a, b]` for bounded streams).
    pub ci_upper: f64,
}

/// Time-uniform conjugate-mixture confidence sequence result (Howard et al. 2021, eq. 14 & Prop. 5).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConfidenceSequenceResult {
    /// Final running sample mean.
    pub final_mean: f64,
    /// Final intersected lower bound.
    pub final_ci_lower: f64,
    /// Final intersected upper bound.
    pub final_ci_upper: f64,
    /// Per-step confidence sequence (length equal to the input stream).
    pub steps: Vec<ConfidenceSequenceStep>,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn validate_alpha(alpha: f64) -> Result<(), Error> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(Error::invalid(
            "Significance level alpha must be a fraction strictly inside (0, 1) (for example 0.05, not 5.0).",
        ));
    }
    Ok(())
}

/// Named inputs for [`optimal_normal_mixture_rho`].
///
/// Naming `target_variance_time` and `alpha` guards against swapping two positive `f64` scalars.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OptimalRhoInput {
    /// Target cumulative intrinsic variance time `V = sigma^2 * n > 0` (squared observation units).
    pub target_variance_time: f64,
    /// Two-sided significance level `alpha` as a fraction strictly inside `(0, 1)` (for example `0.05`).
    pub alpha: f64,
}

/// Computes the optimal tuning parameter `rho*` minimizing the two-sided normal-mixture
/// uniform boundary `u(m)` at target intrinsic variance time `m = target_variance_time`
/// (Howard et al. 2021, Proposition 3, eq. 21, p. 12):
///
/// `rho* = m / (-W_{-1}(-alpha^2 / e) - 1)`,
///
/// where `W_{-1}` is the lower real branch of the Lambert `W` function. Solved directly in
/// log-space (`d - ln(1 + d) = -2 ln(alpha)`, `rho* = m / d`) to prevent underflow for very
/// small `alpha` and to reduce cancellation when `alpha` approaches `1`.
///
/// # Units
///
/// - `target_variance_time`: cumulative intrinsic variance time `V = sigma^2 * n` (squared
///   observation units).
/// - `alpha`: dimensionless two-sided significance level in `(0, 1)`.
/// - Return value: tuning parameter `rho*` in the same squared observation units as
///   `target_variance_time`.
///
/// # Limits
///
/// `O(1)` scalar Newton solve (at most `64` iterations) with no heap allocation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): non-finite or non-positive
///   `target_variance_time`, or `alpha` outside `(0, 1)`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): result overflows `binary64`.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): result underflows to zero.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{OptimalRhoInput, optimal_normal_mixture_rho};
///
/// let rho = optimal_normal_mixture_rho(&OptimalRhoInput {
///     target_variance_time: 300.0,
///     alpha: 0.05,
/// })?;
/// assert!(rho > 30.0 && rho < 45.0);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional `f64` arguments (which would allow swapping `target_variance_time` and `alpha`) are
/// rejected at compile time:
///
/// ```compile_fail
/// use marketing::experiment::optimal_normal_mixture_rho;
///
/// let _ = optimal_normal_mixture_rho(0.05, 300.0);
/// ```
pub fn optimal_normal_mixture_rho(input: &OptimalRhoInput) -> Result<f64, Error> {
    let OptimalRhoInput {
        target_variance_time,
        alpha,
    } = *input;
    if !target_variance_time.is_finite() || target_variance_time <= 0.0 {
        return Err(Error::invalid(
            "target_variance_time must be finite and strictly positive.",
        ));
    }
    validate_alpha(alpha)?;

    // Solve d - ln(1 + d) = target where target = -2 * ln(alpha) > 0.
    // For alpha very close to 1, use -2 * ln(1 - (1 - alpha)) = -2 * (alpha - 1).ln_1p()
    // which preserves precision when 1 - alpha is small.
    let target = if alpha > 0.5 {
        -2.0 * (alpha - 1.0).ln_1p()
    } else {
        -2.0 * alpha.ln()
    };
    if !target.is_finite() || target <= 0.0 {
        return Err(Error::invalid(
            "Significance level alpha is indistinguishable from 1.0 in binary64.",
        ));
    }

    let mut d = if target < 1e-4 {
        (2.0 * target).sqrt()
    } else {
        let y = 1.0 + target;
        (y + y.ln() - 1.0).max(1e-12)
    };
    for _ in 0..64 {
        let f = d - d.ln_1p() - target;
        let fp = d / (1.0 + d);
        let step = f / fp;
        let next = (d - step).max(0.5 * d);
        let converged = step.abs() <= 1e-15 * d.max(1.0);
        d = next;
        if converged {
            break;
        }
    }

    let rho = target_variance_time / d;
    if !rho.is_finite() {
        return Err(Error::out_of_range(
            "Optimal normal-mixture rho overflowed binary64.",
        ));
    }
    if rho == 0.0 {
        return Err(Error::below_normal(
            "Optimal normal-mixture rho underflowed to zero.",
            0.0,
        ));
    }
    Ok(normalize_zero(rho))
}

/// Named inputs for [`msprt_normal_step`].
///
/// Naming `sample_mean`, `null_mean`, `variance`, `mixing_variance`, and `alpha` guards against
/// swapping five `f64` scalars.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MsprtNormalStepInput {
    /// Observed sample mean (or mean difference) through `sample_size` observations.
    pub sample_mean: f64,
    /// Number of observations `n >= 1`.
    pub sample_size: usize,
    /// Hypothesized null mean `theta_0`.
    pub null_mean: f64,
    /// Known per-observation variance `sigma^2 > 0` (squared observation units, not standard deviation).
    pub variance: f64,
    /// Centered normal mixing prior variance `tau^2 > 0` (squared observation units).
    pub mixing_variance: f64,
    /// Two-sided significance level `alpha` as a fraction strictly inside `(0, 1)` (for example `0.05`).
    pub alpha: f64,
}

/// Evaluates a single step of the normal-mixture SPRT (`mSPRT`) for a sample mean with known
/// per-observation variance `variance = sigma^2` and centered normal mixing variance
/// `mixing_variance = tau^2` (Johari et al. 2022, Sec. 5.2 eqs. 7–9, Sec. 5.4/5.6).
///
/// Works entirely in log-space (`ln(Lambda_n^H)`) and scale-normalized ratios
/// `r = n * tau^2 / sigma^2` to avoid needless overflow with large evidence and extreme
/// variance scales. A result that still overflows is refused.
///
/// The observations must be close to normal. Rare sales are not, and the p-value can then be too often below its
/// level: use [`bounded_confidence_sequence`](crate::experiment::bounded_confidence_sequence) for conversions.
///
/// # Units
///
/// - `sample_mean` and `null_mean`: observation units; `sample_size`: sample count (`>= 1`).
/// - `variance` and `mixing_variance`: squared observation units.
/// - `alpha`: dimensionless significance level in `(0, 1)`.
/// - Returned `half_width`, `ci_lower`, and `ci_upper`: observation units; `p_value`:
///   dimensionless in `[0, 1]`; `log_likelihood_ratio`: nats.
///
/// # Limits
///
/// `O(1)` scalar operation with no heap allocation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `sample_size == 0`, non-finite
///   parameters, `variance <= 0`, `mixing_variance <= 0`, or `alpha` outside `(0, 1)`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): log-likelihood ratio or
///   confidence interval bounds overflow `binary64`, or `sample_size * mixing_variance / variance`
///   is below about `1e-304`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{MsprtNormalStepInput, msprt_normal_step};
///
/// let step = msprt_normal_step(&MsprtNormalStepInput {
///     sample_mean: 1.8,
///     sample_size: 10,
///     null_mean: 0.0,
///     variance: 1.0,
///     mixing_variance: 0.5,
///     alpha: 0.05,
/// })?;
/// assert!(step.reject);
/// assert!(step.p_value < 0.05);
/// assert!(step.ci_lower > 0.0);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional scalar arguments (which would allow swapping `variance`, `mixing_variance`, `null_mean`,
/// and `alpha`) are rejected at compile time:
///
/// ```compile_fail
/// use marketing::experiment::msprt_normal_step;
///
/// let _ = msprt_normal_step(1.8, 10, 0.0, 0.5, 1.0, 0.05);
/// ```
pub fn msprt_normal_step(input: &MsprtNormalStepInput) -> Result<MsprtStepResult, Error> {
    let MsprtNormalStepInput {
        sample_mean,
        sample_size: n,
        null_mean,
        variance,
        mixing_variance,
        alpha,
    } = *input;
    if n == 0 {
        return Err(Error::invalid("sample_size must be at least 1."));
    }
    if !sample_mean.is_finite() || !null_mean.is_finite() {
        return Err(Error::invalid("sample_mean and null_mean must be finite."));
    }
    if !variance.is_finite() || variance <= 0.0 {
        return Err(Error::invalid(
            "Observation variance must be finite and strictly positive.",
        ));
    }
    if !mixing_variance.is_finite() || mixing_variance <= 0.0 {
        return Err(Error::invalid(
            "Mixing variance tau^2 must be finite and strictly positive.",
        ));
    }
    validate_alpha(alpha)?;

    step_from_difference(input, sample_mean - null_mean)
}

/// The step for the difference `diff` between the sample mean and the null mean. `input` is valid.
fn step_from_difference(input: &MsprtNormalStepInput, diff: f64) -> Result<MsprtStepResult, Error> {
    let MsprtNormalStepInput {
        sample_mean,
        sample_size: n,
        null_mean: _,
        variance,
        mixing_variance,
        alpha,
    } = *input;
    let n_f = n as f64;
    if !diff.is_finite() {
        return Err(Error::out_of_range(
            "Difference sample_mean - null_mean overflowed binary64.",
        ));
    }

    // Scale-safe ratio r = (n * mixing_variance) / variance computed via logs when extreme.
    let log_r = n_f.ln() + mixing_variance.ln() - variance.ln();
    let (log1p_r, frac, one_plus_inv_r) = if log_r > 700.0 {
        (log_r, 1.0, 1.0)
    } else if log_r < -700.0 {
        // r underflows to 0: r / (1 + r) ~ r, ln(1 + r) ~ r, 1 + 1/r overflows.
        return Err(Error::out_of_range(
            "Ratio n * mixing_variance / variance is too small for binary64.",
        ));
    } else {
        let r = log_r.exp();
        (r.ln_1p(), r / (1.0 + r), 1.0 + 1.0 / r)
    };

    // z = sqrt(n) * diff / sqrt(variance) without squaring diff prematurely.
    let se_mean = (variance / n_f).sqrt();
    let z = diff / se_mean;
    let quad_term = if z == 0.0 {
        0.0
    } else {
        let z_half = 0.5 * z * z;
        if !z_half.is_finite() {
            return Err(Error::out_of_range(
                "mSPRT log-likelihood ratio overflowed binary64.",
            ));
        }
        z_half * frac
    };
    let log_lr = -0.5 * log1p_r + quad_term;
    if !log_lr.is_finite() {
        return Err(Error::out_of_range(
            "mSPRT log-likelihood ratio overflowed binary64.",
        ));
    }

    let p_value = if log_lr <= 0.0 {
        1.0
    } else {
        (-log_lr).exp().min(1.0)
    };

    let neg_2_ln_alpha = if alpha > 0.5 {
        -2.0 * (alpha - 1.0).ln_1p()
    } else {
        -2.0 * alpha.ln()
    };
    let log_factor = log1p_r + neg_2_ln_alpha;
    let half_width = se_mean * one_plus_inv_r.sqrt() * log_factor.sqrt();
    if !half_width.is_finite() {
        return Err(Error::out_of_range(
            "mSPRT always-valid confidence half-width overflowed binary64.",
        ));
    }
    let ci_lower = sample_mean - half_width;
    let ci_upper = sample_mean + half_width;
    if !ci_lower.is_finite() || !ci_upper.is_finite() {
        return Err(Error::out_of_range(
            "mSPRT always-valid confidence interval bounds overflowed binary64.",
        ));
    }

    Ok(MsprtStepResult {
        n,
        sample_mean: normalize_zero(sample_mean),
        log_likelihood_ratio: normalize_zero(log_lr),
        p_value: normalize_zero(p_value),
        half_width: normalize_zero(half_width),
        ci_lower: normalize_zero(ci_lower),
        ci_upper: normalize_zero(ci_upper),
        reject: p_value <= alpha,
    })
}

/// Named inputs for [`msprt_normal_trajectory`].
///
/// Naming `null_mean`, `variance`, `mixing_variance`, and `alpha` guards against swapping four `f64`
/// scalars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MsprtNormalTrajectoryInput<'a> {
    /// Ordered stream of scalar observations `X_1, ..., X_T`.
    pub observations: &'a [f64],
    /// Hypothesized null mean `theta_0`.
    pub null_mean: f64,
    /// Known per-observation variance `sigma^2 > 0` (squared observation units).
    pub variance: f64,
    /// Centered normal mixing prior variance `tau^2 > 0` (squared observation units).
    pub mixing_variance: f64,
    /// Two-sided significance level `alpha` as a fraction strictly inside `(0, 1)` (for example `0.05`).
    pub alpha: f64,
}

/// Evaluates a sequential single-stream normal `mSPRT` trajectory across `observations`
/// (Johari et al. 2022, Defs. 1–2, Thm. 1, Prop. 1, Sec. 5.2 eqs. 7–9).
///
/// Accumulates running sums with an exact expansion accumulator so cancelling giants do not
/// corrupt the prefix means. The null mean is taken from the observations before their sum is
/// rounded, so that a small spread at a high level keeps its digits. Maintains the monotone
/// always-valid p-value process `p_n = min_{k <= n} min(1, 1 / Lambda_k)`, and intersects the
/// always-valid confidence intervals across `k = 1..=n`.
///
/// The observations must be close to normal. Rare sales are not, and the p-value can then be too often below its
/// level: use [`bounded_confidence_sequence`](crate::experiment::bounded_confidence_sequence) for conversions.
///
/// Looking after every observation is allowed, but each observation has to be independent of the
/// others. With 20 rows of each of 5 customers and no effect, 71 of 100 simulated streams were rejected
/// at an `alpha` of 0.05: see [Rows that belong together](crate#rows-that-belong-together).
///
/// # Units
///
/// - `observations` and `null_mean`: arbitrary consistent observation units.
/// - `variance` and `mixing_variance`: squared observation units.
/// - `alpha`: dimensionless significance level in `(0, 1)`.
/// - Returned prefix means and confidence bounds: same units as `observations`; p-values:
///   dimensionless in `[0, 1]`; log-likelihood ratios: nats.
///
/// # Limits
///
/// At most [`MAX_SEQUENTIAL_STEPS`] (`1,000,000`) observations.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `observations`, any
///   non-finite input, `variance <= 0`, `mixing_variance <= 0`, or `alpha` outside `(0, 1)`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `observations.len() > MAX_SEQUENTIAL_STEPS`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): prefix sums, log-likelihood
///   ratio, or confidence bounds overflow `binary64`, or `mixing_variance / variance` is below
///   about `1e-304`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{MsprtNormalTrajectoryInput, msprt_normal_trajectory};
///
/// let obs = [1.8, 1.4, 2.1, 1.6, 1.9, 2.3, 1.5, 2.0];
/// let traj = msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
///     observations: &obs,
///     null_mean: 0.0,
///     variance: 1.0,
///     mixing_variance: 0.5,
///     alpha: 0.05,
/// })?;
/// assert!(traj.first_rejection_step.is_some());
/// assert!(traj.final_p_value <= 0.05);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional scalar arguments are rejected at compile time:
///
/// ```compile_fail
/// use marketing::experiment::msprt_normal_trajectory;
///
/// let obs = [1.8, 1.4, 2.1, 1.6];
/// let _ = msprt_normal_trajectory(&obs, 0.0, 0.5, 1.0, 0.05);
/// ```
pub fn msprt_normal_trajectory(
    input: &MsprtNormalTrajectoryInput<'_>,
) -> Result<MsprtTrajectory, Error> {
    let MsprtNormalTrajectoryInput {
        observations,
        null_mean,
        variance,
        mixing_variance,
        alpha,
    } = *input;
    if observations.is_empty() {
        return Err(Error::invalid(
            "Sequential mSPRT requires at least one observation.",
        ));
    }
    if observations.len() > MAX_SEQUENTIAL_STEPS {
        return Err(Error::work_limit(
            "Observation count exceeds MAX_SEQUENTIAL_STEPS (1,000,000).",
        ));
    }
    if !null_mean.is_finite()
        || !variance.is_finite()
        || variance <= 0.0
        || !mixing_variance.is_finite()
        || mixing_variance <= 0.0
    {
        return Err(Error::invalid(
            "null_mean must be finite and variance/mixing_variance must be finite and positive.",
        ));
    }
    validate_alpha(alpha)?;
    if observations.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("All observations must be finite."));
    }

    let mut steps = Vec::new();
    steps
        .try_reserve_exact(observations.len())
        .map_err(|_| Error::work_limit("mSPRT trajectory buffer allocation exceeded memory."))?;

    let mut sum_acc = ExactSum::new();
    let mut above_null = ExactSum::new();
    let mut run_p = 1.0_f64;
    let mut run_lo = f64::NEG_INFINITY;
    let mut run_hi = f64::INFINITY;
    let mut first_rejection_step = None;

    for (idx, &x) in observations.iter().enumerate() {
        let n = idx + 1;
        sum_acc.add(x);
        above_null.add(x);
        above_null.add(-null_mean);
        let overflow = "mSPRT prefix mean overflowed binary64.";
        let step = MsprtNormalStepInput {
            sample_mean: sum_acc.div_by(n as f64, overflow)?,
            sample_size: n,
            null_mean,
            variance,
            mixing_variance,
            alpha,
        };
        let st = step_from_difference(&step, above_null.div_by(n as f64, overflow)?)?;

        if st.p_value < run_p {
            run_p = st.p_value;
        }
        if st.ci_lower > run_lo {
            run_lo = st.ci_lower;
        }
        if st.ci_upper < run_hi {
            run_hi = st.ci_upper;
        }
        if first_rejection_step.is_none() && run_p <= alpha {
            first_rejection_step = Some(n);
        }

        steps.push(MsprtTrajectoryStep {
            n,
            sample_mean: st.sample_mean,
            log_likelihood_ratio: st.log_likelihood_ratio,
            instantaneous_p_value: st.p_value,
            running_p_value: normalize_zero(run_p),
            half_width: st.half_width,
            running_ci_lower: normalize_zero(run_lo),
            running_ci_upper: normalize_zero(run_hi),
        });
    }

    Ok(MsprtTrajectory {
        first_rejection_step,
        final_p_value: normalize_zero(run_p),
        final_ci_lower: normalize_zero(run_lo),
        final_ci_upper: normalize_zero(run_hi),
        steps,
    })
}

/// Named inputs for [`msprt_two_sample_trajectory`].
///
/// Naming `control` and `treatment` guards against silently flipping the sign of
/// `treatment - control`, and naming the four trailing `f64` parameters guards against mixing up
/// `null_diff`, `variance`, `mixing_variance`, and `alpha`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MsprtTwoSampleInput<'a> {
    /// Ordered control-arm observations `X_1, ..., X_T`.
    pub control: &'a [f64],
    /// Ordered treatment-arm observations `Y_1, ..., Y_T` (paired with `control`; effect is `Y_t - X_t`).
    pub treatment: &'a [f64],
    /// Hypothesized null difference `mu_treatment - mu_control` (usually `0.0`).
    pub null_diff: f64,
    /// Common known per-arm observation variance `sigma^2 > 0` (paired difference variance is `2 * sigma^2`).
    pub variance: f64,
    /// Centered normal mixing prior variance `tau^2 > 0` on the arm difference (squared observation units).
    pub mixing_variance: f64,
    /// Two-sided significance level `alpha` as a fraction strictly inside `(0, 1)` (for example `0.05`).
    pub alpha: f64,
}

/// Evaluates the paired two-stream normal `mSPRT` A/B test trajectory (Johari et al. 2022,
/// Sec. 6.1, pp. 29–30).
///
/// Visitors arrive in control/treatment pairs `(X_t, Y_t)` of independent observations with
/// common known arm variance `variance = sigma^2`, reducing the composite null `H_0: mu_1 - mu_0 = null_diff`
/// to a single-stream normal `mSPRT` on paired differences `D_t = Y_t - X_t` with variance
/// `2 * sigma^2`. Differencing `Y_t - X_t` first cancels large shared level offsets before
/// prefix accumulation, and the differences then lose `null_diff` before they are summed up.
///
/// The observations must be close to normal. Rare sales are not, and the p-value can then be too often below its
/// level: use [`bounded_confidence_sequence`](crate::experiment::bounded_confidence_sequence) for conversions.
///
/// # Units
///
/// - `control`, `treatment`, and `null_diff`: arbitrary consistent observation units.
/// - `variance` and `mixing_variance`: squared observation units.
/// - `alpha`: dimensionless significance level in `(0, 1)`.
/// - Returned means and confidence bounds: same units as `treatment - control`; p-values:
///   dimensionless in `[0, 1]`; log-likelihood ratios: nats.
///
/// # Limits
///
/// At most [`MAX_SEQUENTIAL_STEPS`] (`1,000,000`) paired observations.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty or mismatched-length
///   streams, non-finite inputs, `variance <= 0`, `mixing_variance <= 0`, or `alpha` outside `(0, 1)`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): stream length exceeds
///   [`MAX_SEQUENTIAL_STEPS`].
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): `2 * variance`, paired
///   differences, log-likelihood ratio, or confidence bounds overflow `binary64`, or
///   `mixing_variance / (2 * variance)` is below about `1e-304`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{MsprtTwoSampleInput, msprt_two_sample_trajectory};
///
/// let ctrl = [10.0, 10.5, 9.8, 10.2, 10.1, 9.9, 10.3, 10.0];
/// let trt = [12.2, 12.8, 11.9, 12.5, 12.1, 12.4, 12.6, 12.3];
/// let traj = msprt_two_sample_trajectory(&MsprtTwoSampleInput {
///     control: &ctrl,
///     treatment: &trt,
///     null_diff: 0.0,
///     variance: 1.0,
///     mixing_variance: 1.0,
///     alpha: 0.05,
/// })?;
/// assert!(traj.first_rejection_step.is_some());
/// assert!(traj.final_ci_lower > 0.0);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional slice arguments (which would allow swapping `control` and `treatment` and flipping the
/// effect sign) are rejected at compile time:
///
/// ```compile_fail
/// use marketing::experiment::msprt_two_sample_trajectory;
///
/// let ctrl = [10.0, 10.5, 9.8];
/// let trt = [12.2, 12.8, 11.9];
/// let _ = msprt_two_sample_trajectory(&trt, &ctrl, 0.0, 1.0, 1.0, 0.05);
/// ```
pub fn msprt_two_sample_trajectory(
    input: &MsprtTwoSampleInput<'_>,
) -> Result<MsprtTrajectory, Error> {
    let MsprtTwoSampleInput {
        control,
        treatment,
        null_diff,
        variance,
        mixing_variance,
        alpha,
    } = *input;
    if control.is_empty() || control.len() != treatment.len() {
        return Err(Error::invalid(
            "Paired two-sample mSPRT requires non-empty control and treatment slices of equal length.",
        ));
    }
    if control.len() > MAX_SEQUENTIAL_STEPS {
        return Err(Error::work_limit(
            "Observation count exceeds MAX_SEQUENTIAL_STEPS (1,000,000).",
        ));
    }
    if !variance.is_finite() || variance <= 0.0 {
        return Err(Error::invalid(
            "Per-arm variance must be finite and strictly positive.",
        ));
    }
    let pair_variance = 2.0 * variance;
    if !pair_variance.is_finite() {
        return Err(Error::out_of_range(
            "Paired difference variance 2 * variance overflowed binary64.",
        ));
    }
    let mut diffs = Vec::new();
    diffs
        .try_reserve_exact(control.len())
        .map_err(|_| Error::work_limit("mSPRT paired difference buffer exceeded memory."))?;
    for (&x, &y) in control.iter().zip(treatment) {
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::invalid(
                "All control and treatment observations must be finite.",
            ));
        }
        let d = y - x;
        if !d.is_finite() {
            return Err(Error::out_of_range(
                "Paired observation difference treatment[t] - control[t] overflowed binary64.",
            ));
        }
        diffs.push(d);
    }
    msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
        observations: &diffs,
        null_mean: null_diff,
        variance: pair_variance,
        mixing_variance,
        alpha,
    })
}

fn confidence_sequence_core(
    observations: &[f64],
    sub_gaussian_scale: f64,
    rho: f64,
    alpha: f64,
    clip_bounds: Option<(f64, f64)>,
) -> Result<ConfidenceSequenceResult, Error> {
    if observations.is_empty() {
        return Err(Error::invalid(
            "Confidence sequence requires at least one observation.",
        ));
    }
    if observations.len() > MAX_SEQUENTIAL_STEPS {
        return Err(Error::work_limit(
            "Observation count exceeds MAX_SEQUENTIAL_STEPS (1,000,000).",
        ));
    }
    if !sub_gaussian_scale.is_finite() || sub_gaussian_scale <= 0.0 {
        return Err(Error::invalid(
            "sub_gaussian_scale must be finite and strictly positive.",
        ));
    }
    if !rho.is_finite() || rho <= 0.0 {
        return Err(Error::invalid(
            "Tuning parameter rho must be finite and strictly positive.",
        ));
    }
    validate_alpha(alpha)?;

    for &x in observations {
        if !x.is_finite() {
            return Err(Error::invalid("All observations must be finite."));
        }
        if let Some((lo_b, hi_b)) = clip_bounds
            && (x < lo_b || x > hi_b)
        {
            return Err(Error::invalid(
                "Every bounded observation must lie inside [lower_bound, upper_bound].",
            ));
        }
    }

    let neg_2_ln_alpha = if alpha > 0.5 {
        -2.0 * (alpha - 1.0).ln_1p()
    } else {
        -2.0 * alpha.ln()
    };

    let mut steps = Vec::new();
    steps
        .try_reserve_exact(observations.len())
        .map_err(|_| Error::work_limit("Confidence sequence buffer allocation exceeded memory."))?;

    let mut sum_acc = ExactSum::new();
    let (mut run_lo, mut run_hi) = clip_bounds.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    let mut final_mean = 0.0_f64;

    let log_sigma2 = 2.0 * sub_gaussian_scale.ln();
    let log_rho = rho.ln();

    for (idx, &x) in observations.iter().enumerate() {
        let n = idx + 1;
        let n_f = n as f64;
        sum_acc.add(x);
        let mean = sum_acc.div_by(n_f, "Confidence sequence prefix mean overflowed binary64.")?;
        final_mean = mean;

        // V_n = sigma^2 * n; q = V_n / rho computed safely in log-space.
        let log_v = log_sigma2 + n_f.ln();
        let v_n = if log_v > 709.0 {
            return Err(Error::out_of_range(
                "Cumulative intrinsic variance time V_n overflowed binary64.",
            ));
        } else {
            let v = (sub_gaussian_scale * sub_gaussian_scale) * n_f;
            if !v.is_finite() {
                return Err(Error::out_of_range(
                    "Cumulative intrinsic variance time V_n overflowed binary64.",
                ));
            }
            v
        };
        let log_q = log_v - log_rho;
        let (log1p_q, one_plus_inv_q) = if log_q > 700.0 {
            (log_q, 1.0)
        } else if log_q < -700.0 {
            return Err(Error::out_of_range(
                "Ratio V_n / rho is too small for binary64.",
            ));
        } else {
            let q = log_q.exp();
            (q.ln_1p(), 1.0 + 1.0 / q)
        };

        // half_width = (sigma / sqrt(n)) * sqrt(1 + 1/q) * sqrt(ln(1 + q) - 2 ln(alpha)).
        let hw = (sub_gaussian_scale / n_f.sqrt())
            * one_plus_inv_q.sqrt()
            * (log1p_q + neg_2_ln_alpha).sqrt();
        if !hw.is_finite() {
            return Err(Error::out_of_range(
                "Confidence sequence half-width overflowed binary64.",
            ));
        }

        let mut step_lo = mean - hw;
        let mut step_hi = mean + hw;
        if let Some((lo_b, hi_b)) = clip_bounds {
            step_lo = step_lo.max(lo_b);
            step_hi = step_hi.min(hi_b);
        }
        if !step_lo.is_finite() || !step_hi.is_finite() {
            return Err(Error::out_of_range(
                "Confidence sequence bounds overflowed binary64.",
            ));
        }
        if step_lo > run_lo {
            run_lo = step_lo;
        }
        if step_hi < run_hi {
            run_hi = step_hi;
        }

        steps.push(ConfidenceSequenceStep {
            n,
            sample_mean: normalize_zero(mean),
            variance_time: normalize_zero(v_n),
            half_width: normalize_zero(hw),
            ci_lower: normalize_zero(run_lo),
            ci_upper: normalize_zero(run_hi),
        });
    }

    Ok(ConfidenceSequenceResult {
        final_mean: normalize_zero(final_mean),
        final_ci_lower: normalize_zero(run_lo),
        final_ci_upper: normalize_zero(run_hi),
        steps,
    })
}

/// Named inputs for [`normal_mixture_confidence_sequence`].
///
/// Naming `sub_gaussian_scale`, `rho`, and `alpha` guards against swapping three positive `f64`
/// scalars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalMixtureCsInput<'a> {
    /// Ordered stream of scalar observations `X_1, ..., X_T`.
    pub observations: &'a [f64],
    /// Sub-Gaussian scale parameter `sigma > 0` (observation units, not variance `sigma^2`).
    pub sub_gaussian_scale: f64,
    /// Variance-time tuning parameter `rho > 0` (squared observation units; see [`optimal_normal_mixture_rho`]).
    pub rho: f64,
    /// Time-uniform two-sided miscoverage level `alpha` as a fraction strictly inside `(0, 1)` (for example `0.05`).
    pub alpha: f64,
}

/// Computes a time-uniform two-sided conjugate-mixture normal confidence sequence for a stream
/// of `sub_gaussian_scale`-sub-Gaussian observations (Howard et al. 2021, Sec. 3.2 eq. 14 &
/// Sec. A.3 Prop. 5 eq. 51):
///
/// `u(V_t) = sqrt((V_t + rho) * ln((V_t + rho) / (alpha^2 * rho)))`, `V_t = sigma^2 * t`.
///
/// Intersects successive intervals over `t = 1..=T` while preserving uniform `(1 - alpha)`
/// coverage across all stopping times simultaneously.
///
/// See [Rows that belong together](crate#rows-that-belong-together).
///
/// # Units
///
/// - `observations` and `sub_gaussian_scale`: observation units (`sigma > 0`).
/// - `rho`: squared observation units (variance-time scale; see [`optimal_normal_mixture_rho`]).
/// - `alpha`: dimensionless time-uniform miscoverage level in `(0, 1)`.
/// - Returned means, half-widths, and confidence bounds: observation units; `variance_time`:
///   squared observation units.
///
/// # Limits
///
/// At most [`MAX_SEQUENTIAL_STEPS`] (`1,000,000`) observations.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `observations`,
///   non-finite inputs, `sub_gaussian_scale <= 0`, `rho <= 0`, or `alpha` outside `(0, 1)`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `observations.len() > MAX_SEQUENTIAL_STEPS`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intrinsic variance time or
///   confidence bounds overflow `binary64`, or the ratio of the variance time to the mixture
///   parameter is below about `1e-304`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{
///     NormalMixtureCsInput, OptimalRhoInput, normal_mixture_confidence_sequence,
///     optimal_normal_mixture_rho,
/// };
///
/// let rho = optimal_normal_mixture_rho(&OptimalRhoInput {
///     target_variance_time: 100.0,
///     alpha: 0.05,
/// })?;
/// let cs = normal_mixture_confidence_sequence(&NormalMixtureCsInput {
///     observations: &[0.5, 1.2, 0.8, 1.1, 0.9, 1.4],
///     sub_gaussian_scale: 1.0,
///     rho,
///     alpha: 0.05,
/// })?;
/// assert!(cs.final_ci_lower < cs.final_mean && cs.final_mean < cs.final_ci_upper);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional `f64` arguments (which would allow swapping `sub_gaussian_scale`, `rho`, and `alpha`)
/// are rejected at compile time:
///
/// ```compile_fail
/// use marketing::experiment::normal_mixture_confidence_sequence;
///
/// let _ = normal_mixture_confidence_sequence(&[0.5, 1.2, 0.8], 1.0, 0.05, 12.0);
/// ```
pub fn normal_mixture_confidence_sequence(
    input: &NormalMixtureCsInput<'_>,
) -> Result<ConfidenceSequenceResult, Error> {
    let NormalMixtureCsInput {
        observations,
        sub_gaussian_scale,
        rho,
        alpha,
    } = *input;
    confidence_sequence_core(observations, sub_gaussian_scale, rho, alpha, None)
}

/// Named inputs for [`bounded_confidence_sequence`].
///
/// Naming `lower_bound`, `upper_bound`, `rho`, and `alpha` guards against swapping four `f64`
/// scalars.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundedCsInput<'a> {
    /// Ordered stream of scalar observations lying inside `[lower_bound, upper_bound]`.
    pub observations: &'a [f64],
    /// Finite lower support bound `a` (`< upper_bound`).
    pub lower_bound: f64,
    /// Finite upper support bound `b` (`> lower_bound`).
    pub upper_bound: f64,
    /// Variance-time tuning parameter `rho > 0` (squared observation units; see [`optimal_normal_mixture_rho`]).
    pub rho: f64,
    /// Time-uniform two-sided miscoverage level `alpha` as a fraction strictly inside `(0, 1)` (for example `0.05`).
    pub alpha: f64,
}

/// Computes a nonasymptotic, finite-sample, time-uniform confidence sequence for observations
/// bounded in `[lower_bound, upper_bound]` (e.g., `[0.0, 1.0]` Bernoulli conversions) using
/// Hoeffding sub-Gaussianity `sigma = (upper_bound - lower_bound) / 2` and the two-sided
/// conjugate-mixture normal boundary (Howard et al. 2021, Sec. 3.2 eq. 14 & Sec. 5 item 1, p. 18).
///
/// Every observation must lie inside `[lower_bound, upper_bound]`, and each
/// running confidence interval is intersected with `[lower_bound, upper_bound]`.
///
/// An observation is [compared as stored](crate#numbers-as-stored) with the bounds.
///
/// See [Rows that belong together](crate#rows-that-belong-together).
///
/// # Units
///
/// - `observations`, `lower_bound`, and `upper_bound`: observation units (e.g., `[0.0, 1.0]`
///   for Bernoulli indicators).
/// - `rho`: squared observation units (variance-time scale; see [`optimal_normal_mixture_rho`]).
/// - `alpha`: dimensionless time-uniform miscoverage level in `(0, 1)`.
/// - Returned means, half-widths, and confidence bounds: observation units; `variance_time`:
///   squared observation units.
///
/// # Limits
///
/// At most [`MAX_SEQUENTIAL_STEPS`] (`1,000,000`) observations.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `observations`,
///   non-finite inputs, `lower_bound >= upper_bound`, any observation outside
///   `[lower_bound, upper_bound]`, `rho <= 0`, or `alpha` outside `(0, 1)`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `observations.len() > MAX_SEQUENTIAL_STEPS`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): variance time or half-width
///   overflows `binary64`, or half the range rounds to zero.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{BoundedCsInput, bounded_confidence_sequence};
///
/// let convs = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0];
/// let cs = bounded_confidence_sequence(&BoundedCsInput {
///     observations: &convs,
///     lower_bound: 0.0,
///     upper_bound: 1.0,
///     rho: 2.0,
///     alpha: 0.05,
/// })?;
/// assert!(cs.final_ci_lower >= 0.0 && cs.final_ci_upper <= 1.0);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional `f64` arguments (which would allow swapping `lower_bound`, `upper_bound`, `rho`, and
/// `alpha`) are rejected at compile time:
///
/// ```compile_fail
/// use marketing::experiment::bounded_confidence_sequence;
///
/// let convs = [1.0, 0.0, 1.0, 1.0];
/// let _ = bounded_confidence_sequence(&convs, 1.0, 0.0, 2.0, 0.05);
/// ```
pub fn bounded_confidence_sequence(
    input: &BoundedCsInput<'_>,
) -> Result<ConfidenceSequenceResult, Error> {
    let BoundedCsInput {
        observations,
        lower_bound,
        upper_bound,
        rho,
        alpha,
    } = *input;
    if !lower_bound.is_finite() || !upper_bound.is_finite() || lower_bound >= upper_bound {
        return Err(Error::invalid(
            "Bounded confidence sequence requires finite lower_bound < upper_bound (check that lower_bound and upper_bound were not swapped).",
        ));
    }
    let half_range = 0.5 * upper_bound - 0.5 * lower_bound;
    if !half_range.is_finite() || half_range <= 0.0 {
        return Err(Error::out_of_range(
            "Bounded range half-width (upper_bound - lower_bound) / 2 overflowed or rounded to zero.",
        ));
    }
    confidence_sequence_core(
        observations,
        half_range,
        rho,
        alpha,
        Some((lower_bound, upper_bound)),
    )
}
