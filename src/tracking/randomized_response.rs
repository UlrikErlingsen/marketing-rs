// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Randomized response prevalence estimation, Fisher information, and power analysis across
//! the four standard randomized-response survey designs.
//!
//! # Source
//!
//! - G. Blair, K. Imai, and Y.-Y. Zhou (2015), "Design and Analysis of the Randomized
//!   Response Technique", *Journal of the American Statistical Association* 110(511),
//!   1304–1319, <https://doi.org/10.1080/01621459.2015.1050028>
//!   (`https://imai.fas.harvard.edu/research/files/randresp.pdf`, Sec. 2.1–2.4 eqs. 1–5
//!   and Table 1 pp. 1305–1308, Sec. 3.1 eq. 7 p. 1308, Sec. 4 eqs. 13–15 p. 1311).

use crate::Error;
use crate::experiment::{erfc_nonnegative, normal_central_quantile, normal_upper_quantile};
use std::f64::consts::FRAC_1_SQRT_2;

/// Standard randomized response survey design parameterized by known randomization
/// probabilities (Blair, Imai & Zhou 2015, Sec. 2.1–2.4 & Table 1, pp. 1305–1308).
///
/// Every design maps latent sensitive-trait prevalence `f = Pr(Z = 1)` to observed affirmative
/// probability `Pr(Y = 1) = c * f + d`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RandomizedResponseDesign {
    /// Mirrored question design (Sec. 2.1 eqs. 1–2): respondent answers the sensitive item
    /// with probability `p` and its inverse with probability `1 - p` (`p in [0, 1], p != 0.5`).
    /// Gives `c = 2p - 1`, `d = 1 - p`.
    Mirrored {
        /// Probability of receiving the direct sensitive statement rather than its inverse.
        p: f64,
    },
    /// Forced response design (Sec. 2.2 eqs. 3–4): respondent is forced to answer "yes" with
    /// probability `p_forced_yes`, forced to answer "no" with probability `p_forced_no`, and
    /// answers truthfully with probability `1 - p_forced_yes - p_forced_no > 0`.
    /// Gives `c = 1 - p_forced_yes - p_forced_no`, `d = p_forced_yes`.
    Forced {
        /// Probability of a forced affirmative response (`p_1`).
        p_forced_yes: f64,
        /// Probability of a forced negative response (`p_0`).
        p_forced_no: f64,
    },
    /// Disguised response design (Sec. 2.3): respondent selects from the "yes" or "no" card
    /// stack with known matching probability `p in [0, 1], p != 0.5`.
    /// Shares `c = 2p - 1`, `d = 1 - p` with [`Self::Mirrored`].
    Disguised {
        /// Known probability of selecting a matching card from the corresponding stack.
        p: f64,
    },
    /// Unrelated question design with known unrelated affirmative rate `p_unrelated_yes = q`
    /// (Sec. 2.4 eq. 5): respondent answers the sensitive question with probability
    /// `p_sensitive in (0, 1]` and an independent unrelated question with probability
    /// `1 - p_sensitive`. Gives `c = p_sensitive`, `d = (1 - p_sensitive) * p_unrelated_yes`.
    UnrelatedQuestion {
        /// Probability of receiving the sensitive question (`p in (0, 1]`).
        p_sensitive: f64,
        /// Known probability of an affirmative answer to the unrelated question (`q in [0, 1]`).
        p_unrelated_yes: f64,
    },
}

/// Estimated sensitive-trait prevalence and uncertainty under a randomized response design
/// (Blair, Imai & Zhou 2015, Table 1 & Sec. 4 eqs. 13–14).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RandomizedResponseResult {
    /// Observed proportion of affirmative responses `yes_count / total_count`.
    pub observed_yes_rate: f64,
    /// Linear slope parameter `c` in `Pr(Y = 1) = c * f + d` (Table 1).
    pub design_c: f64,
    /// Linear intercept parameter `d` in `Pr(Y = 1) = c * f + d` (Table 1).
    pub design_d: f64,
    /// Unconstrained method-of-moments prevalence `(observed_yes_rate - d) / c`.
    /// The calculation sets it to `0` or `1` when the observed rate matches
    /// the corresponding endpoint of the design within the rounding allowance.
    /// Unbiased but for that rounding when respondents follow the design. May fall outside `[0, 1]` under finite-sample sampling
    /// noise or design violation.
    pub prevalence_unconstrained: f64,
    /// The same estimate clamped to `[0, 1]`: the constrained binomial maximum likelihood estimate
    /// (Sec. 3.1 eq. 7), up to rounding.
    pub prevalence_mle: f64,
    /// Whether `prevalence_unconstrained` lies inside `[0, 1]`.
    pub in_bounds: bool,
    /// Plug-in standard error `sqrt(p_obs * (1 - p_obs) / n) / |c|` (Sec. 4 eq. 14). It is 0 when everybody
    /// gives the same answer, which shows nothing about the error. The Wilson interval below does not use it.
    pub standard_error: f64,
    /// Per-observation Fisher information `I(c, d, f_mle) = c^2 / (p_mle * (1 - p_mle))`
    /// (Sec. 4 eq. 13), or `None` when the implied observed probability `c * f_mle + d` is
    /// `0.0` or `1.0`.
    pub fisher_information_per_obs: Option<f64>,
    /// Nominal two-sided confidence level `1 - alpha` in `(0, 1)`.
    pub confidence_level: f64,
    /// Lower endpoint of the Wilson score interval linearly mapped through `(p_Y - d) / c`,
    /// without clamping to `[0, 1]`. Always finite and paired with `unconstrained_ci_upper`.
    pub unconstrained_ci_lower: f64,
    /// Upper endpoint of the Wilson score interval linearly mapped through `(p_Y - d) / c`,
    /// without clamping to `[0, 1]`.
    pub unconstrained_ci_upper: f64,
    /// Lower endpoint of the `[0, 1]`-constrained Wilson-mapped confidence interval
    /// (`[unconstrained_ci_lower, unconstrained_ci_upper] ∩ [0, 1]`), or `None` when the
    /// mapped interval lies entirely outside `(0, 1)` (an end that only touches 0 or 1 gives no
    /// zero-width `[0, 0]` or `[1, 1]` interval).
    pub ci_lower: Option<f64>,
    /// Upper endpoint of the `[0, 1]`-constrained Wilson-mapped confidence interval, or `None`
    /// when the mapped interval lies entirely outside `(0, 1)`.
    pub ci_upper: Option<f64>,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// More than rounding can add to the difference between an observed yes rate and the rate a design gives at a
/// prevalence of 0 or 1. Rates that differ on paper are much further apart, as counts and design probabilities are.
const RATE_ROUNDING: f64 = 4.0 * f64::EPSILON;

fn design_cd(design: RandomizedResponseDesign) -> Result<(f64, f64), Error> {
    match design {
        RandomizedResponseDesign::Mirrored { p } | RandomizedResponseDesign::Disguised { p } => {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(Error::invalid(
                    "Randomization probability p must be a fraction in [0, 1] (for example 0.75, not 75.0).",
                ));
            }
            let c = 2.0 * p - 1.0;
            if c.abs() <= 1e-12 {
                return Err(Error::not_identified(
                    "Mirrored/disguised design is not identified with p at 0.5, or so close that |2p - 1| is at most 1e-12.",
                ));
            }
            Ok((c, 1.0 - p))
        }
        RandomizedResponseDesign::Forced {
            p_forced_yes,
            p_forced_no,
        } => {
            if !p_forced_yes.is_finite()
                || !p_forced_no.is_finite()
                || p_forced_yes < 0.0
                || p_forced_no < 0.0
                || p_forced_yes > 1.0
                || p_forced_no > 1.0
            {
                return Err(Error::invalid(
                    "Forced response probabilities must be fractions in [0, 1] (for example 0.25, not 25.0).",
                ));
            }
            let sum = p_forced_yes + p_forced_no;
            if sum > 1.0 {
                return Err(Error::invalid(
                    "p_forced_yes + p_forced_no must not exceed 1.0.",
                ));
            }
            let c = 1.0 - sum;
            if c <= 1e-12 {
                return Err(Error::not_identified(
                    "Forced response design is not identified with p_forced_yes + p_forced_no at 1, or within 1e-12 of it.",
                ));
            }
            Ok((c, p_forced_yes))
        }
        RandomizedResponseDesign::UnrelatedQuestion {
            p_sensitive,
            p_unrelated_yes,
        } => {
            if !p_sensitive.is_finite()
                || !(0.0..=1.0).contains(&p_sensitive)
                || !p_unrelated_yes.is_finite()
                || !(0.0..=1.0).contains(&p_unrelated_yes)
            {
                return Err(Error::invalid(
                    "Unrelated question probabilities must be fractions in [0, 1] (for example 0.75, not 75.0).",
                ));
            }
            if p_sensitive <= 1e-12 {
                return Err(Error::not_identified(
                    "Unrelated question design is not identified with p_sensitive at 0, or at most 1e-12.",
                ));
            }
            Ok((p_sensitive, (1.0 - p_sensitive) * p_unrelated_yes))
        }
    }
}

fn exact_normal_cdf(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 - 0.5 * erfc_nonnegative(x * FRAC_1_SQRT_2)
    } else {
        0.5 * erfc_nonnegative((-x) * FRAC_1_SQRT_2)
    }
}

fn exact_normal_sf(x: f64) -> f64 {
    if x >= 0.0 {
        0.5 * erfc_nonnegative(x * FRAC_1_SQRT_2)
    } else {
        1.0 - 0.5 * erfc_nonnegative((-x) * FRAC_1_SQRT_2)
    }
}

/// Named inputs for [`randomized_response_prevalence`].
///
/// Naming `yes_count` and `total_count` guards against swapping the affirmative count with
/// the sample size (two `usize` values).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RandomizedResponseInput {
    /// Observed count of affirmative ("yes") responses (`<= total_count`).
    pub yes_count: usize,
    /// Total number of surveyed respondents (`>= 1`).
    pub total_count: usize,
    /// Known randomized response survey design and randomization probabilities.
    pub design: RandomizedResponseDesign,
    /// Two-sided Wilson confidence level `1 - alpha` as a fraction strictly inside `(0, 1)`
    /// (for example `0.95`, not `95.0`).
    pub confidence_level: f64,
}

/// Estimates sensitive-trait prevalence from randomized response counts under any of the four
/// standard designs (Blair, Imai & Zhou 2015, Sec. 2.1–2.4, Table 1, Sec. 3.1 eq. 7, and
/// Sec. 4 eqs. 13–14).
///
/// Reports both the unconstrained method-of-moments estimate `prevalence_unconstrained` and the
/// `[0, 1]`-constrained binomial MLE `prevalence_mle`, alongside an `in_bounds` indicator,
/// plug-in standard error (eq. 14), per-observation Fisher information (eq. 13), the unconstrained
/// linearly mapped Wilson score interval (`unconstrained_ci_lower`, `unconstrained_ci_upper`),
/// and its intersection with `[0, 1]` (`ci_lower`, `ci_upper`, returning `None` rather than a
/// zero-width `[0, 0]` or `[1, 1]` interval when the mapped interval lies entirely outside `(0, 1)`).
///
/// Counts are whole numbers, so a 95% interval can miss the true share a little more or less often than 5%: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample).
///
/// # Units
///
/// - `yes_count` and `total_count`: integer respondent counts.
/// - `design` probabilities and `confidence_level`: dimensionless probabilities in `(0, 1)` or
///   `[0, 1]`.
/// - Returned `observed_yes_rate`, `prevalence_unconstrained`, `prevalence_mle`, `standard_error`,
///   `unconstrained_ci_lower`, `unconstrained_ci_upper`, `ci_lower`, and `ci_upper`: dimensionless
///   prevalence / probability scale; `fisher_information_per_obs`: dimensionless inverse-variance
///   per respondent.
///
/// # Limits
///
/// `O(1)` scalar operation with no heap allocation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `total_count == 0`,
///   `yes_count > total_count`, `confidence_level` outside `(0, 1)`, or invalid design
///   probabilities.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): non-identified design
///   (`|c| <= 1e-12`, e.g., `p = 0.5` in a mirrored design).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): the Fisher information
///   overflows `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::tracking::{
///     RandomizedResponseDesign, RandomizedResponseInput, randomized_response_prevalence,
/// };
///
/// let res = randomized_response_prevalence(&RandomizedResponseInput {
///     yes_count: 380,
///     total_count: 1000,
///     design: RandomizedResponseDesign::Mirrored { p: 0.75 },
///     confidence_level: 0.95,
/// })?;
/// assert!((res.prevalence_mle - 0.26).abs() < 1e-12);
/// assert!(res.in_bounds);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional `usize` arguments (which would allow swapping `yes_count` and `total_count`) are
/// rejected at compile time:
///
/// ```compile_fail
/// use marketing::tracking::{RandomizedResponseDesign, randomized_response_prevalence};
///
/// let _ = randomized_response_prevalence(
///     1000,
///     380,
///     RandomizedResponseDesign::Mirrored { p: 0.75 },
///     0.95,
/// );
/// ```
pub fn randomized_response_prevalence(
    input: &RandomizedResponseInput,
) -> Result<RandomizedResponseResult, Error> {
    let RandomizedResponseInput {
        yes_count,
        total_count,
        design,
        confidence_level,
    } = *input;
    if total_count == 0 {
        return Err(Error::invalid(
            "Randomized response estimation requires total_count >= 1.",
        ));
    }
    if yes_count > total_count {
        return Err(Error::invalid(
            "yes_count cannot exceed total_count (check that yes_count and total_count were not swapped).",
        ));
    }
    if !confidence_level.is_finite() || confidence_level <= 0.0 || confidence_level >= 1.0 {
        return Err(Error::invalid(
            "confidence_level must be a fraction strictly inside (0, 1) (for example 0.95, not 95.0).",
        ));
    }

    let (c, d) = design_cd(design)?;
    let n_f = total_count as f64;
    let p_obs = (yes_count as f64) / n_f;
    let q_obs = ((total_count - yes_count) as f64) / n_f;

    // The yes rate of the design is `d` at a prevalence of 0 and `d + c` at 1. An observed rate equal to one of them
    // must not end up outside `[0, 1]` by a last digit.
    let above_none = p_obs - d;
    let prevalence_unconstrained = if above_none.abs() <= RATE_ROUNDING {
        0.0
    } else if (above_none - c).abs() <= RATE_ROUNDING {
        1.0
    } else {
        above_none / c
    };
    let in_bounds = (0.0..=1.0).contains(&prevalence_unconstrained);
    let prevalence_mle = prevalence_unconstrained.clamp(0.0, 1.0);
    let std_error = (p_obs * q_obs / n_f).sqrt() / c.abs();

    let p_mle_obs = (c * prevalence_mle + d).clamp(0.0, 1.0);
    let fisher_information_per_obs = if p_mle_obs > 0.0 && p_mle_obs < 1.0 {
        let info = (c * c) / (p_mle_obs * (1.0 - p_mle_obs));
        if !info.is_finite() {
            return Err(Error::out_of_range(
                "Randomized response Fisher information overflowed binary64.",
            ));
        }
        Some(normalize_zero(info))
    } else {
        None
    };

    // Wilson (1927) score interval for p_obs mapped linearly through (p_Y - d) / c.
    let z = normal_central_quantile(confidence_level)?;
    let z2 = z * z;
    let denom = 1.0 + z2 / n_f;
    let center = (p_obs + 0.5 * z2 / n_f) / denom;
    let margin = (z * (p_obs * q_obs / n_f + 0.25 * z2 / (n_f * n_f)).sqrt()) / denom;
    // The interval ends at 0 when nobody says yes and at 1 when everybody does, without rounding.
    let w_lo = if yes_count == 0 {
        0.0
    } else {
        (center - margin).clamp(0.0, 1.0)
    };
    let w_hi = if yes_count == total_count {
        1.0
    } else {
        (center + margin).clamp(0.0, 1.0)
    };

    let m1 = (w_lo - d) / c;
    let m2 = (w_hi - d) / c;
    if !m1.is_finite() || !m2.is_finite() {
        return Err(Error::out_of_range(
            "Randomized response confidence interval overflowed binary64.",
        ));
    }
    // The estimate lies inside the interval, also when an end is only a last digit away from it.
    let unconstrained_ci_lower = normalize_zero(m1.min(m2).min(prevalence_unconstrained));
    let unconstrained_ci_upper = normalize_zero(m1.max(m2).max(prevalence_unconstrained));
    // Intersect the mapped Wilson score interval with the feasible domain [0, 1].
    // When the entire mapped interval lies outside (0, 1), return (None, None) rather than
    // a spurious zero-width [0, 0] or [1, 1] interval.
    let (ci_lower, ci_upper) = if unconstrained_ci_upper <= 0.0 || unconstrained_ci_lower >= 1.0 {
        (None, None)
    } else {
        (
            Some(normalize_zero(unconstrained_ci_lower.max(0.0))),
            Some(normalize_zero(unconstrained_ci_upper.min(1.0))),
        )
    };

    Ok(RandomizedResponseResult {
        observed_yes_rate: normalize_zero(p_obs),
        design_c: normalize_zero(c),
        design_d: normalize_zero(d),
        prevalence_unconstrained: normalize_zero(prevalence_unconstrained),
        prevalence_mle: normalize_zero(prevalence_mle),
        in_bounds,
        standard_error: normalize_zero(std_error),
        fisher_information_per_obs,
        confidence_level,
        unconstrained_ci_lower,
        unconstrained_ci_upper,
        ci_lower,
        ci_upper,
    })
}

/// Named inputs for [`randomized_response_power`].
///
/// Naming `null_prevalence`, `alt_prevalence`, and `alpha` guards against swapping three `f64`
/// probabilities in `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RandomizedResponsePowerInput {
    /// Known randomized response survey design and randomization probabilities.
    pub design: RandomizedResponseDesign,
    /// Planned respondent sample size `n >= 1`.
    pub sample_size: usize,
    /// Hypothesized null prevalence `f_0 in [0, 1]` (fraction, not percentage).
    pub null_prevalence: f64,
    /// Alternative prevalence `f* in [0, 1]` (`!= null_prevalence`, fraction, not percentage).
    pub alt_prevalence: f64,
    /// One-sided significance level `alpha` as a fraction strictly inside `(0, 1)` (for example `0.05`).
    pub alpha: f64,
}

/// Computes the approximate one-sided statistical power `psi(c, d, n, f_0, f*, alpha)` for
/// testing `H_0: f = null_prevalence` against `H_1: f > null_prevalence` (or `f < null_prevalence`
/// when `alt_prevalence < null_prevalence`) under a randomized response design
/// (Blair, Imai & Zhou 2015, Sec. 4 eqs. 14–15, p. 1311).
///
/// # Units
///
/// - `sample_size`: integer sample size (`>= 1`).
/// - `null_prevalence`, `alt_prevalence`, `alpha`, and return value: dimensionless probabilities
///   in `[0, 1]` (`alpha` strictly in `(0, 1)`).
///
/// # Limits
///
/// `O(1)` scalar operation with no heap allocation.
///
/// The power is that of the normal distribution. To tell 25% from 5% with a mirrored design at 0.75, it
/// says 19% for 10 people, 35% for 30 and 71% for 100. The power of an exact test at a level of 5% or less is 13%,
/// 31% and 66%.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `sample_size == 0`, prevalences
///   outside `[0, 1]`, `null_prevalence == alt_prevalence`, `alpha` outside `(0, 1)`, or invalid
///   design.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): non-identified design or
///   zero variance at `alt_prevalence` (`c * alt_prevalence + d` equals `0.0` or `1.0`).
///
/// # Examples
///
/// ```
/// use marketing::tracking::{
///     RandomizedResponseDesign, RandomizedResponsePowerInput, randomized_response_power,
/// };
///
/// // Detect an increase from zero prevalence with a mirrored question.
/// let pwr = randomized_response_power(&RandomizedResponsePowerInput {
///     design: RandomizedResponseDesign::Mirrored { p: 0.817 },
///     sample_size: 683,
///     null_prevalence: 0.0,
///     alt_prevalence: 0.067,
///     alpha: 0.043,
/// })?;
/// assert!((pwr - 0.857_215_681_330_038).abs() < 1e-11);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional probability arguments (which would allow swapping `null_prevalence`, `alt_prevalence`,
/// and `alpha`) are rejected at compile time:
///
/// ```compile_fail
/// use marketing::tracking::{RandomizedResponseDesign, randomized_response_power};
///
/// let _ = randomized_response_power(
///     RandomizedResponseDesign::Mirrored { p: 0.817 },
///     683,
///     0.067,
///     0.0,
///     0.043,
/// );
/// ```
pub fn randomized_response_power(input: &RandomizedResponsePowerInput) -> Result<f64, Error> {
    let RandomizedResponsePowerInput {
        design,
        sample_size: n,
        null_prevalence,
        alt_prevalence,
        alpha,
    } = *input;
    if n == 0 {
        return Err(Error::invalid("sample_size must be at least 1."));
    }
    if !null_prevalence.is_finite()
        || !(0.0..=1.0).contains(&null_prevalence)
        || !alt_prevalence.is_finite()
        || !(0.0..=1.0).contains(&alt_prevalence)
    {
        return Err(Error::invalid(
            "null_prevalence and alt_prevalence must be fractions in [0, 1] (for example 0.10, not 10.0).",
        ));
    }
    if null_prevalence == alt_prevalence {
        return Err(Error::invalid(
            "alt_prevalence must differ from null_prevalence for power analysis.",
        ));
    }
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(Error::invalid(
            "Significance level alpha must be a fraction strictly inside (0, 1) (for example 0.05, not 5.0).",
        ));
    }

    let (c, d) = design_cd(design)?;
    let n_f = n as f64;
    let p0 = (c * null_prevalence + d).clamp(0.0, 1.0);
    let p1 = (c * alt_prevalence + d).clamp(0.0, 1.0);
    let s0 = (p0 * (1.0 - p0) / n_f).sqrt() / c.abs();
    let s1 = (p1 * (1.0 - p1) / n_f).sqrt() / c.abs();
    if s1 <= 0.0 || !s1.is_finite() {
        return Err(Error::not_identified(
            "Standard error under alt_prevalence is zero; normal-approximation power is undefined.",
        ));
    }

    let z_crit = normal_upper_quantile(alpha)?;
    let power = if alt_prevalence > null_prevalence {
        let arg = (null_prevalence - alt_prevalence + z_crit * s0) / s1;
        exact_normal_sf(arg)
    } else {
        let arg = (null_prevalence - alt_prevalence - z_crit * s0) / s1;
        exact_normal_cdf(arg)
    };
    Ok(normalize_zero(power.clamp(0.0, 1.0)))
}
