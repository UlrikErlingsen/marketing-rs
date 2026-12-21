//! Multi-step conversion funnels, Kaplan-Meier right-censored survival analysis, and the
//! two-sample Mantel-Haenszel log-rank test.
//!
//! This module implements three nonparametric cohort and time-to-event analysis kernels:
//!
//! - [`conversion_funnel`] (and [`wilson_interval`]): Multi-step conversion funnel metrics from
//!   monotonically non-increasing stage counts, returning overall conversion rate, per-step
//!   conversion, drop-off, and cumulative conversion rates, and Wilson (1927) score confidence
//!   intervals.
//! - [`kaplan_meier`]: Right-censored product-limit survival curve estimator (Kaplan and Meier,
//!   1958) with Greenwood (1926, not opened) variance and standard errors, log-log transformed confidence
//!   intervals in `[0, 1]` (this crate's formula, which matches R
//!   `survfit(..., conf.type = "log-log")`; background reference: Kalbfleisch and Prentice, 1980, not
//!   opened), Nelson-Aalen cumulative hazard (Nelson, 1972, not opened; Aalen, 1978, not opened),
//!   exact median survival time `inf { t : S(t) <= 0.5 }`, and restricted mean survival time
//!   (RMST) up to an arbitrary horizon `tau`.
//! - [`log_rank_test`]: Two-sample Mantel-Haenszel (1966, not opened) log-rank test comparing two
//!   right-censored survival groups across pooled distinct event times with hypergeometric
//!   expectations and variances (pooling tied event times) and an upper-tail `chi^2(1)`
//!   p-value.
//!
//! All time inputs are nonnegative dimensionless scalars (such as days, hours, or sessions).
//! Filtering, consent gating, and business segmentation belong in callers outside this crate.
//!
//! # Sources and conventions
//!
//! - E. B. Wilson (1927), "Probable Inference, the Law of Succession, and Statistical Inference,"
//!   *Journal of the American Statistical Association* 22(158), 209-212,
//!   <https://doi.org/10.1080/01621459.1927.10502953>.
//! - M. Greenwood (1926, not opened), "The Natural Duration of Cancer," *Reports on Public Health and Medical
//!   Subjects*, No. 33, His Majesty's Stationery Office, London.
//! - E. L. Kaplan and P. Meier (1958), "Nonparametric Estimation from Incomplete Observations,"
//!   *Journal of the American Statistical Association* 53(282), 457-481,
//!   <https://doi.org/10.1080/01621459.1958.10501452>.
//! - N. Mantel (1966, not opened), "Evaluation of Survival Data and Two New Rank Order Statistics Arising in
//!   Its Consideration," *Cancer Chemotherapy Reports* 50(3), 163-170.
//! - W. Nelson (1972, not opened), "Theory and Applications of Hazard Plotting for Censored Failure Data,"
//!   *Technometrics* 14(4), 945-966, <https://doi.org/10.1080/00401706.1972.10488991>.
//! - O. O. Aalen (1978, not opened), "Nonparametric Inference for a Family of Counting Processes," *The Annals
//!   of Statistics* 6(4), 701-726, <https://doi.org/10.1214/aos/1176344247>.
//! - J. D. Kalbfleisch and R. L. Prentice (1980, not opened), *The Statistical Analysis of Failure Time Data*,
//!   John Wiley & Sons, New York.
//!
//! Conventions of this module:
//! - **Ties between events and right-censorings:** At any shared timestamp `t`, events are
//!   treated as occurring immediately before right-censorings at `t`. Subjects right-censored at
//!   `t` remain in the risk set `n(t)` at time `t` and exit immediately after `t`. This is the
//!   standard Kaplan-Meier and Mantel-Haenszel convention.
//! - **Zero-entry funnel steps:** When an earlier funnel stage reaches `0`, subsequent steps have
//!   `entered == 0`, `converted == 0`, `dropped == 0`, `cumulative_conversion_rate == 0.0`, and
//!   `None` for `step_conversion_rate`, `drop_off_rate`, and `step_ci`.
//! - **Zero-survival terminal KM step:** When all remaining at-risk subjects experience the event
//!   at the final event time (`d_j == n_j`), `survival`, `variance`, and `std_error` are exact
//!   `0.0` (the removable singularity `(n_j - d_j)` cancels in `S(t_j)^2 * G_j`) and `ci` is
//!   `None` because `ln(-ln(0))` is undefined (matching R `survfit(..., conf.type = "log-log")`).
//! - **Median survival time:** Defined as the exact first crossing `inf { t : S(t) <= 0.5 }`,
//!   returning `None` if `S(t)` remains strictly above `0.5`. Near `S(t) == 0.5`, exact integer
//!   product comparison prevents floating-point rounding from misclassifying an exact half.
//! - **Restricted mean survival time (RMST):** [`KaplanMeierResult::rmst`] integrates the
//!   right-continuous step function `S(t)` from `0` to `tau`, holding the final survival estimate
//!   constant after the last event time.
//!
//! # Numerical formulation
//!
//! - **Cancellation-free Wilson bounds:** For `k` successes in `n` trials with critical value
//!   `z = Phi^{-1}((1 + confidence) / 2)`, setting `A = k + z^2 / 2` and
//!   `B = z * sqrt(k * (n - k) / n + z^2 / 4)` yields the rationalized lower bound
//!   `(k * (k / n)) / (A + B)` and upper bound `(A + B) / (n + z^2)`. Every intermediate sum is
//!   nonnegative, avoiding subtraction cancellation for extreme proportions near `0` or `1`.
//! - **Log-space product-limit and compensated accumulation:** Log survival
//!   `ln S(t_j) = sum_{k <= j} ln(1 - d_k / n_k)` uses `ln_1p(-d_k / n_k)` when `2 * d_k <= n_k`
//!   and `ln((n_k - d_k) / n_k)` otherwise, accumulated with Neumaier compensated summation along
//!   with the Greenwood variance sum and Nelson-Aalen cumulative hazard. Log-log confidence
//!   intervals evaluate `exp(ln S * exp(+- z * sqrt(G_j) / (-ln S)))` directly from `ln S` and
//!   `G_j`.
//! - **Exact antisymmetric log-rank score:** At each pooled event time `t_j`, the group-A score
//!   contribution `d_{a,j} - n_{a,j} d_j / n_j` is formed from exact integer arithmetic
//!   `(d_{a,j} * n_{b,j} - d_{b,j} * n_{a,j}) / n_j`, and the hypergeometric variance is factored
//!   symmetrically in `(min(n_a, n_b), max(n_a, n_b))` so swapping groups preserves `statistic`,
//!   `variance`, and `p_value` bit for bit and negates `z_statistic`. A zero `z_statistic` is
//!   `+0.0` in both orders.
//! - **Pure-`std` normal quantile and `chi^2(1)` tail:** `erfc(x)` uses a positive-term series
//!   for `x <= 1.25` and Laplace's continued fraction with an exact high-low `x^2` split for
//!   `x > 1.25`. Two-sided normal quantiles refine Acklam's rational approximation with two Halley
//!   steps against `erf` (for `confidence <= 0.5`) or `erfc` (for `confidence > 0.5`).
//!
//! ```
//! use marketing::funnel::{
//!     SurvivalObs, conversion_funnel, kaplan_meier, log_rank_test,
//! };
//!
//! // Multi-step conversion funnel.
//! let funnel = conversion_funnel(&[1000, 420, 168, 84], 0.95)?;
//! assert!((funnel.overall_conversion_rate - 0.084).abs() < 1e-12);
//! assert_eq!(funnel.steps.len(), 3);
//! assert!((funnel.steps[1].step_conversion_rate.unwrap() - 0.4).abs() < 1e-12);
//!
//! // Right-censored Kaplan-Meier survival curve.
//! let obs = vec![
//!     SurvivalObs::new(2.0, true),
//!     SurvivalObs::new(3.0, false),
//!     SurvivalObs::new(4.0, true),
//!     SurvivalObs::new(6.0, true),
//!     SurvivalObs::new(8.0, false),
//! ];
//! let km = kaplan_meier(&obs, 0.95)?;
//! assert_eq!(km.steps.len(), 3);
//! assert_eq!(km.median_survival, Some(6.0));
//! assert!(km.rmst(8.0)? > 0.0);
//!
//! // Two-sample Mantel-Haenszel log-rank test.
//! let fast = vec![
//!     SurvivalObs::new(1.0, true),
//!     SurvivalObs::new(2.0, true),
//!     SurvivalObs::new(3.0, true),
//!     SurvivalObs::new(4.0, false),
//! ];
//! let slow = vec![
//!     SurvivalObs::new(5.0, true),
//!     SurvivalObs::new(6.0, true),
//!     SurvivalObs::new(7.0, false),
//!     SurvivalObs::new(8.0, true),
//! ];
//! let lr = log_rank_test(&fast, &slow)?;
//! assert!(lr.statistic > 0.0);
//! assert!(lr.p_value > 0.0 && lr.p_value < 0.05);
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

/// Largest admitted number of stages in [`conversion_funnel`].
pub const MAX_STAGES: usize = 10_000;

/// Largest admitted number of survival observations in [`kaplan_meier`] or pooled across both
/// groups in [`log_rank_test`].
pub const MAX_OBSERVATIONS: usize = 2_000_000;

/// A two-sided confidence interval `[lower, upper]` in `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConfidenceInterval {
    /// Lower confidence bound.
    pub lower: f64,
    /// Upper confidence bound.
    pub upper: f64,
}

/// Per-step conversion and drop-off metrics between stage `i` and stage `i + 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FunnelStep {
    /// Count of subjects entering this step (`counts[i]`).
    pub entered: u64,
    /// Count of subjects completing this step (`counts[i + 1]`).
    pub converted: u64,
    /// Count of subjects dropping off at this step (`entered - converted`).
    pub dropped: u64,
    /// Step conversion rate `converted / entered`, or `None` when `entered == 0`.
    pub step_conversion_rate: Option<f64>,
    /// Step drop-off rate `dropped / entered`, or `None` when `entered == 0`.
    pub drop_off_rate: Option<f64>,
    /// Cumulative conversion rate from the initial stage `converted / counts[0]`.
    pub cumulative_conversion_rate: f64,
    /// Wilson (1927) score confidence interval for `step_conversion_rate`, or `None` when
    /// `entered == 0`.
    pub step_ci: Option<ConfidenceInterval>,
}

/// Output of [`conversion_funnel`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FunnelResult {
    /// Initial cohort count (`counts[0]`).
    pub initial_count: u64,
    /// Final stage count (`counts[counts.len() - 1]`).
    pub final_count: u64,
    /// Overall conversion rate `final_count / initial_count`.
    pub overall_conversion_rate: f64,
    /// Wilson (1927) score confidence interval for `overall_conversion_rate`.
    pub overall_ci: ConfidenceInterval,
    /// Two-sided confidence level used for all Wilson score intervals, in `(0, 1)`.
    pub confidence: f64,
    /// Per-step metrics for each consecutive transition (`counts.len() - 1` entries).
    pub steps: Vec<FunnelStep>,
}

/// A right-censored time-to-event observation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SurvivalObs {
    /// Nonnegative, finite observed time to event or right-censoring.
    pub time: f64,
    /// `true` if the event occurred at `time`; `false` if right-censored at `time`.
    pub event: bool,
}

impl SurvivalObs {
    /// Creates a survival observation at `time` with event indicator `event`.
    pub const fn new(time: f64, event: bool) -> Self {
        Self { time, event }
    }
}

/// One event-time step in a Kaplan-Meier (1958) product-limit survival curve.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KaplanMeierStep {
    /// Distinct event time `t_j`.
    pub time: f64,
    /// Number of subjects at risk immediately before `t_j` (`n_j`).
    pub at_risk: u64,
    /// Number of events occurring at `t_j` (`d_j >= 1`).
    pub events: u64,
    /// Number of subjects right-censored at the exact timestamp `t_j` (`c_j`).
    ///
    /// Under the standard Kaplan-Meier tie convention, these subjects remain in `at_risk`
    /// at `t_j` and leave the risk set immediately after `t_j`.
    pub censored: u64,
    /// Product-limit survival probability `S(t_j) = prod_{k <= j} (1 - d_k / n_k)`.
    pub survival: f64,
    /// Greenwood (1926, not opened) variance estimate `Var(S(t_j))`.
    pub variance: f64,
    /// Greenwood (1926, not opened) standard error `sqrt(Var(S(t_j)))`.
    pub std_error: f64,
    /// Log-log transformed confidence interval `S(t_j)^{exp(+- z * SE_log_log)}`, matching R
    /// `survfit(..., conf.type = "log-log")`, or `None` when `survival == 0.0` at a terminal
    /// event (`d_j == n_j`).
    pub ci: Option<ConfidenceInterval>,
    /// Nelson-Aalen (1972, 1978, not opened) cumulative hazard `H(t_j) = sum_{k <= j} d_k / n_k`.
    pub cumulative_hazard: f64,
}

/// Output of [`kaplan_meier`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KaplanMeierResult {
    /// Total number of input observations.
    pub n_observations: u64,
    /// Total number of observed events across all timestamps.
    pub total_events: u64,
    /// Total number of right-censored observations across all timestamps.
    pub total_censored: u64,
    /// Largest observed time (event or censoring) in the input.
    pub max_time: f64,
    /// Two-sided confidence level used for log-log intervals, in `(0, 1)`.
    pub confidence: f64,
    /// Event-time steps sorted by strictly increasing `time`.
    pub steps: Vec<KaplanMeierStep>,
    /// Exact median survival time `inf { t : S(t) <= 0.5 }`, or `None` if `S(t)` never reaches
    /// `0.5`.
    pub median_survival: Option<f64>,
    /// Restricted mean survival time (RMST) integrated from `0` to `max_time`.
    pub rmst_at_max_time: f64,
}

impl KaplanMeierResult {
    /// Evaluates the right-continuous Kaplan-Meier survival step function `S(time)`.
    ///
    /// Returns `1.0` before the first event time, and the survival estimate at the largest event
    /// time `t_j <= time` otherwise.
    ///
    /// # Errors
    ///
    /// - [`crate::ErrorKind::InvalidInput`] if `time` is not finite or is negative, or if
    ///   `self.steps` violates KM step invariants (nonfinite or negative `time`, non-strictly-
    ///   increasing `time`, nonfinite or out-of-`[0, 1]` or increasing `survival`, or nonfinite
    ///   or negative `cumulative_hazard`).
    pub fn survival_at(&self, time: f64) -> Result<f64, Error> {
        validate_km_steps(&self.steps)?;
        let t =
            validate_nonnegative_time(time, "funnel: query time must be finite and nonnegative")?;
        let idx = self.steps.partition_point(|s| s.time <= t);
        if idx == 0 {
            Ok(1.0)
        } else {
            Ok(self.steps[idx - 1].survival)
        }
    }

    /// Evaluates the right-continuous Nelson-Aalen cumulative hazard step function `H(time)`.
    ///
    /// Returns `0.0` before the first event time, and the cumulative hazard at the largest event
    /// time `t_j <= time` otherwise.
    ///
    /// # Errors
    ///
    /// - [`crate::ErrorKind::InvalidInput`] if `time` is not finite or is negative, or if
    ///   `self.steps` violates KM step invariants (nonfinite or negative `time`, non-strictly-
    ///   increasing `time`, nonfinite or out-of-`[0, 1]` or increasing `survival`, or nonfinite
    ///   or negative `cumulative_hazard`).
    pub fn cumulative_hazard_at(&self, time: f64) -> Result<f64, Error> {
        validate_km_steps(&self.steps)?;
        let t =
            validate_nonnegative_time(time, "funnel: query time must be finite and nonnegative")?;
        let idx = self.steps.partition_point(|s| s.time <= t);
        if idx == 0 {
            Ok(0.0)
        } else {
            Ok(self.steps[idx - 1].cumulative_hazard)
        }
    }

    /// Computes the restricted mean survival time `RMST(tau) = integral_0^tau S(t) dt`.
    ///
    /// Integrates the right-continuous Kaplan-Meier step function from `0` to `tau`, holding the
    /// final survival estimate constant after the last event time (so for `tau > max_time` when
    /// the final observation is right-censored, the curve is extended flat at `S(max_time)`).
    ///
    /// # Errors
    ///
    /// - [`crate::ErrorKind::InvalidInput`] if `tau` is not finite or is negative, or if
    ///   `self.steps` violates KM step invariants (nonfinite or negative `time`, non-strictly-
    ///   increasing `time`, nonfinite or out-of-`[0, 1]` or increasing `survival`, or nonfinite
    ///   or negative `cumulative_hazard`).
    /// - [`crate::ErrorKind::OutOfRange`] if the computed integral overflows finite binary64.
    pub fn rmst(&self, tau: f64) -> Result<f64, Error> {
        validate_km_steps(&self.steps)?;
        let horizon = validate_nonnegative_time(
            tau,
            "funnel: RMST horizon tau must be finite and nonnegative",
        )?;
        rmst_from_steps(&self.steps, horizon)
    }
}

/// Output of [`log_rank_test`], the two-sample Mantel-Haenszel (1966, not opened) log-rank test.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LogRankResult {
    /// Mantel-Haenszel chi-square test statistic `(O_a - E_a)^2 / V` with 1 degree of freedom.
    pub statistic: f64,
    /// Signed asymptotic standard-normal z-statistic `(O_a - E_a) / sqrt(V)`.
    ///
    /// Positive values indicate more observed events in group A than expected under equal
    /// hazards.
    pub z_statistic: f64,
    /// Two-sided upper-tail `chi^2(1)` p-value `erfc(sqrt(statistic / 2))`.
    pub p_value: f64,
    /// Total observed events `O_a` in group A.
    pub observed_a: u64,
    /// Total observed events `O_b` in group B.
    pub observed_b: u64,
    /// Hypergeometric expected events `E_a = sum_j n_{a,j} * d_j / n_j` in group A.
    pub expected_a: f64,
    /// Hypergeometric expected events `E_b = sum_j n_{b,j} * d_j / n_j` in group B.
    pub expected_b: f64,
    /// Sum of hypergeometric variances `V = sum_j V_j` across pooled event times.
    pub variance: f64,
    /// Number of pooled distinct event times with at least one event.
    pub distinct_event_times: usize,
}

/// Computes the Wilson (1927) score confidence interval for `successes` out of `trials` at
/// two-sided confidence level `confidence` in `(0, 1)`.
///
/// Always satisfies `0.0 <= lower <= successes / trials <= upper <= 1.0`.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `trials == 0`, `successes > trials`, or `confidence`
///   is not finite or outside `(0, 1)`.
pub fn wilson_interval(
    successes: u64,
    trials: u64,
    confidence: f64,
) -> Result<ConfidenceInterval, Error> {
    if trials == 0 {
        return Err(Error::invalid("funnel: trials must be positive"));
    }
    if successes > trials {
        return Err(Error::invalid("funnel: successes must not exceed trials"));
    }
    validate_confidence(confidence)?;
    let z = normal_two_sided_z(confidence);
    Ok(wilson_interval_with_z(successes, trials, z))
}

/// Computes multi-step conversion funnel metrics and Wilson (1927) score confidence intervals
/// from monotonically non-increasing stage counts.
///
/// `counts` gives the subject count at each sequential funnel stage (`counts[0]` entering the
/// funnel through `counts[counts.len() - 1]` completing the final stage). When an earlier stage
/// drops to `0`, later steps report `entered == 0`, `converted == 0`, `dropped == 0`,
/// `cumulative_conversion_rate == 0.0`, and `None` for `step_conversion_rate`, `drop_off_rate`,
/// and `step_ci`.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `counts.len() < 2`, `counts[0] == 0`, `counts` is not
///   monotonically non-increasing, or `confidence` is not finite or outside `(0, 1)`.
/// - [`crate::ErrorKind::WorkLimit`] if `counts.len() > MAX_STAGES`.
pub fn conversion_funnel(counts: &[u64], confidence: f64) -> Result<FunnelResult, Error> {
    if counts.len() < 2 {
        return Err(Error::invalid(
            "funnel: at least two stage counts are required",
        ));
    }
    if counts.len() > MAX_STAGES {
        return Err(Error::work_limit("funnel: stage count exceeds MAX_STAGES"));
    }
    if counts[0] == 0 {
        return Err(Error::invalid(
            "funnel: initial stage count must be positive",
        ));
    }
    for pair in counts.windows(2) {
        if pair[1] > pair[0] {
            return Err(Error::invalid(
                "funnel: stage counts must be monotonically non-increasing",
            ));
        }
    }
    validate_confidence(confidence)?;

    let z = normal_two_sided_z(confidence);
    let initial_count = counts[0];
    let final_count = counts[counts.len() - 1];
    let initial_f = initial_count as f64;
    let overall_conversion_rate = normalize_zero(final_count as f64 / initial_f);
    let overall_ci = wilson_interval_with_z(final_count, initial_count, z);

    let mut steps = Vec::with_capacity(counts.len() - 1);
    for pair in counts.windows(2) {
        let entered = pair[0];
        let converted = pair[1];
        let dropped = entered - converted;
        let cumulative_conversion_rate = normalize_zero(converted as f64 / initial_f);
        let (step_conversion_rate, drop_off_rate, step_ci) = if entered == 0 {
            (None, None, None)
        } else {
            let entered_f = entered as f64;
            (
                Some(normalize_zero(converted as f64 / entered_f)),
                Some(normalize_zero(dropped as f64 / entered_f)),
                Some(wilson_interval_with_z(converted, entered, z)),
            )
        };
        steps.push(FunnelStep {
            entered,
            converted,
            dropped,
            step_conversion_rate,
            drop_off_rate,
            cumulative_conversion_rate,
            step_ci,
        });
    }

    Ok(FunnelResult {
        initial_count,
        final_count,
        overall_conversion_rate,
        overall_ci,
        confidence,
        steps,
    })
}

/// Computes the Kaplan-Meier (1958) product-limit survival curve, Greenwood (1926, not opened) variance and
/// standard errors, log-log confidence intervals, Nelson-Aalen (1972, 1978, not opened) cumulative hazard,
/// exact median survival time, and restricted mean survival time from right-censored
/// observations.
///
/// At any shared timestamp `t`, events are ordered before right-censorings so subjects censored
/// at `t` remain in the risk set at `t` and exit immediately after `t`. If all observations are
/// right-censored (`total_events == 0`), `steps` is empty, `median_survival` is `None`,
/// `survival_at(t)` is `1.0`, and `rmst(tau)` is `tau`.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if `observations` is empty, any `time` is negative or
///   nonfinite, or `confidence` is not finite or outside `(0, 1)`.
/// - [`crate::ErrorKind::WorkLimit`] if `observations.len() > MAX_OBSERVATIONS`.
/// - [`crate::ErrorKind::OutOfRange`] if the restricted mean survival time integral overflows
///   finite binary64.
pub fn kaplan_meier(
    observations: &[SurvivalObs],
    confidence: f64,
) -> Result<KaplanMeierResult, Error> {
    if observations.is_empty() {
        return Err(Error::invalid(
            "funnel: Kaplan-Meier requires at least one observation",
        ));
    }
    if observations.len() > MAX_OBSERVATIONS {
        return Err(Error::work_limit(
            "funnel: observation count exceeds MAX_OBSERVATIONS",
        ));
    }
    validate_confidence(confidence)?;

    let mut sorted = Vec::with_capacity(observations.len());
    for obs in observations {
        let t = validate_nonnegative_time(
            obs.time,
            "funnel: observation time must be finite and nonnegative",
        )?;
        sorted.push((t, obs.event));
    }
    sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let z = normal_two_sided_z(confidence);
    let n_observations = sorted.len() as u64;
    let max_time = sorted[sorted.len() - 1].0;

    let mut n_at_risk = n_observations;
    let mut total_events: u64 = 0;
    let mut total_censored: u64 = 0;

    let mut log_s_sum = NeumaierSum::default();
    let mut greenwood_sum = NeumaierSum::default();
    let mut hazard_sum = NeumaierSum::default();
    let mut prev_survival = 1.0_f64;
    let mut median_survival: Option<f64> = None;
    let mut steps: Vec<KaplanMeierStep> = Vec::new();

    let mut i = 0usize;
    while i < sorted.len() {
        let t = sorted[i].0;
        let mut d_j: u64 = 0;
        let mut c_j: u64 = 0;
        while i < sorted.len() && sorted[i].0 == t {
            if sorted[i].1 {
                d_j += 1;
            } else {
                c_j += 1;
            }
            i += 1;
        }
        total_events += d_j;
        total_censored += c_j;

        if d_j > 0 {
            let n_j = n_at_risk;
            let n_f = n_j as f64;
            let d_f = d_j as f64;

            hazard_sum.add(d_f / n_f);
            let cumulative_hazard = normalize_zero(hazard_sum.value());

            let (survival, variance, std_error, ci) = if d_j == n_j {
                if median_survival.is_none() {
                    median_survival = Some(t);
                }
                prev_survival = 0.0;
                (0.0, 0.0, 0.0, None)
            } else {
                let surv_n = n_j - d_j;
                let log_step = if 2 * d_j <= n_j {
                    (-(d_f / n_f)).ln_1p()
                } else {
                    (surv_n as f64 / n_f).ln()
                };
                log_s_sum.add(log_step);
                let log_s = log_s_sum.value();
                let survival = normalize_zero(log_s.exp().min(prev_survival).clamp(0.0, 1.0));
                prev_survival = survival;

                greenwood_sum.add(d_f / (n_f * (surv_n as f64)));
                let g = greenwood_sum.value();
                let variance = normalize_zero(survival * survival * g);
                let std_error = normalize_zero(survival * g.sqrt());

                let ci = log_log_ci(log_s, survival, g, z);

                if median_survival.is_none() {
                    let half_band = 1e-11_f64.max((steps.len() as f64 + 1.0) * 1e-14);
                    let crossed = if log_s < -std::f64::consts::LN_2 - half_band {
                        true
                    } else if log_s > -std::f64::consts::LN_2 + half_band {
                        false
                    } else {
                        exact_survival_le_half(&steps, n_j, d_j)
                    };
                    if crossed {
                        median_survival = Some(t);
                    }
                }

                (survival, variance, std_error, Some(ci))
            };

            steps.push(KaplanMeierStep {
                time: t,
                at_risk: n_j,
                events: d_j,
                censored: c_j,
                survival,
                variance,
                std_error,
                ci,
                cumulative_hazard,
            });
        }

        n_at_risk -= d_j + c_j;
    }

    let rmst_at_max_time = rmst_from_steps(&steps, max_time)?;

    Ok(KaplanMeierResult {
        n_observations,
        total_events,
        total_censored,
        max_time,
        confidence,
        steps,
        median_survival,
        rmst_at_max_time,
    })
}

/// Computes the two-sample Mantel-Haenszel (1966, not opened) log-rank test comparing `group_a` and
/// `group_b`.
///
/// Pools all distinct event times across both groups, applying the standard tie convention
/// (events before right-censorings at a shared timestamp) and hypergeometric expectations
/// and variances:
///
/// - `E_{a,j} = n_{a,j} * d_j / n_j`
/// - `V_j = n_{a,j} * n_{b,j} * d_j * (n_j - d_j) / (n_j^2 * (n_j - 1))` (with `V_j = 0` when
///   `n_j <= 1`)
/// - `statistic = (O_a - E_a)^2 / sum_j V_j`
/// - `p_value = erfc(sqrt(statistic / 2))`
///
/// Swapping `group_a` and `group_b` preserves `statistic`, `variance`, and `p_value` bit for bit
/// and negates `z_statistic`. A zero `z_statistic` is `+0.0` in both orders.
///
/// # Errors
///
/// - [`crate::ErrorKind::InvalidInput`] if either group is empty or any observation time is
///   negative or nonfinite.
/// - [`crate::ErrorKind::WorkLimit`] if the combined observation count exceeds
///   [`MAX_OBSERVATIONS`].
/// - [`crate::ErrorKind::NotIdentified`] if the pooled hypergeometric variance `sum_j V_j` is
///   zero (for example, zero events across both groups, non-overlapping risk sets at all event
///   times, or all remaining subjects failing simultaneously at every overlapping event time).
/// - [`crate::ErrorKind::OutOfRange`] if the computed chi-square statistic or z-statistic
///   overflows finite binary64.
pub fn log_rank_test(
    group_a: &[SurvivalObs],
    group_b: &[SurvivalObs],
) -> Result<LogRankResult, Error> {
    if group_a.is_empty() || group_b.is_empty() {
        return Err(Error::invalid(
            "funnel: both survival groups must be non-empty",
        ));
    }
    let total_len = group_a.len().checked_add(group_b.len()).ok_or_else(|| {
        Error::work_limit("funnel: pooled observation count exceeds MAX_OBSERVATIONS")
    })?;
    if total_len > MAX_OBSERVATIONS {
        return Err(Error::work_limit(
            "funnel: pooled observation count exceeds MAX_OBSERVATIONS",
        ));
    }

    // Tuple: (time, is_group_b, event)
    let mut pooled = Vec::with_capacity(total_len);
    for obs in group_a {
        let t = validate_nonnegative_time(
            obs.time,
            "funnel: observation time must be finite and nonnegative",
        )?;
        pooled.push((t, false, obs.event));
    }
    for obs in group_b {
        let t = validate_nonnegative_time(
            obs.time,
            "funnel: observation time must be finite and nonnegative",
        )?;
        pooled.push((t, true, obs.event));
    }
    pooled.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut n_a = group_a.len() as u64;
    let mut n_b = group_b.len() as u64;

    let mut observed_a: u64 = 0;
    let mut observed_b: u64 = 0;
    let mut expected_a_sum = NeumaierSum::default();
    let mut expected_b_sum = NeumaierSum::default();
    let mut score_a_sum = NeumaierSum::default();
    let mut variance_sum = NeumaierSum::default();
    let mut distinct_event_times: usize = 0;

    let mut i = 0usize;
    while i < pooled.len() {
        let t = pooled[i].0;
        let mut d_a: u64 = 0;
        let mut c_a: u64 = 0;
        let mut d_b: u64 = 0;
        let mut c_b: u64 = 0;
        while i < pooled.len() && pooled[i].0 == t {
            let is_b = pooled[i].1;
            let ev = pooled[i].2;
            match (is_b, ev) {
                (false, true) => d_a += 1,
                (false, false) => c_a += 1,
                (true, true) => d_b += 1,
                (true, false) => c_b += 1,
            }
            i += 1;
        }

        let d = d_a + d_b;
        if d > 0 {
            distinct_event_times += 1;
            observed_a += d_a;
            observed_b += d_b;

            let n = n_a + n_b;
            let n_f = n as f64;
            let d_f = d as f64;
            let na_f = n_a as f64;
            let nb_f = n_b as f64;

            expected_a_sum.add((na_f * d_f) / n_f);
            expected_b_sum.add((nb_f * d_f) / n_f);

            // Exact integer numerator for d_a - n_a * d / n = (d_a * n_b - d_b * n_a) / n:
            // eliminates per-step cancellation and guarantees bit-for-bit group-swap antisymmetry.
            let diff_num = i128::from(d_a) * i128::from(n_b) - i128::from(d_b) * i128::from(n_a);
            score_a_sum.add((diff_num as f64) / n_f);

            if n > 1 && n_a > 0 && n_b > 0 && d < n {
                let (lo_n, hi_n) = if n_a <= n_b {
                    (na_f, nb_f)
                } else {
                    (nb_f, na_f)
                };
                let surv_f = (n - d) as f64;
                let v_j = (lo_n / n_f) * (hi_n / n_f) * d_f * (surv_f / ((n - 1) as f64));
                variance_sum.add(v_j);
            }
        }

        n_a -= d_a + c_a;
        n_b -= d_b + c_b;
    }

    let variance = normalize_zero(variance_sum.value());
    if !variance.is_finite() || variance <= 0.0 {
        return Err(Error::not_identified(
            "funnel: log-rank variance is zero (no informative overlapping events)",
        ));
    }

    let score_a = score_a_sum.value();
    let z_statistic = normalize_zero(score_a / variance.sqrt());
    let statistic = normalize_zero((score_a * score_a) / variance);
    if !statistic.is_finite() || !z_statistic.is_finite() {
        return Err(Error::out_of_range(
            "funnel: log-rank statistic overflowed finite binary64",
        ));
    }
    let p_value = normalize_zero(erfc_nonnegative((0.5 * statistic).sqrt()));

    Ok(LogRankResult {
        statistic,
        z_statistic,
        p_value,
        observed_a,
        observed_b,
        expected_a: normalize_zero(expected_a_sum.value()),
        expected_b: normalize_zero(expected_b_sum.value()),
        variance,
        distinct_event_times,
    })
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    fn value(&self) -> f64 {
        self.sum + self.comp
    }
}

#[inline]
fn normalize_zero(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x }
}

fn validate_confidence(confidence: f64) -> Result<(), Error> {
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(Error::invalid(
            "funnel: confidence must be finite and strictly between 0 and 1",
        ));
    }
    Ok(())
}

fn validate_nonnegative_time(time: f64, msg: &'static str) -> Result<f64, Error> {
    if !time.is_finite() || time < 0.0 {
        return Err(Error::invalid(msg));
    }
    Ok(normalize_zero(time))
}

fn wilson_interval_with_z(successes: u64, trials: u64, z: f64) -> ConfidenceInterval {
    let z2 = z * z;
    let n = trials as f64;
    if successes == 0 {
        return ConfidenceInterval {
            lower: 0.0,
            upper: normalize_zero((z2 / (n + z2)).clamp(0.0, 1.0)),
        };
    }
    if successes == trials {
        return ConfidenceInterval {
            lower: normalize_zero((n / (n + z2)).clamp(0.0, 1.0)),
            upper: 1.0,
        };
    }
    let k = successes as f64;
    let p = k / n;
    let q = (trials - successes) as f64 / n;
    let a = k + 0.5 * z2;
    let b = z * (k * q + 0.25 * z2).sqrt();
    let lower = normalize_zero(((k * p) / (a + b)).clamp(0.0, p));
    let upper = normalize_zero(((a + b) / (n + z2)).clamp(p, 1.0));
    ConfidenceInterval { lower, upper }
}

fn log_log_ci(log_s: f64, survival: f64, greenwood_sum: f64, z: f64) -> ConfidenceInterval {
    debug_assert!(log_s < 0.0 && greenwood_sum >= 0.0);
    let se_ll = greenwood_sum.sqrt() / (-log_s);
    let z_se = z * se_ll;
    let (lower, upper) = if !z_se.is_finite() || z_se > 700.0 {
        (0.0, 1.0)
    } else {
        let lo = (log_s * z_se.exp()).exp();
        let hi = (log_s * (-z_se).exp()).exp();
        (lo.clamp(0.0, survival), hi.clamp(survival, 1.0))
    };
    ConfidenceInterval {
        lower: normalize_zero(lower),
        upper: normalize_zero(upper),
    }
}

fn validate_km_steps(steps: &[KaplanMeierStep]) -> Result<(), Error> {
    let mut prev_time: Option<f64> = None;
    let mut prev_survival = 1.0_f64;
    for step in steps {
        if !step.time.is_finite() || step.time < 0.0 {
            return Err(Error::invalid(
                "funnel: KM step time must be finite and nonnegative",
            ));
        }
        let t = normalize_zero(step.time);
        if prev_time.is_some_and(|pt| t <= pt) {
            return Err(Error::invalid(
                "funnel: KM step times must be strictly increasing",
            ));
        }
        if !step.survival.is_finite() || step.survival < 0.0 || step.survival > 1.0 {
            return Err(Error::invalid(
                "funnel: KM step survival must be finite and in [0, 1]",
            ));
        }
        if step.survival > prev_survival {
            return Err(Error::invalid(
                "funnel: KM step survival must be non-increasing",
            ));
        }
        if !step.cumulative_hazard.is_finite() || step.cumulative_hazard < 0.0 {
            return Err(Error::invalid(
                "funnel: KM step cumulative_hazard must be finite and nonnegative",
            ));
        }
        prev_time = Some(t);
        prev_survival = step.survival;
    }
    Ok(())
}

fn rmst_from_steps(steps: &[KaplanMeierStep], tau: f64) -> Result<f64, Error> {
    let mut area = NeumaierSum::default();
    let mut prev_t = 0.0_f64;
    let mut prev_s = 1.0_f64;
    for step in steps {
        if step.time >= tau {
            break;
        }
        let dt = step.time - prev_t;
        if dt > 0.0 {
            area.add(prev_s * dt);
        }
        prev_t = step.time;
        prev_s = step.survival;
    }
    let rem = tau - prev_t;
    if rem > 0.0 {
        area.add(prev_s * rem);
    }
    let val = area.value();
    if !val.is_finite() {
        return Err(Error::out_of_range(
            "funnel: RMST integral overflowed finite binary64",
        ));
    }
    Ok(normalize_zero(val))
}

/// Exact integer product check for `prod_{k <= j} (n_k - d_k) / n_k <= 1 / 2`, i.e.,
/// `2 * prod (n_k - d_k) <= prod n_k`.
///
/// Cancels telescoping adjacent factors (`n_k - d_k == n_{k+1}`), cancels identical factors across
/// numerator and denominator, reduces remaining factor pairs by `gcd`, and multiplies surviving
/// factors with a balanced Karatsuba product tree so exact median detection holds across all of
/// `MAX_OBSERVATIONS`.
fn exact_survival_le_half(prev_steps: &[KaplanMeierStep], curr_n: u64, curr_d: u64) -> bool {
    let mut num_raw: Vec<u64> = Vec::new();
    let mut den_raw: Vec<u64> = Vec::new();
    num_raw.push(2);

    let mut pending_num: Option<u64> = None;
    for step in prev_steps {
        let n = step.at_risk;
        let s = n - step.events;
        if pending_num == Some(n) {
            pending_num = Some(s);
        } else {
            if let Some(p) = pending_num {
                num_raw.push(p);
            }
            den_raw.push(n);
            pending_num = Some(s);
        }
    }
    let curr_s = curr_n - curr_d;
    if pending_num == Some(curr_n) {
        pending_num = Some(curr_s);
    } else {
        if let Some(p) = pending_num {
            num_raw.push(p);
        }
        den_raw.push(curr_n);
        pending_num = Some(curr_s);
    }
    if let Some(p) = pending_num {
        num_raw.push(p);
    }

    // Cancel identical factors across numerator and denominator via sorted two-pointer merge.
    num_raw.sort_unstable();
    den_raw.sort_unstable();
    let mut num_rem: Vec<u64> = Vec::with_capacity(num_raw.len());
    let mut den_rem: Vec<u64> = Vec::with_capacity(den_raw.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < num_raw.len() && j < den_raw.len() {
        match num_raw[i].cmp(&den_raw[j]) {
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                if num_raw[i] > 1 {
                    num_rem.push(num_raw[i]);
                }
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                if den_raw[j] > 1 {
                    den_rem.push(den_raw[j]);
                }
                j += 1;
            }
        }
    }
    for &x in &num_raw[i..] {
        if x > 1 {
            num_rem.push(x);
        }
    }
    for &y in &den_raw[j..] {
        if y > 1 {
            den_rem.push(y);
        }
    }

    // Pairwise GCD reduction on surviving factors.
    let pairs = num_rem.len().min(den_rem.len());
    for k in 0..pairs {
        let g = gcd_u64(num_rem[k], den_rem[k]);
        if g > 1 {
            num_rem[k] /= g;
            den_rem[k] /= g;
        }
    }
    num_rem.retain(|&x| x > 1);
    den_rem.retain(|&y| y > 1);

    let lhs = BigUint::product_of(&num_rem);
    let rhs = BigUint::product_of(&den_rem);
    lhs.cmp_le(&rhs)
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigUint {
    limbs: Vec<u64>,
}

impl BigUint {
    const KARATSUBA_THRESHOLD: usize = 32;

    fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self { limbs: Vec::new() }
        } else {
            Self { limbs: vec![v] }
        }
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn product_of(factors: &[u64]) -> Self {
        let mut packed: Vec<u64> = Vec::new();
        let mut acc: u64 = 1;
        for &f in factors {
            if f == 0 {
                return Self { limbs: Vec::new() };
            }
            if f == 1 {
                continue;
            }
            if let Some(prod) = acc.checked_mul(f) {
                acc = prod;
            } else {
                packed.push(acc);
                acc = f;
            }
        }
        if acc > 1 || packed.is_empty() {
            packed.push(acc);
        }
        Self::product_tree(&packed)
    }

    fn product_tree(packed: &[u64]) -> Self {
        match packed.len() {
            0 => Self::from_u64(1),
            1 => Self::from_u64(packed[0]),
            2 => {
                let prod = u128::from(packed[0]) * u128::from(packed[1]);
                let lo = prod as u64;
                let hi = (prod >> 64) as u64;
                if hi == 0 {
                    Self::from_u64(lo)
                } else {
                    Self {
                        limbs: vec![lo, hi],
                    }
                }
            }
            _ => {
                let mid = packed.len() / 2;
                let left = Self::product_tree(&packed[..mid]);
                let right = Self::product_tree(&packed[mid..]);
                left.mul(&right)
            }
        }
    }

    fn add(&self, other: &Self) -> Self {
        let n = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry: u128 = 0;
        for i in 0..n {
            let a = u128::from(*self.limbs.get(i).unwrap_or(&0));
            let b = u128::from(*other.limbs.get(i).unwrap_or(&0));
            let sum = a + b + carry;
            out.push(sum as u64);
            carry = sum >> 64;
        }
        if carry > 0 {
            out.push(carry as u64);
        }
        Self { limbs: out }
    }

    fn sub(&self, other: &Self) -> Self {
        debug_assert!(other.cmp_le(self));
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow: u128 = 0;
        for (i, &limb) in self.limbs.iter().enumerate() {
            let a = u128::from(limb);
            let b = u128::from(*other.limbs.get(i).unwrap_or(&0)) + borrow;
            if a >= b {
                out.push((a - b) as u64);
                borrow = 0;
            } else {
                out.push(((1_u128 << 64) + a - b) as u64);
                borrow = 1;
            }
        }
        debug_assert_eq!(borrow, 0);
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn add_shifted(&mut self, other: &Self, shift: usize) {
        if other.limbs.is_empty() {
            return;
        }
        let needed = shift + other.limbs.len();
        if self.limbs.len() < needed {
            self.limbs.resize(needed, 0);
        }
        let mut carry: u128 = 0;
        for (i, &b) in other.limbs.iter().enumerate() {
            let idx = shift + i;
            let sum = u128::from(self.limbs[idx]) + u128::from(b) + carry;
            self.limbs[idx] = sum as u64;
            carry = sum >> 64;
        }
        let mut idx = needed;
        while carry > 0 {
            if idx == self.limbs.len() {
                self.limbs.push(carry as u64);
                break;
            }
            let sum = u128::from(self.limbs[idx]) + carry;
            self.limbs[idx] = sum as u64;
            carry = sum >> 64;
            idx += 1;
        }
        self.trim();
    }

    fn mul_schoolbook(&self, other: &Self) -> Self {
        if self.limbs.is_empty() || other.limbs.is_empty() {
            return Self { limbs: Vec::new() };
        }
        let mut out = vec![0_u64; self.limbs.len() + other.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            let a128 = u128::from(a);
            let mut carry: u128 = 0;
            for (j, &b) in other.limbs.iter().enumerate() {
                let idx = i + j;
                let prod = a128 * u128::from(b) + u128::from(out[idx]) + carry;
                out[idx] = prod as u64;
                carry = prod >> 64;
            }
            out[i + other.limbs.len()] = carry as u64;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn mul(&self, other: &Self) -> Self {
        if self.limbs.is_empty() || other.limbs.is_empty() {
            return Self { limbs: Vec::new() };
        }
        if self.limbs.len().min(other.limbs.len()) < Self::KARATSUBA_THRESHOLD {
            return self.mul_schoolbook(other);
        }
        let m = self.limbs.len().max(other.limbs.len()) / 2;
        let split = |x: &Self| -> (Self, Self) {
            let lo_len = x.limbs.len().min(m);
            let mut lo = Self {
                limbs: x.limbs[..lo_len].to_vec(),
            };
            lo.trim();
            let hi = if x.limbs.len() > m {
                Self {
                    limbs: x.limbs[m..].to_vec(),
                }
            } else {
                Self { limbs: Vec::new() }
            };
            (lo, hi)
        };
        let (x_lo, x_hi) = split(self);
        let (y_lo, y_hi) = split(other);
        let z0 = x_lo.mul(&y_lo);
        let z2 = x_hi.mul(&y_hi);
        let x_sum = x_lo.add(&x_hi);
        let y_sum = y_lo.add(&y_hi);
        let z1 = x_sum.mul(&y_sum).sub(&z0).sub(&z2);

        let mut res = z0;
        res.add_shifted(&z1, m);
        res.add_shifted(&z2, 2 * m);
        res
    }

    fn cmp_le(&self, other: &Self) -> bool {
        if self.limbs.len() != other.limbs.len() {
            return self.limbs.len() < other.limbs.len();
        }
        for (&a, &b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
            if a != b {
                return a < b;
            }
        }
        true
    }
}

/// Evaluates `exp(-x^2)` using an exact high-low split of `x` so `x^2` rounding does not degrade
/// relative accuracy in the tail.
#[inline]
fn exp_neg_sq(x: f64) -> f64 {
    let xh = (x * 16.0).floor() / 16.0;
    let xl = x - xh;
    (-xh * xh).exp() * (-xl * (xh + x)).exp()
}

/// Positive-term series for `erf(x)` with `0 <= x <= 1.25`.
fn erf_small_nonnegative(x: f64) -> f64 {
    debug_assert!((0.0..=1.25).contains(&x));
    if x == 0.0 {
        return 0.0;
    }
    let x2 = x * x;
    let two_x2 = 2.0 * x2;
    let mut term = x;
    let mut total = x;
    for n in 1..100_u32 {
        term *= two_x2 / f64::from(2 * n + 1);
        let next = total + term;
        if next == total {
            break;
        }
        total = next;
    }
    std::f64::consts::FRAC_2_SQRT_PI * (-x2).exp() * total
}

/// Complementary error function `erfc(x)` for `x >= 0` in pure `std` arithmetic.
///
/// Uses the positive-term series for `0 <= x <= 1.25` and Laplace's continued fraction via
/// modified Lentz evaluation with an exact high-low `x^2` split for `x > 1.25`.
fn erfc_nonnegative(x: f64) -> f64 {
    debug_assert!(x >= 0.0 && x.is_finite());
    if x == 0.0 {
        return 1.0;
    }
    if x > 28.0 {
        return 0.0;
    }
    if x <= 1.25 {
        return (1.0 - erf_small_nonnegative(x)).max(0.0);
    }
    const TINY: f64 = 1e-300;
    let inv_sqrt_pi = std::f64::consts::FRAC_2_SQRT_PI * 0.5;
    let mut f = x;
    let mut c = x;
    let mut d = 0.0;
    for n in 1..200_u32 {
        let an = 0.5 * f64::from(n);
        d = x + an * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = x + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() <= 1e-16 {
            break;
        }
    }
    (exp_neg_sq(x) * inv_sqrt_pi / f).max(0.0)
}

/// Two-sided standard normal critical value `z = Phi^{-1}((1 + confidence) / 2)` for
/// `confidence` in `(0, 1)`, computed in pure `std` to near machine precision.
fn normal_two_sided_z(confidence: f64) -> f64 {
    debug_assert!(confidence.is_finite() && confidence > 0.0 && confidence < 1.0);
    // Acklam's rational approximation for initial estimate (relative error < 1.15e-9).
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];

    let z0 = if confidence <= 0.9515 {
        let r = 0.5 * confidence;
        let r2 = r * r;
        let num = (((((A[0] * r2 + A[1]) * r2 + A[2]) * r2 + A[3]) * r2 + A[4]) * r2 + A[5]) * r;
        let den = ((((B[0] * r2 + B[1]) * r2 + B[2]) * r2 + B[3]) * r2 + B[4]) * r2 + 1.0;
        num / den
    } else {
        let q = 0.5 * (1.0 - confidence);
        let t = (-2.0 * q.ln()).sqrt();
        let num = ((((C[0] * t + C[1]) * t + C[2]) * t + C[3]) * t + C[4]) * t + C[5];
        let den = (((D[0] * t + D[1]) * t + D[2]) * t + D[3]) * t + 1.0;
        -num / den
    };

    // Two Halley refinement steps on u = z / sqrt(2) for full binary64 precision.
    let mut u = z0 * std::f64::consts::FRAC_1_SQRT_2;
    if confidence <= 0.5 {
        for _ in 0..2 {
            let fp = std::f64::consts::FRAC_2_SQRT_PI * exp_neg_sq(u);
            let w = (erf_small_nonnegative(u) - confidence) / fp;
            u -= w / (1.0 + u * w);
        }
    } else {
        let alpha = 1.0 - confidence;
        for _ in 0..2 {
            let gp = -std::f64::consts::FRAC_2_SQRT_PI * exp_neg_sq(u);
            let w = (erfc_nonnegative(u) - alpha) / gp;
            u -= w / (1.0 + u * w);
        }
    }

    std::f64::consts::SQRT_2 * u
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn normal_z_and_erfc_match_standard_critical_values() {
        let z90 = normal_two_sided_z(0.90);
        let z95 = normal_two_sided_z(0.95);
        let z99 = normal_two_sided_z(0.99);
        assert!((z90 - 1.644_853_626_951_472_2).abs() < 1e-14);
        assert!((z95 - 1.959_963_984_540_054).abs() < 1e-14);
        assert!((z99 - 2.575_829_303_548_900_4).abs() < 1e-14);

        // chi^2(1) 95th percentile gives upper-tail p = 0.05.
        let p = erfc_nonnegative((0.5_f64 * 3.841_458_820_694_124).sqrt());
        assert!((p - 0.05).abs() < 1e-14);
        assert_eq!(erfc_nonnegative(0.0), 1.0);
        assert_eq!(erfc_nonnegative(30.0), 0.0);
    }

    #[test]
    fn funnel_handles_zero_tail_gracefully() {
        let res = conversion_funnel(&[100, 20, 0, 0], 0.95).unwrap();
        assert_eq!(res.overall_conversion_rate, 0.0);
        assert_eq!(res.overall_ci.lower, 0.0);
        assert!(res.overall_ci.upper > 0.0);
        assert_eq!(res.steps.len(), 3);

        // Step 1: 20 -> 0
        assert_eq!(res.steps[1].entered, 20);
        assert_eq!(res.steps[1].converted, 0);
        assert_eq!(res.steps[1].dropped, 20);
        assert_eq!(res.steps[1].step_conversion_rate, Some(0.0));
        assert_eq!(res.steps[1].drop_off_rate, Some(1.0));
        assert_eq!(res.steps[1].cumulative_conversion_rate, 0.0);
        assert_eq!(res.steps[1].step_ci.unwrap().lower, 0.0);

        // Step 2: 0 -> 0
        assert_eq!(res.steps[2].entered, 0);
        assert_eq!(res.steps[2].converted, 0);
        assert_eq!(res.steps[2].dropped, 0);
        assert_eq!(res.steps[2].step_conversion_rate, None);
        assert_eq!(res.steps[2].drop_off_rate, None);
        assert_eq!(res.steps[2].cumulative_conversion_rate, 0.0);
        assert_eq!(res.steps[2].step_ci, None);
    }

    #[test]
    fn km_all_censored_returns_unit_survival() {
        let obs = vec![
            SurvivalObs::new(1.0, false),
            SurvivalObs::new(4.5, false),
            SurvivalObs::new(10.0, false),
        ];
        let km = kaplan_meier(&obs, 0.95).unwrap();
        assert!(km.steps.is_empty());
        assert_eq!(km.total_events, 0);
        assert_eq!(km.total_censored, 3);
        assert_eq!(km.median_survival, None);
        assert_eq!(km.survival_at(0.0).unwrap(), 1.0);
        assert_eq!(km.survival_at(5.0).unwrap(), 1.0);
        assert_eq!(km.cumulative_hazard_at(5.0).unwrap(), 0.0);
        assert_eq!(km.rmst(10.0).unwrap(), 10.0);
        assert_eq!(km.rmst_at_max_time, 10.0);
    }

    #[test]
    fn km_exact_half_median_not_missed_by_rounding() {
        // S(1) = 5/6, S(2) = 5/6 * 3/5 = 1/2 exactly, S(3) = 1/2 * 2/3 = 1/3.
        let obs = vec![
            SurvivalObs::new(1.0, true),
            SurvivalObs::new(2.0, true),
            SurvivalObs::new(2.0, true),
            SurvivalObs::new(3.0, true),
            SurvivalObs::new(4.0, false),
            SurvivalObs::new(5.0, false),
        ];
        let km = kaplan_meier(&obs, 0.95).unwrap();
        assert_eq!(km.median_survival, Some(2.0));
    }

    #[test]
    fn biguint_karatsuba_matches_schoolbook() {
        let a = BigUint {
            limbs: (1_u64..=75)
                .map(|k| k.wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .collect(),
        };
        let b = BigUint {
            limbs: (1_u64..=83)
                .map(|k| k.wrapping_mul(0xbf58_476d_1ce4_e5b9))
                .collect(),
        };
        assert_eq!(a.mul(&b), a.mul_schoolbook(&b));
        assert_eq!(b.mul(&a), a.mul_schoolbook(&b));
    }

    #[test]
    fn log_rank_refuses_zero_variance() {
        let a = vec![SurvivalObs::new(1.0, false), SurvivalObs::new(2.0, false)];
        let b = vec![SurvivalObs::new(3.0, false), SurvivalObs::new(4.0, false)];
        assert_eq!(
            log_rank_test(&a, &b).unwrap_err().kind(),
            ErrorKind::NotIdentified
        );
    }
}
