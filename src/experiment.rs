//! Marketing experimentation, A/B testing, variance reduction, multiplicity
//! adjustment, and statistical power analysis.
//!
//! This module implements pure-`std` frequentist inference and experimental
//! design routines for binary conversion experiments and continuous metric
//! experiments:
//!
//! - **Binary proportion and conversion tests:**
//!   - [`wilson_interval`]: Wilson (1927) score confidence interval for a
//!     single binomial proportion, well-behaved at boundary rates `0` and `1`.
//!   - [`two_proportion_test`]: Two-sample comparison of independent
//!     proportions returning rate difference `p2 - p1`, relative lift, pooled
//!     z-test, Pearson chi-square test, log-likelihood ratio G-test, and the
//!     Newcombe (1998, not opened) hybrid Wilson score confidence interval for
//!     `p2 - p1`.
//!   - [`sample_ratio_mismatch`]: Pearson chi-square goodness-of-fit test for
//!     sample ratio mismatch (SRM) across two or more experiment arms.
//! - **Continuous metric tests and covariate variance reduction:**
//!   - [`welch_t_test`]: Welch (1947, not opened) unequal-variance two-sample t-test with
//!     Welch-Satterthwaite degrees of freedom, Student-t p-value, and
//!     confidence interval.
//!   - [`cuped_test`]: Deng, Xu, Kohavi, and Walker (2013) CUPED covariate
//!     adjustment `Y_cuped = Y - theta * (X - mean(X))` using pooled
//!     `theta = Cov(Y, X) / Var(X)`, reporting both the variance-reduction
//!     factor `1 - rho^2` and Welch inference on the adjusted metric.
//!   - [`lin_ancova_test`]: Lin (2013) interacted OLS ANCOVA
//!     `Y = alpha + tau * T + beta * (X - mean(X)) + gamma * T * (X - mean(X)) + eps`
//!     with MacKinnon and White (1985) HC2 or HC3 heteroskedasticity-robust
//!     standard errors ([`RobustSe`]).
//! - **Multi-arm comparisons and quasi-experimental designs:**
//!   - [`anova_one_way`]: Classical Fisher (1925, not opened) one-way analysis of variance
//!     across two or more independent arms with exact F-distribution p-value,
//!     variance explained `eta^2`, and Hays (1963, not opened) `omega^2`.
//!   - [`welch_anova`]: Welch (1951, not opened) heteroskedastic one-way ANOVA for two or
//!     more groups with unequal variances and Welch-Satterthwaite denominator
//!     degrees of freedom.
//!   - [`difference_in_differences`]: Canonical 2x2 difference-in-differences
//!     estimator for pre/post treated-vs-control designs with MacKinnon and
//!     White (1985) HC2/HC3 or one-way CR1 cluster-robust standard errors
//!     ([`DidSeMethod`]; Bertrand, Duflo, and Mullainathan 2004).
//! - **Multiplicity corrections:**
//!   - [`bonferroni_adjust`]: Bonferroni family-wise error rate (FWER)
//!     adjustment (Dunn 1961).
//!   - [`holm_bonferroni_adjust`]: Holm (1979, not opened) step-down FWER-adjusted
//!     p-values, preserving original input order and tie invariance.
//!   - [`benjamini_hochberg_adjust`]: Benjamini and Hochberg (1995) step-up
//!     false discovery rate (FDR) q-values, preserving original input order
//!     and tie invariance.
//! - **Power and sample size analysis:**
//!   - [`sample_size_proportions`] and
//!     [`minimum_detectable_effect_proportions`]: Two-sample normal-approximation
//!     sample size and inverse minimum detectable effect for conversion
//!     rates under pooled null variance and unpooled alternative variance (this
//!     crate's formula; Fleiss, Levin, and Paik 2003, not opened, is cited as background).
//!   - [`sample_size_means`] and [`minimum_detectable_effect_means`]:
//!     Two-sample normal-approximation sample size and inverse minimum
//!     detectable effect for continuous metrics (this crate's formula; Cohen 1988, not
//!     opened, is cited as background).
//!
//! # Sources and conventions
//!
//! - Wilson, E. B. (1927), "Probable Inference, the Law of Succession, and
//!   Statistical Inference", *Journal of the American Statistical Association*
//!   22(158), 209-212, <https://doi.org/10.1080/01621459.1927.10502953>.
//! - Newcombe, R. G. (1998, not opened), "Interval estimation for the difference between
//!   independent proportions: comparison of eleven methods", *Statistics in
//!   Medicine* 17(8), 873-890,
//!   <https://doi.org/10.1002/(SICI)1097-0258(19980430)17:8%3C873::AID-SIM779%3E3.0.CO;2-I>.
//! - Pearson, K. (1900), "On the criterion that a given system of deviations
//!   from the probable in the case of a correlated system of variables is such
//!   that it can be reasonably supposed to have arisen from random sampling",
//!   *Philosophical Magazine* Series 5, 50(302), 157-175,
//!   <https://doi.org/10.1080/14786440009463897>.
//! - Wilks, S. S. (1938, not opened), "The Large-Sample Distribution of the Likelihood
//!   Ratio for Testing Composite Hypotheses", *Annals of Mathematical
//!   Statistics* 9(1), 60-62, <https://doi.org/10.1214/aoms/1177732360>.
//! - Fabijan, A., Gupchup, J., Gupta, S., Omhover, J., Qin, W., Vermeer, L.,
//!   and Dmitriev, P. (2019), "Diagnosing Sample Ratio Mismatch in Online
//!   Controlled Experiments: A Taxonomy and Rules of Thumb for Practitioners",
//!   *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge
//!   Discovery & Data Mining (KDD '19)*, 2156-2164,
//!   <https://doi.org/10.1145/3292500.3330722>.
//! - Welch, B. L. (1947, not opened), "The generalization of 'Student's' problem when
//!   several different population variances are involved", *Biometrika*
//!   34(1-2), 28-35, <https://doi.org/10.1093/biomet/34.1-2.28>.
//! - Welch, B. L. (1951, not opened), "On the Comparison of Several Mean Values: An
//!   Alternative Approach", *Biometrika* 38(3-4), 330-336,
//!   <https://doi.org/10.1093/biomet/38.3-4.330>.
//! - Fisher, R. A. (1925, not opened), *Statistical Methods for Research Workers*, Oliver
//!   and Boyd, Edinburgh.
//! - Fisher, R. A. (1925, not opened), "Expansion of 'Student's' Integral in Powers of
//!   n^(-1)", *Metron* 5(3), 109-120.
//! - Hays, W. L. (1963, not opened), *Statistics for Psychologists*, Holt, Rinehart and
//!   Winston, New York.
//! - Deng, A., Xu, Y., Kohavi, R., and Walker, T. (2013), "Improving the
//!   Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment
//!   Data", *Proceedings of the Sixth ACM International Conference on Web
//!   Search and Data Mining (WSDM '13)*, 123-132,
//!   <https://doi.org/10.1145/2433396.2433413>.
//! - Lin, W. (2013), "Agnostic notes on regression adjustments to experimental
//!   data: Reexamining Freedman's critique", *Annals of Applied Statistics*
//!   7(1), 295-318, <https://doi.org/10.1214/12-AOAS583>.
//! - MacKinnon, J. G. and White, H. (1985), "Some heteroskedasticity-consistent
//!   covariance matrix estimators with improved finite sample properties",
//!   *Journal of Econometrics* 29(3), 305-325,
//!   <https://doi.org/10.1016/0304-4076(85)90158-7> (HC2 `1 / (1 - h_i)`).
//! - Davidson, R. and MacKinnon, J. G. (1993, not opened), *Estimation and Inference in
//!   Econometrics*, Oxford University Press.
//! - Bertrand, M., Duflo, E., and Mullainathan, S. (2004), "How Much Should We
//!   Trust Differences-in-Differences Estimates?", *Quarterly Journal of
//!   Economics* 119(1), 249-275, <https://doi.org/10.1162/003355304772839588>.
//! - Dunn, O. J. (1961), "Multiple Comparisons among Means", *Journal of the
//!   American Statistical Association* 56(293), 52-64,
//!   <https://doi.org/10.1080/01621459.1961.10482090>.
//! - Holm, S. (1979, not opened), "A Simple Sequentially Rejective Multiple Test
//!   Procedure", *Scandinavian Journal of Statistics* 6(2), 65-70.
//! - Benjamini, Y. and Hochberg, Y. (1995), "Controlling the False Discovery
//!   Rate: A Practical and Powerful Approach to Multiple Testing", *Journal of
//!   the Royal Statistical Society: Series B (Methodological)* 57(1), 289-300,
//!   <https://doi.org/10.1111/j.2517-6161.1995.tb02031.x>.
//! - Cohen, J. (1988, not opened), *Statistical Power Analysis for the Behavioral
//!   Sciences*, 2nd ed., Lawrence Erlbaum Associates.
//! - Fleiss, J. L., Levin, B., and Paik, M. C. (2003, not opened), *Statistical Methods
//!   for Rates and Proportions*, 3rd ed., Wiley.
//!
//! Conventions of this module:
//! - Treatment effects are always oriented as `treatment - control`.
//! - All hypothesis tests and power formulas are two-sided (except omnibus F
//!   and chi-square tests, which are upper-tailed).
//! - In [`cuped_test`], if the pre-experiment covariate `X` is constant across
//!   the pooled sample (`Var(X) == 0`), the adjustment falls back cleanly to
//!   `theta = 0.0` (the unadjusted Welch t-test), with `correlation = 0.0` and
//!   `variance_reduction_ratio = 1.0`.
//! - In [`lin_ancova_test`], both arms must contain at least 3 observations
//!   with positive within-arm covariate variance and every observation must
//!   have leverage strictly below `1`, so that the 4-parameter interacted OLS
//!   and HC2/HC3 variance estimators are identified.
//! - In [`anova_one_way`] and [`welch_anova`], at least 2 groups of at least 2
//!   finite observations each are required. Classical ANOVA requires positive
//!   pooled within-group variance; Welch ANOVA requires positive sample
//!   variance within every group.
//! - In [`difference_in_differences`], each of the four `(treated, post)` cells
//!   must contain at least 2 observations. Under [`DidSeMethod::ClusterCr1`],
//!   every observation must provide a `cluster_id` with at least 2 distinct
//!   clusters, and inference uses `df = num_clusters - 1`.
//!
//! ```
//! use marketing::experiment::{
//!     benjamini_hochberg_adjust, sample_ratio_mismatch, sample_size_proportions,
//!     two_proportion_test, wilson_interval,
//! };
//!
//! let ci = wilson_interval(50, 500, 0.95)?;
//! assert!(ci.lower < ci.rate && ci.rate < ci.upper);
//!
//! let ab = two_proportion_test(100, 1000, 130, 1000, 0.95)?;
//! assert!((ab.difference - 0.03).abs() < 1e-12);
//! assert!(ab.ci_lower > 0.0 && ab.p_value < 0.05);
//!
//! let srm = sample_ratio_mismatch(&[5020, 4980], &[0.5, 0.5])?;
//! assert!(srm.p_value > 0.05);
//!
//! let q = benjamini_hochberg_adjust(&[0.01, 0.04, 0.20])?;
//! assert!((q[0] - 0.03).abs() < 1e-12);
//!
//! let ss = sample_size_proportions(0.10, 0.02, 0.05, 0.80, 1.0)?;
//! assert_eq!(ss.n_control, 3841);
//! assert_eq!(ss.n_treatment, 3841);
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
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, PI};

/// Result of [`wilson_interval`]: Wilson (1927) score confidence interval for
/// a single binomial proportion.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WilsonInterval {
    /// Observed sample proportion `successes / trials`.
    pub rate: f64,
    /// Lower endpoint of the Wilson score interval in `[0, 1]`.
    pub lower: f64,
    /// Upper endpoint of the Wilson score interval in `[0, 1]`.
    pub upper: f64,
    /// Wilson interval center `(p + z^2 / (2n)) / (1 + z^2 / n)`.
    pub center: f64,
    /// Wilson interval half-width around `center`.
    pub half_width: f64,
    /// Nominal two-sided confidence level in `(0, 1)`.
    pub confidence: f64,
    /// Number of observed successes.
    pub successes: u64,
    /// Number of observed trials.
    pub trials: u64,
}

/// Result of [`two_proportion_test`]: comparison of two independent binomial
/// proportions (`treatment - control`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TwoProportionTest {
    /// Control conversion rate `p1 = control_successes / control_trials`.
    pub control_rate: f64,
    /// Treatment conversion rate `p2 = treatment_successes / treatment_trials`.
    pub treatment_rate: f64,
    /// Absolute rate difference `p2 - p1`.
    pub difference: f64,
    /// Relative lift `(p2 - p1) / p1`, or `None` when `control_successes == 0`.
    pub relative_lift: Option<f64>,
    /// Pooled conversion rate `(x1 + x2) / (n1 + n2)`.
    pub pooled_rate: f64,
    /// Pooled null standard error `sqrt(p_pool * (1 - p_pool) * (1/n1 + 1/n2))`.
    pub pooled_se: f64,
    /// Two-sample pooled z-test statistic `(p2 - p1) / pooled_se`.
    pub z_statistic: f64,
    /// Two-sided p-value of the pooled z-test.
    pub p_value: f64,
    /// Uncorrected Pearson 2x2 chi-square statistic (1 degree of freedom).
    pub chi_square_statistic: f64,
    /// Upper-tail p-value of the Pearson chi-square statistic (`df = 1`).
    pub chi_square_p_value: f64,
    /// Log-likelihood ratio G-test statistic (`2 * sum O * ln(O / E)`, `df = 1`).
    pub g_statistic: f64,
    /// Upper-tail p-value of the G-test statistic (`df = 1`).
    pub g_p_value: f64,
    /// Nominal two-sided confidence level in `(0, 1)`.
    pub confidence: f64,
    /// Lower endpoint of the Newcombe (1998, not opened) hybrid Wilson score
    /// confidence interval for `p2 - p1`, guaranteed in `[-1, 1]`.
    pub ci_lower: f64,
    /// Upper endpoint of the Newcombe (1998, not opened) hybrid Wilson score
    /// confidence interval for `p2 - p1`, guaranteed in `[-1, 1]`.
    pub ci_upper: f64,
    /// Individual Wilson score interval for the control arm.
    pub control_interval: WilsonInterval,
    /// Individual Wilson score interval for the treatment arm.
    pub treatment_interval: WilsonInterval,
}

/// Result of [`sample_ratio_mismatch`]: Pearson chi-square goodness-of-fit
/// test for sample ratio mismatch across two or more experiment arms.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SampleRatioMismatch {
    /// Pearson chi-square goodness-of-fit statistic `sum (O_i - E_i)^2 / E_i`.
    pub statistic: f64,
    /// Degrees of freedom `k - 1`, where `k` is the number of arms.
    pub df: usize,
    /// Upper-tail chi-square p-value `P(chi2_df >= statistic)`.
    pub p_value: f64,
    /// Observed traffic share `O_i / N` for each arm.
    pub observed_shares: Vec<f64>,
    /// Expected count `N * share_i` for each arm (normalized by `sum(expected_shares)`).
    pub expected_counts: Vec<f64>,
}

/// Result of [`welch_t_test`]: Welch (1947, not opened) unequal-variance two-sample t-test
/// (`treatment - control`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WelchTTest {
    /// Sample mean of the control arm.
    pub control_mean: f64,
    /// Sample mean of the treatment arm.
    pub treatment_mean: f64,
    /// Unbiased sample variance (`n - 1` denominator) of the control arm.
    pub control_variance: f64,
    /// Unbiased sample variance (`n - 1` denominator) of the treatment arm.
    pub treatment_variance: f64,
    /// Number of control observations.
    pub control_n: usize,
    /// Number of treatment observations.
    pub treatment_n: usize,
    /// Difference in means `treatment_mean - control_mean`.
    pub difference: f64,
    /// Welch standard error `sqrt(var_c / n_c + var_t / n_t)`.
    pub standard_error: f64,
    /// Welch t-statistic `difference / standard_error`.
    pub t_statistic: f64,
    /// Welch-Satterthwaite approximate degrees of freedom.
    pub df: f64,
    /// Two-sided Student-t p-value `P(|T_df| >= |t_statistic|)`.
    pub p_value: f64,
    /// Nominal two-sided confidence level in `(0, 1)`.
    pub confidence: f64,
    /// Lower endpoint of the two-sided Welch confidence interval for `difference`.
    pub ci_lower: f64,
    /// Upper endpoint of the two-sided Welch confidence interval for `difference`.
    pub ci_upper: f64,
}

/// Result of [`cuped_test`]: Deng, Xu, Kohavi, and Walker (2013) CUPED
/// covariate-adjusted A/B test (`treatment - control`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CupedTest {
    /// Unadjusted difference in outcome means `mean(treatment_y) - mean(control_y)`.
    pub unadjusted_difference: f64,
    /// CUPED-adjusted difference in means `mean(treatment_y_cuped) - mean(control_y_cuped)`.
    pub difference: f64,
    /// Pooled covariate adjustment coefficient `theta = Cov(Y, X) / Var(X)`, or
    /// `0.0` when `Var(X) == 0`.
    pub theta: f64,
    /// Pooled sample Pearson correlation `rho` between `Y` and `X`, or `0.0`
    /// when `Var(X) == 0` or `Var(Y) == 0`.
    pub correlation: f64,
    /// Pooled sample variance of the unadjusted outcome `Y`.
    pub unadjusted_variance: f64,
    /// Pooled sample variance of the CUPED-adjusted outcome `Y_cuped`.
    pub cuped_variance: f64,
    /// Ratio `cuped_variance / unadjusted_variance`, equal to `1 - rho^2`.
    pub variance_reduction_ratio: f64,
    /// Fraction of variance removed `1 - variance_reduction_ratio`, equal to `rho^2`.
    pub variance_reduction_fraction: f64,
    /// Welch standard error computed on `Y_cuped`.
    pub standard_error: f64,
    /// Welch t-statistic computed on `Y_cuped`.
    pub t_statistic: f64,
    /// Welch-Satterthwaite degrees of freedom on `Y_cuped`.
    pub df: f64,
    /// Two-sided Student-t p-value on `Y_cuped`.
    pub p_value: f64,
    /// Nominal two-sided confidence level in `(0, 1)`.
    pub confidence: f64,
    /// Lower endpoint of the two-sided confidence interval for `difference`.
    pub ci_lower: f64,
    /// Upper endpoint of the two-sided confidence interval for `difference`.
    pub ci_upper: f64,
    /// Number of control observations.
    pub control_n: usize,
    /// Number of treatment observations.
    pub treatment_n: usize,
}

/// Heteroskedasticity-consistent covariance estimator variant used by
/// [`lin_ancova_test`]: HC2 (MacKinnon and White 1985) or approximate jackknife
/// HC3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RobustSe {
    /// MacKinnon and White (1985) HC2 estimator, weighting each squared
    /// residual by `1 / (1 - h_i)`.
    Hc2,
    /// Approximate jackknife HC3 estimator,
    /// weighting each squared residual by `1 / (1 - h_i)^2`.
    Hc3,
}

/// Result of [`lin_ancova_test`]: Lin (2013) interacted OLS ANCOVA estimator
/// with HC2 (MacKinnon and White 1985) or HC3
/// heteroskedasticity-robust inference.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LinAncovaTest {
    /// Lin (2013) regression-adjusted average treatment effect estimate `tau`.
    pub estimate: f64,
    /// Within-control OLS slope `beta_0` on the covariate `X`.
    pub control_slope: f64,
    /// Within-treatment OLS slope `beta_1` on the covariate `X`.
    pub treatment_slope: f64,
    /// Heteroskedasticity-robust standard error (HC2 or HC3) of `estimate`.
    pub standard_error: f64,
    /// Student-t statistic `estimate / standard_error`.
    pub t_statistic: f64,
    /// Residual degrees of freedom `control_n + treatment_n - 4`.
    pub df: f64,
    /// Two-sided Student-t p-value `P(|T_df| >= |t_statistic|)`.
    pub p_value: f64,
    /// Nominal two-sided confidence level in `(0, 1)`.
    pub confidence: f64,
    /// Lower endpoint of the two-sided confidence interval for `estimate`.
    pub ci_lower: f64,
    /// Upper endpoint of the two-sided confidence interval for `estimate`.
    pub ci_upper: f64,
    /// Coefficient of determination `R^2` of the interacted regression.
    pub r_squared: f64,
    /// Heteroskedasticity-consistent variance estimator used.
    pub robust_se: RobustSe,
    /// Number of control observations.
    pub control_n: usize,
    /// Number of treatment observations.
    pub treatment_n: usize,
}

/// Result of [`sample_size_proportions`] and [`sample_size_means`]: required
/// per-arm and total sample sizes under a two-sided normal approximation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SampleSize {
    /// Required control arm sample size (`ceil(n_control_exact)`).
    pub n_control: u64,
    /// Required treatment arm sample size (`ceil(n_treatment_exact)`).
    pub n_treatment: u64,
    /// Total required sample size `n_control + n_treatment`.
    pub total: u64,
    /// Unrounded continuous solution for the control arm sample size.
    pub n_control_exact: f64,
    /// Unrounded continuous solution for the treatment arm sample size.
    pub n_treatment_exact: f64,
}

// ===========================================================================
// 1. Binary proportion and conversion A/B tests
// ===========================================================================

/// Computes the Wilson (1927) score confidence interval for a single binomial
/// proportion `successes / trials` at two-sided level `confidence`.
///
/// Handles boundary counts (`successes == 0` and `successes == trials`) and
/// large `u64` counts cleanly without catastrophic cancellation.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
/// `trials == 0`, `successes > trials`, or `confidence` is not finite and
/// strictly inside `(0, 1)`.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::wilson_interval;
///
/// let zero = wilson_interval(0, 100, 0.95)?;
/// assert_eq!(zero.lower, 0.0);
/// assert!(zero.upper > 0.0 && zero.upper < 0.05);
///
/// let full = wilson_interval(100, 100, 0.95)?;
/// assert_eq!(full.upper, 1.0);
/// assert!(full.lower > 0.95 && full.lower < 1.0);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn wilson_interval(
    successes: u64,
    trials: u64,
    confidence: f64,
) -> Result<WilsonInterval, Error> {
    validate_confidence(confidence)?;
    let (interval, _, _) = wilson_interval_with_deltas(successes, trials, confidence)?;
    Ok(interval)
}

/// Internal Wilson interval helper returning `(WilsonInterval, p - lower, upper - p)`
/// without cancellation even near `0` or `1` or for huge `u64` counts.
fn wilson_interval_with_deltas(
    successes: u64,
    trials: u64,
    confidence: f64,
) -> Result<(WilsonInterval, f64, f64), Error> {
    if trials == 0 {
        return Err(Error::invalid("Number of trials must be positive."));
    }
    if successes > trials {
        return Err(Error::invalid("Number of successes cannot exceed trials."));
    }

    let z = normal_central_quantile(confidence)?;
    let z2 = z * z;
    let n = trials as f64;
    let p = (successes as f64) / n;
    let q = ((trials - successes) as f64) / n;
    let denom = 1.0 + z2 / n;
    let n_plus_z2 = n + z2;

    let center = (p + 0.5 * z2 / n) / denom;
    // Compute sqrt(p*q/n + (z/(2n))^2) via hypot to avoid underflow/overflow.
    let half_width = (z / denom) * (p * q / n).sqrt().hypot(0.5 * z / n);

    // Exact cancellation-free shift = center - p = (z^2 / (2*(n + z^2))) * (q - p).
    let shift = (0.5 * z2 / n_plus_z2) * (q - p);
    let (p_minus_l, u_minus_p, lower, upper) = if z == 0.0 {
        (0.0, 0.0, p, p)
    } else if successes == 0 {
        let u = (z2 / n_plus_z2).clamp(0.0, 1.0);
        (0.0, u, 0.0, u)
    } else if successes == trials {
        let d = (z2 / n_plus_z2).clamp(0.0, 1.0);
        let l = (n / n_plus_z2).clamp(0.0, 1.0);
        (d, 0.0, l, 1.0)
    } else if shift >= 0.0 {
        let u_d = half_width + shift;
        let l_d = if u_d == 0.0 {
            0.0
        } else {
            (z2 * p * q / n_plus_z2) / u_d
        };
        let l = (p - l_d).clamp(0.0, 1.0);
        let u = (p + u_d).clamp(0.0, 1.0);
        (l_d, u_d, l, u)
    } else {
        let l_d = half_width - shift;
        let u_d = if l_d == 0.0 {
            0.0
        } else {
            (z2 * p * q / n_plus_z2) / l_d
        };
        let l = (p - l_d).clamp(0.0, 1.0);
        let u = (p + u_d).clamp(0.0, 1.0);
        (l_d, u_d, l, u)
    };

    Ok((
        WilsonInterval {
            rate: p,
            lower,
            upper,
            center,
            half_width,
            confidence,
            successes,
            trials,
        },
        p_minus_l,
        u_minus_p,
    ))
}

/// Compares two independent binomial proportions (`treatment - control`),
/// returning pooled z-test, Pearson chi-square, log-likelihood ratio G-test,
/// and the Newcombe (1998, not opened) hybrid Wilson score confidence interval.
///
/// The Newcombe (1998, not opened) interval is clipped to `[-1, 1]`.
/// Very narrow intervals can round to a single value.
/// When both arms have `0%` or both have `100%` conversions, the test
/// statistics are `0.0` and their p-values are `1.0`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
/// either trial count is `0`, either success count exceeds its trial count,
/// or `confidence` is not finite and strictly inside `(0, 1)`.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
/// A nonfinite G-test statistic gives `OutOfRange`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::two_proportion_test;
///
/// let res = two_proportion_test(120, 1000, 155, 1000, 0.95)?;
/// assert!((res.difference - 0.035).abs() < 1e-12);
/// assert!((res.relative_lift.unwrap() - 0.035 / 0.12).abs() < 1e-12);
/// assert!(res.ci_lower >= -1.0 && res.ci_upper <= 1.0);
/// assert!(res.ci_lower < res.difference && res.difference < res.ci_upper);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn two_proportion_test(
    control_successes: u64,
    control_trials: u64,
    treatment_successes: u64,
    treatment_trials: u64,
    confidence: f64,
) -> Result<TwoProportionTest, Error> {
    validate_confidence(confidence)?;
    let (control_interval, p1_minus_l1, u1_minus_p1) =
        wilson_interval_with_deltas(control_successes, control_trials, confidence)?;
    let (treatment_interval, p2_minus_l2, u2_minus_p2) =
        wilson_interval_with_deltas(treatment_successes, treatment_trials, confidence)?;

    let p1 = control_interval.rate;
    let p2 = treatment_interval.rate;
    let n1_f = control_trials as f64;
    let n2_f = treatment_trials as f64;

    // Exact u128 cross-product avoids catastrophic cancellation in p2 - p1.
    let lhs = u128::from(treatment_successes) * u128::from(control_trials);
    let rhs = u128::from(control_successes) * u128::from(treatment_trials);
    let cross_signed = if lhs >= rhs {
        (lhs - rhs) as f64
    } else {
        -((rhs - lhs) as f64)
    };
    let difference = cross_signed / (n1_f * n2_f);
    let relative_lift = if control_successes == 0 {
        None
    } else {
        Some(cross_signed / ((control_successes as f64) * n2_f))
    };

    let x_pool = u128::from(control_successes) + u128::from(treatment_successes);
    let n_pool = u128::from(control_trials) + u128::from(treatment_trials);
    let n_pool_f = n_pool as f64;
    let pooled_rate = (x_pool as f64) / n_pool_f;
    let pooled_q = ((n_pool - x_pool) as f64) / n_pool_f;

    // Newcombe (1998, not opened) hybrid Wilson score interval for p2 - p1.
    let delta_lower = p2_minus_l2.hypot(u1_minus_p1);
    let delta_upper = u2_minus_p2.hypot(p1_minus_l1);
    let ci_lower = (difference - delta_lower).clamp(-1.0, 1.0);
    let ci_upper = (difference + delta_upper).clamp(-1.0, 1.0);

    if x_pool == 0 || x_pool == n_pool {
        return Ok(TwoProportionTest {
            control_rate: p1,
            treatment_rate: p2,
            difference,
            relative_lift,
            pooled_rate,
            pooled_se: 0.0,
            z_statistic: 0.0,
            p_value: 1.0,
            chi_square_statistic: 0.0,
            chi_square_p_value: 1.0,
            g_statistic: 0.0,
            g_p_value: 1.0,
            confidence,
            ci_lower,
            ci_upper,
            control_interval,
            treatment_interval,
        });
    }

    let pooled_se = (pooled_rate * pooled_q * (1.0 / n1_f + 1.0 / n2_f)).sqrt();
    let z_statistic = difference / pooled_se;
    let p_value = normal_two_sided_p_value(z_statistic);
    let chi_square_statistic = z_statistic * z_statistic;
    let chi_square_p_value = chi_square_survival(chi_square_statistic, 1)?;

    // Cancellation-free G-test:
    // G = 2 * sum_{i,j} E_ij * ((1 + d_ij) * ln(1 + d_ij) - d_ij),
    // where O_11 - E_11 = -delta_count, O_10 - E_10 = +delta_count,
    //       O_21 - E_21 = +delta_count, O_20 - E_20 = -delta_count.
    let delta_count = cross_signed / n_pool_f;
    let e11 = n1_f * pooled_rate;
    let e10 = n1_f * pooled_q;
    let e21 = n2_f * pooled_rate;
    let e20 = n2_f * pooled_q;
    let g_half = g_cell_term(control_successes, e11, -delta_count)
        + g_cell_term(control_trials - control_successes, e10, delta_count)
        + g_cell_term(treatment_successes, e21, delta_count)
        + g_cell_term(treatment_trials - treatment_successes, e20, -delta_count);
    if !g_half.is_finite() {
        return Err(Error::out_of_range("G-test statistic is not finite."));
    }
    let g_statistic = if g_half <= 0.0 { 0.0 } else { 2.0 * g_half };
    if !g_statistic.is_finite() {
        return Err(Error::out_of_range("G-test statistic overflowed binary64."));
    }
    let g_p_value = chi_square_survival(g_statistic, 1)?;

    Ok(TwoProportionTest {
        control_rate: p1,
        treatment_rate: p2,
        difference,
        relative_lift,
        pooled_rate,
        pooled_se,
        z_statistic,
        p_value,
        chi_square_statistic,
        chi_square_p_value,
        g_statistic,
        g_p_value,
        confidence,
        ci_lower,
        ci_upper,
        control_interval,
        treatment_interval,
    })
}

/// Evaluates `E * ((1 + d) * ln(1 + d) - d) >= 0` for a contingency cell with
/// observed count `obs`, expected count `expected > 0`, and signed deviation
/// `diff = obs - expected` (so `d = diff / expected`).
fn g_cell_term(obs: u64, expected: f64, diff: f64) -> f64 {
    if expected <= 0.0 {
        return 0.0;
    }
    if obs == 0 {
        return expected;
    }
    let d = diff / expected;
    if d.abs() < 1e-3 {
        // (1 + d) * ln(1 + d) - d = d^2 * (1/2 - d/6 + d^2/12 - d^3/20 + d^4/30 - d^5/42)
        let poly = 0.5
            + d * (-1.0 / 6.0 + d * (1.0 / 12.0 + d * (-1.0 / 20.0 + d * (1.0 / 30.0 - d / 42.0))));
        expected * d * d * poly
    } else if d <= -0.5 {
        // Avoid (1 + d) * ln(1 + d) = 0 * (-inf) when obs << expected on huge counts.
        let obs_f = obs as f64;
        obs_f * (obs_f.ln() - expected.ln()) + (expected - obs_f)
    } else {
        expected * ((1.0 + d) * d.ln_1p() - d)
    }
}

/// Performs a Pearson chi-square goodness-of-fit test for sample ratio
/// mismatch (SRM) across two or more experiment arms (Pearson 1900; Fabijan
/// et al. 2019).
///
/// The entries of `expected_shares` must be strictly positive and sum to `1.0`
/// within `1e-6` (they are normalized by their sum so repeating decimals such
/// as `[1.0 / 3.0; 3]` incur no drift).
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if:
/// - fewer than 2 arms are provided;
/// - `observed.len() != expected_shares.len()`;
/// - any share is non-finite or `<= 0.0`, or the sum of shares differs from
///   `1.0` by more than `1e-6`;
/// - all observed counts are `0`.
///
/// Returns [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the sum
/// of observed counts overflows `u128` or the chi-square statistic overflows
/// binary64.
///
/// Returns [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) if the
/// chi-square survival evaluation does not converge for extreme degrees of
/// freedom.
///
/// ```
/// use marketing::experiment::sample_ratio_mismatch;
///
/// let ok = sample_ratio_mismatch(&[5000, 5000], &[0.5, 0.5])?;
/// assert_eq!(ok.statistic, 0.0);
/// assert_eq!(ok.df, 1);
/// assert_eq!(ok.p_value, 1.0);
///
/// let bad = sample_ratio_mismatch(&[4800, 5200], &[0.5, 0.5])?;
/// assert!((bad.statistic - 16.0).abs() < 1e-12);
/// assert!(bad.p_value < 1e-4);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn sample_ratio_mismatch(
    observed: &[u64],
    expected_shares: &[f64],
) -> Result<SampleRatioMismatch, Error> {
    if observed.len() < 2 {
        return Err(Error::invalid(
            "Sample ratio mismatch test requires at least 2 arms.",
        ));
    }
    if observed.len() != expected_shares.len() {
        return Err(Error::invalid(
            "Observed counts and expected shares must have the same length.",
        ));
    }

    let mut share_sum = 0.0;
    for &s in expected_shares {
        if !s.is_finite() || s <= 0.0 {
            return Err(Error::invalid(
                "All expected shares must be finite and strictly positive.",
            ));
        }
        share_sum += s;
    }
    if !share_sum.is_finite() || (share_sum - 1.0).abs() > 1e-6 {
        return Err(Error::invalid("Expected shares must sum to 1.0."));
    }

    let total: u128 = observed
        .iter()
        .try_fold(0_u128, |acc, &c| acc.checked_add(u128::from(c)))
        .ok_or_else(|| Error::out_of_range("Total observed count exceeds u128 range."))?;
    if total == 0 {
        return Err(Error::invalid("Total observed count must be positive."));
    }

    let total_f = total as f64;
    let mut observed_shares = Vec::with_capacity(observed.len());
    let mut expected_counts = Vec::with_capacity(observed.len());
    let mut statistic = 0.0;

    for (&obs, &share) in observed.iter().zip(expected_shares.iter()) {
        let norm_share = share / share_sum;
        let obs_f = obs as f64;
        let exp_f = total_f * norm_share;
        let diff = obs_f - exp_f;
        statistic += (diff * diff) / exp_f;
        observed_shares.push(obs_f / total_f);
        expected_counts.push(exp_f);
    }

    if !statistic.is_finite() {
        return Err(Error::out_of_range(
            "Chi-square statistic overflowed binary64.",
        ));
    }

    let df = observed.len() - 1;
    let p_value = chi_square_survival(statistic, df)?;

    Ok(SampleRatioMismatch {
        statistic,
        df,
        p_value,
        observed_shares,
        expected_counts,
    })
}

// ===========================================================================
// 2. Continuous metric tests, CUPED, and Lin (2013) ANCOVA
// ===========================================================================

/// Performs Welch's (1947, not opened) unequal-variance two-sample t-test for
/// `mean(treatment) - mean(control)` with Welch-Satterthwaite degrees of
/// freedom, Student-t two-sided p-value, and two-sided confidence
/// interval.
///
/// One group may have zero sample variance as long as the other group has
/// positive sample variance (in which case `df` reduces cleanly to
/// `n_nonzero - 1`).
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive sample variance falls below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): either slice
///   has fewer than 2 observations, contains any non-finite value, or
///   `confidence` is not finite and strictly inside `(0, 1)`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): both arms
///   have zero sample variance (`standard_error == 0`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate
///   sums or variances overflow binary64.
/// - [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent): the
///   incomplete-beta continued fraction for the Student-t tail fails to converge.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::welch_t_test;
///
/// let control = [10.0, 12.0, 11.0, 13.0, 9.0];
/// let treatment = [14.0, 16.0, 15.0, 13.0, 17.0];
/// let res = welch_t_test(&control, &treatment, 0.95)?;
/// assert!((res.difference - 4.0).abs() < 1e-12);
/// assert!(res.p_value < 0.01);
/// assert!(res.ci_lower > 0.0);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn welch_t_test(
    control: &[f64],
    treatment: &[f64],
    confidence: f64,
) -> Result<WelchTTest, Error> {
    validate_confidence(confidence)?;
    validate_sample(control)?;
    validate_sample(treatment)?;

    let (control_mean, _, control_variance, c_err) = mean_ss_and_variance(control)?;
    let (treatment_mean, _, treatment_variance, t_err) = mean_ss_and_variance(treatment)?;

    let n_c = control.len() as f64;
    let n_t = treatment.len() as f64;
    let se_c_sq = control_variance / n_c;
    let se_t_sq = treatment_variance / n_t;
    let se_sq = se_c_sq + se_t_sq;
    if !se_sq.is_finite() {
        return Err(Error::out_of_range(
            "Welch standard error overflowed binary64.",
        ));
    }
    if se_sq == 0.0 {
        return Err(Error::not_identified(
            "Welch t-test requires positive variance in at least one group.",
        ));
    }

    let scale = se_c_sq.max(se_t_sq);
    let a = se_c_sq / scale;
    let b = se_t_sq / scale;
    let ab = a + b;
    let df = (ab * ab) / ((a * a) / (n_c - 1.0) + (b * b) / (n_t - 1.0));
    if !df.is_finite() || df <= 0.0 {
        return Err(Error::out_of_range(
            "Welch-Satterthwaite degrees of freedom are not finite.",
        ));
    }

    let difference = (treatment_mean - control_mean) + (t_err - c_err);
    let standard_error = se_sq.sqrt();
    let t_statistic = difference / standard_error;
    if !difference.is_finite() || !t_statistic.is_finite() {
        return Err(Error::out_of_range(
            "Welch t-statistic overflowed binary64.",
        ));
    }

    let p_value = student_t_two_sided_p_value(t_statistic, df)?;
    let t_crit = student_t_central_quantile(confidence, df)?;
    let margin = t_crit * standard_error;
    let ci_lower = difference - margin;
    let ci_upper = difference + margin;
    if !ci_lower.is_finite() || !ci_upper.is_finite() {
        return Err(Error::out_of_range(
            "Welch confidence interval overflowed binary64.",
        ));
    }

    Ok(WelchTTest {
        control_mean,
        treatment_mean,
        control_variance,
        treatment_variance,
        control_n: control.len(),
        treatment_n: treatment.len(),
        difference,
        standard_error,
        t_statistic,
        df,
        p_value,
        confidence,
        ci_lower,
        ci_upper,
    })
}

/// Performs CUPED (Controlled-experiment Using Pre-Experiment Data) variance
/// reduction (Deng, Xu, Kohavi, and Walker 2013) followed by Welch's t-test on
/// the adjusted metric.
///
/// Computes the pooled covariate coefficient `theta = Cov(Y, X) / Var(X)` over
/// the combined control and treatment sample, forms
/// `Y_cuped = Y - theta * (X - mean(X))`, and runs [`welch_t_test`] on
/// `control_y_cuped` vs `treatment_y_cuped`. By construction, the pooled
/// sample variance satisfies the following identity in real arithmetic
/// `Var(Y_cuped) / Var(Y) = 1 - rho^2`.
///
/// When the pre-experiment covariate `X` is constant (`Var(X) == 0`), the
/// routine falls back cleanly to `theta = 0.0`, `correlation = 0.0`,
/// `variance_reduction_ratio = 1.0`, and the unadjusted Welch t-test.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive sample variance falls below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): mismatched
///   `(y, x)` lengths within either arm, fewer than 2 observations in either
///   arm, any non-finite value, or `confidence` outside `(0, 1)`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): both arms
///   have zero sample variance after CUPED adjustment.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate
///   statistics overflow binary64.
/// - [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent): the
///   incomplete-beta continued fraction for the Student-t tail fails to converge.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::cuped_test;
///
/// let cy = [10.2, 12.1, 14.3, 15.9, 18.0];
/// let cx = [10.0, 12.0, 14.0, 16.0, 18.0];
/// let ty = [11.3, 13.1, 15.2, 17.0, 19.1];
/// let tx = [10.1, 12.0, 14.1, 16.0, 17.9];
/// let res = cuped_test(&cy, &cx, &ty, &tx, 0.95)?;
/// assert!(res.variance_reduction_fraction > 0.9);
/// assert!((res.variance_reduction_ratio - (1.0 - res.correlation * res.correlation)).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn cuped_test(
    control_y: &[f64],
    control_x: &[f64],
    treatment_y: &[f64],
    treatment_x: &[f64],
    confidence: f64,
) -> Result<CupedTest, Error> {
    validate_confidence(confidence)?;
    validate_sample(control_y)?;
    validate_sample(treatment_y)?;
    if control_y.len() != control_x.len() {
        return Err(Error::invalid(
            "Control outcome and covariate slices must have the same length.",
        ));
    }
    if treatment_y.len() != treatment_x.len() {
        return Err(Error::invalid(
            "Treatment outcome and covariate slices must have the same length.",
        ));
    }
    if control_x.iter().any(|v| !v.is_finite()) || treatment_x.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("All covariate values must be finite."));
    }

    let n_c = control_y.len();
    let n_t = treatment_y.len();
    let n_total = (n_c + n_t) as f64;

    let mean_cy = compensated_mean(control_y)?;
    let mean_ty = compensated_mean(treatment_y)?;
    let unadjusted_difference = mean_ty - mean_cy;
    if !unadjusted_difference.is_finite() {
        return Err(Error::out_of_range(
            "Unadjusted mean difference overflowed binary64.",
        ));
    }

    let x_bar = compensated_mean_two(control_x, treatment_x)?;
    let y_bar = compensated_mean_two(control_y, treatment_y)?;

    let x_const = control_x
        .iter()
        .chain(treatment_x.iter())
        .all(|&v| v == control_x[0]);
    let y_const = control_y
        .iter()
        .chain(treatment_y.iter())
        .all(|&v| v == control_y[0]);

    let mut max_dx = 0.0_f64;
    let mut max_dy = 0.0_f64;
    for (&y, &x) in control_y
        .iter()
        .zip(control_x.iter())
        .chain(treatment_y.iter().zip(treatment_x.iter()))
    {
        if !x_const {
            max_dx = max_dx.max((x - x_bar).abs());
        }
        if !y_const {
            max_dy = max_dy.max((y - y_bar).abs());
        }
    }
    if !max_dx.is_finite() || !max_dy.is_finite() {
        return Err(Error::out_of_range(
            "Pooled covariance sums overflowed binary64.",
        ));
    }

    let shift_x = if x_const || max_dx == 0.0 {
        0
    } else {
        (-max_dx.log2().floor() as i32).clamp(-1020, 1020)
    };
    let shift_y = if y_const || max_dy == 0.0 {
        0
    } else {
        (-max_dy.log2().floor() as i32).clamp(-1020, 1020)
    };
    let scale_x = 2.0_f64.powi(shift_x);
    let scale_y = 2.0_f64.powi(shift_y);

    let mut su_xx = 0.0;
    let mut su_yy = 0.0;
    let mut su_xy = 0.0;
    for (&y, &x) in control_y
        .iter()
        .zip(control_x.iter())
        .chain(treatment_y.iter().zip(treatment_x.iter()))
    {
        let dx = if x_const { 0.0 } else { (x - x_bar) * scale_x };
        let dy = if y_const { 0.0 } else { (y - y_bar) * scale_y };
        su_xx += dx * dx;
        su_yy += dy * dy;
        su_xy += dx * dy;
    }

    let inv_scale_y = 2.0_f64.powi(-shift_y);
    let unadjusted_variance = if y_const || su_yy == 0.0 {
        0.0
    } else {
        ((su_yy / (n_total - 1.0)) * inv_scale_y) * inv_scale_y
    };
    if !unadjusted_variance.is_finite() {
        return Err(Error::out_of_range(
            "Pooled covariance sums overflowed binary64.",
        ));
    }
    let (theta, correlation) = if x_const || y_const || su_xx == 0.0 || su_yy == 0.0 {
        (0.0, 0.0)
    } else {
        let exp_diff = shift_x - shift_y;
        let half = exp_diff / 2;
        let th = ((su_xy / su_xx) * 2.0_f64.powi(half)) * 2.0_f64.powi(exp_diff - half);
        let rho = ((su_xy / su_xx.sqrt()) / su_yy.sqrt()).clamp(-1.0, 1.0);
        if !th.is_finite() || !rho.is_finite() {
            return Err(Error::out_of_range(
                "CUPED adjustment parameter overflowed binary64.",
            ));
        }
        (th, rho)
    };

    let mut control_cuped = Vec::with_capacity(n_c);
    for (&y, &x) in control_y.iter().zip(control_x.iter()) {
        let yc = y - theta * (x - x_bar);
        if !yc.is_finite() {
            return Err(Error::out_of_range(
                "CUPED-adjusted outcome overflowed binary64.",
            ));
        }
        control_cuped.push(yc);
    }
    let mut treatment_cuped = Vec::with_capacity(n_t);
    for (&y, &x) in treatment_y.iter().zip(treatment_x.iter()) {
        let yc = y - theta * (x - x_bar);
        if !yc.is_finite() {
            return Err(Error::out_of_range(
                "CUPED-adjusted outcome overflowed binary64.",
            ));
        }
        treatment_cuped.push(yc);
    }

    let yc_bar = compensated_mean_two(&control_cuped, &treatment_cuped)?;
    let mut max_dyc = 0.0_f64;
    for &yc in control_cuped.iter().chain(treatment_cuped.iter()) {
        max_dyc = max_dyc.max((yc - yc_bar).abs());
    }
    if !max_dyc.is_finite() {
        return Err(Error::out_of_range(
            "CUPED-adjusted variance overflowed binary64.",
        ));
    }
    let cuped_variance = if max_dyc == 0.0 {
        0.0
    } else {
        let shift_yc = (-max_dyc.log2().floor() as i32).clamp(-1020, 1020);
        let scale_yc = 2.0_f64.powi(shift_yc);
        let inv_yc = 2.0_f64.powi(-shift_yc);
        let su_cuped: f64 = control_cuped
            .iter()
            .chain(treatment_cuped.iter())
            .map(|&yc| {
                let d = (yc - yc_bar) * scale_yc;
                d * d
            })
            .sum();
        let var = ((su_cuped / (n_total - 1.0)) * inv_yc) * inv_yc;
        if !var.is_finite() {
            return Err(Error::out_of_range(
                "CUPED-adjusted variance overflowed binary64.",
            ));
        }
        var
    };
    let variance_reduction_ratio = if unadjusted_variance == 0.0 {
        1.0
    } else {
        (cuped_variance / unadjusted_variance).clamp(0.0, 1.0)
    };
    let variance_reduction_fraction = (1.0 - variance_reduction_ratio).clamp(0.0, 1.0);

    let welch = welch_t_test(&control_cuped, &treatment_cuped, confidence)?;

    Ok(CupedTest {
        unadjusted_difference,
        difference: welch.difference,
        theta,
        correlation,
        unadjusted_variance,
        cuped_variance,
        variance_reduction_ratio,
        variance_reduction_fraction,
        standard_error: welch.standard_error,
        t_statistic: welch.t_statistic,
        df: welch.df,
        p_value: welch.p_value,
        confidence,
        ci_lower: welch.ci_lower,
        ci_upper: welch.ci_upper,
        control_n: n_c,
        treatment_n: n_t,
    })
}

/// Fits Lin's (2013) interacted OLS ANCOVA model
/// `Y = alpha + tau * T + beta * (X - mean(X)) + gamma * T * (X - mean(X)) + eps`
/// with HC2 (MacKinnon and White 1985) or HC3
/// heteroskedasticity-robust standard errors.
///
/// Inference uses the Student-t distribution with residual degrees of freedom
/// `df = control_n + treatment_n - 4`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): mismatched
///   `(y, x)` lengths, fewer than 3 observations in either arm, any non-finite
///   value, or `confidence` outside `(0, 1)`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): zero
///   covariate variance in either arm, an observation with leverage `>= 1 - 1e-12`
///   where HC2/HC3 is undefined, or a robust standard error indistinguishable from zero.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate
///   statistics overflow binary64.
/// - [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent): the
///   incomplete-beta continued fraction for the Student-t tail fails to converge.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{RobustSe, lin_ancova_test};
///
/// let cy = [10.1, 12.3, 13.8, 16.2, 17.9, 20.1];
/// let cx = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0];
/// let ty = [12.2, 14.0, 16.1, 18.4, 20.0, 22.3];
/// let tx = [10.2, 11.9, 14.1, 16.1, 17.8, 20.1];
/// let hc2 = lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, RobustSe::Hc2)?;
/// let hc3 = lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, RobustSe::Hc3)?;
/// assert!(hc3.standard_error >= hc2.standard_error);
/// assert!(hc2.estimate > 1.5 && hc2.p_value < 0.001);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn lin_ancova_test(
    control_y: &[f64],
    control_x: &[f64],
    treatment_y: &[f64],
    treatment_x: &[f64],
    confidence: f64,
    robust_se: RobustSe,
) -> Result<LinAncovaTest, Error> {
    validate_confidence(confidence)?;
    if control_y.len() != control_x.len() {
        return Err(Error::invalid(
            "Control outcome and covariate slices must have the same length.",
        ));
    }
    if treatment_y.len() != treatment_x.len() {
        return Err(Error::invalid(
            "Treatment outcome and covariate slices must have the same length.",
        ));
    }
    if control_y.len() < 3 || treatment_y.len() < 3 {
        return Err(Error::invalid(
            "Lin ANCOVA requires at least 3 observations in each arm.",
        ));
    }
    if control_y
        .iter()
        .chain(control_x.iter())
        .chain(treatment_y.iter())
        .chain(treatment_x.iter())
        .any(|v| !v.is_finite())
    {
        return Err(Error::invalid(
            "All outcome and covariate values must be finite.",
        ));
    }

    let x_bar_all = compensated_mean_two(control_x, treatment_x)?;
    let y_bar_all = compensated_mean_two(control_y, treatment_y)?;

    let (alpha_0, beta_0, var_0, rss_0) =
        lin_arm_ols_hc(control_y, control_x, x_bar_all, robust_se)?;
    let (alpha_1, beta_1, var_1, rss_1) =
        lin_arm_ols_hc(treatment_y, treatment_x, x_bar_all, robust_se)?;

    let estimate = alpha_1 - alpha_0;
    let var_tau = var_0 + var_1;
    if !estimate.is_finite() || !var_tau.is_finite() {
        return Err(Error::out_of_range(
            "Lin ANCOVA estimate or variance overflowed binary64.",
        ));
    }
    if var_tau <= 0.0 {
        return Err(Error::not_identified(
            "Lin ANCOVA requires positive residual variance.",
        ));
    }

    let standard_error = var_tau.sqrt();
    let t_statistic = estimate / standard_error;
    if !t_statistic.is_finite() {
        return Err(Error::out_of_range(
            "Lin ANCOVA t-statistic overflowed binary64.",
        ));
    }
    let df = (control_y.len() + treatment_y.len() - 4) as f64;
    let p_value = student_t_two_sided_p_value(t_statistic, df)?;
    let t_crit = student_t_central_quantile(confidence, df)?;
    let margin = t_crit * standard_error;
    let ci_lower = estimate - margin;
    let ci_upper = estimate + margin;
    if !ci_lower.is_finite() || !ci_upper.is_finite() {
        return Err(Error::out_of_range(
            "Lin ANCOVA confidence interval overflowed binary64.",
        ));
    }

    // Scale deviations by max_abs so R^2 stays exact even when raw TSS would overflow binary64.
    let mut max_abs = 0.0_f64;
    for &y in control_y.iter().chain(treatment_y.iter()) {
        let a = (y - y_bar_all).abs();
        if !a.is_finite() {
            return Err(Error::out_of_range(
                "Lin ANCOVA total sum of squares overflowed binary64.",
            ));
        }
        if a > max_abs {
            max_abs = a;
        }
    }
    let r_squared = if max_abs > 0.0 {
        let mut tss_scaled = 0.0;
        for &y in control_y.iter().chain(treatment_y.iter()) {
            let s = (y - y_bar_all) / max_abs;
            tss_scaled += s * s;
        }
        let rss_scaled = (rss_0 / max_abs) / max_abs + (rss_1 / max_abs) / max_abs;
        (1.0 - rss_scaled / tss_scaled).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(LinAncovaTest {
        estimate,
        control_slope: beta_0,
        treatment_slope: beta_1,
        standard_error,
        t_statistic,
        df,
        p_value,
        confidence,
        ci_lower,
        ci_upper,
        r_squared,
        robust_se,
        control_n: control_y.len(),
        treatment_n: treatment_y.len(),
    })
}

/// Fits one arm's block of Lin (2013)'s interacted OLS:
/// `Y_i = alpha_g + beta_g * (X_i - x_bar_all) + e_i`, returning
/// `(alpha_g, beta_g, var_hc(alpha_g), rss_g)`.
fn lin_arm_ols_hc(
    y: &[f64],
    x: &[f64],
    x_bar_all: f64,
    robust_se: RobustSe,
) -> Result<(f64, f64, f64, f64), Error> {
    let n_f = y.len() as f64;
    let y_bar = compensated_mean(y)?;
    let x_bar = compensated_mean(x)?;

    let mut s_xx = 0.0;
    let mut s_xy = 0.0;
    for (&yi, &xi) in y.iter().zip(x.iter()) {
        let dx = xi - x_bar;
        let dy = yi - y_bar;
        s_xx += dx * dx;
        s_xy += dx * dy;
    }
    if !s_xx.is_finite() || !s_xy.is_finite() {
        return Err(Error::out_of_range(
            "Lin ANCOVA arm sums overflowed binary64.",
        ));
    }
    if s_xx == 0.0 {
        return Err(Error::not_identified(
            "Lin ANCOVA requires positive covariate variance in both arms.",
        ));
    }

    let beta = s_xy / s_xx;
    let z_bar = x_bar - x_bar_all;
    let alpha = y_bar - beta * z_bar;
    if !beta.is_finite() || !alpha.is_finite() {
        return Err(Error::out_of_range(
            "Lin ANCOVA arm coefficients overflowed binary64.",
        ));
    }

    let inv_n = 1.0 / n_f;
    let z_over_sxx = z_bar / s_xx;
    let mut var_hc = 0.0;
    let mut rss = 0.0;
    let mut resolved = false;
    for (&yi, &xi) in y.iter().zip(x.iter()) {
        let dx = xi - x_bar;
        let resid = (yi - y_bar) - beta * dx;
        // Both fitted terms are rounded. An exactly affine arm can leave
        // a few ulps of residual even though its sandwich contribution is zero.
        let magnitude = (yi - y_bar).abs().max((beta * dx).abs());
        resolved |= resid.abs() > 8.0 * f64::EPSILON * n_f * magnitude;
        let e2 = resid * resid;
        rss += e2;

        let h = inv_n + (dx * dx) / s_xx;
        let one_minus_h = 1.0 - h;
        if !one_minus_h.is_finite() || one_minus_h <= 1e-12 {
            return Err(Error::not_identified(
                "Lin ANCOVA HC2/HC3 is undefined when an observation has leverage 1.",
            ));
        }

        // First row of (X_g' X_g)^(-1) X_g': weight w_i for intercept alpha_g at x_bar_all.
        let w = inv_n - z_over_sxx * dx;
        let denom = match robust_se {
            RobustSe::Hc2 => one_minus_h,
            RobustSe::Hc3 => one_minus_h * one_minus_h,
        };
        var_hc += (w * w * e2) / denom;
    }

    if !var_hc.is_finite() || !rss.is_finite() {
        return Err(Error::out_of_range(
            "Lin ANCOVA robust variance overflowed binary64.",
        ));
    }
    if !resolved {
        return Ok((alpha, beta, 0.0, 0.0));
    }
    Ok((alpha, beta, var_hc, rss))
}

// ===========================================================================
// 3. Multiplicity corrections (FWER and FDR)
// ===========================================================================

/// Computes Bonferroni family-wise error rate (FWER) adjusted p-values
/// `min(m * p_i, 1.0)` (Dunn 1961), preserving original order.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
/// `p_values` is empty or any entry is not finite or outside `[0, 1]`.
///
/// ```
/// use marketing::experiment::bonferroni_adjust;
///
/// let adj = bonferroni_adjust(&[0.01, 0.04, 0.50])?;
/// assert!((adj[0] - 0.03).abs() < 1e-15);
/// assert!((adj[1] - 0.12).abs() < 1e-15);
/// assert_eq!(adj[2], 1.0);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn bonferroni_adjust(p_values: &[f64]) -> Result<Vec<f64>, Error> {
    validate_p_values(p_values)?;
    let m = p_values.len() as f64;
    Ok(p_values
        .iter()
        .map(|&p| normalize_zero((p * m).min(1.0)))
        .collect())
}

/// Computes Holm-Bonferroni (1979, not opened) step-down FWER-adjusted p-values,
/// preserving original input order, monotonicity in sorted order, and exact
/// invariance across tied p-values.
///
/// For sorted p-values `p_(1) <= ... <= p_(m)`, the adjusted p-values are
/// `p_adj_(k) = min(1, max_{j <= k} (m - j + 1) * p_(j))`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
/// `p_values` is empty or any entry is not finite or outside `[0, 1]`.
///
/// ```
/// use marketing::experiment::holm_bonferroni_adjust;
///
/// let adj = holm_bonferroni_adjust(&[0.04, 0.01, 0.03, 0.20])?;
/// assert!((adj[1] - 0.04).abs() < 1e-15);
/// assert!((adj[2] - 0.09).abs() < 1e-15);
/// assert!((adj[0] - 0.09).abs() < 1e-15);
/// assert!((adj[3] - 0.20).abs() < 1e-15);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn holm_bonferroni_adjust(p_values: &[f64]) -> Result<Vec<f64>, Error> {
    validate_p_values(p_values)?;
    let m = p_values.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]).then_with(|| a.cmp(&b)));

    let mut adjusted = vec![0.0; m];
    let mut running_max = 0.0_f64;
    for (k, &idx) in order.iter().enumerate() {
        let raw = normalize_zero(((m - k) as f64) * p_values[idx]);
        running_max = running_max.max(raw).min(1.0);
        adjusted[idx] = normalize_zero(running_max);
    }
    Ok(adjusted)
}

/// Computes Benjamini-Hochberg (1995) step-up false discovery rate (FDR)
/// adjusted q-values, preserving original input order, monotonicity in sorted
/// order, and exact invariance across tied p-values.
///
/// For sorted p-values `p_(1) <= ... <= p_(m)`, the adjusted q-values are
/// `q_(k) = min(1, min_{j >= k} (m / j) * p_(j))`.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if
/// `p_values` is empty or any entry is not finite or outside `[0, 1]`.
///
/// ```
/// use marketing::experiment::benjamini_hochberg_adjust;
///
/// let q = benjamini_hochberg_adjust(&[0.04, 0.01, 0.03, 0.20])?;
/// assert!((q[1] - 0.04).abs() < 1e-15);
/// assert!((q[2] - 0.05333333333333334).abs() < 1e-15);
/// assert!((q[0] - 0.05333333333333334).abs() < 1e-15);
/// assert!((q[3] - 0.20).abs() < 1e-15);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn benjamini_hochberg_adjust(p_values: &[f64]) -> Result<Vec<f64>, Error> {
    validate_p_values(p_values)?;
    let m = p_values.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p_values[a].total_cmp(&p_values[b]).then_with(|| a.cmp(&b)));

    let m_f = m as f64;
    let mut adjusted = vec![0.0; m];
    let mut running_min = 1.0_f64;
    for (k, &idx) in order.iter().enumerate().rev() {
        let rank = (k + 1) as f64;
        let raw = normalize_zero((m_f / rank) * p_values[idx]);
        running_min = running_min.min(raw);
        adjusted[idx] = normalize_zero(running_min);
    }
    Ok(adjusted)
}

// ===========================================================================
// 4. Power and sample size analysis
// ===========================================================================

/// Computes the two-sample normal-approximation sample size required to detect
/// an absolute difference `mde` from `baseline_rate` at two-sided significance
/// level `alpha`, target statistical `power`, and arm ratio
/// `allocation_ratio = n_treatment / n_control`. Background reference: Fleiss, Levin, and Paik
/// (2003, not opened); the formula below is this crate's.
///
/// Uses the pooled null standard error under `H_0` and the unpooled standard
/// error under `H_1`:
/// `n_control_exact = (z_{1 - alpha/2} * se_0 + z_power * se_1)^2 / mde^2`,
/// where `p2 = baseline_rate + mde`, `p_bar = (p1 + kappa * p2) / (1 + kappa)`,
/// `se_0 = sqrt(p_bar * (1 - p_bar) * (1 + 1 / kappa))`, and
/// `se_1 = sqrt(p1 * (1 - p1) + p2 * (1 - p2) / kappa)`.
/// Both positive (`mde > 0`) and negative (`mde < 0`) target shifts are
/// accepted as long as `0 < baseline_rate + mde < 1`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput):
///   `baseline_rate` outside `(0, 1)`, `mde == 0` or not finite,
///   `baseline_rate + mde` outside `(0, 1)`, `alpha` outside `(0, 1)`, `power`
///   outside `[0.5, 1)` or `<= alpha`, or `allocation_ratio <= 0`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): the required
///   sample size overflows `u64`.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::sample_size_proportions;
///
/// let ss = sample_size_proportions(0.10, 0.02, 0.05, 0.80, 1.0)?;
/// assert_eq!(ss.n_control, 3841);
/// assert_eq!(ss.n_treatment, 3841);
/// assert_eq!(ss.total, 7682);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn sample_size_proportions(
    baseline_rate: f64,
    mde: f64,
    alpha: f64,
    power: f64,
    allocation_ratio: f64,
) -> Result<SampleSize, Error> {
    validate_proportion_rate(baseline_rate)?;
    if !mde.is_finite() || mde == 0.0 {
        return Err(Error::invalid(
            "Minimum detectable effect must be finite and non-zero.",
        ));
    }
    let treatment_rate = baseline_rate + mde;
    if !treatment_rate.is_finite() || treatment_rate <= 0.0 || treatment_rate >= 1.0 {
        return Err(Error::invalid(
            "baseline_rate + mde must lie strictly between 0 and 1.",
        ));
    }
    validate_power_args(alpha, power, allocation_ratio)?;

    let z_alpha = normal_upper_quantile(0.5 * alpha)?;
    let z_beta = normal_quantile(power)?;
    let (se0, se1) = prop_power_se(baseline_rate, treatment_rate, allocation_ratio);
    let num = z_alpha * se0 + z_beta * se1;
    let ratio = num / mde;
    let n_control_exact = ratio * ratio;
    let n_treatment_exact = allocation_ratio * n_control_exact;

    build_sample_size(n_control_exact, n_treatment_exact)
}

/// Computes the two-sample normal-approximation sample size required to detect
/// an absolute mean difference `mde > 0` for a continuous metric with common
/// standard deviation `std_dev > 0`, two-sided significance level `alpha`,
/// target `power`, and arm ratio `allocation_ratio = n_treatment / n_control`. Background
/// reference: Cohen (1988, not opened); the formula below is this crate's.
///
/// Solves
/// `n_control_exact = ((z_{1 - alpha/2} + z_power) * std_dev / mde)^2 * (1 + 1 / allocation_ratio)`
/// and `n_treatment_exact = allocation_ratio * n_control_exact`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput):
///   `std_dev <= 0`, `mde <= 0`, `alpha` outside `(0, 1)`, `power` outside
///   `[0.5, 1)` or `<= alpha`, `allocation_ratio <= 0`, or any non-finite
///   argument.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): the required
///   sample size overflows `u64`.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::sample_size_means;
///
/// let ss = sample_size_means(10.0, 2.0, 0.05, 0.80, 1.0)?;
/// assert_eq!(ss.n_control, 393);
/// assert_eq!(ss.n_treatment, 393);
/// assert_eq!(ss.total, 786);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn sample_size_means(
    std_dev: f64,
    mde: f64,
    alpha: f64,
    power: f64,
    allocation_ratio: f64,
) -> Result<SampleSize, Error> {
    if !std_dev.is_finite() || std_dev <= 0.0 {
        return Err(Error::invalid(
            "Standard deviation must be finite and strictly positive.",
        ));
    }
    if !mde.is_finite() || mde <= 0.0 {
        return Err(Error::invalid(
            "Minimum detectable effect must be finite and strictly positive.",
        ));
    }
    validate_power_args(alpha, power, allocation_ratio)?;

    let z_alpha = normal_upper_quantile(0.5 * alpha)?;
    let z_beta = normal_quantile(power)?;
    let factor = ((z_alpha + z_beta) * std_dev) / mde;
    let base = factor * factor;
    let n_control_exact = base * (1.0 + 1.0 / allocation_ratio);
    let n_treatment_exact = base * (1.0 + allocation_ratio);

    build_sample_size(n_control_exact, n_treatment_exact)
}

/// Computes the estimated positive minimum detectable effect `mde > 0`
/// (`treatment_rate = baseline_rate + mde < 1`) achieved at sample sizes
/// `(n_control, n_treatment)`, two-sided significance level `alpha`, and
/// target `power`.
///
/// This solves the continuous equation behind [`sample_size_proportions`] under the
/// pooled-null / unpooled-alternative normal approximation equation:
/// `mde = (z_{1 - alpha/2} * se_0(p1, p1 + mde, kappa) + z_power * se_1(p1, p1 + mde, kappa)) / sqrt(n_control)`,
/// where `kappa = n_treatment / n_control`. Bisection ends at a computed zero, a midpoint
/// equal to an endpoint, width at most `1e-15 * max(hi, 1e-15)`, or 100 iterations.
/// Rounding the original sample sizes can change the recovered effect.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput):
///   `baseline_rate` outside `(0, 1)`, `n_control == 0`, `n_treatment == 0`,
///   `alpha` outside `(0, 1)`, or `power` outside `[0.5, 1)` or `<= alpha`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): the sample size
///   is too small to achieve `power` for any feasible treatment rate
///   `p2 < 1` above `baseline_rate`.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{
///     minimum_detectable_effect_proportions, sample_size_proportions,
/// };
///
/// let ss = sample_size_proportions(0.10, 0.02, 0.05, 0.80, 1.0)?;
/// let mde = minimum_detectable_effect_proportions(0.10, ss.n_control, ss.n_treatment, 0.05, 0.80)?;
/// assert!(mde <= 0.02 && (mde - 0.02).abs() < 1e-4);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn minimum_detectable_effect_proportions(
    baseline_rate: f64,
    n_control: u64,
    n_treatment: u64,
    alpha: f64,
    power: f64,
) -> Result<f64, Error> {
    validate_proportion_rate(baseline_rate)?;
    if n_control == 0 || n_treatment == 0 {
        return Err(Error::invalid("Sample sizes must be positive."));
    }
    let kappa = (n_treatment as f64) / (n_control as f64);
    validate_power_args(alpha, power, kappa)?;

    let z_alpha = normal_upper_quantile(0.5 * alpha)?;
    let z_beta = normal_quantile(power)?;
    let inv_sqrt_n = 1.0 / (n_control as f64).sqrt();

    let eval = |mde: f64| -> f64 {
        let p2 = baseline_rate + mde;
        let (se0, se1) = prop_power_se(baseline_rate, p2, kappa);
        mde - (z_alpha * se0 + z_beta * se1) * inv_sqrt_n
    };

    let hi_limit = 1.0 - baseline_rate;
    let f_hi = eval(hi_limit);
    if !f_hi.is_finite() || f_hi <= 0.0 {
        return Err(Error::out_of_range(
            "Sample size is too small to achieve target power for any feasible rate above baseline_rate.",
        ));
    }

    // f(0) < 0 and f(1 - baseline_rate) > 0; bisect to binary64 accuracy.
    let mut lo = 0.0_f64;
    let mut hi = hi_limit;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mid == lo || mid == hi {
            break;
        }
        let f_mid = eval(mid);
        if f_mid == 0.0 {
            return Ok(mid);
        } else if f_mid < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= 1e-15 * hi.max(1e-15) {
            break;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Computes the estimated positive minimum detectable effect `mde > 0` for a
/// continuous metric with common standard deviation `std_dev > 0` at sample
/// sizes `(n_control, n_treatment)`, two-sided significance level `alpha`, and
/// target `power`.
///
/// Closed-form inverse of the continuous equation behind [`sample_size_means`]:
/// `mde = (z_{1 - alpha/2} + z_power) * std_dev * sqrt(1 / n_control + 1 / n_treatment)`.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if the effect falls below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput):
///   `std_dev <= 0` or not finite, `n_control == 0`, `n_treatment == 0`,
///   `alpha` outside `(0, 1)`, or `power` outside `[0.5, 1)` or `<= alpha`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): the result
///   overflows binary64.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{minimum_detectable_effect_means, sample_size_means};
///
/// let ss = sample_size_means(10.0, 2.0, 0.05, 0.80, 1.0)?;
/// let mde = minimum_detectable_effect_means(10.0, ss.n_control, ss.n_treatment, 0.05, 0.80)?;
/// assert!(mde <= 2.0 && (mde - 2.0).abs() < 0.01);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn minimum_detectable_effect_means(
    std_dev: f64,
    n_control: u64,
    n_treatment: u64,
    alpha: f64,
    power: f64,
) -> Result<f64, Error> {
    if !std_dev.is_finite() || std_dev <= 0.0 {
        return Err(Error::invalid(
            "Standard deviation must be finite and strictly positive.",
        ));
    }
    if n_control == 0 || n_treatment == 0 {
        return Err(Error::invalid("Sample sizes must be positive."));
    }
    let kappa = (n_treatment as f64) / (n_control as f64);
    validate_power_args(alpha, power, kappa)?;

    let z_alpha = normal_upper_quantile(0.5 * alpha)?;
    let z_beta = normal_quantile(power)?;
    let factor =
        (z_alpha + z_beta) * (1.0 / (n_control as f64) + 1.0 / (n_treatment as f64)).sqrt();
    let mde = factor * std_dev;
    if mde < f64::MIN_POSITIVE {
        return Err(Error::below_normal_unvalued(
            "Minimum detectable effect is below the normal binary64 range.",
        ));
    }
    if !mde.is_finite() {
        return Err(Error::out_of_range(
            "Minimum detectable effect overflowed binary64.",
        ));
    }
    Ok(mde)
}

fn prop_power_se(p1: f64, p2: f64, kappa: f64) -> (f64, f64) {
    let p_bar = (p1 + kappa * p2) / (1.0 + kappa);
    let se0 = (p_bar * (1.0 - p_bar) * (1.0 + 1.0 / kappa))
        .max(0.0)
        .sqrt();
    let se1 = (p1 * (1.0 - p1) + p2 * (1.0 - p2) / kappa).max(0.0).sqrt();
    (se0, se1)
}

fn build_sample_size(n_control_exact: f64, n_treatment_exact: f64) -> Result<SampleSize, Error> {
    // 2^64 is the exact binary64 value of (u64::MAX as f64); reject >= 2^64.
    const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;
    if !n_control_exact.is_finite()
        || !n_treatment_exact.is_finite()
        || n_control_exact <= 0.0
        || n_treatment_exact <= 0.0
    {
        return Err(Error::out_of_range(
            "Required sample size is not finite or positive.",
        ));
    }
    let nc_ceil = n_control_exact.ceil().max(1.0);
    let nt_ceil = n_treatment_exact.ceil().max(1.0);
    if nc_ceil >= TWO_POW_64 || nt_ceil >= TWO_POW_64 {
        return Err(Error::out_of_range("Required sample size exceeds u64."));
    }
    let n_control = nc_ceil as u64;
    let n_treatment = nt_ceil as u64;
    let total = n_control
        .checked_add(n_treatment)
        .ok_or_else(|| Error::out_of_range("Total required sample size exceeds u64."))?;
    Ok(SampleSize {
        n_control,
        n_treatment,
        total,
        n_control_exact,
        n_treatment_exact,
    })
}

// ===========================================================================
// Multi-arm ANOVA and canonical 2x2 Difference-in-Differences
// ===========================================================================

/// Descriptive summary for a single group in [`anova_one_way`] or [`welch_anova`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AnovaGroupSummary {
    /// Number of observations in the group.
    pub n: usize,
    /// Sample mean of the group.
    pub mean: f64,
    /// Unbiased sample variance (`ddof = 1`) of the group.
    pub variance: f64,
}

/// Result of a classical Fisher (1925, not opened) one-way analysis of variance ([`anova_one_way`]).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OneWayAnovaResult {
    /// Number of groups `k`.
    pub num_groups: usize,
    /// Total number of observations `N = sum_j n_j`.
    pub total_n: usize,
    /// Overall grand mean across all observations.
    pub grand_mean: f64,
    /// Per-group sample size, mean, and unbiased sample variance.
    pub groups: Vec<AnovaGroupSummary>,
    /// Between-group sum of squares `SS_between = sum_j n_j * (ybar_j - ybar)^2`.
    pub ss_between: f64,
    /// Within-group (residual) sum of squares `SS_within = sum_j sum_i (y_{ji} - ybar_j)^2`.
    pub ss_within: f64,
    /// Total sum of squares `SS_total = SS_between + SS_within`.
    pub ss_total: f64,
    /// Between-group degrees of freedom `k - 1`.
    pub df_between: usize,
    /// Within-group degrees of freedom `N - k`.
    pub df_within: usize,
    /// Between-group mean square `MS_between = SS_between / (k - 1)`.
    pub ms_between: f64,
    /// Within-group mean square `MS_within = SS_within / (N - k)`.
    pub ms_within: f64,
    /// Omnibus F-statistic `F = MS_between / MS_within`.
    pub f_statistic: f64,
    /// Upper-tail F-distribution p-value `P(F_{k-1, N-k} >= F)`.
    pub p_value: f64,
    /// Variance-explained effect size `eta^2 = SS_between / SS_total`.
    pub eta_squared: f64,
    /// Less-biased variance-explained effect size, computed in this crate as
    /// `omega^2 = (SS_between - (k - 1) * MS_within) / (SS_total + MS_within)`
    /// (background reference: Hays 1963, not opened).
    /// May be negative when `F < 1`.
    pub omega_squared: f64,
}

/// Result of Welch's (1951, not opened) heteroskedastic one-way ANOVA ([`welch_anova`]).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WelchAnovaResult {
    /// Number of groups `k`.
    pub num_groups: usize,
    /// Total number of observations `N = sum_j n_j`.
    pub total_n: usize,
    /// Precision-weighted grand mean `ybar_w = (sum_j w_j * ybar_j) / (sum_j w_j)`
    /// with weights `w_j = n_j / s_j^2`.
    pub weighted_mean: f64,
    /// Per-group sample size, mean, and unbiased sample variance.
    pub groups: Vec<AnovaGroupSummary>,
    /// Welch F-test statistic.
    pub f_statistic: f64,
    /// Numerator degrees of freedom `k - 1`.
    pub df1: f64,
    /// Welch-Satterthwaite denominator degrees of freedom.
    pub df2: f64,
    /// Upper-tail F-distribution p-value `P(F_{df1, df2} >= F)`.
    pub p_value: f64,
}

/// Single observation in a canonical 2x2 difference-in-differences design
/// ([`difference_in_differences`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DidObservation {
    /// Observed continuous outcome `Y_i`.
    pub outcome: f64,
    /// `true` for the treated group (`D_i = 1`), `false` for control (`D_i = 0`).
    pub treated: bool,
    /// `true` for the post-treatment period (`Post_i = 1`), `false` for pre (`Post_i = 0`).
    pub post: bool,
    /// Optional cluster identifier (such as store, market, or panel unit ID), required
    /// when `se_method` is [`DidSeMethod::ClusterCr1`].
    pub cluster_id: Option<u64>,
}

/// Standard-error estimator for [`difference_in_differences`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DidSeMethod {
    /// MacKinnon and White (1985) HC2 heteroskedasticity-robust standard error
    /// (`Var_HC2 = sum_c s_c^2 / n_c`, `df = N - 4`).
    Hc2,
    /// Approximate jackknife HC3 heteroskedasticity-robust
    /// standard error (`Var_HC3 = sum_c s_c^2 / (n_c - 1)`, `df = N - 4`).
    Hc3,
    /// One-way cluster-robust CR1 standard error with small-sample adjustment
    /// `(G / (G - 1)) * ((N - 1) / (N - 4))` and `df = G - 1`
    /// (Bertrand, Duflo, and Mullainathan 2004).
    ClusterCr1,
}

/// Summary statistics for one cell of a canonical 2x2 difference-in-differences table.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DidCellSummary {
    /// Number of observations in the cell.
    pub n: usize,
    /// Sample mean of outcomes in the cell.
    pub mean: f64,
    /// Unbiased sample variance (`ddof = 1`) of outcomes in the cell.
    pub variance: f64,
}

/// Result of a canonical 2x2 difference-in-differences analysis
/// ([`difference_in_differences`]).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DidResult {
    /// Control group, pre-treatment cell (`treated = false, post = false`).
    pub control_pre: DidCellSummary,
    /// Control group, post-treatment cell (`treated = false, post = true`).
    pub control_post: DidCellSummary,
    /// Treated group, pre-treatment cell (`treated = true, post = false`).
    pub treated_pre: DidCellSummary,
    /// Treated group, post-treatment cell (`treated = true, post = true`).
    pub treated_post: DidCellSummary,
    /// Control group pre-to-post change `mean(control_post) - mean(control_pre)`.
    pub control_change: f64,
    /// Treated group pre-to-post change `mean(treated_post) - mean(treated_pre)`.
    pub treated_change: f64,
    /// Difference-in-differences treatment effect estimate `treated_change - control_change`.
    pub estimate: f64,
    /// Standard error of `estimate` under `se_method`.
    pub standard_error: f64,
    /// Student-t statistic `estimate / standard_error`.
    pub t_statistic: f64,
    /// Degrees of freedom (`N - 4` for HC2/HC3; `G - 1` for `ClusterCr1`).
    pub df: f64,
    /// Two-sided Student-t p-value `P(|T_df| >= |t_statistic|)`.
    pub p_value: f64,
    /// Nominal two-sided confidence level in `(0, 1)`.
    pub confidence: f64,
    /// Lower endpoint of the two-sided confidence interval for `estimate`.
    pub ci_lower: f64,
    /// Upper endpoint of the two-sided confidence interval for `estimate`.
    pub ci_upper: f64,
    /// Standard-error estimator used.
    pub se_method: DidSeMethod,
    /// Number of distinct clusters when `se_method == DidSeMethod::ClusterCr1`, else `None`.
    pub num_clusters: Option<usize>,
}

/// Classical Fisher (1925, not opened) one-way analysis of variance across two or more
/// independent groups, returning the F-test, upper-tail p-value,
/// `eta^2`, and Hays (1963, not opened) `omega^2`.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive sample variance falls below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): fewer than 2
///   groups, any group with fewer than 2 observations, or any non-finite value.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): pooled
///   within-group sum of squares is zero (`MS_within == 0`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate
///   statistics overflow binary64.
/// - [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent): the
///   incomplete-beta continued fraction for the F-distribution tail fails to converge.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::anova_one_way;
///
/// let a = [10.0, 11.0, 12.0, 10.5];
/// let b = [14.0, 15.0, 13.5, 14.5];
/// let c = [18.0, 19.0, 17.5, 18.5];
/// let res = anova_one_way(&[&a, &b, &c])?;
/// assert_eq!(res.df_between, 2);
/// assert_eq!(res.df_within, 9);
/// assert!(res.f_statistic > 50.0 && res.p_value < 1e-4);
/// assert!(res.eta_squared > 0.9 && res.omega_squared > 0.85);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn anova_one_way(groups: &[&[f64]]) -> Result<OneWayAnovaResult, Error> {
    if groups.len() < 2 {
        return Err(Error::invalid("One-way ANOVA requires at least 2 groups."));
    }

    let mut summaries = Vec::with_capacity(groups.len());
    let mut corrections = Vec::with_capacity(groups.len());
    let mut total_n: usize = 0;
    let mut ss_within = 0.0_f64;

    for &g in groups {
        validate_sample(g)?;
        let (mean, ss, variance, correction) = mean_ss_and_variance(g)?;
        corrections.push(correction);
        total_n = total_n
            .checked_add(g.len())
            .ok_or_else(|| Error::out_of_range("Total sample size overflowed usize."))?;
        ss_within += ss;
        if !ss_within.is_finite() {
            return Err(Error::out_of_range(
                "Within-group sum of squares overflowed binary64.",
            ));
        }
        summaries.push(AnovaGroupSummary {
            n: g.len(),
            mean,
            variance,
        });
    }

    let num_groups = summaries.len();
    let df_between = num_groups - 1;
    let df_within = total_n - num_groups;

    // Shift-invariant grand mean and between-group sum of squares.
    let anchor = summaries[0].mean;
    let mut weighted_offset_num = 0.0_f64;
    for (s, &correction) in summaries.iter().zip(&corrections) {
        weighted_offset_num += (s.n as f64) * ((s.mean - anchor) + correction);
    }
    let grand_offset = weighted_offset_num / (total_n as f64);
    let grand_mean = anchor + grand_offset;
    if !grand_offset.is_finite() || !grand_mean.is_finite() {
        return Err(Error::out_of_range(
            "Grand mean overflowed binary64 in one-way ANOVA.",
        ));
    }

    let mut ss_between = 0.0_f64;
    for (s, &correction) in summaries.iter().zip(&corrections) {
        let diff = ((s.mean - anchor) + correction) - grand_offset;
        ss_between += (s.n as f64) * diff * diff;
    }
    let ss_total = ss_between + ss_within;
    if !ss_between.is_finite() || !ss_total.is_finite() {
        return Err(Error::out_of_range(
            "Between-group sum of squares overflowed binary64.",
        ));
    }

    if ss_within <= 0.0 {
        return Err(Error::not_identified(
            "One-way ANOVA requires positive pooled within-group variance.",
        ));
    }

    let ms_between = ss_between / (df_between as f64);
    let ms_within = ss_within / (df_within as f64);
    let f_statistic = normalize_zero(ms_between / ms_within);
    if !f_statistic.is_finite() {
        return Err(Error::out_of_range(
            "One-way ANOVA F-statistic overflowed binary64.",
        ));
    }

    let p_value = f_upper_tail_p_value(f_statistic, df_between as f64, df_within as f64)?;
    let eta_squared = (ss_between / ss_total).clamp(0.0, 1.0);
    let omega_num = ss_between - (df_between as f64) * ms_within;
    let omega_den = ss_total + ms_within;
    let omega_squared = normalize_zero(omega_num / omega_den);

    Ok(OneWayAnovaResult {
        num_groups,
        total_n,
        grand_mean,
        groups: summaries,
        ss_between,
        ss_within,
        ss_total,
        df_between,
        df_within,
        ms_between,
        ms_within,
        f_statistic,
        p_value,
        eta_squared,
        omega_squared,
    })
}

/// Welch's (1951, not opened) heteroskedastic one-way ANOVA across two or more independent
/// groups with unequal population variances.
///
/// In real arithmetic for `k = 2` groups, `f_statistic` equals the square of the Welch two-sample
/// t-statistic ([`welch_t_test`]), `df2` equals the Welch-Satterthwaite degrees
/// of freedom, and `p_value` equals the two-sided Welch t-test p-value.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive sample variance falls below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): fewer than 2
///   groups, any group with fewer than 2 observations, or any non-finite value.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): any group
///   has zero sample variance (`s_j^2 == 0`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate
///   statistics overflow binary64.
/// - [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent): the
///   incomplete-beta continued fraction for the F-distribution tail fails to converge.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{welch_anova, welch_t_test};
///
/// let g0 = [10.0, 10.5, 11.0, 9.5, 10.2];
/// let g1 = [12.0, 15.0, 9.0, 18.0, 14.0, 16.0];
/// let wa = welch_anova(&[&g0, &g1])?;
/// let wt = welch_t_test(&g0, &g1, 0.95)?;
/// assert!((wa.f_statistic - wt.t_statistic * wt.t_statistic).abs() < 1e-11);
/// assert!((wa.df2 - wt.df).abs() < 1e-11);
/// assert!((wa.p_value - wt.p_value).abs() < 1e-11);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn welch_anova(groups: &[&[f64]]) -> Result<WelchAnovaResult, Error> {
    if groups.len() < 2 {
        return Err(Error::invalid("Welch ANOVA requires at least 2 groups."));
    }

    let mut summaries = Vec::with_capacity(groups.len());
    let mut corrections = Vec::with_capacity(groups.len());
    let mut var_means = Vec::with_capacity(groups.len());
    let mut total_n: usize = 0;

    for &g in groups {
        validate_sample(g)?;
        let (mean, _, variance, correction) = mean_ss_and_variance(g)?;
        corrections.push(correction);
        if variance <= 0.0 {
            return Err(Error::not_identified(
                "Welch ANOVA requires positive sample variance in every group.",
            ));
        }
        let var_mean = variance / (g.len() as f64);
        if !var_mean.is_finite() || var_mean <= 0.0 {
            return Err(Error::out_of_range(
                "Group mean variance underflowed or overflowed binary64.",
            ));
        }
        total_n = total_n
            .checked_add(g.len())
            .ok_or_else(|| Error::out_of_range("Total sample size overflowed usize."))?;
        summaries.push(AnovaGroupSummary {
            n: g.len(),
            mean,
            variance,
        });
        var_means.push(var_mean);
    }

    let k = summaries.len();
    let k_f = k as f64;
    let df1 = (k - 1) as f64;

    // Normalize inverse-variance weights relative to min(s_j^2 / n_j) to prevent
    // overflow or underflow when variances have extreme scale.
    let min_var_mean = var_means.iter().copied().fold(f64::INFINITY, f64::min);
    let rel_weights: Vec<f64> = var_means.iter().map(|&vm| min_var_mean / vm).collect();
    let rel_weight_sum: f64 = rel_weights.iter().sum();

    let anchor = summaries[0].mean;
    let mut weighted_offset = 0.0_f64;
    for ((s, &rw), &correction) in summaries.iter().zip(rel_weights.iter()).zip(&corrections) {
        weighted_offset += (rw / rel_weight_sum) * ((s.mean - anchor) + correction);
    }
    let weighted_mean = anchor + weighted_offset;
    if !weighted_offset.is_finite() || !weighted_mean.is_finite() {
        return Err(Error::out_of_range(
            "Welch ANOVA weighted mean overflowed binary64.",
        ));
    }

    let mut sum_scaled_sq = 0.0_f64;
    for ((s, &vm), &correction) in summaries.iter().zip(var_means.iter()).zip(&corrections) {
        let diff = ((s.mean - anchor) + correction) - weighted_offset;
        let u = diff / vm.sqrt();
        sum_scaled_sq += u * u;
    }
    if !sum_scaled_sq.is_finite() {
        return Err(Error::out_of_range(
            "Welch ANOVA numerator overflowed binary64.",
        ));
    }

    // Cancellation-free 1 - w_j / W = (sum_{m != j} rel_w_m) / rel_weight_sum.
    let mut lambda_sum = 0.0_f64;
    for (j, summary) in summaries.iter().enumerate() {
        let mut other_sum = 0.0_f64;
        for (m, &rw) in rel_weights.iter().enumerate() {
            if m != j {
                other_sum += rw;
            }
        }
        let one_minus_p = other_sum / rel_weight_sum;
        lambda_sum += (one_minus_p * one_minus_p) / ((summary.n - 1) as f64);
    }
    let lambda = (3.0 / (k_f * k_f - 1.0)) * lambda_sum;
    if !lambda.is_finite() || lambda <= 0.0 {
        return Err(Error::out_of_range(
            "Welch ANOVA heterogeneity factor is not finite and positive.",
        ));
    }

    let denom = 1.0 + (2.0 * (k - 2) as f64 / 3.0) * lambda;
    let f_statistic = normalize_zero((sum_scaled_sq / df1) / denom);
    let df2 = 1.0 / lambda;
    if !f_statistic.is_finite() || !df2.is_finite() {
        return Err(Error::out_of_range(
            "Welch ANOVA F-statistic or degrees of freedom overflowed binary64.",
        ));
    }

    let p_value = f_upper_tail_p_value(f_statistic, df1, df2)?;

    Ok(WelchAnovaResult {
        num_groups: k,
        total_n,
        weighted_mean,
        groups: summaries,
        f_statistic,
        df1,
        df2,
        p_value,
    })
}

/// Estimates the canonical 2x2 difference-in-differences treatment effect
/// `tau = (mean(Y_11) - mean(Y_10)) - (mean(Y_01) - mean(Y_00))` with HC2
/// (MacKinnon and White 1985), approximate jackknife HC3, or one-way CR1 cluster-robust standard errors (Bertrand,
/// Duflo, and Mullainathan 2004).
///
/// The canonical 2x2 specification is equivalent to the saturated four-cell
/// regression `Y = beta_0 + beta_1 * D + beta_2 * Post + tau * (D * Post) + eps`.
/// Under [`DidSeMethod::Hc2`] and [`DidSeMethod::Hc3`], inference uses Student-t
/// with `df = N - 4`. Under [`DidSeMethod::ClusterCr1`], residuals are aggregated
/// within each `cluster_id` with small-sample adjustment
/// `(G / (G - 1)) * ((N - 1) / (N - 4))` and Student-t inference with `df = G - 1`.
///
/// # Errors
///
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) if a positive sample variance falls below the normal binary64 range.
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `confidence`
///   outside `(0, 1)`, any non-finite outcome, fewer than 2 observations in any
///   of the four `(treated, post)` cells, missing `cluster_id` when
///   `se_method == DidSeMethod::ClusterCr1`, or fewer than 2 distinct clusters
///   for `ClusterCr1`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): estimated
///   standard error is zero.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate
///   statistics overflow binary64.
/// - [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent): the
///   incomplete-beta continued fraction for the Student-t tail fails to converge.
///
/// A numerical failure in the quantile or tail calculation gives `InsufficientPrecision`.
///
/// # Examples
///
/// ```
/// use marketing::experiment::{DidObservation, DidSeMethod, difference_in_differences};
///
/// let obs = vec![
///     // Control pre (clusters 1..=3)
///     DidObservation { outcome: 10.0, treated: false, post: false, cluster_id: Some(1) },
///     DidObservation { outcome: 12.0, treated: false, post: false, cluster_id: Some(2) },
///     DidObservation { outcome: 11.0, treated: false, post: false, cluster_id: Some(3) },
///     // Control post
///     DidObservation { outcome: 11.0, treated: false, post: true, cluster_id: Some(1) },
///     DidObservation { outcome: 13.0, treated: false, post: true, cluster_id: Some(2) },
///     DidObservation { outcome: 12.0, treated: false, post: true, cluster_id: Some(3) },
///     // Treated pre (clusters 4..=6)
///     DidObservation { outcome: 15.0, treated: true, post: false, cluster_id: Some(4) },
///     DidObservation { outcome: 17.0, treated: true, post: false, cluster_id: Some(5) },
///     DidObservation { outcome: 16.0, treated: true, post: false, cluster_id: Some(6) },
///     // Treated post (+5 lift above the +1 common trend)
///     DidObservation { outcome: 21.0, treated: true, post: true, cluster_id: Some(4) },
///     DidObservation { outcome: 23.0, treated: true, post: true, cluster_id: Some(5) },
///     DidObservation { outcome: 22.0, treated: true, post: true, cluster_id: Some(6) },
/// ];
/// let res = difference_in_differences(&obs, DidSeMethod::Hc2, 0.95)?;
/// assert!((res.estimate - 5.0).abs() < 1e-12);
/// assert!(res.p_value < 0.01);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn difference_in_differences(
    observations: &[DidObservation],
    se_method: DidSeMethod,
    confidence: f64,
) -> Result<DidResult, Error> {
    validate_confidence(confidence)?;

    let mut c_pre = Vec::new();
    let mut c_post = Vec::new();
    let mut t_pre = Vec::new();
    let mut t_post = Vec::new();

    for obs in observations {
        if !obs.outcome.is_finite() {
            return Err(Error::invalid("All DiD outcome values must be finite."));
        }
        if se_method == DidSeMethod::ClusterCr1 && obs.cluster_id.is_none() {
            return Err(Error::invalid(
                "Every DiD observation must include a cluster_id when using ClusterCr1.",
            ));
        }
        match (obs.treated, obs.post) {
            (false, false) => c_pre.push(obs.outcome),
            (false, true) => c_post.push(obs.outcome),
            (true, false) => t_pre.push(obs.outcome),
            (true, true) => t_post.push(obs.outcome),
        }
    }

    if c_pre.len() < 2 || c_post.len() < 2 || t_pre.len() < 2 || t_post.len() < 2 {
        return Err(Error::invalid(
            "Each of the four (treated, post) DiD cells must contain at least 2 observations.",
        ));
    }

    let (m00, _, v00, e00) = mean_ss_and_variance(&c_pre)?;
    let (m01, _, v01, e01) = mean_ss_and_variance(&c_post)?;
    let (m10, _, v10, e10) = mean_ss_and_variance(&t_pre)?;
    let (m11, _, v11, e11) = mean_ss_and_variance(&t_post)?;

    let control_pre = DidCellSummary {
        n: c_pre.len(),
        mean: m00,
        variance: v00,
    };
    let control_post = DidCellSummary {
        n: c_post.len(),
        mean: m01,
        variance: v01,
    };
    let treated_pre = DidCellSummary {
        n: t_pre.len(),
        mean: m10,
        variance: v10,
    };
    let treated_post = DidCellSummary {
        n: t_post.len(),
        mean: m11,
        variance: v11,
    };

    let control_change = normalize_zero((m01 - m00) + (e01 - e00));
    let treated_change = normalize_zero((m11 - m10) + (e11 - e10));
    let estimate = normalize_zero(treated_change - control_change);
    if !control_change.is_finite() || !treated_change.is_finite() || !estimate.is_finite() {
        return Err(Error::out_of_range(
            "Difference-in-differences estimate overflowed binary64.",
        ));
    }

    let n_total = observations.len();
    let (variance, df, num_clusters) = match se_method {
        DidSeMethod::Hc2 => {
            let var = v00 / (c_pre.len() as f64)
                + v01 / (c_post.len() as f64)
                + v10 / (t_pre.len() as f64)
                + v11 / (t_post.len() as f64);
            (var, (n_total - 4) as f64, None)
        }
        DidSeMethod::Hc3 => {
            let var = v00 / ((c_pre.len() - 1) as f64)
                + v01 / ((c_post.len() - 1) as f64)
                + v10 / ((t_pre.len() - 1) as f64)
                + v11 / ((t_post.len() - 1) as f64);
            (var, (n_total - 4) as f64, None)
        }
        DidSeMethod::ClusterCr1 => {
            let w00 = 1.0 / (c_pre.len() as f64);
            let w01 = -1.0 / (c_post.len() as f64);
            let w10 = -1.0 / (t_pre.len() as f64);
            let w11 = 1.0 / (t_post.len() as f64);
            let cell_slices: [&[f64]; 4] = [&c_pre, &c_post, &t_pre, &t_post];
            let cell_means = [m00, m01, m10, m11];
            let corrections = [e00, e01, e10, e11];
            let cell_weights = [w00, w01, w10, w11];
            let cell_ns = [c_pre.len(), c_post.len(), t_pre.len(), t_post.len()];
            let mut per_cluster: BTreeMap<u64, [Vec<f64>; 4]> = BTreeMap::new();
            for obs in observations {
                let cid = obs.cluster_id.expect("checked above");
                let idx = usize::from(obs.treated) * 2 + usize::from(obs.post);
                per_cluster.entry(cid).or_default()[idx].push(obs.outcome);
            }
            let g = per_cluster.len();
            if g < 2 {
                return Err(Error::invalid(
                    "Cluster-robust DiD standard errors require at least 2 distinct clusters.",
                ));
            }
            let mut sum_sq = 0.0_f64;
            for cells in per_cluster.values() {
                let mut score = 0.0_f64;
                let mut comp = 0.0_f64;
                let mut abs_scale = 0.0_f64;
                let mut has_split_cell = false;
                for k in 0..4 {
                    let count = cells[k].len();
                    if count == 0 || count == cell_ns[k] {
                        // Cluster contains none or all observations in cell k, so its
                        // within-cell sum of residuals is mathematically zero.
                        continue;
                    }
                    has_split_cell = true;
                    let w = cell_weights[k];
                    let mean_k = cell_means[k];
                    for &y in &cells[k] {
                        let term = w * ((y - mean_k) - corrections[k]);
                        abs_scale += w.abs() * (y.abs() + mean_k.abs());
                        let next = score + term;
                        if score.abs() >= term.abs() {
                            comp += (score - next) + term;
                        } else {
                            comp += (term - next) + score;
                        }
                        score = next;
                    }
                }
                let mut total_score = score + comp;
                if has_split_cell
                    && abs_scale > 0.0
                    && total_score.abs() <= 64.0 * (n_total as f64) * f64::EPSILON * abs_scale
                    && did_cluster_score_is_exact_zero(cells, &cell_slices)
                {
                    total_score = 0.0;
                }
                sum_sq += total_score * total_score;
            }
            let g_f = g as f64;
            let n_f = n_total as f64;
            let dof_adj = (g_f / (g_f - 1.0)) * ((n_f - 1.0) / (n_f - 4.0));
            (dof_adj * sum_sq, g_f - 1.0, Some(g))
        }
    };

    if !variance.is_finite() {
        return Err(Error::out_of_range(
            "Difference-in-differences variance overflowed binary64.",
        ));
    }
    if variance <= 0.0 {
        return Err(Error::not_identified(
            "Difference-in-differences standard error is zero; inference is not identified.",
        ));
    }

    let standard_error = variance.sqrt();
    let t_statistic = normalize_zero(estimate / standard_error);
    if !t_statistic.is_finite() {
        return Err(Error::out_of_range(
            "Difference-in-differences t-statistic overflowed binary64.",
        ));
    }
    let p_value = student_t_two_sided_p_value(t_statistic, df)?;
    let t_crit = student_t_central_quantile(confidence, df)?;
    let margin = t_crit * standard_error;
    let ci_lower = estimate - margin;
    let ci_upper = estimate + margin;
    if !ci_lower.is_finite() || !ci_upper.is_finite() {
        return Err(Error::out_of_range(
            "Difference-in-differences confidence interval overflowed binary64.",
        ));
    }

    Ok(DidResult {
        control_pre,
        control_post,
        treated_pre,
        treated_post,
        control_change,
        treated_change,
        estimate,
        standard_error,
        t_statistic,
        df,
        p_value,
        confidence,
        ci_lower,
        ci_upper,
        se_method,
        num_clusters,
    })
}

// ===========================================================================
// Validation and numerically stable descriptive statistics
// ===========================================================================

fn validate_confidence(confidence: f64) -> Result<(), Error> {
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(Error::invalid(
            "Confidence level must be finite and strictly between 0 and 1.",
        ));
    }
    Ok(())
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn validate_proportion_rate(rate: f64) -> Result<(), Error> {
    if !rate.is_finite() || rate <= 0.0 || rate >= 1.0 {
        return Err(Error::invalid(
            "Baseline rate must be finite and strictly between 0 and 1.",
        ));
    }
    Ok(())
}

fn validate_power_args(alpha: f64, power: f64, allocation_ratio: f64) -> Result<(), Error> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(Error::invalid(
            "Significance level alpha must be finite and strictly between 0 and 1.",
        ));
    }
    if !power.is_finite() || power < 0.5 || power <= alpha || power >= 1.0 {
        return Err(Error::invalid(
            "Statistical power must be finite, at least 0.5, strictly greater than alpha, and less than 1.",
        ));
    }
    if !allocation_ratio.is_finite() || allocation_ratio <= 0.0 {
        return Err(Error::invalid(
            "Allocation ratio must be finite and strictly positive.",
        ));
    }
    Ok(())
}

fn validate_p_values(p_values: &[f64]) -> Result<(), Error> {
    if p_values.is_empty() {
        return Err(Error::invalid("p_values must not be empty."));
    }
    for &p in p_values {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(Error::invalid("All p-values must be finite and in [0, 1]."));
        }
    }
    Ok(())
}

fn validate_sample(values: &[f64]) -> Result<(), Error> {
    if values.len() < 2 {
        return Err(Error::invalid(
            "Each arm must contain at least 2 observations.",
        ));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("All observations must be finite."));
    }
    Ok(())
}

fn compensated_mean(values: &[f64]) -> Result<f64, Error> {
    let n = values.len() as f64;
    let mut sum = 0.0;
    for &v in values {
        sum += v;
    }
    let mut mean = sum / n;
    if !mean.is_finite() {
        // Fallback running mean to avoid sum overflow on large-magnitude inputs.
        mean = 0.0;
        for (i, &v) in values.iter().enumerate() {
            mean += (v - mean) / ((i + 1) as f64);
        }
        if !mean.is_finite() {
            return Err(Error::out_of_range("Sample mean overflowed binary64."));
        }
    }
    let mut corr = 0.0;
    for &v in values {
        corr += v - mean;
    }
    let refined = mean + corr / n;
    if !refined.is_finite() {
        return Err(Error::out_of_range("Sample mean overflowed binary64."));
    }
    Ok(refined)
}

fn compensated_mean_two(a: &[f64], b: &[f64]) -> Result<f64, Error> {
    let n = (a.len() + b.len()) as f64;
    let mut sum = 0.0;
    for &v in a.iter().chain(b.iter()) {
        sum += v;
    }
    let mut mean = sum / n;
    if !mean.is_finite() {
        mean = 0.0;
        for (i, &v) in a.iter().chain(b.iter()).enumerate() {
            mean += (v - mean) / ((i + 1) as f64);
        }
        if !mean.is_finite() {
            return Err(Error::out_of_range("Pooled mean overflowed binary64."));
        }
    }
    let mut corr = 0.0;
    for &v in a.iter().chain(b.iter()) {
        corr += v - mean;
    }
    let refined = mean + corr / n;
    if !refined.is_finite() {
        return Err(Error::out_of_range("Pooled mean overflowed binary64."));
    }
    Ok(refined)
}

// Keep the low part of each mean for contrasts and residuals. The reported
// means alone may lose an entire group difference at a large common offset.
fn mean_ss_and_variance(values: &[f64]) -> Result<(f64, f64, f64, f64), Error> {
    let mean = compensated_mean(values)?;
    let correction = values.iter().map(|&v| v - mean).sum::<f64>() / values.len() as f64;
    let mut ss = 0.0;
    for &v in values {
        let d = (v - mean) - correction;
        ss += d * d;
    }
    if !ss.is_finite() {
        return Err(Error::out_of_range("Sample variance overflowed binary64."));
    }
    let var = ss / ((values.len() - 1) as f64);
    // The result exposes each variance in the original units. A rescaled
    // test statistic alone would still leave an unreliable variance.
    if var < f64::MIN_POSITIVE && values.iter().any(|&v| v != values[0]) {
        return Err(Error::below_normal_unvalued(
            "Sample variance is below the normal binary64 range.",
        ));
    }
    Ok((mean, ss, var, correction))
}

fn add_scaled_f64(pos: &mut [u64; 42], neg: &mut [u64; 42], v: f64, mult: u128, mult_neg: bool) {
    if mult == 0 {
        return;
    }
    let bits = v.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (v_neg, mant, exp) = if raw_exp == 0 {
        (bits >> 63 == 1, frac, -1074)
    } else {
        (bits >> 63 == 1, frac | (1u64 << 52), raw_exp - 1075)
    };
    if mant == 0 {
        return;
    }
    let m128 = u128::from(mant);
    let lo = m128 * u128::from(mult as u64);
    let hi = m128 * u128::from((mult >> 64) as u64);
    let w0 = lo as u64;
    let (w1, c1) = ((lo >> 64) as u64).overflowing_add(hi as u64);
    let w2 = ((hi >> 64) as u64) + u64::from(c1);

    let shift = usize::try_from(exp + 1074).expect("finite binary64 exponent in range");
    let limb = shift / 64;
    let bit = shift % 64;
    let words = if bit == 0 {
        [w0, w1, w2, 0]
    } else {
        [
            w0 << bit,
            (w1 << bit) | (w0 >> (64 - bit)),
            (w2 << bit) | (w1 >> (64 - bit)),
            w2 >> (64 - bit),
        ]
    };
    let target = if v_neg != mult_neg { neg } else { pos };
    let mut carry = 0u64;
    for (off, word) in words.iter().enumerate() {
        let (s1, c1) = target[limb + off].overflowing_add(*word);
        let (s2, c2) = s1.overflowing_add(carry);
        target[limb + off] = s2;
        carry = u64::from(c1) + u64::from(c2);
    }
    let mut idx = limb + 4;
    while carry != 0 {
        let (s, c) = target[idx].overflowing_add(carry);
        target[idx] = s;
        carry = u64::from(c);
        idx += 1;
    }
}

fn did_cluster_score_is_exact_zero(cells: &[Vec<f64>; 4], cell_slices: &[&[f64]; 4]) -> bool {
    let mut common = 1_u128;
    for k in 0..4 {
        let count = cells[k].len();
        let n_k = cell_slices[k].len();
        if count > 0 && count < n_k {
            let Some(n_sq) = (n_k as u128).checked_mul(n_k as u128) else {
                return false;
            };
            let Some(next) = common.checked_mul(n_sq) else {
                return false;
            };
            common = next;
        }
    }
    let mut pos = [0_u64; 42];
    let mut neg = [0_u64; 42];
    for k in 0..4 {
        let count = cells[k].len();
        let n_k = cell_slices[k].len();
        if count == 0 || count == n_k {
            continue;
        }
        let n_k_u = n_k as u128;
        let rest = common / (n_k_u * n_k_u);
        let Some(mult_in) = rest.checked_mul(n_k_u) else {
            return false;
        };
        let Some(mult_all) = rest.checked_mul(count as u128) else {
            return false;
        };
        let cell_neg = k == 1 || k == 2;
        for &y in &cells[k] {
            add_scaled_f64(&mut pos, &mut neg, y, mult_in, cell_neg);
        }
        for &y in cell_slices[k] {
            add_scaled_f64(&mut pos, &mut neg, y, mult_all, !cell_neg);
        }
    }
    pos == neg
}

// ===========================================================================
// Pure-std special functions: Normal, Chi-square, Student-t, and Snedecor-F
// ===========================================================================

/// Error function `erf(x)` for `x >= 0` in pure `std` without cancellation near `0`.
fn erf_nonnegative(x: f64) -> f64 {
    debug_assert!(x >= 0.0 && x.is_finite());
    if x == 0.0 {
        return 0.0;
    }
    if x <= 1.25 {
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
        (FRAC_2_SQRT_PI * (-x2).exp() * total).clamp(0.0, 1.0)
    } else {
        (1.0 - erfc_nonnegative(x)).clamp(0.0, 1.0)
    }
}

/// Complementary error function `erfc(x)` for `x >= 0` in pure `std`.
fn erfc_nonnegative(x: f64) -> f64 {
    debug_assert!(x >= 0.0 && x.is_finite());
    if x == 0.0 {
        return 1.0;
    }
    if x > 28.0 {
        return 0.0;
    }
    let inv_sqrt_pi = FRAC_2_SQRT_PI * 0.5;
    if x <= 1.25 {
        (1.0 - erf_nonnegative(x)).max(0.0)
    } else {
        // Laplace continued fraction for erfc(x) via modified Lentz evaluation.
        const TINY: f64 = 1e-300;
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
        ((-x * x).exp() * inv_sqrt_pi / f).max(0.0)
    }
}

/// Two-sided standard normal p-value `P(|Z| >= |z|) = erfc(|z| / sqrt(2))`.
fn normal_two_sided_p_value(z: f64) -> f64 {
    if z.is_infinite() {
        return 0.0;
    }
    erfc_nonnegative(z.abs() * FRAC_1_SQRT_2)
}

/// Standard normal density `phi(z) = exp(-z^2 / 2) / sqrt(2 * pi)`.
fn normal_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Standard normal upper-tail quantile `Phi^{-1}(1 - tail)` for `tail in (0, 1)`.
fn normal_upper_quantile(tail: f64) -> Result<f64, Error> {
    if !tail.is_finite() || tail <= 0.0 || tail >= 1.0 {
        return Err(Error::invalid(
            "Normal tail probability must be finite and strictly inside (0, 1).",
        ));
    }
    if tail == 0.5 {
        return Ok(0.0);
    }
    if tail > 0.5 {
        return Ok(-normal_upper_quantile(1.0 - tail)?);
    }

    // Acklam's minimax rational approximation as initial guess (~1e-9 accuracy).
    let mut z = acklam_upper_quantile(tail);
    // Two Halley iterations on f(z) = 0.5 * erfc(z / sqrt(2)) - tail
    // refine to full IEEE 754 binary64 precision.
    for _ in 0..3 {
        let sf = 0.5 * erfc_nonnegative(z * FRAC_1_SQRT_2);
        let pdf = normal_pdf(z);
        if pdf == 0.0 {
            break;
        }
        let u = (sf - tail) / (-pdf);
        let step = u / (1.0 + 0.5 * z * u);
        if !step.is_finite() {
            break;
        }
        z -= step;
        if step.abs() <= 1e-15 * z.abs().max(1.0) {
            break;
        }
    }
    if !z.is_finite() {
        return Err(Error::precision(
            "Normal quantile did not converge to a finite value.",
        ));
    }
    Ok(z)
}

/// Standard normal quantile `Phi^{-1}(p)` for `p in (0, 1)`.
fn normal_quantile(p: f64) -> Result<f64, Error> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(Error::invalid(
            "Normal probability must be finite and strictly inside (0, 1).",
        ));
    }
    if p >= 0.5 {
        normal_upper_quantile(1.0 - p)
    } else {
        Ok(-normal_upper_quantile(p)?)
    }
}

/// Central two-sided standard normal quantile `z > 0` satisfying
/// `P(|Z| <= z) = confidence` for `confidence in (0, 1)` without cancellation
/// for arbitrarily small `confidence`.
fn normal_central_quantile(confidence: f64) -> Result<f64, Error> {
    validate_confidence(confidence)?;
    if confidence >= 0.5 {
        return normal_upper_quantile(0.5 * (1.0 - confidence));
    }
    // sqrt(pi / 2)
    const SQRT_FRAC_PI_2: f64 = 1.253_314_137_315_500_3;
    let u = SQRT_FRAC_PI_2 * confidence;
    if confidence <= 1e-4 {
        let u2 = u * u;
        return Ok(u * (1.0 + u2 * (1.0 / 6.0 + u2 * (7.0 / 120.0 + u2 * (127.0 / 5040.0)))));
    }
    let mut z = acklam_upper_quantile(0.5 * (1.0 - confidence));
    for _ in 0..4 {
        let f = erf_nonnegative(z * FRAC_1_SQRT_2) - confidence;
        let fp = 2.0 * normal_pdf(z);
        if fp == 0.0 {
            break;
        }
        let step_n = f / fp;
        let step = step_n / (1.0 + 0.5 * z * step_n);
        if !step.is_finite() {
            break;
        }
        z -= step;
        if step.abs() <= 1e-15 * z.abs().max(1.0) {
            break;
        }
    }
    if !z.is_finite() || z < 0.0 {
        return Err(Error::precision(
            "Normal central quantile did not converge to a finite value.",
        ));
    }
    Ok(z)
}

/// Acklam rational approximation for `Phi^{-1}(1 - tail)` with `0 < tail <= 0.5`.
#[allow(clippy::excessive_precision)]
fn acklam_upper_quantile(tail: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    const P_LOW: f64 = 0.02425;

    if tail < P_LOW {
        let q = (-2.0 * tail.ln()).sqrt();
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        -num / den
    } else {
        let q = 0.5 - tail;
        let r = q * q;
        let num = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q;
        let den = ((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0;
        num / den
    }
}

/// Stirling remainder `ln(Gamma(x)) - ((x - 0.5) * ln(x) - x + 0.5 * ln(2*pi))`
/// for `x >= 10.0` (absolute series truncation error below binary64 epsilon).
fn stirling_remainder(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    // B_{2k} / (2k * (2k - 1)) for k = 1..=7
    const C1: f64 = 1.0 / 12.0;
    const C2: f64 = -1.0 / 360.0;
    const C3: f64 = 1.0 / 1260.0;
    const C4: f64 = -1.0 / 1680.0;
    const C5: f64 = 1.0 / 1188.0;
    const C6: f64 = -691.0 / 360_360.0;
    const C7: f64 = 1.0 / 156.0;
    inv * (C1 + inv2 * (C2 + inv2 * (C3 + inv2 * (C4 + inv2 * (C5 + inv2 * (C6 + inv2 * C7))))))
}

/// Natural logarithm of the Gamma function `ln(Gamma(x))` for `x > 0` in pure `std`.
fn ln_gamma(x: f64) -> f64 {
    debug_assert!(x > 0.0 && x.is_finite());
    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
    if x >= 12.0 {
        return (x - 0.5) * x.ln() - x + HALF_LN_2PI + stirling_remainder(x);
    }
    // Lanczos approximation (g = 7, 9-term double-precision coefficients).
    const G: f64 = 7.0;
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut acc = P[0];
    for (i, &coeff) in P.iter().enumerate().skip(1) {
        acc += coeff / (z + (i as f64));
    }
    let t = z + G + 0.5;
    HALF_LN_2PI + (z + 0.5) * t.ln() - t + acc.ln()
}

/// Cancellation-free `ln(Beta(a, 0.5)) = ln(Gamma(a)) + 0.5 * ln(pi) - ln(Gamma(a + 0.5))`
/// for `a > 0`.
fn ln_beta_half(a: f64) -> f64 {
    const HALF_LN_PI: f64 = 0.572_364_942_924_700_1;
    if a < 12.0 {
        return ln_gamma(a) + HALF_LN_PI - ln_gamma(a + 0.5);
    }
    // ln(Gamma(a)) - ln(Gamma(a + 0.5))
    // = -0.5 * ln(a) + (0.5 - a * ln(1 + 0.5/a)) + R(a) - R(a + 0.5).
    let u = 0.5 / a;
    let delta = if u < 1e-2 {
        // 0.5 - a * ln(1 + u) = 0.5 * u * (1/2 - u/3 + u^2/4 - u^3/5 + u^4/6 - u^5/7)
        0.5 * u * (0.5 + u * (-1.0 / 3.0 + u * (0.25 + u * (-0.2 + u * (1.0 / 6.0 - u / 7.0)))))
    } else {
        0.5 - a * u.ln_1p()
    };
    HALF_LN_PI - 0.5 * a.ln() + delta + stirling_remainder(a) - stirling_remainder(a + 0.5)
}

/// Cancellation-free `ln(Beta(a, b)) = ln(Gamma(a)) + ln(Gamma(b)) - ln(Gamma(a + b))`
/// for `a > 0, b > 0` in pure `std`.
fn ln_beta(a: f64, b: f64) -> f64 {
    debug_assert!(a > 0.0 && b > 0.0 && a.is_finite() && b.is_finite());
    const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;
    let (p, q) = if a <= b { (a, b) } else { (b, a) };
    if q < 12.0 {
        return ln_gamma(p) + ln_gamma(q) - ln_gamma(p + q);
    }
    if p < 12.0 {
        let u = p / q;
        // p - (q - 0.5) * ln(1 + u) = 0.5 * ln(1 + u) + q * (u - ln(1 + u))
        let delta = if u < 1e-2 {
            let u_minus_ln1p = u
                * u
                * (0.5
                    + u * (-1.0 / 3.0
                        + u * (0.25 + u * (-0.2 + u * (1.0 / 6.0 + u * (-1.0 / 7.0 + u / 8.0))))));
            0.5 * u.ln_1p() + q * u_minus_ln1p
        } else {
            p - (q - 0.5) * u.ln_1p()
        };
        return ln_gamma(p) - p * (q + p).ln() + delta + stirling_remainder(q)
            - stirling_remainder(q + p);
    }
    // Both p >= 12 and q >= 12: all dominant terms share the same sign.
    let r = p / q;
    let ln_1pr = r.ln_1p();
    let ln_p_over_pq = r.ln() - ln_1pr;
    let ln_q_over_pq = -ln_1pr;
    HALF_LN_2PI + (p - 0.5) * ln_p_over_pq + (q - 0.5) * ln_q_over_pq - 0.5 * (p + q).ln()
        + stirling_remainder(p)
        + stirling_remainder(q)
        - stirling_remainder(p + q)
}

/// Regularized upper incomplete gamma function `Q(df / 2, statistic / 2)`,
/// equal to the chi-square upper-tail probability `P(chi2_df >= statistic)`.
fn chi_square_survival(statistic: f64, df: usize) -> Result<f64, Error> {
    if df == 0 {
        return Err(Error::invalid(
            "Chi-square degrees of freedom must be positive.",
        ));
    }
    if !statistic.is_finite() || statistic < 0.0 {
        return Err(Error::invalid(
            "Chi-square statistic must be finite and non-negative.",
        ));
    }
    if statistic == 0.0 {
        return Ok(1.0);
    }
    if df == 1 {
        return Ok(erfc_nonnegative((0.5 * statistic).sqrt()));
    }
    if df == 2 {
        return Ok((-0.5 * statistic).exp());
    }

    let a = 0.5 * (df as f64);
    let x = 0.5 * statistic;
    let log_prefactor = -x + a * x.ln() - ln_gamma(a);

    const MAX_ITER: usize = 5000;
    const REL_TOL: f64 = 1e-15;

    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        let mut converged = false;
        for n in 1..=MAX_ITER {
            term *= x / (a + n as f64);
            sum += term;
            if term <= sum * REL_TOL {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(Error::not_convergent(
                "Chi-square incomplete gamma series did not converge.",
            ));
        }
        let log_p = log_prefactor + sum.ln();
        let p = if log_p < -750.0 { 0.0 } else { log_p.exp() };
        Ok((1.0 - p).clamp(0.0, 1.0))
    } else {
        const TINY: f64 = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        let mut converged = false;
        for j in 1..=MAX_ITER {
            let jf = j as f64;
            let an = -jf * (jf - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= REL_TOL {
                converged = true;
                break;
            }
        }
        if !converged || !h.is_finite() || h <= 0.0 {
            return Err(Error::not_convergent(
                "Chi-square incomplete gamma continued fraction did not converge.",
            ));
        }
        let log_q = log_prefactor + h.ln();
        if log_q < -750.0 {
            return Ok(0.0);
        }
        Ok(log_q.exp().clamp(0.0, 1.0))
    }
}

/// Evaluates the regularized incomplete beta function `I_x(a, b)` via the
/// NIST DLMF 8.17(v) continued fraction (modified Lentz algorithm), given
/// `one_minus_x = 1 - x` and precomputed
/// `log_front = a * ln(x) + b * ln(1 - x) - ln(Beta(a, b))`.
/// Requires `x <= (a + 1) / (a + b + 2)` for rapid convergence.
fn beta_cf_lower(a: f64, b: f64, x: f64, one_minus_x: f64, log_front: f64) -> Result<f64, Error> {
    const TINY: f64 = 1e-300;
    const MAX_ITER: usize = 10_000;
    let mut c = 1.0;
    // Cancellation-free 1 - ((a + b) / (a + 1)) * x = ((1 - b) + (a + b) * (1 - x)) / (a + 1).
    let mut d = ((1.0 - b) + (a + b) * one_minus_x) / (a + 1.0);
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut fraction = d;
    let mut converged = 0_u32;

    for step in 1..=MAX_ITER {
        let m = step as f64;
        let even = (m * (b - m) * x) / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        let odd = -((a + m) * (a + b + m) * x) / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        let mut change = 0.0_f64;
        for term in [even, odd] {
            let mut denom = 1.0 + term * d;
            if denom.abs() < TINY {
                denom = TINY;
            }
            c = 1.0 + term / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / denom;
            let delta = c * d;
            fraction *= delta;
            change = change.max((delta - 1.0).abs());
        }
        if !fraction.is_finite() || fraction <= 0.0 {
            return Err(Error::precision(
                "Incomplete beta continued fraction lost numerical stability.",
            ));
        }
        if change <= 4.0 * f64::EPSILON {
            converged += 1;
            if converged >= 2 {
                let log_val = log_front + fraction.ln() - a.ln();
                if log_val < -750.0 {
                    return Ok(0.0);
                }
                return Ok(log_val.exp().clamp(0.0, 1.0));
            }
        } else {
            converged = 0;
        }
    }

    Err(Error::not_convergent(
        "Incomplete beta continued fraction did not converge.",
    ))
}

/// Two-sided Student-t p-value `P(|T_df| >= |t|) = I_{df/(df + t^2)}(df/2, 1/2)`
/// in pure `std`, accurate across small and very large degrees of freedom.
fn student_t_two_sided_p_value(t: f64, df: f64) -> Result<f64, Error> {
    if !df.is_finite() || df <= 0.0 {
        return Err(Error::invalid(
            "Student-t degrees of freedom must be finite and positive.",
        ));
    }
    if t.is_nan() {
        return Err(Error::invalid("Student-t statistic must not be NaN."));
    }
    let abs_t = t.abs();
    if abs_t == 0.0 {
        return Ok(1.0);
    }
    if abs_t.is_infinite() {
        return Ok(0.0);
    }
    if df == 1.0 {
        return Ok(if abs_t < 1.0 {
            (1.0 - (2.0 / PI) * abs_t.atan()).clamp(0.0, 1.0)
        } else {
            ((2.0 / PI) * (1.0 / abs_t).atan()).clamp(0.0, 1.0)
        });
    }
    if df == 2.0 {
        let r = abs_t.hypot(std::f64::consts::SQRT_2);
        return Ok((2.0 / (r * (r + abs_t))).clamp(0.0, 1.0));
    }
    if df >= 1e14 {
        return Ok(normal_two_sided_p_value(abs_t));
    }

    let t2 = abs_t * abs_t;
    if !t2.is_finite() {
        return Ok(0.0);
    }

    // A four-term asymptotic expansion in 1/df, as this crate evaluates it, avoids cancellation in
    // the incomplete beta continued fraction when df is very large and t^2 / df is tiny. Background
    // reference for expansions of Student's integral in 1/df: Fisher (1925, Metron, not opened).
    if df >= 2_000.0 && ((t2 + 1.0) * (t2 + 1.0)) / df < 0.04 {
        let erfc_part = normal_two_sided_p_value(abs_t);
        let phi = normal_pdf(abs_t);
        let t4 = t2 * t2;
        let t6 = t4 * t2;
        let t8 = t4 * t4;
        let t10 = t8 * t2;
        let t12 = t6 * t6;
        let t14 = t12 * t2;
        let g1 = abs_t * (t2 + 1.0) / 4.0;
        let g2 = abs_t * (3.0 * t6 - 7.0 * t4 - 5.0 * t2 - 3.0) / 96.0;
        let g3 = abs_t * (t10 - 11.0 * t8 + 14.0 * t6 + 6.0 * t4 - 3.0 * t2 - 15.0) / 384.0;
        let g4 = abs_t
            * (15.0 * t14 - 375.0 * t12 + 2_225.0 * t10 - 2_141.0 * t8 - 939.0 * t6 - 213.0 * t4
                + 915.0 * t2
                + 945.0)
            / 92_160.0;
        let inv = 1.0 / df;
        let corr = 2.0 * phi * inv * (g1 + inv * (g2 + inv * (g3 + inv * g4)));
        return Ok((erfc_part + corr).clamp(0.0, 1.0));
    }

    let a = 0.5 * df;
    let b = 0.5;
    let (x, one_minus_x, log_x, log_1mx) = if t2 <= df {
        let ratio = t2 / df;
        let x = 1.0 / (1.0 + ratio);
        let omx = ratio / (1.0 + ratio);
        (x, omx, -ratio.ln_1p(), omx.ln())
    } else {
        let ratio = df / t2;
        let x = ratio / (1.0 + ratio);
        let omx = 1.0 / (1.0 + ratio);
        (x, omx, x.ln(), -ratio.ln_1p())
    };

    let log_front = a * log_x + b * log_1mx - ln_beta_half(a);
    let threshold = (a + 1.0) / (a + b + 2.0);
    if x <= threshold {
        beta_cf_lower(a, b, x, one_minus_x, log_front)
    } else {
        let comp = beta_cf_lower(b, a, one_minus_x, x, log_front)?;
        Ok((1.0 - comp).clamp(0.0, 1.0))
    }
}

/// Student-t density `f(t; df)` for `df > 0`.
fn student_t_pdf(t: f64, df: f64) -> f64 {
    let a = 0.5 * df;
    let t2 = t * t;
    let log_term = if t2 <= df {
        -(a + 0.5) * (t2 / df).ln_1p()
    } else {
        -(a + 0.5) * (t2.ln() - df.ln() + (df / t2).ln_1p())
    };
    let log_pdf = -0.5 * df.ln() - ln_beta_half(a) + log_term;
    if log_pdf < -750.0 { 0.0 } else { log_pdf.exp() }
}

/// Upper-tail quantile `t_{1 - tail, df} > 0` satisfying
/// `P(T_df >= t) = tail` (equivalently `P(|T_df| >= t) = 2 * tail`) for
/// `tail in (0, 0.5)` and `df > 0`.
fn student_t_upper_quantile(tail: f64, df: f64) -> Result<f64, Error> {
    if !tail.is_finite() || tail <= 0.0 || tail >= 0.5 {
        return Err(Error::invalid(
            "Student-t upper-tail probability must be finite and strictly inside (0, 0.5).",
        ));
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(Error::invalid(
            "Student-t degrees of freedom must be finite and positive.",
        ));
    }
    if df == 1.0 {
        return Ok(1.0 / (PI * tail).tan());
    }
    if df == 2.0 {
        return Ok((1.0 - 2.0 * tail) / (2.0 * tail * (1.0 - tail)).sqrt());
    }
    if df >= 1e14 {
        return normal_upper_quantile(tail);
    }

    let target = 2.0 * tail;
    let z = normal_upper_quantile(tail)?;

    // Cornish-Fisher expansion gives a tight initial guess for df >= 2.
    let mut t = if df >= 2.0 {
        let z2 = z * z;
        let z3 = z2 * z;
        let z5 = z3 * z2;
        let z7 = z5 * z2;
        let z9 = z7 * z2;
        let g1 = (z3 + z) / 4.0;
        let g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0;
        let g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / 384.0;
        let g4 = (79.0 * z9 + 776.0 * z7 + 1482.0 * z5 - 1920.0 * z3 - 945.0 * z) / 92_160.0;
        let inv_df = 1.0 / df;
        (z + inv_df * (g1 + inv_df * (g2 + inv_df * (g3 + inv_df * g4)))).max(z)
    } else {
        // Asymptotic power-law tail approximation for small df.
        let coeff = (2.0 / (df * ln_beta_half(0.5 * df).exp())) * df.powf(0.5 * df);
        (coeff / target).powf(1.0 / df).max(z)
    };

    // Establish a strict bracket [lo, hi] with p(lo) >= target >= p(hi).
    let mut lo = z.min(t);
    while student_t_two_sided_p_value(lo, df)? < target {
        lo *= 0.5;
        if lo < 1e-15 {
            lo = 0.0;
            break;
        }
    }
    let mut hi = t.max(lo.max(1.0));
    for _ in 0..200 {
        if student_t_two_sided_p_value(hi, df)? <= target {
            break;
        }
        hi *= 2.0;
        if !hi.is_finite() {
            return Err(Error::out_of_range(
                "Student-t quantile overflowed binary64.",
            ));
        }
    }
    t = t.clamp(lo, hi);

    // Safeguarded Newton-Raphson on log(p(t)) - log(target) with bisection fallback.
    let log_target = target.ln();
    for _ in 0..80 {
        let p = student_t_two_sided_p_value(t, df)?;
        if p > target {
            lo = lo.max(t);
        } else {
            hi = hi.min(t);
        }
        if (hi - lo) <= 1e-14 * t.max(1.0) {
            return Ok(t);
        }
        let pdf = student_t_pdf(t, df);
        let next = if p > 0.0 && pdf > 0.0 {
            let g = p.ln() - log_target;
            let gp = -2.0 * pdf / p;
            let cand = t - g / gp;
            if cand.is_finite() && cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - t).abs() <= 1e-14 * t.max(1.0) {
            return Ok(next);
        }
        t = next;
    }

    Ok(0.5 * (lo + hi))
}

/// Central two-sided Student-t probability `P(|T_df| <= |t|)` without `1 - p`
/// cancellation near `t = 0`.
fn student_t_central_prob(t: f64, df: f64) -> Result<f64, Error> {
    let abs_t = t.abs();
    if abs_t == 0.0 {
        return Ok(0.0);
    }
    if abs_t.is_infinite() {
        return Ok(1.0);
    }
    if df == 1.0 {
        return Ok(((2.0 / PI) * abs_t.atan()).clamp(0.0, 1.0));
    }
    if df == 2.0 {
        return Ok((abs_t / abs_t.hypot(std::f64::consts::SQRT_2)).clamp(0.0, 1.0));
    }
    if df >= 1e14 {
        return Ok(erf_nonnegative(abs_t * FRAC_1_SQRT_2));
    }
    let t2 = abs_t * abs_t;
    if !t2.is_finite() {
        return Ok(1.0);
    }
    if df >= 2_000.0 && ((t2 + 1.0) * (t2 + 1.0)) / df < 0.04 {
        let erf_part = erf_nonnegative(abs_t * FRAC_1_SQRT_2);
        let phi = normal_pdf(abs_t);
        let t4 = t2 * t2;
        let t6 = t4 * t2;
        let t8 = t4 * t4;
        let t10 = t8 * t2;
        let t12 = t6 * t6;
        let t14 = t12 * t2;
        let g1 = abs_t * (t2 + 1.0) / 4.0;
        let g2 = abs_t * (3.0 * t6 - 7.0 * t4 - 5.0 * t2 - 3.0) / 96.0;
        let g3 = abs_t * (t10 - 11.0 * t8 + 14.0 * t6 + 6.0 * t4 - 3.0 * t2 - 15.0) / 384.0;
        let g4 = abs_t
            * (15.0 * t14 - 375.0 * t12 + 2_225.0 * t10 - 2_141.0 * t8 - 939.0 * t6 - 213.0 * t4
                + 915.0 * t2
                + 945.0)
            / 92_160.0;
        let inv = 1.0 / df;
        let corr = 2.0 * phi * inv * (g1 + inv * (g2 + inv * (g3 + inv * g4)));
        return Ok((erf_part - corr).clamp(0.0, 1.0));
    }

    let a = 0.5 * df;
    let b = 0.5;
    let (x, one_minus_x, log_x, log_1mx) = if t2 <= df {
        let ratio = t2 / df;
        let x = 1.0 / (1.0 + ratio);
        let omx = ratio / (1.0 + ratio);
        (x, omx, -ratio.ln_1p(), omx.ln())
    } else {
        let ratio = df / t2;
        let x = ratio / (1.0 + ratio);
        let omx = 1.0 / (1.0 + ratio);
        (x, omx, x.ln(), -ratio.ln_1p())
    };
    let log_front = a * log_x + b * log_1mx - ln_beta_half(a);
    let threshold = (b + 1.0) / (a + b + 2.0);
    if one_minus_x <= threshold {
        beta_cf_lower(b, a, one_minus_x, x, log_front)
    } else {
        let tail = beta_cf_lower(a, b, x, one_minus_x, log_front)?;
        Ok((1.0 - tail).clamp(0.0, 1.0))
    }
}

/// Central two-sided Student-t quantile `t > 0` satisfying
/// `P(|T_df| <= t) = confidence` for `confidence in (0, 1)` and `df > 0`,
/// without `1 - confidence` cancellation for arbitrarily small `confidence`.
fn student_t_central_quantile(confidence: f64, df: f64) -> Result<f64, Error> {
    validate_confidence(confidence)?;
    if !df.is_finite() || df <= 0.0 {
        return Err(Error::invalid(
            "Student-t degrees of freedom must be finite and positive.",
        ));
    }
    if confidence >= 0.5 {
        return student_t_upper_quantile(0.5 * (1.0 - confidence), df);
    }
    if df == 1.0 {
        return Ok((0.5 * PI * confidence).tan());
    }
    if df == 2.0 {
        return Ok(confidence * (2.0 / ((1.0 - confidence) * (1.0 + confidence))).sqrt());
    }
    if df >= 1e14 {
        return normal_central_quantile(confidence);
    }

    let f0 = student_t_pdf(0.0, df);
    let u = confidence / (2.0 * f0);
    let k1 = (df + 1.0) / (6.0 * df);
    let k2 = (df + 1.0) * (df + 3.0) / (40.0 * df * df);
    let u2 = u * u;
    if u2 * (1.0 + 1.0 / df) <= 1e-8 {
        return Ok(u * (1.0 + u2 * (k1 + u2 * (3.0 * k1 * k1 - k2))));
    }

    let mut t = u * (1.0 + u * u * k1);
    let mut lo = 0.0_f64;
    let mut hi = t.max(u);
    for _ in 0..200 {
        if student_t_central_prob(hi, df)? >= confidence {
            break;
        }
        hi *= 2.0;
        if !hi.is_finite() {
            return Err(Error::out_of_range(
                "Student-t central quantile overflowed binary64.",
            ));
        }
    }
    t = t.clamp(lo, hi);

    for _ in 0..80 {
        let c = student_t_central_prob(t, df)?;
        if c < confidence {
            lo = lo.max(t);
        } else {
            hi = hi.min(t);
        }
        if (hi - lo) <= 1e-14 * t.max(1e-300) {
            return Ok(t);
        }
        let pdf = student_t_pdf(t, df);
        let next = if pdf > 0.0 {
            let cand = t - (c - confidence) / (2.0 * pdf);
            if cand.is_finite() && cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - t).abs() <= 1e-14 * t.max(1e-300) {
            return Ok(next);
        }
        t = next;
    }

    Ok(0.5 * (lo + hi))
}

/// Upper-tail Snedecor-F probability `P(F_{df1, df2} >= f_stat) = I_x(df2/2, df1/2)`
/// where `x = df2 / (df2 + df1 * f_stat)` in pure `std`.
fn f_upper_tail_p_value(f_stat: f64, df1: f64, df2: f64) -> Result<f64, Error> {
    if !df1.is_finite() || df1 <= 0.0 || !df2.is_finite() || df2 <= 0.0 {
        return Err(Error::invalid(
            "F-distribution degrees of freedom must be finite and positive.",
        ));
    }
    if f_stat.is_nan() || f_stat < 0.0 {
        return Err(Error::invalid(
            "F-statistic must be non-negative and not NaN.",
        ));
    }
    if f_stat == 0.0 {
        return Ok(1.0);
    }
    if f_stat.is_infinite() {
        return Ok(0.0);
    }
    if df1 == 1.0 {
        return student_t_two_sided_p_value(f_stat.sqrt(), df2);
    }
    if df1 == 2.0 {
        // I_x(df2/2, 1) = x^(df2/2) = (1 + 2*f/df2)^(-df2/2).
        let ratio = (2.0 / df2) * f_stat;
        let log_p = if ratio.is_finite() {
            -0.5 * df2 * ratio.ln_1p()
        } else {
            f64::NEG_INFINITY
        };
        return Ok(if log_p < -750.0 {
            0.0
        } else {
            log_p.exp().clamp(0.0, 1.0)
        });
    }
    if df2 == 2.0 {
        // I_x(1, df1/2) = 1 - (1 - x)^(df1/2) = -expm1(-(df1/2) * ln(1 + 2/(df1*f))).
        let inv = (2.0 / df1) / f_stat;
        if inv == 0.0 {
            return Ok(0.0);
        }
        let exponent = -0.5 * df1 * inv.ln_1p();
        return Ok((-exponent.exp_m1()).clamp(0.0, 1.0));
    }

    let a = 0.5 * df2;
    let b = 0.5 * df1;
    let (x, one_minus_x, log_x, log_1mx) = if f_stat <= df2 / df1 {
        let ratio = (df1 / df2) * f_stat;
        let x = 1.0 / (1.0 + ratio);
        let omx = ratio / (1.0 + ratio);
        let ln1p = ratio.ln_1p();
        (x, omx, -ln1p, ratio.ln() - ln1p)
    } else {
        let ratio = (df2 / df1) / f_stat;
        if ratio == 0.0 {
            return Ok(0.0);
        }
        let x = ratio / (1.0 + ratio);
        let omx = 1.0 / (1.0 + ratio);
        let ln1p = ratio.ln_1p();
        (x, omx, ratio.ln() - ln1p, -ln1p)
    };

    let log_front = a * log_x + b * log_1mx - ln_beta(a, b);
    let threshold = (a + 1.0) / (a + b + 2.0);
    if x <= threshold {
        beta_cf_lower(a, b, x, one_minus_x, log_front)
    } else {
        let comp = beta_cf_lower(b, a, one_minus_x, x, log_front)?;
        Ok((1.0 - comp).clamp(0.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_quantile_round_trips() {
        for &tail in &[0.25, 0.05, 0.025, 0.005, 0.0005, 1e-6, 1e-10] {
            let z = normal_upper_quantile(tail).unwrap();
            let got = 0.5 * erfc_nonnegative(z * FRAC_1_SQRT_2);
            let rel = (got - tail).abs() / tail;
            assert!(rel < 1e-13, "tail={tail}: z={z}, got={got}, rel={rel:.3e}");
        }
    }

    #[test]
    fn student_t_cdf_and_quantile_round_trip() {
        for &df in &[1.0, 2.0, 3.5, 10.0, 42.7, 500.0, 1e6, 1e12] {
            for &tail in &[0.1, 0.025, 0.005, 0.0005] {
                let t = student_t_upper_quantile(tail, df).unwrap();
                let p = student_t_two_sided_p_value(t, df).unwrap();
                let target = 2.0 * tail;
                let rel = (p - target).abs() / target;
                assert!(
                    rel < 1e-12,
                    "df={df} tail={tail}: t={t}, p={p}, target={target}, rel={rel:.3e}"
                );
            }
        }
    }

    #[test]
    fn central_quantiles_tiny_confidence_round_trip() {
        for &c in &[1e-17, 1e-16, 1e-10, 1e-4, 0.05, 0.25, 0.49, 0.5, 0.95] {
            let z = normal_central_quantile(c).unwrap();
            assert!(z.is_finite() && z > 0.0, "normal c={c}: z={z}");
            let got = erf_nonnegative(z * FRAC_1_SQRT_2);
            let rel = (got - c).abs() / c;
            assert!(rel < 1e-13, "normal c={c}: z={z}, got={got}, rel={rel:.3e}");

            for &df in &[1.0, 2.0, 3.5, 10.0, 500.0, 1e6, 1e14] {
                let t = student_t_central_quantile(c, df).unwrap();
                assert!(t.is_finite() && t > 0.0, "t df={df} c={c}: t={t}");
                let got_c = student_t_central_prob(t, df).unwrap();
                let rel_t = (got_c - c).abs() / c;
                assert!(
                    rel_t < 1e-11,
                    "t df={df} c={c}: t={t}, got_c={got_c}, rel={rel_t:.3e}"
                );
            }
        }
    }

    #[test]
    fn chi_square_exact_small_df() {
        for &x in &[0.0, 0.5, 2.0, 5.991_464_547_107_979, 25.0] {
            let got = chi_square_survival(x, 2).unwrap();
            let exact = (-0.5 * x).exp();
            assert!((got - exact).abs() <= 1e-15 * exact.max(1.0));
        }
        let p1 = chi_square_survival(3.841_458_820_694_124, 1).unwrap();
        assert!((p1 - 0.05).abs() < 1e-14);
    }

    #[test]
    fn f_distribution_exact_identities() {
        // F_{1, df2} = T_{df2}^2
        for &df2 in &[1.0, 2.0, 5.5, 25.0, 1_000.0] {
            for &t in &[0.5, 2.0, 4.5] {
                let pf = f_upper_tail_p_value(t * t, 1.0, df2).unwrap();
                let pt = student_t_two_sided_p_value(t, df2).unwrap();
                assert!((pf - pt).abs() <= 1e-14);
            }
        }
        // Reciprocal symmetry: P(F_{d1, d2} >= f) + P(F_{d2, d1} >= 1/f) = 1.
        for &(d1, d2, f) in &[
            (2.0, 5.0, 3.1),
            (3.0, 12.0, 2.4),
            (4.5, 18.7, 1.9),
            (25.0, 40.0, 1.5),
            (10.0, 1_000.0, 2.0),
        ] {
            let p1 = f_upper_tail_p_value(f, d1, d2).unwrap();
            let p2 = f_upper_tail_p_value(1.0 / f, d2, d1).unwrap();
            assert!(
                (p1 + p2 - 1.0).abs() < 1e-13,
                "d1={d1} d2={d2} f={f}: p1={p1}, p2={p2}"
            );
        }
        // Asymptotic limit: P(F_{k, huge} >= x/k) -> P(chi2_k >= x).
        for &(k, x) in &[
            (3_usize, 7.814_727_903_251_179),
            (5, 11.070_497_693_516_351),
        ] {
            let pf = f_upper_tail_p_value(x / (k as f64), k as f64, 1e9).unwrap();
            let pc = chi_square_survival(x, k).unwrap();
            assert!((pf - pc).abs() < 1e-7, "k={k}: pf={pf}, pc={pc}");
        }
    }
}
