// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::close_fit::{level, leveled, plane_through, rounding_leaves, same_on_paper};
use crate::exact_sum::{ExactSum, power_of_two_below};
use crate::experiment::typed::whole_steps;
use crate::experiment::{student_t_central_quantile, student_t_two_sided_p_value};
use std::borrow::Cow;

/// Maximum pre- or post-treatment series length admitted by [`time_based_regression`].
pub const MAX_TBR_PERIODS: usize = 5_000_000;

/// Single-period counterfactual prediction and Student-t predictive interval for one
/// post-treatment period of [`time_based_regression`] (Kerman, Wang, and Vaver 2017, eqs. 5–6).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TbrPointwisePrediction {
    /// Predicted counterfactual `y_hat_t = y_bar + slope * (x_t - x_bar)`.
    pub counterfactual: f64,
    /// Pointwise incremental effect `phi_t = y_t - y_hat_t`.
    pub effect: f64,
    /// Relative incremental lift `phi_t / y_hat_t`, or `None` when `y_hat_t` is zero, as far as
    /// rounding can tell, or the ratio overflows.
    pub relative_effect: Option<f64>,
    /// Single-period predictive Student-t scale `s * sqrt(1 + 1/n + (x_t - x_bar)^2 / S_xx)`. It and the four
    /// endpoints are `None` after [a perfect fit](time_based_regression#a-perfect-fit).
    pub prediction_scale: Option<f64>,
    /// Lower endpoint of the two-sided predictive interval for the counterfactual `y_hat_t`.
    pub counterfactual_ci_lower: Option<f64>,
    /// Upper endpoint of the two-sided predictive interval for the counterfactual `y_hat_t`.
    pub counterfactual_ci_upper: Option<f64>,
    /// Lower endpoint of the two-sided predictive interval for the pointwise effect `phi_t`.
    pub effect_ci_lower: Option<f64>,
    /// Upper endpoint of the two-sided predictive interval for the pointwise effect `phi_t`.
    pub effect_ci_upper: Option<f64>,
}

/// Running cumulative lift and predictive Student-t interval through post-treatment
/// prefix `1..=post_periods` of [`time_based_regression`] (Kerman, Wang, and Vaver 2017,
/// eqs. 2–6, 9).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TbrCumulativeStep {
    /// Number of post-treatment periods included in this prefix (`1..=T`).
    pub post_periods: usize,
    /// Cumulative incremental effect `Delta(k)` over the first `k` post-treatment periods.
    pub cumulative_effect: f64,
    /// Predictive Student-t scale of `Delta(k)`. It, the endpoints and `prob_positive` are `None` after
    /// [a perfect fit](time_based_regression#a-perfect-fit).
    pub cumulative_scale: Option<f64>,
    /// Lower endpoint of the two-sided predictive interval for `Delta(k)`.
    pub ci_lower: Option<f64>,
    /// Upper endpoint of the two-sided predictive interval for `Delta(k)`.
    pub ci_upper: Option<f64>,
    /// Posterior probability `P(Delta(k) > 0)` under the Student-t (`df = n - 2`) distribution.
    pub prob_positive: Option<f64>,
}

/// Result of [`time_based_regression`], the Time-Based Regression (`TBR`) geo-experiment
/// estimator of Kerman, Wang, and Vaver (2017).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TimeBasedRegressionResult {
    /// Number of pre-treatment periods `n >= 3`.
    pub pre_periods: usize,
    /// Number of post-treatment (analysis) periods `T >= 1`.
    pub post_periods: usize,
    /// Pre-period OLS intercept `alpha_hat`.
    pub intercept: f64,
    /// Pre-period OLS slope `beta_hat` on the control geo series.
    pub slope: f64,
    /// Pre-period residual standard deviation `s = sqrt(RSS / (n - 2))`.
    pub residual_std: f64,
    /// Pre-period coefficient of determination `R^2`. It is `1` for a constant treated series that
    /// the fit matches.
    pub pre_r_squared: f64,
    /// Student-t degrees of freedom `n - 2`.
    pub df: usize,
    /// Pre-period fitted values `y_bar + slope * (x_i - x_bar)` (length `n`).
    pub pre_fitted: Vec<f64>,
    /// Pre-period regression residuals `y_i - pre_fitted[i]` (length `n`).
    pub pre_residuals: Vec<f64>,
    /// Per-period counterfactual predictions `y_hat_t = alpha_hat + beta_hat * x_t` over
    /// the post-treatment period.
    pub post_counterfactual: Vec<f64>,
    /// Per-period incremental effects `phi_t = y_t - y_hat_t` over the post-treatment period.
    pub pointwise_effects: Vec<f64>,
    /// Per-period counterfactual predictions, pointwise lifts, and single-period predictive
    /// Student-t intervals over the post-treatment period (length `T`).
    pub pointwise_predictions: Vec<TbrPointwisePrediction>,
    /// Running cumulative effect trajectory and predictive Student-t intervals across
    /// post-treatment prefixes `1..=T` (length `T`).
    pub cumulative_trajectory: Vec<TbrCumulativeStep>,
    /// Cumulative observed response over the post-treatment period, `sum_{t=1}^T y_t`.
    pub cumulative_observed: f64,
    /// Cumulative predicted counterfactual over the post-treatment period, `sum_{t=1}^T y_hat_t`.
    pub cumulative_counterfactual: f64,
    /// Cumulative incremental effect `Delta(T) = sum_{t=1}^T (y_t - y_hat_t)` (eqs. 2–4).
    pub cumulative_effect: f64,
    /// Predictive Student-t scale of `Delta(T)` (eqs. 5–6, 9):
    /// `s * sqrt(T + T^2 / n + T^2 * (x_bar_T - x_bar_n)^2 / S_xx)`. It, the endpoints, `prob_positive` and
    /// `iroas_scale` are `None` after [a perfect fit](time_based_regression#a-perfect-fit).
    pub cumulative_scale: Option<f64>,
    /// Requested two-sided interval confidence level `p in (0, 1)`.
    pub confidence: f64,
    /// Lower endpoint of the two-sided `100*p%` Student-t interval for `Delta(T)`.
    pub ci_lower: Option<f64>,
    /// Upper endpoint of the two-sided `100*p%` Student-t interval for `Delta(T)`.
    pub ci_upper: Option<f64>,
    /// Posterior probability `P(Delta(T) > 0)` under the non-informative conjugate normal-linear
    /// model (`t_{n - 2}` distribution).
    pub prob_positive: Option<f64>,
    /// Optional known constant total incremental cost `C > 0` supplied for `iROAS`.
    pub incremental_cost: Option<f64>,
    /// Point estimate `Delta(T) / C` when `incremental_cost` is supplied (eq. 7).
    pub iroas: Option<f64>,
    /// Student-t scale `cumulative_scale / C` when `incremental_cost` is supplied (eq. 8).
    pub iroas_scale: Option<f64>,
    /// Lower endpoint of the `100*p%` Student-t interval for `iROAS`.
    pub iroas_ci_lower: Option<f64>,
    /// Upper endpoint of the `100*p%` Student-t interval for `iROAS`.
    pub iroas_ci_upper: Option<f64>,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// A counterfactual smaller than this share of its parts is what the arithmetic, with about 32 digits, leaves of zero.
const NOTHING_LEFT: f64 = 1e-28;

/// The mean of a series as a number and two corrections, so that a deviation from it has about 32 digits even when
/// the values differ by only a few rounding steps.
struct Mean([f64; 3]);

impl Mean {
    fn of(values: &[f64], overflow_msg: &'static str) -> Result<Self, Error> {
        let mut parts = [0.0; 3];
        for known in 0..3 {
            let mut acc = ExactSum::new();
            for &v in values {
                acc.add(v);
                for part in &parts[..known] {
                    acc.add(-part);
                }
            }
            parts[known] = acc.mean(values.len(), overflow_msg)?;
        }
        Ok(Self(parts))
    }

    /// The deviation `v - mean` in units of `scale`, a power of two.
    fn deviation(&self, v: f64, scale: f64) -> Dd {
        let [mean, rest, last] = self.0;
        let rests = Dd {
            hi: -rest,
            lo: -last,
        };
        in_units(dd::add(dd::two_sum(v, -mean), rests), scale)
    }

    /// Adds `v - mean` to `sum`.
    fn add_deviation(&self, v: f64, sum: &mut ExactSum) {
        sum.add(v);
        for part in self.0 {
            sum.add(-part);
        }
    }

    /// The largest power of two that is not above any largest deviation, or `None` when every value is the mean.
    fn scale(&self, values: &[f64], overflow_msg: &'static str) -> Result<Option<f64>, Error> {
        let mut largest = 0.0_f64;
        for &v in values {
            let d = self.deviation(v, 1.0).hi.abs();
            if !d.is_finite() {
                return Err(Error::out_of_range(overflow_msg));
            }
            largest = largest.max(d);
        }
        Ok((largest > 0.0).then(|| power_of_two_below(largest)))
    }
}

/// `v / scale`, for a power of two.
fn in_units(v: Dd, scale: f64) -> Dd {
    Dd {
        hi: v.hi / scale,
        lo: v.lo / scale,
    }
}

/// The line through two pre-period points. It tells whether other points lie on it, exactly unless
/// a term underflows.
struct LineThrough {
    x: f64,
    y: f64,
    x_step: Dd,
    y_step: Dd,
    x_scale: f64,
    y_scale: f64,
}

impl LineThrough {
    /// The terms of `(y - y_a) * x_step - (x - x_a) * y_step`, whose sum is exact. It is zero for a point on the
    /// line. `None` when a term overflows.
    fn off_line(&self, x: f64, y: f64) -> Option<[f64; 16]> {
        let dx = in_units(dd::two_sum(x, -self.x), self.x_scale);
        let dy = in_units(dd::two_sum(y, -self.y), self.y_scale);
        let mut terms = [0.0; 16];
        let pairs = [
            (dy.hi, self.x_step.hi),
            (dy.hi, self.x_step.lo),
            (dy.lo, self.x_step.hi),
            (dy.lo, self.x_step.lo),
            (-dx.hi, self.y_step.hi),
            (-dx.hi, self.y_step.lo),
            (-dx.lo, self.y_step.hi),
            (-dx.lo, self.y_step.lo),
        ];
        for (i, (a, b)) in pairs.into_iter().enumerate() {
            let product = dd::two_prod(a, b);
            terms[2 * i] = product.hi;
            terms[2 * i + 1] = product.lo;
        }
        terms.iter().all(|t| t.is_finite()).then_some(terms)
    }

    /// Whether every point lies on the line.
    fn holds_all(&self, xs: &[f64], ys: &[f64]) -> bool {
        let mut acc = ExactSum::new();
        xs.iter().zip(ys).all(|(&x, &y)| {
            acc.clear();
            self.off_line(x, y).is_some_and(|terms| {
                terms.iter().for_each(|&t| acc.add(t));
                acc.is_exact_zero()
            })
        })
    }

    /// The distance `y - line(x)` summed over the points whose terms are in `acc`. Zero only when the exact sum is,
    /// or when the result underflows.
    fn effect(&self, acc: &ExactSum) -> Option<f64> {
        let off = acc.sum("Effect overflowed binary64.").ok()?;
        Some(off / self.x_step.hi * self.y_scale)
    }
}

/// The line of a perfect fit and the periods after it: in whole steps of the last decimals when all numbers are typed,
/// and as they are stored otherwise. Whether the fit is perfect, what it predicts and how far an outcome lies from the
/// prediction then come from one line.
struct PerfectLine<'a> {
    line: LineThrough,
    control: Cow<'a, [f64]>,
    treated: Cow<'a, [f64]>,
    /// Steps in one unit of the response.
    per_unit: f64,
}

impl PerfectLine<'_> {
    /// Adds the terms of period `t` after the start to the exact sums of the effects and of the predictions.
    fn add(&self, t: usize, [effect, predicted]: [&mut ExactSum; 2]) -> Option<()> {
        for term in self.line.off_line(self.control[t], self.treated[t])? {
            effect.add(term);
        }
        // An outcome of zero lies below the line by the prediction.
        for term in self.line.off_line(self.control[t], 0.0)? {
            predicted.add(-term);
        }
        Some(())
    }

    /// The effect and the prediction whose terms are in the sums. Each is zero only when its exact sum is,
    /// or when it underflows.
    fn values(&self, sums: [&ExactSum; 2]) -> Option<[f64; 2]> {
        let [effect, predicted] = sums.map(|acc| self.line.effect(acc));
        Some([effect? / self.per_unit, predicted? / self.per_unit])
    }
}

/// The sum in units of `scale`, a power of two, with about 32 digits unless it is huge or tiny.
fn sum_in_units(sum: &ExactSum, scale: f64, overflow_msg: &'static str) -> Result<Dd, Error> {
    match sum.double() {
        Some(v) => Ok(in_units(v, scale)),
        None => Ok(Dd::from_f64(sum.div_by(scale, overflow_msg)?)),
    }
}

/// Named inputs for [`time_based_regression`].
///
/// The field names show at the call site which series is before or after the start, and which
/// is control or treated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeBasedRegressionInput<'a> {
    /// Control-group response across pre-treatment periods (`len >= 3`).
    pub pre_control: &'a [f64],
    /// Treatment-group response across pre-treatment periods (same length as `pre_control`).
    pub pre_treated: &'a [f64],
    /// Control-group response across post-treatment periods (`len >= 1`).
    pub post_control: &'a [f64],
    /// Treatment-group response across post-treatment periods (same length as `post_control`).
    pub post_treated: &'a [f64],
    /// Two-sided posterior credible level as a fraction in `(0, 1)` (for example, `0.95`).
    pub confidence_level: f64,
    /// Optional strictly positive total incremental ad spend over the post period for `iROAS`.
    pub incremental_cost: Option<f64>,
}

/// Estimates cumulative geo-experiment lift and optional fixed-spend `iROAS` using
/// Time-Based Regression (`TBR`).
///
/// The check for a perfect fit keeps the rounding remainders in the sum of squared errors.
///
/// Fits the pre-treatment linear relationship `y_t = alpha + beta * x_t + eps_t`
/// (`eps_t ~ N(0, sigma^2)`, Kerman, Wang, and Vaver 2017, eq. 1) on aligned pre-period
/// control and treatment aggregates `(pre_control, pre_treated)` (`n >= 3`), predicts the
/// post-treatment counterfactual `y_hat_t = alpha_hat + beta_hat * x_t`, and evaluates the
/// shifted-and-scaled Student-t (`df = n - 2`) posterior distribution of the
/// cumulative effect `Delta(T) = sum_{t=1}^T (y_t - y_hat_t)` (eqs. 2–6, 9). That distribution
/// follows from the normal linear model and the non-informative prior. It does not cover a
/// relationship that changes after the pre-period.
///
/// The periods must be independent, and each has one row: see
/// [Rows that belong together](crate#rows-that-belong-together). With 8 weeks before the campaign and a correlation
/// of 0.7 from one week to the next in what the control does not explain, simulated campaigns without an effect had
/// one at a level of 5% in 8 of 100 when they ran for one week, 24 for four and 31 for eight. Without such a
/// correlation it was 5 for each. Look at the residuals before the campaign first. When they hang together, use a
/// comparison that takes the regions as observations, such as
/// [`ClusterCr1`](crate::experiment::DidSeMethod::ClusterCr1) with about ten regions or more on each side.
///
/// Using centered pre-period sums `S_xx = sum_{i=1}^n (x_i - x_bar_n)^2`, the scale formula
/// of eq. (6) together with eq. (9) simplifies to:
///
/// `scale = s * sqrt(T + T^2 / n + T^2 * (x_bar_T - x_bar_n)^2 / S_xx)`.
///
/// When `incremental_cost = Some(C)` (`C > 0`, known constant total incremental spend over
/// the `T` analysis periods), `iROAS` and its Student-t scale follow eqs. (7)–(8)
/// and (12).
///
/// With uneven weeks, where a few are far above the others, the 95% interval missed the truth in 18 of
/// 100 simulated experiments with 10 periods before the start and in 12 with 30: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample).
///
/// # Units
///
/// - `pre_control`, `pre_treated`, `post_control`, and `post_treated`: response per time period
///   (typically currency revenue or conversions per day/week).
/// - `confidence_level`: dimensionless posterior credible level in `(0, 1)`.
/// - `incremental_cost`: optional strictly positive total incremental ad spend over the post
///   period (currency units).
/// - Returned `intercept`, `residual_std`, `pre_fitted`, `pre_residuals`, `post_counterfactual`,
///   `pointwise_effects`, `cumulative_effect`, `cumulative_scale`, and credible bounds: response
///   units (`slope`: treated-response per control-response unit); `iroas` and `iroas_scale`:
///   response per currency unit (dimensionless when response and cost share one currency);
///   `prob_positive`: dimensionless probability in `[0, 1]`.
///
/// # A perfect fit
///
/// When every pre-period point lies on one line, the data do not show how far a prediction can be off. The effects are
/// still given. The scales, the intervals and `prob_positive` are `None`. Typed decimals are compared as on paper, and
/// the predictions come from that same line. A prediction of zero has no relative effect.
/// Calculated numbers, such as 0.7 times the control series, lie on a line when
/// [rounding explains](crate::experiment#when-an-error-is-zero) what is left. With three or four periods of small whole numbers, a perfect line also comes
/// about by chance.
///
/// # Limits
///
/// `pre_control.len()` and `post_control.len()` are each capped at [`MAX_TBR_PERIODS`]
/// (`5,000,000`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): mismatched pre or post
///   lengths, fewer than `3` pre-treatment periods, empty post-treatment period, any
///   non-finite value, `confidence_level` outside `(0, 1)`, or `incremental_cost` non-finite or
///   `<= 0`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `pre_control.len() > MAX_TBR_PERIODS`
///   or `post_control.len() > MAX_TBR_PERIODS`.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): pre-period control
///   series has zero variance (`S_xx == 0`) or varies by rounding alone: see
///   [Predictor precision](crate::panel#predictor-precision).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate sums or interval
///   endpoints overflow `binary64`.
///
/// # Source
///
/// J. Kerman, P. Wang, and J. Vaver (2017), *Estimating Ad Effectiveness Using Geo
/// Experiments in a Time-Based Regression Framework*, Google Research technical report
/// (`https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/45950.pdf`,
/// Sec. 3 eq. 1 p. 4; Sec. 9.1–9.3 eqs. 2–9 pp. 17–18; Sec. 9.5 eq. 12 p. 19).
///
/// # Examples
///
/// ```
/// use marketing::geo_experiment::{TimeBasedRegressionInput, time_based_regression};
///
/// let res = time_based_regression(&TimeBasedRegressionInput {
///     pre_control: &[10.0, 20.0, 30.0, 40.0],
///     pre_treated: &[25.0, 45.0, 65.0, 85.0],
///     post_control: &[20.0, 30.0],
///     post_treated: &[55.0, 75.0],
///     confidence_level: 0.95,
///     incremental_cost: Some(10.0),
/// })?;
/// assert!((res.intercept - 5.0).abs() < 1e-12);
/// assert!((res.slope - 2.0).abs() < 1e-12);
/// assert!((res.cumulative_effect - 20.0).abs() < 1e-12);
/// assert!((res.iroas.unwrap() - 2.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::geo_experiment::time_based_regression;
///
/// let _ = time_based_regression(
///     &[25.0, 45.0, 65.0],
///     &[10.0, 20.0, 30.0],
///     &[55.0],
///     &[20.0],
///     0.95,
///     None,
/// );
/// ```
pub fn time_based_regression(
    input: &TimeBasedRegressionInput<'_>,
) -> Result<TimeBasedRegressionResult, Error> {
    let TimeBasedRegressionInput {
        pre_control,
        pre_treated,
        post_control,
        post_treated,
        confidence_level: confidence,
        incremental_cost,
    } = *input;
    let n = pre_control.len();
    let t_len = post_control.len();

    if n != pre_treated.len() {
        return Err(Error::invalid(
            "Pre-period control and treated series must have equal lengths.",
        ));
    }
    if t_len != post_treated.len() {
        return Err(Error::invalid(
            "Post-period control and treated series must have equal lengths.",
        ));
    }
    if n < 3 {
        return Err(Error::invalid(
            "Time-Based Regression requires at least 3 pre-treatment periods (df = n - 2 >= 1).",
        ));
    }
    if t_len == 0 {
        return Err(Error::invalid(
            "Time-Based Regression requires at least 1 post-treatment period.",
        ));
    }
    if n > MAX_TBR_PERIODS || t_len > MAX_TBR_PERIODS {
        return Err(Error::work_limit("Series length exceeds MAX_TBR_PERIODS."));
    }
    if pre_control.iter().any(|v| !v.is_finite())
        || pre_treated.iter().any(|v| !v.is_finite())
        || post_control.iter().any(|v| !v.is_finite())
        || post_treated.iter().any(|v| !v.is_finite())
    {
        return Err(Error::invalid(
            "All pre- and post-treatment series values must be finite.",
        ));
    }
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(Error::invalid(
            "Confidence level must be a finite fraction strictly inside (0, 1) (for example, 0.95 for 95%, not 95).",
        ));
    }
    if let Some(cost) = incremental_cost
        && (!cost.is_finite() || cost <= 0.0)
    {
        return Err(Error::invalid(
            "Incremental cost must be finite and strictly positive.",
        ));
    }

    // A response at the one level of the series before treatment is that level after it too.
    let post_treated = &match level(pre_treated) {
        Some(level) => (post_treated.iter())
            .map(|&y| if same_on_paper(y, level) { level } else { y })
            .collect(),
        None => Cow::Borrowed(post_treated),
    }[..];
    let pre_treated = &leveled(pre_treated)[..];
    let n_f = n as f64;

    // Everything below works in units of `sx` and `sy`, powers of two close to the largest deviations, so that
    // `S_xx`, `S_xy`, `S_yy` and `RSS` never overflow at 1e200 or underflow at 1e-200.
    let x_mean = Mean::of(pre_control, "Pre-period control mean overflowed binary64.")?;
    let y_mean = Mean::of(pre_treated, "Pre-period treated mean overflowed binary64.")?;
    let no_variance = || {
        Error::not_identified(
            "Pre-period control series is constant up to rounding; regression slope is not identified.",
        )
    };
    if crate::close_fit::constant(pre_control.iter().copied()) {
        return Err(no_variance());
    }
    let sx = x_mean
        .scale(
            pre_control,
            "Pre-period control deviation overflowed binary64.",
        )?
        .ok_or_else(no_variance)?;
    let sy = y_mean
        .scale(
            pre_treated,
            "Pre-period treated deviation overflowed binary64.",
        )?
        .unwrap_or(1.0);

    let mut s_xx = dd::ZERO;
    let mut s_xy = dd::ZERO;
    let mut s_yy = dd::ZERO;
    for (&x, &y) in pre_control.iter().zip(pre_treated) {
        let ux = x_mean.deviation(x, sx);
        let uy = y_mean.deviation(y, sy);
        s_xx = dd::add(s_xx, dd::mul(ux, ux));
        s_xy = dd::add(s_xy, dd::mul(ux, uy));
        s_yy = dd::add(s_yy, dd::mul(uy, uy));
    }
    let (s_xx_hat, s_yy_hat) = (s_xx.hi, s_yy.hi);
    if s_xx_hat <= 0.0 {
        return Err(no_variance());
    }
    // The slope in units of `sy / sx`.
    let slope_hat = dd::div(s_xy, s_xx);
    let ratio = sy / sx;
    let slope = if ratio.is_finite() && ratio != 0.0 {
        slope_hat.hi * ratio
    } else {
        (slope_hat.hi * sy) / sx
    };
    if !slope.is_finite() {
        return Err(Error::out_of_range(
            "Pre-period OLS slope overflowed binary64.",
        ));
    }
    // `dy - slope * dx`, in units of `sy`.
    let off_the_line = |dy: Dd, dx: Dd| dd::sub(dy, dd::mul(slope_hat, dx)).hi;
    // The fitted value at a deviation `dx`, and the sizes of its two parts.
    let fitted = |dx: Dd| {
        let moved = dd::mul(slope_hat, dx);
        let moved = Dd {
            hi: moved.hi * sy,
            lo: moved.lo * sy,
        };
        let [mean, rest, _] = y_mean.0;
        let fit = dd::add(Dd { hi: mean, lo: rest }, moved).hi;
        (fit, mean.abs() + moved.hi.abs())
    };
    let mut intercept = {
        let [x_bar, x_rest, _] = x_mean.0;
        let [y_bar, y_rest, _] = y_mean.0;
        let slope_lo = if ratio.is_finite() {
            slope_hat.lo * ratio
        } else {
            0.0
        };
        let at_mean = dd::mul(
            Dd {
                hi: slope,
                lo: slope_lo,
            },
            Dd {
                hi: x_bar,
                lo: x_rest,
            },
        );
        dd::sub(
            Dd {
                hi: y_bar,
                lo: y_rest,
            },
            at_mean,
        )
        .hi
    };
    if !intercept.is_finite() {
        return Err(Error::out_of_range(
            "Pre-period OLS intercept overflowed binary64.",
        ));
    }

    // The fit is perfect when every pre-period point lies on the line through two of them. That is decided without
    // rounding, unless a term underflows, on the numbers as they are stored or, when both series are typed decimals,
    // as they are on paper.
    let other = (pre_control.iter())
        .position(|&v| v != pre_control[0])
        .ok_or_else(no_variance)?;
    let line_through = |xs: &[f64], ys: &[f64], x_scale: f64, y_scale: f64| LineThrough {
        x: xs[0],
        y: ys[0],
        x_step: in_units(dd::two_sum(xs[other], -xs[0]), x_scale),
        y_step: in_units(dd::two_sum(ys[other], -ys[0]), y_scale),
        x_scale,
        y_scale,
    };
    let typed = (whole_steps([pre_control, post_control]))
        .zip(whole_steps([pre_treated, post_treated]))
        .and_then(|(control, treated)| {
            let per_unit = treated.per_unit;
            let ([xs, control], [ys, treated]) = (control.lists, treated.lists);
            let line = line_through(&xs, &ys, 1.0, 1.0);
            line.holds_all(&xs, &ys).then_some(PerfectLine {
                line,
                control: control.into(),
                treated: treated.into(),
                per_unit,
            })
        });
    let perfect = typed.or_else(|| {
        let line = line_through(pre_control, pre_treated, sx, sy);
        (line.holds_all(pre_control, pre_treated)).then_some(PerfectLine {
            line,
            control: post_control.into(),
            treated: post_treated.into(),
            per_unit: 1.0,
        })
    });
    // Typed periods before can lie on a line on paper next to calculated ones after it.
    let value = |t: usize, j: usize| [pre_control, pre_treated][j][t];
    let has_spread = perfect.is_none() && !plane_through(n, 1, value, false)?[2] && {
        let squares = (pre_control.iter().zip(pre_treated))
            .map(|(&x, &y)| off_the_line(y_mean.deviation(y, sy), x_mean.deviation(x, sx)).powi(2));
        crate::products::row_sum(squares)
            > rounding_leaves(pre_treated, &[(slope, pre_control)], sy)
    };
    if let Some(perfect) = &perfect {
        let mut at_zero = ExactSum::new();
        if let Some(terms) = perfect.line.off_line(0.0, 0.0) {
            terms.iter().for_each(|&t| at_zero.add(-t));
            let exact = perfect.line.effect(&at_zero);
            intercept = exact.map_or(intercept, |v| v / perfect.per_unit);
        }
    }

    let mut pre_fitted = Vec::new();
    let mut pre_residuals = Vec::new();
    pre_fitted
        .try_reserve_exact(n)
        .map_err(|_| Error::work_limit("Unable to allocate TBR pre-period fitted vector."))?;
    pre_residuals
        .try_reserve_exact(n)
        .map_err(|_| Error::work_limit("Unable to allocate TBR pre-period residual vector."))?;
    // The largest residual, and later their sum of squares, in units of `sy`.
    let mut sr = 0.0_f64;
    for (&x, &y) in pre_control.iter().zip(pre_treated) {
        let dx = x_mean.deviation(x, sx);
        let r = if !has_spread {
            0.0
        } else {
            off_the_line(y_mean.deviation(y, sy), dx)
        };
        let fit_y = if !has_spread { y } else { fitted(dx).0 };
        if !fit_y.is_finite() || !(r * sy).is_finite() {
            return Err(Error::out_of_range(
                "Pre-period regression fitted value or residual overflowed binary64.",
            ));
        }
        pre_fitted.push(normalize_zero(fit_y));
        pre_residuals.push(normalize_zero(r * sy));
        sr = sr.max(r.abs());
    }
    let df = n - 2;
    let (rss_hat, residual_std) = if sr == 0.0 {
        (0.0, 0.0)
    } else {
        let mut rss_acc = ExactSum::new();
        for (&x, &y) in pre_control.iter().zip(pre_treated) {
            let r = off_the_line(y_mean.deviation(y, sy), x_mean.deviation(x, sx));
            let u = r / sr;
            rss_acc.add(u * u);
        }
        let rh = rss_acc
            .sum("Pre-period residual sum of squares overflowed binary64.")?
            .max(0.0);
        let std = sr * (rh / (df as f64)).sqrt() * sy;
        if !std.is_finite() {
            return Err(Error::out_of_range(
                "Pre-period residual standard deviation overflowed binary64.",
            ));
        }
        (rh, std)
    };

    let pre_r_squared = if s_yy_hat > 0.0 {
        let rss_over_syy = (sr * sr) * (rss_hat / s_yy_hat);
        (1.0 - rss_over_syy).clamp(0.0, 1.0)
    } else if sr == 0.0 {
        1.0
    } else {
        0.0
    };

    let mut post_counterfactual = Vec::new();
    let mut pointwise_effects = Vec::new();
    post_counterfactual
        .try_reserve_exact(t_len)
        .map_err(|_| Error::work_limit("Unable to allocate TBR counterfactual vector."))?;
    pointwise_effects
        .try_reserve_exact(t_len)
        .map_err(|_| Error::work_limit("Unable to allocate TBR pointwise effect vector."))?;
    let mut obs_acc = ExactSum::new();
    let mut cf_acc = ExactSum::new();
    // Without a spread to compare an effect with, a last digit would decide whether there is one. The effects of a
    // perfect fit are therefore taken from exact sums.
    let mut exact = [ExactSum::new(), ExactSum::new()];
    for (t, (&x, &y)) in post_control.iter().zip(post_treated.iter()).enumerate() {
        let dx = x_mean.deviation(x, sx);
        let on_a_perfect_line = perfect.as_ref().and_then(|line| {
            exact.iter_mut().for_each(ExactSum::clear);
            line.add(t, exact.each_mut())?;
            line.values(exact.each_ref())
        });
        let [phi, y_hat] = on_a_perfect_line.unwrap_or_else(|| {
            let phi = off_the_line(y_mean.deviation(y, sy), dx) * sy;
            [phi, fitted(dx).0]
        });
        if !y_hat.is_finite() || !phi.is_finite() {
            return Err(Error::out_of_range(
                "Post-period counterfactual prediction overflowed binary64.",
            ));
        }
        let y_hat_n = normalize_zero(y_hat);
        obs_acc.add(y);
        cf_acc.add(y_hat_n);
        post_counterfactual.push(y_hat_n);
        pointwise_effects.push(normalize_zero(phi));
    }

    let cumulative_observed =
        obs_acc.sum("Post-period cumulative observed response overflowed binary64.")?;
    let mut cumulative_counterfactual =
        cf_acc.sum("Post-period cumulative counterfactual overflowed binary64.")?;
    let t_crit = student_t_central_quantile(confidence, df as f64)?;

    // The scale is above zero wherever this is used.
    let prob_positive_of = |eff: f64, scale: f64| {
        let beyond = 0.5 * student_t_two_sided_p_value(eff / scale, df as f64)?;
        Ok::<_, Error>(if eff > 0.0 { 1.0 - beyond } else { beyond })
    };
    let known = |v: f64| has_spread.then(|| normalize_zero(v));

    // Single-period predictive intervals and running cumulative prefix trajectory (eqs. 2-6, 9).
    let mut pointwise_predictions = Vec::new();
    let mut cumulative_trajectory = Vec::new();
    pointwise_predictions
        .try_reserve_exact(t_len)
        .map_err(|_| Error::work_limit("Unable to allocate TBR pointwise predictions."))?;
    cumulative_trajectory
        .try_reserve_exact(t_len)
        .map_err(|_| Error::work_limit("Unable to allocate TBR cumulative trajectory."))?;
    let mut dx_prefix_acc = ExactSum::new();
    let mut dy_prefix_acc = ExactSum::new();
    let mut exact_prefix = perfect
        .is_some()
        .then(|| [ExactSum::new(), ExactSum::new()]);
    for idx in 0..t_len {
        let x = post_control[idx];
        let y = post_treated[idx];
        let y_hat = post_counterfactual[idx];
        let phi = pointwise_effects[idx];
        let dx_i = x_mean.deviation(x, sx);
        let vf_i = 1.0 + 1.0 / n_f + (dx_i.hi * dx_i.hi) / s_xx_hat;
        let scale_i = if !has_spread && vf_i.is_finite() {
            0.0
        } else {
            residual_std * vf_i.sqrt()
        };
        let hw_i = t_crit * scale_i;
        let cf_lo = y_hat - hw_i;
        let cf_hi = y_hat + hw_i;
        let eff_lo = phi - hw_i;
        let eff_hi = phi + hw_i;
        if !scale_i.is_finite()
            || !hw_i.is_finite()
            || !cf_lo.is_finite()
            || !cf_hi.is_finite()
            || !eff_lo.is_finite()
            || !eff_hi.is_finite()
        {
            return Err(Error::out_of_range(
                "Pointwise TBR predictive interval overflowed binary64.",
            ));
        }
        let relative_effect = if y_hat.abs() > NOTHING_LEFT * fitted(dx_i).1 {
            let rel = phi / y_hat;
            if rel.is_finite() {
                Some(normalize_zero(rel))
            } else {
                None
            }
        } else {
            None
        };
        pointwise_predictions.push(TbrPointwisePrediction {
            counterfactual: y_hat,
            effect: phi,
            relative_effect,
            prediction_scale: known(scale_i),
            counterfactual_ci_lower: known(cf_lo),
            counterfactual_ci_upper: known(cf_hi),
            effect_ci_lower: known(eff_lo),
            effect_ci_upper: known(eff_hi),
        });

        x_mean.add_deviation(x, &mut dx_prefix_acc);
        y_mean.add_deviation(y, &mut dy_prefix_acc);
        let mut exact_so_far = None;
        if let Some((line, mut sums)) = perfect.as_ref().zip(exact_prefix.take()) {
            exact_so_far =
                (line.add(idx, sums.each_mut())).and_then(|()| line.values(sums.each_ref()));
            exact_prefix = exact_so_far.map(|_| sums);
        }
        let k_f = (idx + 1) as f64;
        let dx_sum = sum_in_units(
            &dx_prefix_acc,
            sx,
            "Post-period prefix control sum overflowed binary64.",
        )?;
        let dy_sum = sum_in_units(
            &dy_prefix_acc,
            sy,
            "Post-period prefix treated sum overflowed binary64.",
        )?;
        let c_eff = exact_so_far.map_or_else(|| off_the_line(dy_sum, dx_sum) * sy, |v| v[0]);
        if let Some([_, predicted]) = exact_so_far {
            cumulative_counterfactual = predicted;
        }
        let vf_k = k_f + (k_f * k_f) / n_f + (dx_sum.hi * dx_sum.hi) / s_xx_hat;
        let c_scale = if !has_spread && vf_k.is_finite() {
            0.0
        } else {
            residual_std * vf_k.sqrt()
        };
        let hw_k = t_crit * c_scale;
        let c_lo = c_eff - hw_k;
        let c_hi = c_eff + hw_k;
        if !c_eff.is_finite()
            || !c_scale.is_finite()
            || !hw_k.is_finite()
            || !c_lo.is_finite()
            || !c_hi.is_finite()
        {
            return Err(Error::out_of_range(
                "Running cumulative TBR predictive interval overflowed binary64.",
            ));
        }
        let step = TbrCumulativeStep {
            post_periods: idx + 1,
            cumulative_effect: normalize_zero(c_eff),
            cumulative_scale: known(c_scale),
            ci_lower: known(c_lo),
            ci_upper: known(c_hi),
            prob_positive: has_spread
                .then(|| prob_positive_of(c_eff, c_scale))
                .transpose()?,
        };
        cumulative_trajectory.push(step);
    }

    let TbrCumulativeStep {
        cumulative_effect,
        cumulative_scale,
        ci_lower,
        ci_upper,
        prob_positive,
        ..
    } = cumulative_trajectory[t_len - 1];

    let per_cost = |v: Option<f64>| {
        let Some((v, cost)) = v.zip(incremental_cost) else {
            return Ok(None);
        };
        let share = v / cost;
        if !share.is_finite() {
            return Err(Error::out_of_range(
                "Time-Based Regression iROAS overflowed binary64.",
            ));
        }
        Ok(Some(normalize_zero(share)))
    };
    let iroas = per_cost(Some(cumulative_effect))?;
    let iroas_scale = per_cost(cumulative_scale)?;
    let iroas_ci_lower = per_cost(ci_lower)?;
    let iroas_ci_upper = per_cost(ci_upper)?;

    Ok(TimeBasedRegressionResult {
        pre_periods: n,
        post_periods: t_len,
        intercept: normalize_zero(intercept),
        slope: normalize_zero(slope),
        residual_std: normalize_zero(residual_std),
        pre_r_squared: normalize_zero(pre_r_squared),
        df,
        pre_fitted,
        pre_residuals,
        post_counterfactual,
        pointwise_effects,
        pointwise_predictions,
        cumulative_trajectory,
        cumulative_observed: normalize_zero(cumulative_observed),
        cumulative_counterfactual: normalize_zero(cumulative_counterfactual),
        cumulative_effect: normalize_zero(cumulative_effect),
        cumulative_scale,
        confidence,
        ci_lower,
        ci_upper,
        prob_positive,
        incremental_cost,
        iroas,
        iroas_scale,
        iroas_ci_lower,
        iroas_ci_upper,
    })
}
