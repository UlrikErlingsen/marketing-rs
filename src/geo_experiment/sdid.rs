// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::simplex_qp::{penalized_gram, solve_simplex_qp};
use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::close_fit::{add_up_to_one, constant, one_difference, radius};
use crate::exact_sum::{ExactSum, centered_squares, exact_mean, mean_rest, power_of_two_below};

/// Maximum number of control units or pre-treatment periods supported by [`synthetic_did`].
pub const MAX_SDID_DIM: usize = 512;

/// Maximum panel cell count `(n_control + n_treated) * (t_pre + t_post)` admitted by
/// [`synthetic_did`] and [`sdid_weighted_contrast`].
pub const MAX_SDID_CELLS: usize = 5_000_000;

/// Result of Synthetic Difference-in-Differences ([`synthetic_did`])
/// (Arkhangelsky et al. 2021, eq. 1.1, Sec. 2.1 eqs. 2.1–2.3, Algorithm 1 & footnote 3).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SdidResult {
    /// Synthetic Difference-in-Differences treatment effect estimate `tau_hat_sdid` (eq. 1.1).
    pub estimate: f64,
    /// Regularized simplex control-unit weights `omega_hat` (length `n_control`, sum `1`).
    pub unit_weights: Vec<f64>,
    /// Fitted unit-balancing intercept `omega_0` from eq. (2.1).
    pub unit_intercept: f64,
    /// Simplex pre-period time weights `lambda_hat` (length `t_pre`, sum `1`) from eq. (2.3)
    /// with footnote 3 uniqueness regularization `1e-6 * sigma_hat`.
    pub time_weights: Vec<f64>,
    /// Fitted time-balancing intercept `lambda_0` from eq. (2.3).
    pub time_intercept: f64,
    /// Control pre-treatment first-difference standard deviation `sigma_hat` (eq. 2.2).
    pub sigma_hat: f64,
    /// Unit-weight regularization scale `zeta = (n_treated * t_post)^{1/4} * sigma_hat` (eq. 2.2).
    pub zeta: f64,
    /// Time-weighted pre-treatment treated mean `sum_t lambda_t * Y_tr_bar_t`.
    pub treated_pre_weighted: f64,
    /// Post-treatment treated mean `Y_tr_post_bar`.
    pub treated_post_mean: f64,
    /// Doubly weighted pre-treatment control mean `sum_{i,t} omega_i * lambda_t * Y_{it}`.
    pub control_pre_weighted: f64,
    /// Unit-weighted post-treatment control mean `sum_i omega_i * Y_{i,post_bar}`.
    pub control_post_weighted: f64,
    /// Pre-treatment treated-minus-synthetic gaps `g_t = Y_tr_bar_t - sum_i omega_i Y_{it}`
    /// (length `t_pre`).
    pub pre_gaps: Vec<f64>,
    /// Post-treatment treated-minus-synthetic gaps `g_t` (length `t_post`).
    pub post_gaps: Vec<f64>,
    /// Mean treated trajectory `Y_tr_bar_t` across all `t_pre + t_post` periods.
    pub treated_mean_trajectory: Vec<f64>,
    /// Unit-weighted synthetic control trajectory `sum_i omega_i Y_{it}` across all
    /// `t_pre + t_post` periods.
    pub synthetic_control_trajectory: Vec<f64>,
    /// Intercept-shifted synthetic control trajectory `sum_i omega_i Y_{it} + omega_0`
    /// aligning pre-period levels for parallel-trends plotting (length `t_pre + t_post`).
    pub shifted_control_trajectory: Vec<f64>,
    /// Per-post-period dynamic SDID treatment effects `tau_s` (length `t_post`), equal to
    /// [`sdid_weighted_contrast`] evaluated on each single post period `s` with the fitted
    /// `unit_weights` and `time_weights`.
    pub dynamic_post_effects: Vec<f64>,
    /// Benchmark unweighted two-way Difference-in-Differences contrast using uniform unit
    /// weights `1 / n_control` and uniform pre-period weights `1 / t_pre`.
    pub unweighted_did: f64,
    /// Control unit weight Herfindahl–Hirschman concentration index `sum_i omega_i^2`.
    pub unit_weight_hhi: f64,
    /// Pre-period time weight Herfindahl–Hirschman concentration index `sum_t lambda_t^2`.
    pub time_weight_hhi: f64,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn validate_panel(
    control_outcomes: &[&[f64]],
    treated_outcomes: &[&[f64]],
    t_pre: usize,
    min_pre: usize,
) -> Result<(usize, usize, usize, usize), Error> {
    let n_co = control_outcomes.len();
    let n_tr = treated_outcomes.len();
    if n_co == 0 {
        return Err(Error::invalid(
            "Synthetic DiD requires at least one control unit.",
        ));
    }
    if n_tr == 0 {
        return Err(Error::invalid(
            "Synthetic DiD requires at least one treated unit.",
        ));
    }
    let t_tot = control_outcomes[0].len();
    if t_pre < min_pre {
        return Err(Error::invalid(
            "Synthetic DiD requires sufficient pre-treatment periods.",
        ));
    }
    if t_tot <= t_pre {
        return Err(Error::invalid(
            "Synthetic DiD requires at least one post-treatment period.",
        ));
    }
    let total_units = n_co
        .checked_add(n_tr)
        .ok_or_else(|| Error::work_limit("SDID panel exceeds MAX_SDID_CELLS (5,000,000)."))?;
    let total_cells = total_units
        .checked_mul(t_tot)
        .ok_or_else(|| Error::work_limit("SDID panel exceeds MAX_SDID_CELLS (5,000,000)."))?;
    if total_cells > MAX_SDID_CELLS {
        return Err(Error::work_limit(
            "SDID panel cell count exceeds MAX_SDID_CELLS (5,000,000).",
        ));
    }
    for row in control_outcomes {
        if row.len() != t_tot || row.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "All control outcome rows must have equal length with finite values.",
            ));
        }
    }
    for row in treated_outcomes {
        if row.len() != t_tot || row.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid(
                "All treated outcome rows must have equal length with finite values.",
            ));
        }
    }
    Ok((n_co, n_tr, t_tot, t_tot - t_pre))
}

const OVERFLOW: &str = "Synthetic DiD sum overflowed binary64.";

/// The mean of a non-empty slice with about 32 digits.
fn precise_mean(values: &[f64]) -> Result<Dd, Error> {
    let mean = exact_mean(values, OVERFLOW)?;
    Ok(dd::quick_two_sum(mean, mean_rest(values, mean, OVERFLOW)?))
}

/// The mean of the treated units in each period.
fn treated_period_means(treated_outcomes: &[&[f64]], t_tot: usize) -> Result<Vec<Dd>, Error> {
    let mut out = Vec::new();
    out.try_reserve_exact(t_tot)
        .map_err(|_| Error::work_limit("SDID mean buffer allocation exceeded memory."))?;
    let mut col = Vec::with_capacity(treated_outcomes.len());
    for t in 0..t_tot {
        col.clear();
        col.extend(treated_outcomes.iter().map(|row| row[t]));
        out.push(precise_mean(&col)?);
    }
    Ok(out)
}

/// A sum with about 32 digits and the size of its parts.
///
/// One value a trillion times as large as the others takes the digits of the others from a sum in
/// `binary64`, although its own share cancels later or has next to no weight.
#[derive(Clone, Copy)]
struct Sum {
    value: Dd,
    size: f64,
}

impl Sum {
    fn less(self, other: Self) -> Self {
        Self {
            value: dd::sub(self.value, other.value),
            size: self.size + other.size,
        }
    }

    /// The sum in `binary64`. What 32 digits leave of zero is zero.
    fn rounded(self, overflow_msg: &'static str) -> Result<f64, Error> {
        if !self.value.hi.is_finite() {
            return Err(Error::out_of_range(overflow_msg));
        }
        if self.value.hi.abs() <= dd::NOTHING_LEFT * self.size {
            return Ok(0.0);
        }
        Ok(self.value.hi)
    }
}

/// The sum of `values` times `weights`.
fn weighted(weights: &[Dd], values: impl Iterator<Item = Sum>) -> Sum {
    let start = Sum {
        value: dd::ZERO,
        size: 0.0,
    };
    weights
        .iter()
        .zip(values)
        .filter(|(w, _)| w.hi != 0.0)
        .fold(start, |sum, (&w, v)| Sum {
            value: dd::add(sum.value, dd::mul(v.value, w)),
            size: sum.size + w.hi * v.size,
        })
}

fn sum_of(value: Dd) -> Sum {
    Sum {
        value,
        size: value.hi.abs(),
    }
}

fn equal_weights(n: usize) -> Vec<Dd> {
    vec![dd::div(dd::ONE, Dd::from_f64(n as f64)); n]
}

/// The weighted double differences.
struct Contrast {
    /// Gaps in which the time fixed effects cancel, `g_t = sum_i omega_i (y_tr_bar[t] - y_co[i][t])`.
    gaps: Vec<f64>,
    /// `g_s - sum_t lambda_t g_t` for each period `s` after the start.
    effects: Vec<f64>,
    /// The mean of the effects.
    estimate: f64,
}

fn contrast(
    control_outcomes: &[&[f64]],
    y_tr_bar: &[Dd],
    t_pre: usize,
    unit_weights: &[Dd],
    time_weights: &[Dd],
) -> Result<Contrast, Error> {
    let mut gaps = Vec::with_capacity(y_tr_bar.len());
    for (t, &treated) in y_tr_bar.iter().enumerate() {
        if (control_outcomes.iter()).any(|row| !(treated.hi - row[t]).is_finite()) {
            return Err(Error::out_of_range("SDID period gap overflowed binary64."));
        }
        gaps.push(weighted(
            unit_weights,
            control_outcomes.iter().map(|row| Sum {
                value: dd::add_f64(dd::two_diff(treated.hi, row[t]), treated.lo),
                size: treated.hi.abs() + row[t].abs(),
            }),
        ));
    }
    // The first gap is taken from all others before they are combined, so that the unit fixed
    // effects (alpha_tr - sum_i omega_i alpha_i) cancel first.
    let anchor = gaps[0];
    let shifted: Vec<Sum> = gaps.iter().map(|gap| gap.less(anchor)).collect();
    if shifted.iter().any(|d| !d.value.hi.is_finite()) {
        return Err(Error::out_of_range(
            "SDID contrast difference overflowed binary64.",
        ));
    }
    let (pre, post) = shifted.split_at(t_pre);
    let before = weighted(time_weights, pre.iter().copied());
    let estimate = weighted(&equal_weights(post.len()), post.iter().copied()).less(before);
    let rounded = |sums: &mut dyn Iterator<Item = Sum>, overflow_msg| -> Result<Vec<f64>, Error> {
        sums.map(|sum| sum.rounded(overflow_msg)).collect()
    };
    Ok(Contrast {
        gaps: rounded(
            &mut gaps.iter().copied(),
            "SDID period gap overflowed binary64.",
        )?,
        effects: rounded(
            &mut post.iter().map(|d| d.less(before)),
            "SDID dynamic post-period contrast overflowed binary64.",
        )?,
        estimate: estimate.rounded("SDID treatment effect estimate overflowed binary64.")?,
    })
}

/// Named inputs for [`sdid_weighted_contrast`].
///
/// The field names show at the call site which panel is control or treated, and which weights
/// belong to units or periods.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdidContrastInput<'a> {
    /// Control-unit outcome rows (`n_control >= 1`, each of length `pre_periods + t_post`).
    pub control_outcomes: &'a [&'a [f64]],
    /// Treated-unit outcome rows (`n_treated >= 1`, each of length `pre_periods + t_post`).
    pub treated_outcomes: &'a [&'a [f64]],
    /// Count of pre-treatment periods (`>= 1`, strictly less than total columns).
    pub pre_periods: usize,
    /// Simplex weights over control units (length `n_control`, non-negative, sum `1.0`).
    pub unit_weights: &'a [f64],
    /// Simplex weights over pre-treatment periods (length `pre_periods`, non-negative, sum `1.0`).
    pub time_weights: &'a [f64],
}

/// Evaluates the Synthetic Difference-in-Differences weighted two-way fixed effects
/// contrast (Arkhangelsky et al. 2021, eq. 1.1 / Algorithm 1 step 4) for caller-supplied
/// simplex unit weights `unit_weights` and pre-period time weights `time_weights`.
///
/// The campaign must not reach the comparison regions (see the
/// [module](crate::geo_experiment#what-the-data-must-be-like)).
///
/// Weights that were rounded, such as three times `0.333333333`, are divided by their sum with about
/// 32 digits. A unit or a period with a weight of zero then has no part in the answer.
///
/// # Units
///
/// - `control_outcomes` and `treated_outcomes`: arbitrary consistent outcome units per unit-period.
/// - `unit_weights` and `time_weights`: dimensionless simplex weights summing to `1.0`.
/// - Return value: estimated average treatment effect in the same outcome units as the panel.
///
/// # Limits
///
/// Total panel cells `(n_control + n_treated) * (pre_periods + t_post)` capped at [`MAX_SDID_CELLS`]
/// (`5,000,000`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): invalid panel dimensions,
///   non-finite outcomes, mismatched weight lengths, negative weights, or weights not summing
///   to `1.0` within `1e-9`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): panel cell count exceeds
///   [`MAX_SDID_CELLS`] (`5,000,000`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate sums overflow
///   `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::geo_experiment::{SdidContrastInput, sdid_weighted_contrast};
///
/// let tau = sdid_weighted_contrast(&SdidContrastInput {
///     control_outcomes: &[&[8.0, 12.0, 14.0], &[12.0, 12.0, 16.0]],
///     treated_outcomes: &[&[12.0, 14.0, 20.0]],
///     pre_periods: 2,
///     unit_weights: &[0.25, 0.75],
///     time_weights: &[0.5, 0.5],
/// })?;
/// assert!((tau - 3.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::geo_experiment::sdid_weighted_contrast;
///
/// let _ = sdid_weighted_contrast(&[&[12.0, 14.0, 20.0]], &[&[8.0, 12.0, 14.0]], 2, &[1.0], &[0.5, 0.5]);
/// ```
pub fn sdid_weighted_contrast(input: &SdidContrastInput<'_>) -> Result<f64, Error> {
    let SdidContrastInput {
        control_outcomes,
        treated_outcomes,
        pre_periods: t_pre,
        unit_weights,
        time_weights,
    } = *input;
    let (n_co, _n_tr, t_tot, _t_post) =
        validate_panel(control_outcomes, treated_outcomes, t_pre, 1)?;
    if unit_weights.len() != n_co || time_weights.len() != t_pre {
        return Err(Error::invalid(
            "unit_weights must match control count and time_weights must match pre_periods.",
        ));
    }
    if unit_weights.iter().any(|&v| !v.is_finite() || v < 0.0)
        || time_weights.iter().any(|&v| !v.is_finite() || v < 0.0)
    {
        return Err(Error::invalid(
            "SDID unit and time weights must be finite and non-negative.",
        ));
    }
    // The levels cancel only when the weights sum to one with all digits.
    let normalized = |weights: &[f64]| -> Result<Vec<Dd>, Error> {
        let mut sum = ExactSum::new();
        weights.iter().for_each(|&w| sum.add(w));
        let total = sum.sum(OVERFLOW)?;
        if !add_up_to_one(weights, 1e-9) {
            return Err(Error::invalid(
                "SDID unit_weights and time_weights must each sum to 1.0.",
            ));
        }
        sum.add(-total);
        let total = dd::quick_two_sum(total, sum.sum(OVERFLOW)?);
        let share = |&w: &f64| dd::div(Dd::from_f64(w), total);
        Ok(weights.iter().map(share).collect())
    };
    let (unit_weights, time_weights) = (normalized(unit_weights)?, normalized(time_weights)?);

    let y_tr_bar = treated_period_means(treated_outcomes, t_tot)?;
    let found = contrast(
        control_outcomes,
        &y_tr_bar,
        t_pre,
        &unit_weights,
        &time_weights,
    )?;
    Ok(found.estimate)
}

/// Named inputs for [`synthetic_did`].
///
/// The field names show at the call site which panel is control and which is treated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdidInput<'a> {
    /// Control-unit outcome rows (`1 <= n_control <= MAX_SDID_DIM`, each of length `pre_periods + t_post`).
    pub control_outcomes: &'a [&'a [f64]],
    /// Treated-unit outcome rows (`n_treated >= 1`, each of length `pre_periods + t_post`).
    pub treated_outcomes: &'a [&'a [f64]],
    /// Count of pre-treatment periods (`2 <= pre_periods <= MAX_SDID_DIM`, strictly less than total columns).
    pub pre_periods: usize,
}

/// Estimates the Synthetic Difference-in-Differences treatment effect together with its
/// unit and time weights (Arkhangelsky et al. 2021, Algorithm 1, eqs. 1.1 and 2.1–2.3,
/// footnote 3).
///
/// The campaign must not reach the comparison regions (see the
/// [module](crate::geo_experiment#what-the-data-must-be-like)).
///
/// # Accuracy
///
/// The weights solve the two regularized least-squares problems up to rounding. Each
/// problem has one solution. The solver works with about 32 digits and bounds the distance to that
/// solution. It refuses when the bound for the weights is above `1e-9`.
///
/// On almost 15,000 random panels with 2 to 8 control units and 2 to 12 earlier periods, compared
/// with solutions of 110 digits, the largest error of a weight was about `1e-12`.
///
/// The estimate, the gaps and the trajectories come from the weights before they are rounded, with
/// about 32 digits, so that one value far larger than the rest costs the others no digits. On 6,000
/// random panels with up to 6 control units, three in four with one control value 1,000 to `1e12`
/// times too large, every number of the result agreed with a solution of 75 digits to `3e-16` of its
/// size, or of one where it is smaller. A gap or an effect below `1e-26` of the outcomes it is made
/// of counts as zero.
///
/// With more earlier periods than control units, many period weights can fit equally well, and the
/// penalty of footnote 3, a millionth of `sigma_hat`, chooses among them. The bound above still
/// holds for the numbers given. When two earlier periods differ by the same amount in every
/// control unit, or an earlier period is a mix of others, that choice can react to a change in the
/// last digits of the outcomes.
///
/// Requires a balanced panel with `n_control >= 1` control units, `n_treated >= 1` treated
/// units, `pre_periods >= 2` pre-treatment periods (for first-difference scale estimation in eq. 2.2),
/// and `t_post >= 1` post-treatment periods, with `n_control <= MAX_SDID_DIM`,
/// `pre_periods <= MAX_SDID_DIM`, and `(n_control + n_treated) * (pre_periods + t_post) <= MAX_SDID_CELLS`.
///
/// # Units
///
/// - `control_outcomes` and `treated_outcomes`: arbitrary consistent outcome units per unit-period.
/// - `pre_periods`: pre-treatment period count (`>= 2`).
/// - Returned `estimate`, `unweighted_did`, `dynamic_post_effects`, trajectories, gaps,
///   `unit_intercept`, `time_intercept`, `sigma_hat`, and `zeta`: outcome units;
///   `unit_weights`, `time_weights`, `unit_weight_hhi`, and `time_weight_hhi`: dimensionless.
///
/// # Limits
///
/// - At most [`MAX_SDID_DIM`] (`512`) control units and at most [`MAX_SDID_DIM`] (`512`)
///   pre-treatment periods.
/// - Total panel cells capped at [`MAX_SDID_CELLS`] (`5,000,000`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): invalid or unbalanced panel,
///   `pre_periods < 2`, `t_post < 1`, or non-finite values.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `n_control > MAX_SDID_DIM`,
///   `pre_periods > MAX_SDID_DIM`, or panel cell count exceeds [`MAX_SDID_CELLS`] (`5,000,000`).
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): control pre-treatment first
///   differences are all equal, leaving the eq. (2.2) regularization scale undefined. Differences
///   that vary by no more than four last digits of the largest outcome, or by the rule in [Predictor
///   precision](crate::panel#predictor-precision), are equal.
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed): `sigma_hat` is so small next to
///   the outcome differences that the weights are not certain to `1e-9`. It takes a control unit
///   that moves by thousands of times the usual change from period to period.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate quantities
///   overflow `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::geo_experiment::{SdidInput, synthetic_did};
///
/// let res = synthetic_did(&SdidInput {
///     control_outcomes: &[
///         &[10.0, 12.0, 13.5, 16.0, 17.5, 19.5, 21.0],
///         &[20.0, 21.0, 23.0, 24.5, 27.0, 28.0, 30.0],
///         &[15.0, 18.0, 19.0, 22.0, 24.0, 26.5, 29.0],
///     ],
///     treated_outcomes: &[&[14.0, 16.5, 18.0, 21.0, 23.0, 29.5, 33.0]],
///     pre_periods: 5,
/// })?;
/// assert!((res.unit_weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// assert!((res.time_weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// assert!(res.estimate > 0.0);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::geo_experiment::synthetic_did;
///
/// let _ = synthetic_did(&[&[14.0, 16.5, 29.5]], &[&[10.0, 12.0, 19.5]], 2);
/// ```
pub fn synthetic_did(input: &SdidInput<'_>) -> Result<SdidResult, Error> {
    let SdidInput {
        control_outcomes,
        treated_outcomes,
        pre_periods: t_pre,
    } = *input;
    let (n_co, n_tr, t_tot, t_post) = validate_panel(control_outcomes, treated_outcomes, t_pre, 2)?;
    if n_co > MAX_SDID_DIM || t_pre > MAX_SDID_DIM {
        return Err(Error::work_limit(
            "Control unit count and pre_periods must each be at most MAX_SDID_DIM (512).",
        ));
    }

    // Step 1: Eq. (2.2) control pre-period first-difference standard deviation sigma_hat and zeta.
    let n_diffs = n_co * (t_pre - 1);
    let mut diffs = Vec::with_capacity(n_diffs);
    for row in control_outcomes {
        for pair in row[..t_pre].windows(2) {
            let d = pair[1] - pair[0];
            if !d.is_finite() {
                return Err(Error::out_of_range(
                    "SDID first difference overflowed binary64.",
                ));
            }
            diffs.push(d);
        }
    }
    let d_bar = exact_mean(&diffs, "Synthetic DiD sum overflowed binary64.")?;
    let step_ends = |k: usize| -> Vec<f64> {
        let rows = control_outcomes.iter();
        let pairs = rows.flat_map(|row| row[..t_pre].windows(2));
        pairs.map(|pair| pair[k]).collect()
    };
    let one_change = one_difference(&step_ends(1), &step_ends(0)).is_some();
    let mut max_dev = 0.0_f64;
    for &d in &diffs {
        let dev = (d - d_bar).abs();
        if !dev.is_finite() {
            return Err(Error::out_of_range(
                "SDID first-difference deviation overflowed binary64.",
            ));
        }
        max_dev = max_dev.max(dev);
    }
    // Changes that differ by no more than rounding of the outcomes are equal.
    let outcomes = control_outcomes.iter().flat_map(|row| &row[..t_pre]);
    let rounding = outcomes.map(|&v| radius(v)).fold(0.0, f64::max);
    if one_change || max_dev <= rounding || constant(diffs.iter().copied()) {
        return Err(Error::not_identified(
            "Control pre-treatment first differences are the same up to rounding; the SDID regularization scale sigma_hat is not identified.",
        ));
    }
    let diff_squares = centered_squares(
        diffs.iter().map(|d| (d - d_bar) / max_dev),
        "Synthetic DiD sum overflowed binary64.",
    )?;
    let sigma_hat = max_dev * (diff_squares / (n_diffs as f64)).sqrt();
    if !sigma_hat.is_finite() {
        return Err(Error::out_of_range(
            "SDID regularization scale sigma_hat overflowed binary64.",
        ));
    }
    if sigma_hat <= 0.0 {
        return Err(Error::not_identified(
            "Control pre-treatment first differences are the same up to rounding; the SDID regularization scale sigma_hat is not identified.",
        ));
    }
    // The square of sigma_hat in the unit `max_dev`, with about 32 digits: a penalty that is off in
    // the last digit moves the weight of a very large value by more than the other values bear.
    let unit = power_of_two_below(max_dev);
    let (total, squares) = (control_outcomes.iter())
        .flat_map(|row| row[..t_pre].windows(2))
        .map(|pair| dd::two_diff(pair[1] / unit, pair[0] / unit))
        .map(|d| dd::sub_f64(d, d_bar / unit))
        .fold((dd::ZERO, dd::ZERO), |(total, squares), d| {
            (dd::add(total, d), dd::add(squares, dd::mul(d, d)))
        });
    let count = Dd::from_f64(n_diffs as f64);
    let variance = dd::sub(
        dd::div(squares, count),
        dd::mul(dd::div(total, count), dd::div(total, count)),
    );
    let zeta = ((n_tr as f64) * (t_post as f64)).powf(0.25) * sigma_hat;
    if !zeta.is_finite() {
        return Err(Error::out_of_range(
            "SDID unit regularization scale zeta overflowed binary64.",
        ));
    }

    // Step 2: Eq. (2.1) unit weights (omega_0 eliminated by demeaning each unit over pre-periods).
    let y_tr_bar = treated_period_means(treated_outcomes, t_tot)?;
    let y_tr_pre_mean = weighted(
        &equal_weights(t_pre),
        y_tr_bar[..t_pre].iter().map(|&v| sum_of(v)),
    );
    let mut y_co_pre_mean = Vec::with_capacity(n_co);
    for row in control_outcomes {
        y_co_pre_mean.push(sum_of(precise_mean(&row[..t_pre])?));
    }

    // Double-differenced residual e_unit[i][t] = (Y_{it} - Y_{i,pre_bar}) - (Y_tr_t - Y_tr_pre_bar)
    // cancels BOTH unit fixed effects (within-unit demeaning) and time fixed effects (Y_i - Y_tr).
    // Compute via `(Y_{it} - Y_tr_t) - (Y_{i,pre_bar} - Y_tr_pre_bar)` so huge time shifts cancel first!
    // In double-double arithmetic and scaled by a power of two, because one large value takes digits from all others.
    let pen_unit_root = zeta * (t_pre as f64).sqrt();
    let mut largest = pen_unit_root;
    for row in control_outcomes {
        for (&v, treated) in row[..t_pre].iter().zip(&y_tr_bar) {
            let d = v - treated.hi;
            if !d.is_finite() {
                return Err(Error::out_of_range(
                    "SDID pre-period unit difference overflowed binary64.",
                ));
            }
            largest = largest.max(d.abs());
        }
    }
    let u_scale = power_of_two_below(largest);
    let unit_rows: Vec<Vec<Dd>> = (control_outcomes.iter())
        .map(|row| {
            let mut gaps: Vec<Dd> = (row[..t_pre].iter())
                .zip(&y_tr_bar)
                .map(|(&v, treated)| {
                    let d = dd::two_diff(v / u_scale, treated.hi / u_scale);
                    dd::sub_f64(d, treated.lo / u_scale)
                })
                .collect();
            let sum = gaps.iter().fold(dd::ZERO, |sum, &d| dd::add(sum, d));
            let mean = dd::div(sum, Dd::from_f64(t_pre as f64));
            gaps.iter_mut().for_each(|d| *d = dd::sub(*d, mean));
            gaps
        })
        .collect();
    // `variance` times `factor`, in the square of `scale`.
    let penalty = |factor: Dd, scale: f64| {
        dd::mul_f64(
            dd::mul_f64(dd::mul(variance, factor), unit / scale),
            unit / scale,
        )
    };
    let pen_unit_hat = penalty(
        dd::mul_f64(
            dd::sqrt(Dd::from_f64(n_tr as f64 * t_post as f64)),
            t_pre as f64,
        ),
        u_scale,
    );
    let q_unit = penalized_gram(&unit_rows, pen_unit_hat);
    let units = solve_simplex_qp(n_co, &q_unit, pen_unit_hat.hi, t_pre)?;

    let unit_intercept = weighted(
        &units.exact,
        y_co_pre_mean.iter().map(|&co| y_tr_pre_mean.less(co)),
    )
    .rounded(OVERFLOW)?;

    // Step 3: Eq. (2.3) + footnote 3 time weights.
    // Because sum_t lambda_t = 1, (Y_{it} - Y_{i,post_bar}) cancels unit fixed effects first,
    // and subtracting its column mean across controls cancels time fixed effects.
    let mut y_co_post_bar = Vec::with_capacity(n_co);
    for row in control_outcomes {
        y_co_post_bar.push(precise_mean(&row[t_pre..])?);
    }
    // The penalty is so small that rounding in these differences can outweigh it, so they are
    // formed with about 32 digits, scaled by a power of two.
    let mut largest = 1e-6 * sigma_hat * (n_co as f64).sqrt();
    for (row, post) in control_outcomes.iter().zip(&y_co_post_bar) {
        for &v in &row[..t_pre] {
            let d = v - post.hi;
            if !d.is_finite() {
                return Err(Error::out_of_range(
                    "SDID pre-post control difference overflowed binary64.",
                ));
            }
            largest = largest.max(d.abs());
        }
    }
    let t_scale = power_of_two_below(largest);
    let mut time_rows = vec![Vec::with_capacity(n_co); t_pre];
    for (row, post) in control_outcomes.iter().zip(&y_co_post_bar) {
        for (dst, &v) in time_rows.iter_mut().zip(&row[..t_pre]) {
            let d = dd::two_diff(v / t_scale, post.hi / t_scale);
            dst.push(dd::sub_f64(d, post.lo / t_scale));
        }
    }
    for row in &mut time_rows {
        let sum = row.iter().fold(dd::ZERO, |sum, &d| dd::add(sum, d));
        let mean = dd::div(sum, Dd::from_f64(n_co as f64));
        for d in row {
            *d = dd::sub(*d, mean);
        }
    }
    let millionth_squared = dd::div(dd::ONE, Dd::from_f64(1e12));
    let pen_time_hat = penalty(dd::mul_f64(millionth_squared, n_co as f64), t_scale);
    let q_time = penalized_gram(&time_rows, pen_time_hat);
    let times = solve_simplex_qp(t_pre, &q_time, pen_time_hat.hi, n_co)?;

    let pre_weighted: Vec<Sum> = (control_outcomes.iter())
        .map(|row| {
            let before = row[..t_pre].iter().map(|&v| sum_of(Dd::from_f64(v)));
            weighted(&times.exact, before)
        })
        .collect();
    // time_intercept = (1 / n_co) * sum_i (Y_{i,post_bar} - sum_t lambda_t Y_{it}).
    let time_intercept = weighted(
        &equal_weights(n_co),
        (y_co_post_bar.iter().zip(&pre_weighted)).map(|(&post, &pre)| sum_of(post).less(pre)),
    )
    .rounded(OVERFLOW)?;

    // Step 4: Eq. (1.1) weighted two-way fixed-effects contrast with double-FE cancellation, and
    // the same contrast for each period after the start by itself.
    let found = contrast(
        control_outcomes,
        &y_tr_bar,
        t_pre,
        &units.exact,
        &times.exact,
    )?;
    let mut pre_gaps = found.gaps;
    let post_gaps = pre_gaps.split_off(t_pre);

    // Synthetic control and intercept-shifted trajectories across all t_pre + t_post periods.
    let trajectory_overflow = "SDID synthetic control trajectory overflowed binary64.";
    let mut synthetic_control_trajectory = Vec::with_capacity(t_tot);
    let mut shifted_control_trajectory = Vec::with_capacity(t_tot);
    for t in 0..t_tot {
        let outcomes = || {
            control_outcomes
                .iter()
                .map(|row| sum_of(Dd::from_f64(row[t])))
        };
        let level = weighted(&units.exact, outcomes());
        let moved = outcomes()
            .zip(&y_co_pre_mean)
            .map(|(v, &mean)| v.less(mean));
        let moved = weighted(&units.exact, moved);
        let shifted = Sum {
            value: dd::add(y_tr_pre_mean.value, moved.value),
            size: y_tr_pre_mean.size + moved.size,
        };
        synthetic_control_trajectory.push(level.rounded(trajectory_overflow)?);
        shifted_control_trajectory.push(shifted.rounded(trajectory_overflow)?);
    }

    // Unweighted DiD benchmark contrast using uniform 1/n_co and 1/t_pre weights.
    let unweighted_did = contrast(
        control_outcomes,
        &y_tr_bar,
        t_pre,
        &equal_weights(n_co),
        &equal_weights(t_pre),
    )?
    .estimate;

    let (unit_weights, time_weights) = (units.weights, times.weights);
    let mut unit_hhi_acc = ExactSum::new();
    for &wi in &unit_weights {
        unit_hhi_acc.add(wi * wi);
    }
    let unit_weight_hhi = unit_hhi_acc.sum("Synthetic DiD sum overflowed binary64.")?;
    let mut time_hhi_acc = ExactSum::new();
    for &lt in &time_weights {
        time_hhi_acc.add(lt * lt);
    }
    let time_weight_hhi = time_hhi_acc.sum("Synthetic DiD sum overflowed binary64.")?;

    let treated = |periods: std::ops::Range<usize>| y_tr_bar[periods].iter().map(|&v| sum_of(v));
    let treated_pre_weighted = weighted(&times.exact, treated(0..t_pre)).rounded(OVERFLOW)?;
    let treated_post_mean =
        weighted(&equal_weights(t_post), treated(t_pre..t_tot)).rounded(OVERFLOW)?;
    let control_pre_weighted =
        weighted(&units.exact, pre_weighted.iter().copied()).rounded(OVERFLOW)?;
    let control_post_weighted =
        weighted(&units.exact, y_co_post_bar.iter().map(|&v| sum_of(v))).rounded(OVERFLOW)?;
    let treated_mean_trajectory: Vec<f64> = y_tr_bar.iter().map(|v| normalize_zero(v.hi)).collect();

    Ok(SdidResult {
        estimate: normalize_zero(found.estimate),
        unit_weights,
        unit_intercept: normalize_zero(unit_intercept),
        time_weights,
        time_intercept: normalize_zero(time_intercept),
        sigma_hat: normalize_zero(sigma_hat),
        zeta: normalize_zero(zeta),
        treated_pre_weighted: normalize_zero(treated_pre_weighted),
        treated_post_mean: normalize_zero(treated_post_mean),
        control_pre_weighted: normalize_zero(control_pre_weighted),
        control_post_weighted: normalize_zero(control_post_weighted),
        pre_gaps,
        post_gaps,
        treated_mean_trajectory,
        synthetic_control_trajectory,
        shifted_control_trajectory,
        dynamic_post_effects: found.effects,
        unweighted_did: normalize_zero(unweighted_did),
        unit_weight_hhi: normalize_zero(unit_weight_hhi),
        time_weight_hhi: normalize_zero(time_weight_hhi),
    })
}
