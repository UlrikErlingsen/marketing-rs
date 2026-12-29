// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::nearest::{close_mix, nearest_mix};
use super::simplex_qp::{penalized_gram, rounded, solve_positive, solve_simplex_qp};
use super::ties::{Before, is_whole, most_even};
use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::close_fit::SHARE;
use crate::exact_sum::{ExactSum, exact_mean, is_stored_exactly, mean_rest, power_of_two_below};
use crate::experiment::typed::whole_steps;

/// Maximum number of donor units supported by [`synthetic_control`] and
/// [`augmented_synthetic_control`].
pub const MAX_SYNTHETIC_DONORS: usize = 512;

/// Maximum number of pre-treatment predictors or post-treatment periods supported by
/// [`synthetic_control`] and [`augmented_synthetic_control`].
pub const MAX_SYNTHETIC_PERIODS: usize = 50_000;

/// Maximum work for the Gram matrix and for checking tied predictions in [`synthetic_control`] and
/// [`augmented_synthetic_control`].
pub const MAX_SYNTHETIC_WORK: usize = 100_000_000;

/// A gap below this share of the largest weighted difference is
/// indistinguishable from zero in the 32-digit calculation.
const NOTHING_LEFT: f64 = 1e-28;

/// Gaps below this share of the differences may come from rounding, so that the weights get more digits.
const NEARLY_NOTHING: f64 = 1e-13;

/// Result of classic simplex Synthetic Control ([`synthetic_control`])
/// (Abadie and Gardeazabal 2003; Abadie, Diamond, and Hainmueller 2010).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SyntheticControlResult {
    /// Fitted non-negative donor weights `w*` summing to `1.0` (length `J`).
    pub weights: Vec<f64>,
    /// Donor weight Herfindahl–Hirschman concentration index `sum_j w_j^2` in `[1/J, 1]`.
    pub weight_hhi: f64,
    /// Fitted pre-treatment synthetic trajectory `X_0 w*` (length `K`).
    pub pre_fitted: Vec<f64>,
    /// Pre-treatment treated-minus-synthetic gaps `x_1 - X_0 w*` (length `K`).
    pub pre_gaps: Vec<f64>,
    /// Minimized weighted pre-treatment squared discrepancy `(x_1 - X_0 w*)' V (x_1 - X_0 w*)`.
    pub pre_weighted_sse: f64,
    /// Weighted pre-treatment root mean squared error `sqrt(pre_weighted_sse / sum(v_weights))`.
    pub pre_rmse: f64,
    /// Post-treatment synthetic counterfactual trajectory `Y_0_post w*` (length `T_post`).
    pub post_counterfactual: Vec<f64>,
    /// Post-treatment estimated treatment effects `y_1_post - post_counterfactual` (length `T_post`).
    pub post_effects: Vec<f64>,
    /// Running cumulative post-treatment effects `sum_{r=0}^s post_effects[r]` (length `T_post`).
    pub cumulative_post_effects: Vec<f64>,
    /// Root mean squared post-treatment effect `sqrt(mean(post_effects^2))`.
    pub post_rmse: f64,
    /// Ratio `post_rmse / pre_rmse`, or `None` when `pre_rmse == 0.0` or the ratio overflows
    /// `binary64`. A mix of the donors that reproduces every weighted pre-period value has an
    /// error of exactly zero.
    pub post_pre_rmse_ratio: Option<f64>,
    /// Mean post-treatment effect across all post periods.
    pub average_effect: f64,
    /// Cumulative sum of post-treatment effects.
    pub cumulative_effect: f64,
    /// KKT optimality gap `w*' g - min_j g_j` of the simplex quadratic program at the returned
    /// weights. The scaled problem is refused when its gap is above `1e-7` times the largest
    /// gradient entry, or above `1e-7` when no entry exceeds one.
    pub kkt_gap: f64,
}

/// Result of Ridge Augmented Synthetic Control ([`augmented_synthetic_control`])
/// (Ben-Michael, Feller, and Rothstein 2021, Sec. 4, Lemma 1, eqs. 10–14).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AugmentedScmResult {
    /// Baseline simplex Synthetic Control donor weights `gamma_scm` (length `J`, `>= 0`, sum `1`).
    pub scm_weights: Vec<f64>,
    /// Ridge-augmented donor weights `gamma_aug` (length `J`, sum `1`; may include negative
    /// weights when the treated unit lies outside the donors' convex hull).
    pub augmented_weights: Vec<f64>,
    /// Euclidean norm `||gamma_aug||_2` measuring ridge weight extrapolation magnitude.
    pub weight_l2_norm: f64,
    /// Ridge regularization hyperparameter `lambda_ridge > 0`.
    pub ridge_lambda: f64,
    /// Pre-treatment baseline SCM fitted trajectory `X_0' gamma_scm` (length `T_0`).
    pub pre_fitted_scm: Vec<f64>,
    /// Pre-treatment ridge-augmented fitted trajectory `X_0' gamma_aug` (length `T_0`).
    pub pre_fitted_augmented: Vec<f64>,
    /// Pre-treatment imbalance `y1_pre - X0' gamma_scm` before ridge augmentation.
    pub pre_imbalance_scm: Vec<f64>,
    /// Pre-treatment imbalance `y1_pre - X0' gamma_aug` after ridge augmentation.
    pub pre_imbalance_augmented: Vec<f64>,
    /// Euclidean norm `||y1_pre - X0' gamma_scm||_2` before augmentation.
    pub pre_l2_scm: f64,
    /// Euclidean norm `||y1_pre - X0' gamma_aug||_2` after augmentation.
    pub pre_l2_augmented: f64,
    /// Pre-treatment RMSE `pre_l2_scm / sqrt(T_0)` before ridge augmentation.
    pub pre_rmse_scm: f64,
    /// Pre-treatment RMSE `pre_l2_augmented / sqrt(T_0)` after ridge augmentation.
    pub pre_rmse_augmented: f64,
    /// Baseline SCM post-treatment counterfactual `Y_0_post gamma_scm`.
    pub post_counterfactual_scm: Vec<f64>,
    /// Ridge-augmented post-treatment counterfactual `Y_0_post gamma_aug`.
    pub post_counterfactual_augmented: Vec<f64>,
    /// Baseline SCM post-treatment effects `y1_post - post_counterfactual_scm` (length `T_post`).
    pub scm_post_effects: Vec<f64>,
    /// Post-treatment effects `y1_post - post_counterfactual_augmented` (length `T_post`).
    pub post_effects: Vec<f64>,
    /// Per-period ridge debiasing adjustment `post_effects[s] - scm_post_effects[s]` (length `T_post`).
    pub ridge_post_adjustments: Vec<f64>,
    /// Running cumulative baseline SCM post-treatment effects (length `T_post`).
    pub scm_cumulative_post_effects: Vec<f64>,
    /// Running cumulative ridge-augmented post-treatment effects (length `T_post`).
    pub augmented_cumulative_post_effects: Vec<f64>,
    /// Average baseline SCM post-treatment effect.
    pub scm_average_effect: f64,
    /// Average ridge-augmented post-treatment effect.
    pub average_effect: f64,
    /// Cumulative sum of ridge-augmented post-treatment effects.
    pub cumulative_effect: f64,
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// `a * b`, with zero when one of them is zero and the other has overflowed.
pub(super) fn product(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 { 0.0 } else { a * b }
}

/// The difference `sum_j w_j d(j)` that a mix leaves in one period, with about 32 digits, and whether it is no more
/// than what that arithmetic leaves of zero.
fn mix(weights: &[Dd], differences: &dyn Fn(usize) -> Dd) -> (f64, bool) {
    let mut sum = dd::ZERO;
    let mut size = 0.0_f64;
    for (j, &w) in weights.iter().enumerate() {
        if w.hi != 0.0 {
            let difference = differences(j);
            let term = dd::mul(w, difference);
            sum = dd::add(sum, term);
            size = size.max(term.hi.abs());
        }
    }
    (sum.hi, sum.hi.abs() <= NOTHING_LEFT * size)
}

/// The difference that a mix leaves in one period, zero when only rounding is left of it.
fn difference_left(weights: &[Dd], differences: &dyn Fn(usize) -> Dd) -> f64 {
    match mix(weights, differences) {
        (_, true) => 0.0,
        (left, false) => left,
    }
}

/// Computes the Euclidean L2 norm `||v||_2` without spurious overflow or underflow.
fn scaled_l2_norm(v: &[f64]) -> Result<f64, Error> {
    let max_abs = v.iter().fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let mut ss = ExactSum::new();
    for &x in v {
        let u = x / max_abs;
        ss.add(u * u);
    }
    let norm = max_abs * ss.sum("Synthetic control sum overflowed binary64.")?.sqrt();
    if !norm.is_finite() {
        return Err(Error::out_of_range("Euclidean norm overflowed binary64."));
    }
    Ok(normalize_zero(norm))
}

/// Named inputs for [`synthetic_control`].
///
/// The field names show at the call site which series is treated or donor, and which window is
/// before or after treatment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyntheticControlInput<'a> {
    /// Treated unit pre-treatment predictors / outcomes (length `K >= 1`).
    pub treated_pre: &'a [f64],
    /// Control donor pre-treatment rows (`J >= 1` donors, each slice of length `K`).
    pub donors_pre: &'a [&'a [f64]],
    /// Optional non-negative predictor weights `V` (length `K`, at least one positive).
    pub predictor_weights: Option<&'a [f64]>,
    /// Treated unit post-treatment outcomes (length `T_post >= 1`).
    pub treated_post: &'a [f64],
    /// Control donor post-treatment rows (`J` donors, each slice of length `T_post`).
    pub donors_post: &'a [&'a [f64]],
}

/// Estimates counterfactual post-treatment outcomes and treatment effects using the classic
/// simplex Synthetic Control estimator (Abadie and Gardeazabal 2003; Abadie, Diamond, and
/// Hainmueller 2010, Sec. 2.2–2.3, eqs. 1–6).
///
/// The campaign must not reach the comparison regions (see the
/// [module](crate::geo_experiment#what-the-data-must-be-like)).
///
/// Minimizes `(treated_pre - donors_pre' w)' V (treated_pre - donors_pre' w)` over the unit simplex
/// `{w_j >= 0, sum_j w_j = 1}`, where `V = diag(predictor_weights)` (or identity when
/// `predictor_weights` is `None`). Formulates the QP directly in centered differences
/// `D_{j,m} = x_{0,j,m} - x_{1,m}` with scale normalization. Changing units or adding a
/// common offset can affect the precision checks below. Refuses with
/// [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) when the tie check finds
/// conflicting post-treatment counterfactuals. When tied mixes agree afterwards, it
/// tries to minimize the sum of squared weights. If this last step
/// fails, the closest mix already found supplies the answer.
///
/// Equal donors then share the weight equally, up to rounding. Where the last step fails, it is open which of them
/// gets it. The effects are the same. A misfit before treatment that typed outcomes do not have on paper gives no
/// `post_pre_rmse_ratio`.
///
/// # Accuracy
///
/// Before treatment, allow for rounding of `1e-12` of each donor value
/// when checking for ties. After treatment, check
/// [agreement](crate::geo_experiment#when-synthetic-controls-agree)
/// among donors whose weights can change. Allow `1e-13` of each outcome's
/// magnitude plus `1e-15` of the largest such magnitude in that period.
/// The second factor is `1e-27` when the check treats the history as exact
/// and those outcomes are whole numbers through `2^53` in magnitude.
/// A calculated difference can carry more rounding than this, especially
/// after subtracting a large mean. Round such differences to the intended
/// precision first.
///
/// Only predictors with positive weight and differences between donors
/// count. If all their donor and treated values are whole numbers up to
/// `2^53` in magnitude, every positive weight counts. Otherwise the
/// rounding allowance applies even to whole donor values. A weight below
/// `1e-6` opens no exchange if the remaining donors can match the fit
/// within rounding. Those donors can fit with different weights and
/// predict a substantially different outcome. The solver does not compare
/// this prediction with the original one. The largest allowance on the
/// fitted point applies across periods because rounding in one can move
/// the fit in another.
///
/// The following limits concern the numerical calculation.
/// - For the treated history and for selecting weights, allow two last
///   places per value, capped at twice machine epsilon times the largest
///   weighted distance from the target rounded down to a power of two.
///   This allowance is zero if every relevant value is whole as above
///   or has at least 12 trailing zero bits. In that case the check
///   when selecting weights also treats the history as exact.
/// - Comparing squared distances adds at most `sqrt(32 (J + K))` times
///   machine epsilon times a donor's largest weighted distance. For a
///   donor difference, cap this at twice the absolute fitted gap in
///   that period, apart from rounding in the 32-digit calculation.
/// - A nonzero separation below `1e-26` of the participating donors'
///   range in a weighted period gives `NotIdentified`. So does losing
///   a nonzero outcome to underflow when scaling the donors that can
///   trade weight.
/// - Elimination treats cancellations to `1e-27` of a coefficient as
///   zero. Near the agreement limit the solver can refuse if 128 passes
///   fail to find a common correction. A gap or effect within `1e-28`
///   of its largest weighted term can round to zero.
///
/// # Units
///
/// - `treated_pre`, `donors_pre`, `treated_post`, and `donors_post`: consistent outcome/predictor
///   units per period (when `predictor_weights` is `None`, all predictors share one scale).
/// - `predictor_weights`: optional non-negative dimensionless predictor weights.
/// - Returned `weights`, `weight_hhi`, and `post_pre_rmse_ratio`: dimensionless; fitted values,
///   gaps, counterfactuals, effects, `pre_rmse`, and `post_rmse`: outcome units;
///   `pre_weighted_sse`: weighted squared predictor units.
///
/// # Limits
///
/// - At most [`MAX_SYNTHETIC_DONORS`] (`512`) donors.
/// - At most [`MAX_SYNTHETIC_PERIODS`] (`50,000`) pre-treatment predictors and post periods.
/// - [`MAX_SYNTHETIC_WORK`] (`100,000,000`) caps Gram work `J^2 * K`.
///   In each tie check it also caps the number of nonzero terms in
///   the reduced equations times the number of later periods. When
///   a joint solve is needed, the first is allowed and each additional
///   one counts `D * N * (D + 128)` against a separate limit of the
///   same size for `D` equations in `N` candidate donors.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty pre/post series or
///   donor pool, mismatched slice lengths, non-finite inputs, or negative / all-zero
///   `predictor_weights`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `J > MAX_SYNTHETIC_DONORS`,
///   `K > MAX_SYNTHETIC_PERIODS`, `T_post > MAX_SYNTHETIC_PERIODS`, or the Gram or tie check exceeds the work limit.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): non-unique optimal donor
///   weights whose post-treatment counterfactual predictions disagree.
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed): the solver runs out of steps, or
///   the optimality gap is too large (see [`SyntheticControlResult::kkt_gap`]).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate sums or squared
///   discrepancy overflow `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::geo_experiment::{SyntheticControlInput, synthetic_control};
///
/// let res = synthetic_control(&SyntheticControlInput {
///     treated_pre: &[2.0],
///     donors_pre: &[&[1.0], &[3.0]],
///     predictor_weights: None,
///     treated_post: &[7.0],
///     donors_post: &[&[3.0], &[5.0]],
/// })?;
/// assert!((res.weights[0] - 0.5).abs() < 1e-10);
/// assert!((res.post_effects[0] - 3.0).abs() < 1e-10);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::geo_experiment::synthetic_control;
///
/// let _ = synthetic_control(&[7.0], &[&[3.0], &[5.0]], None, &[2.0], &[&[1.0], &[3.0]]);
/// ```
pub fn synthetic_control(
    input: &SyntheticControlInput<'_>,
) -> Result<SyntheticControlResult, Error> {
    let (mut fit, order) = ordered(input, |panel| fit_ordered_donors(panel).map(|p| p.0))?;
    restore(&mut fit.weights, &order.donors);
    restore(&mut fit.pre_fitted, &order.periods);
    restore(&mut fit.pre_gaps, &order.periods);
    Ok(fit)
}

struct Order {
    donors: Vec<usize>,
    periods: Vec<usize>,
}

fn restore(values: &mut [f64], order: &[usize]) {
    let sorted = values.to_vec();
    for (&i, value) in order.iter().zip(sorted) {
        values[i] = value;
    }
}

/// Check every dimension before scanning or comparing a single outcome.
/// The same ordering must be used for the projection and the ridge solve.
fn ordered<T>(
    input: &SyntheticControlInput<'_>,
    solve: impl FnOnce(&SyntheticControlInput<'_>) -> Result<T, Error>,
) -> Result<(T, Order), Error> {
    let SyntheticControlInput {
        treated_pre: x1_pre,
        donors_pre: x0_donors_pre,
        predictor_weights: v_weights,
        treated_post: y1_post,
        donors_post: y0_donors_post,
    } = *input;
    let k = x1_pre.len();
    let j_len = x0_donors_pre.len();
    let t_post = y1_post.len();
    if k == 0 {
        return Err(Error::invalid(
            "Synthetic control requires at least one pre-treatment predictor.",
        ));
    }
    if j_len == 0 {
        return Err(Error::invalid(
            "Synthetic control requires at least one donor unit.",
        ));
    }
    if j_len > MAX_SYNTHETIC_DONORS {
        return Err(Error::work_limit(
            "Donor count exceeds MAX_SYNTHETIC_DONORS (512).",
        ));
    }
    if k > MAX_SYNTHETIC_PERIODS || t_post > MAX_SYNTHETIC_PERIODS {
        return Err(Error::work_limit(
            "Pre-treatment or post-treatment length exceeds MAX_SYNTHETIC_PERIODS (50,000).",
        ));
    }
    let gram_work = j_len
        .checked_mul(j_len)
        .and_then(|v| v.checked_mul(k))
        .ok_or_else(|| Error::work_limit("Synthetic control work exceeds MAX_SYNTHETIC_WORK."))?;
    if gram_work > MAX_SYNTHETIC_WORK {
        return Err(Error::work_limit(
            "Synthetic control work J^2 * K exceeds MAX_SYNTHETIC_WORK (100,000,000).",
        ));
    }
    if t_post == 0 {
        return Err(Error::invalid(
            "Synthetic control requires at least one post-treatment period.",
        ));
    }
    if y0_donors_post.len() != j_len {
        return Err(Error::invalid(
            "Post-treatment donor count must match pre-treatment donor count.",
        ));
    }
    if x0_donors_pre.iter().any(|r| r.len() != k)
        || y0_donors_post.iter().any(|r| r.len() != t_post)
        || v_weights.is_some_and(|v| v.len() != k)
    {
        return Err(Error::invalid(
            "Synthetic control row lengths must match their periods.",
        ));
    }
    if x1_pre
        .iter()
        .chain(y1_post)
        .chain(
            x0_donors_pre
                .iter()
                .chain(y0_donors_post)
                .flat_map(|r| r.iter()),
        )
        .any(|v| !v.is_finite())
    {
        return Err(Error::invalid("Synthetic control outcomes must be finite."));
    }
    if v_weights
        .is_some_and(|v| v.iter().any(|&x| !x.is_finite() || x < 0.) || !v.iter().any(|&x| x > 0.))
    {
        return Err(Error::invalid(
            "Predictor weights must be finite, non-negative and not all zero.",
        ));
    }

    let weight = |t: usize| v_weights.map_or(1., |v| v[t]);
    let mut periods: Vec<_> = (0..k).collect();
    // Start with the treated values and weights. Only tied keys need
    // sorted donor profiles, which are independent of the order of rows.
    let key = |a: usize, b: usize| {
        weight(b)
            .total_cmp(&weight(a))
            .then_with(|| x1_pre[a].total_cmp(&x1_pre[b]))
    };
    periods.sort_unstable_by(|&a, &b| key(a, b));
    for group in periods.chunk_by_mut(|&a, &b| key(a, b).is_eq()) {
        if group.len() > 1 {
            let mut profiles: Vec<_> = group
                .iter()
                .map(|&t| {
                    let mut values: Vec<_> = x0_donors_pre.iter().map(|row| row[t]).collect();
                    values.sort_unstable_by(f64::total_cmp);
                    (t, values)
                })
                .collect();
            profiles.sort_unstable_by(|a, b| compare(&a.1, &b.1));
            for (slot, (t, _)) in group.iter_mut().zip(profiles) {
                *slot = t;
            }
        }
    }
    let permute = |v: &[f64]| periods.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let pre: Vec<_> = x0_donors_pre.iter().map(|row| permute(row)).collect();
    let mut donors: Vec<_> = (0..j_len).collect();
    donors.sort_unstable_by(|&a, &b| {
        compare(&pre[a], &pre[b]).then_with(|| compare(y0_donors_post[a], y0_donors_post[b]))
    });
    let weights = v_weights.map(permute);
    let result = solve(&SyntheticControlInput {
        treated_pre: &permute(x1_pre),
        donors_pre: &donors
            .iter()
            .map(|&i| pre[i].as_slice())
            .collect::<Vec<_>>(),
        predictor_weights: weights.as_deref(),
        treated_post: y1_post,
        donors_post: &donors
            .iter()
            .map(|&i| y0_donors_post[i])
            .collect::<Vec<_>>(),
    })?;
    Ok((result, Order { donors, periods }))
}

fn compare(a: &[f64], b: &[f64]) -> std::cmp::Ordering {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.total_cmp(y))
        .find(|x| x.is_ne())
        .unwrap_or(std::cmp::Ordering::Equal)
}

fn fit_ordered_donors(
    input: &SyntheticControlInput<'_>,
) -> Result<(SyntheticControlResult, Vec<Dd>), Error> {
    let SyntheticControlInput {
        treated_pre: x1_pre,
        donors_pre: x0_donors_pre,
        predictor_weights: v_weights,
        treated_post: y1_post,
        donors_post: y0_donors_post,
    } = *input;
    let k = x1_pre.len();
    let j_len = x0_donors_pre.len();
    let t_post = y1_post.len();
    let v_vec = v_weights.map_or_else(|| vec![1.; k], <[f64]>::to_vec);
    let mut v_sum_acc = ExactSum::new();
    let mut v_scale = 0.0_f64;
    for &vm in &v_vec {
        v_sum_acc.add(vm);
        v_scale = v_scale.max(vm);
    }
    let v_sum = v_sum_acc.sum("Synthetic control sum overflowed binary64.")?;
    if !v_sum.is_finite() || v_sum <= 0.0 || v_scale <= 0.0 {
        return Err(Error::invalid(
            "Predictor weights v_weights must have a strictly positive finite sum.",
        ));
    }

    // Offset-invariant difference formulation: since sum_j w_j = 1,
    // X0 w - x1 = sum_j w_j (x0_j - x1) = D w.
    let sqrt_v_hat: Vec<f64> = v_vec.iter().map(|&vm| (vm / v_scale).sqrt()).collect();
    let mut d_scale = 0.0_f64;
    for row in x0_donors_pre {
        for ((&xjm, &x1m), &sv) in row.iter().zip(x1_pre).zip(&sqrt_v_hat) {
            let diff = xjm - x1m;
            if !diff.is_finite() {
                return Err(Error::out_of_range(
                    "Synthetic control pre-treatment difference overflowed binary64.",
                ));
            }
            d_scale = d_scale.max((sv * diff).abs());
        }
    }
    if d_scale > 0.0 {
        // A power of two, so that scaling rounds nothing but terms too small to count.
        d_scale = power_of_two_below(d_scale);
    }

    // The differences from the treated unit, with the part that rounding took from each.
    let scaled = |x: f64| if d_scale > 0.0 { x / d_scale } else { 0.0 };
    let exact_rows: Vec<Vec<Dd>> = x0_donors_pre
        .iter()
        .map(|row| {
            row.iter()
                .zip(x1_pre)
                .zip(&sqrt_v_hat)
                .map(|((&x, &x1), &sv)| {
                    let d = dd::two_sum(x, -x1);
                    dd::mul_f64(
                        Dd {
                            hi: scaled(d.hi),
                            lo: scaled(d.lo),
                        },
                        sv,
                    )
                })
                .collect()
        })
        .collect();
    // A period without weight, or with one value for all donors, moves no weight. Its difference from the treated unit can
    // be so large that the products of the search lose what the other periods say, so the search goes without it.
    let moves: Vec<bool> = (0..k)
        .map(|m| {
            let first = x0_donors_pre[0][m];
            sqrt_v_hat[m] > 0.0 && x0_donors_pre.iter().any(|row| row[m] != first)
        })
        .collect();
    let moving = |row: &[Dd]| -> f64 {
        let values = row.iter().zip(&moves).filter(|(_, moves)| **moves);
        values.fold(0.0, |most, (u, _)| most.max(u.hi.abs()))
    };
    let search_scale = match exact_rows.iter().fold(0.0, |l, row| moving(row).max(l)) {
        0.0 => 0.0,
        most => power_of_two_below(most),
    };
    let search_rows: Vec<Vec<Dd>> = (exact_rows.iter())
        .map(|row| {
            let values = row.iter().zip(&moves);
            values
                .map(|(u, &moves)| match moves {
                    true => Dd {
                        hi: u.hi / search_scale,
                        lo: u.lo / search_scale,
                    },
                    false => dd::ZERO,
                })
                .collect()
        })
        .collect();
    // A rounded value can move the fitted point in every period.
    // Constant and unweighted predictors have no part in this decision.
    let values = || {
        (0..k).filter(|&m| moves[m]).flat_map(|m| {
            x0_donors_pre
                .iter()
                .map(move |row| row[m])
                .chain([x1_pre[m]])
        })
    };
    let whole = values().all(is_whole);
    let stored = whole || values().all(is_stored_exactly);
    let size = |m: usize, x: f64, calculated: bool| {
        let exact = if calculated { whole } else { stored };
        if !moves[m] || exact {
            return 0.;
        }
        let width = if calculated {
            1e-12 * x.abs()
        } else if x.abs() == f64::MAX {
            2. * (f64::MAX - f64::MAX.next_down())
        } else {
            2. * (x.abs().next_up() - x.abs())
        };
        let allowance = product(sqrt_v_hat[m], scaled(width) / search_scale);
        if calculated {
            allowance
        } else {
            // The input can dwarf all moving differences. To preserve
            // the minimum, bound weight changes in the units of the QP.
            allowance.min(2. * f64::EPSILON)
        }
    };
    // Only the donors are exchanged. A large treated value must
    // not increase the allowance for computing their predictors.
    let treated: Vec<_> = x1_pre
        .iter()
        .enumerate()
        .map(|(m, &x)| size(m, x, false))
        .collect();
    let uncertainty = |calculated: bool| {
        x0_donors_pre
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(m, &x)| size(m, x, calculated) + treated[m])
                    .collect()
            })
            .collect::<Vec<Vec<f64>>>()
    };

    // Unit-scaled QP: min 0.5 w' Q w with Q = 2 U U'.
    let q_exact = penalized_gram(&search_rows, dd::ZERO);
    let mut sol = solve_simplex_qp(j_len, &q_exact, 0.0, k)?;
    if search_scale > 0.0 {
        let nearest = nearest_mix(&search_rows, &sol.exact).ok_or_else(|| {
            Error::search_failed("Simplex QP solver did not meet KKT optimality tolerance.")
        })?;
        sol = rounded(j_len, &q_exact, nearest)?;
    }
    let closest = sol.exact.clone();
    let before = Before {
        rows: &search_rows,
        sizes: &uncertainty(true),
        original: x0_donors_pre,
        moves: &moves,
    };
    let even = most_even(&before, y0_donors_post, &closest, || uncertainty(false))?
        .and_then(|even| rounded(j_len, &q_exact, even).ok());
    let is_only_mix = match even {
        Some(even) => {
            sol = even;
            false
        }
        None => true,
    };

    // Rescale KKT gap back to original objective scale (v_scale times the square of the unit of the search).
    let unit = d_scale * search_scale;
    let kkt_gap = if sol.kkt_gap == 0.0 || unit == 0.0 {
        0.0
    } else {
        let g = (sol.kkt_gap * unit) * (unit * v_scale);
        if g.is_finite() { g } else { sol.kkt_gap }
    };

    let mut hhi_acc = ExactSum::new();
    for &wj in &sol.weights {
        hhi_acc.add(wj * wj);
    }
    let weight_hhi = hhi_acc.sum("Synthetic control sum overflowed binary64.")?;

    let difference = |j: usize, m: usize| dd::two_sum(x0_donors_pre[j][m], -x1_pre[m]);
    // Whether a mix of the donors reproduces every weighted pre-period value. How far 32 digits are from such a mix
    // depends on the donors, so a mix that is close gets as many digits as it takes to tell.
    let is_close = (0..k).all(|m| {
        let size = exact_rows
            .iter()
            .zip(&closest)
            .filter(|(_, w)| w.hi != 0.0)
            .fold(0.0_f64, |size, (row, _)| size.max(row[m].hi.abs()));
        mix(&closest, &|j| exact_rows[j][m]).0.abs() <= NEARLY_NOTHING * size
    });
    let close = if is_close && d_scale > 0.0 {
        let scale: Vec<f64> = sqrt_v_hat.iter().map(|sv| sv / d_scale).collect();
        close_mix(&exact_rows, &closest, difference, &scale)?
    } else {
        None
    };
    let fits_exactly = match &close {
        Some(close) => close.exact,
        None => (0..k).all(|m| mix(&closest, &|j| exact_rows[j][m]).1),
    };
    // The refined gaps hold for the mix that is returned, unless several mixes fit equally well.
    let refined = close.filter(|_| is_only_mix);

    let finest: &[Dd] = refined.as_ref().map_or(&sol.exact, |close| &close.weights);

    let mut pre_fitted = Vec::with_capacity(k);
    let mut pre_gaps = Vec::with_capacity(k);
    let mut sse_unit_acc = ExactSum::new();
    for m in 0..k {
        let mut fit_acc = ExactSum::new();
        for (&wj, row) in sol.weights.iter().zip(x0_donors_pre) {
            fit_acc.add(wj * row[m]);
        }
        let fit = fit_acc.sum("Synthetic control sum overflowed binary64.")?;
        // A period with a predictor weight of zero can have a gap although the mix fits all the others.
        let above = match &refined {
            Some(close) => close.gaps[m],
            None => difference_left(&sol.exact, &|j| difference(j, m)),
        };
        let gap = if fits_exactly && sqrt_v_hat[m] > 0.0 {
            0.0
        } else {
            -above
        };
        if !fit.is_finite() || !gap.is_finite() {
            return Err(Error::out_of_range(
                "Pre-treatment synthetic fit or gap overflowed binary64.",
            ));
        }
        if !fits_exactly {
            let du = match &refined {
                Some(close) => close.gaps[m] / d_scale * sqrt_v_hat[m],
                None => mix(&sol.exact, &|j| exact_rows[j][m]).0,
            };
            sse_unit_acc.add(du * du);
        }
        pre_fitted.push(normalize_zero(fit));
        pre_gaps.push(normalize_zero(gap));
    }
    let sse_unit = sse_unit_acc.sum("Synthetic control sum overflowed binary64.")?;
    let v_sum_hat = v_sum / v_scale;
    let pre_rmse = d_scale * (sse_unit / v_sum_hat).max(0.0).sqrt();
    let pre_weighted_sse = if d_scale == 0.0 || sse_unit == 0.0 {
        0.0
    } else {
        (sse_unit * v_scale) * d_scale * d_scale
    };
    if !pre_rmse.is_finite() || !pre_weighted_sse.is_finite() {
        return Err(Error::out_of_range(
            "Pre-treatment SSE or RMSE overflowed binary64.",
        ));
    }

    let mut post_counterfactual = Vec::with_capacity(t_post);
    let mut post_effects = Vec::with_capacity(t_post);
    let mut cumulative_post_effects = Vec::with_capacity(t_post);
    let mut cumulative_acc = ExactSum::new();
    for (s, &y1s) in y1_post.iter().enumerate() {
        let mut syn_acc = ExactSum::new();
        for (&wj, row) in sol.weights.iter().zip(y0_donors_post) {
            syn_acc.add(wj * row[s]);
            if !(y1s - row[s]).is_finite() {
                return Err(Error::out_of_range(
                    "Post-treatment outcome difference overflowed binary64.",
                ));
            }
        }
        let syn = syn_acc.sum("Synthetic control sum overflowed binary64.")?;
        let eff = difference_left(finest, &|j| dd::two_sum(y1s, -y0_donors_post[j][s]));
        if !syn.is_finite() || !eff.is_finite() {
            return Err(Error::out_of_range(
                "Post-treatment counterfactual overflowed binary64.",
            ));
        }
        cumulative_acc.add(eff);
        let running = cumulative_acc.sum("Synthetic control sum overflowed binary64.")?;
        if !running.is_finite() {
            return Err(Error::out_of_range(
                "Post-treatment cumulative effects overflowed binary64.",
            ));
        }
        post_counterfactual.push(normalize_zero(syn));
        post_effects.push(normalize_zero(eff));
        cumulative_post_effects.push(normalize_zero(running));
    }
    let cumulative_effect = cumulative_post_effects[t_post - 1];
    let average_effect = cumulative_effect / (t_post as f64);
    let post_rmse = normalize_zero(scaled_l2_norm(&post_effects)? / (t_post as f64).sqrt());
    // A misfit made of rounding is no misfit that the effects could be a multiple of.
    let misfits = pre_rmse > 0.0
        && (0..k).filter(|&m| sqrt_v_hat[m] > 0.0).any(|m| {
            let column: Vec<f64> = std::iter::once(x1_pre[m])
                .chain(x0_donors_pre.iter().map(|row| row[m]))
                .collect();
            // Typed numbers in whole steps, where the weights carry the only rounding. A last digit of a
            // calculated number counts as it is stored.
            let Some(steps) = whole_steps([&column]) else {
                return pre_gaps[m] != 0.0;
            };
            let [column] = steps.lists;
            let parts = column[1..].iter().zip(&sol.weights);
            let (left, size) = parts.fold((0.0_f64, 0.0_f64), |(left, size), (&v, &w)| {
                let part = w * (column[0] - v);
                (left + part, size + part.abs())
            });
            left.abs() > 0.5 * SHARE * size
        });
    let post_pre_rmse_ratio = if misfits {
        let r = post_rmse / pre_rmse;
        if r.is_finite() {
            Some(normalize_zero(r))
        } else {
            None
        }
    } else {
        None
    };

    let finest = finest.to_vec();
    let result = SyntheticControlResult {
        weights: sol.weights,
        weight_hhi: normalize_zero(weight_hhi),
        pre_fitted,
        pre_gaps,
        pre_weighted_sse: normalize_zero(pre_weighted_sse),
        pre_rmse: normalize_zero(pre_rmse),
        post_counterfactual,
        post_effects,
        cumulative_post_effects,
        post_rmse,
        post_pre_rmse_ratio,
        average_effect: normalize_zero(average_effect),
        cumulative_effect: normalize_zero(cumulative_effect),
        kkt_gap: normalize_zero(kkt_gap),
    };
    Ok((result, finest))
}

/// Named inputs for [`augmented_synthetic_control`].
///
/// The field names show at the call site which series is treated or donor, and which window is
/// before or after treatment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AugmentedScmInput<'a> {
    /// Treated unit pre-treatment outcomes (length `T_0 >= 1`).
    pub treated_pre: &'a [f64],
    /// Control donor pre-treatment rows (`J >= 1` donors, each slice of length `T_0`).
    pub donors_pre: &'a [&'a [f64]],
    /// Treated unit post-treatment outcomes (length `T_post >= 1`).
    pub treated_post: &'a [f64],
    /// Control donor post-treatment rows (`J` donors, each slice of length `T_post`).
    pub donors_post: &'a [&'a [f64]],
    /// Strictly positive ridge regularization penalty `lambda > 0.0`.
    pub ridge_lambda: f64,
}

/// Estimates counterfactual outcomes and treatment effects using Ridge Augmented Synthetic
/// Control (Ben-Michael, Feller, and Rothstein 2021, Sec. 4, Lemma 1, eqs. 10–14).
///
/// The campaign must not reach the comparison regions (see the
/// [module](crate::geo_experiment#what-the-data-must-be-like)).
///
/// Starting from the baseline simplex Synthetic Control weights `gamma_scm`, applies the
/// ridge-regularized linear debiasing adjustment on control-centered pre-treatment outcomes
/// `X_0^c`:
///
/// `gamma_aug = gamma_scm + X_0^c ((X_0^c)' X_0^c + ridge_lambda * I)^{-1} (x_1^c - (X_0^c)' gamma_scm)`
///
/// which equivalently minimizes `(1 / (2 * ridge_lambda)) * ||treated_pre - X_0' gamma||_2^2 +
/// 0.5 * ||gamma - gamma_scm||_2^2` subject to `sum_i gamma_i = 1` (eq. 14).
///
/// When the treated unit lies inside the convex hull of donors (`treated_pre == X_0' gamma_scm`),
/// `gamma_aug` equals `gamma_scm` up to rounding. When outside the convex hull, `gamma_aug` may
/// extrapolate with negative weights. A larger `ridge_lambda` keeps it closer to `gamma_scm`.
///
/// # Accuracy
///
/// The baseline uses the [same tie checks](synthetic_control#accuracy) as synthetic control.
/// The ridge step is solved with about 32 digits, because a small `ridge_lambda` makes its matrix
/// almost singular. On 4,500 random panels with `ridge_lambda` from `1e-6` to `1e6`, some with
/// outcomes of 1 to 2 million, compared with solutions of 110 digits, the largest error of an
/// effect was about `2.7e-8`.
///
/// # Units
///
/// - `treated_pre`, `donors_pre`, `treated_post`, and `donors_post`: consistent outcome units per
///   period.
/// - `ridge_lambda`: positive ridge penalty in squared outcome units
///   (`||treated_pre - X_0' gamma||_2^2` scale).
/// - Returned `scm_weights`, `augmented_weights`, and `weight_l2_norm`: dimensionless; fitted
///   series, counterfactuals, effects, adjustments, RMSEs, and L2 norms: outcome units.
///
/// # Limits
///
/// - At most [`MAX_SYNTHETIC_DONORS`] (`512`) donors.
/// - At most [`MAX_SYNTHETIC_PERIODS`] (`50,000`) pre-treatment and post-treatment periods.
/// - The [Gram and tie work limits](synthetic_control#limits) apply with `K = T_0`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty series/donors,
///   mismatched lengths, non-finite inputs, or `ridge_lambda <= 0.0`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `J > MAX_SYNTHETIC_DONORS`,
///   `T_0 > MAX_SYNTHETIC_PERIODS`, `T_post > MAX_SYNTHETIC_PERIODS`, or the Gram or tie check exceeds the work limit.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): baseline simplex SCM
///   weights are non-unique with conflicting post-treatment predictions, or `ridge_lambda` is
///   below a limit between about `1e-25` and `5e-25` times `T_0` times the largest squared
///   difference from a donor mean.
/// - [`ErrorKind::SearchFailed`](crate::ErrorKind::SearchFailed): the solver runs out of steps, or
///   the optimality gap of the baseline weights is too large (see
///   [`SyntheticControlResult::kkt_gap`]).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): intermediate matrix sums
///   overflow `binary64`.
///
/// # Examples
///
/// ```
/// use marketing::geo_experiment::{AugmentedScmInput, augmented_synthetic_control};
///
/// let res = augmented_synthetic_control(&AugmentedScmInput {
///     treated_pre: &[35.0, 38.0, 42.0, 45.0],
///     donors_pre: &[
///         &[10.0, 11.0, 13.0, 14.0],
///         &[20.0, 22.0, 25.0, 28.0],
///         &[25.0, 27.0, 29.0, 30.0],
///     ],
///     treated_post: &[55.0, 60.0],
///     donors_post: &[&[15.0, 16.0], &[30.0, 33.0], &[31.0, 32.0]],
///     ridge_lambda: 2.0,
/// })?;
/// assert!((res.augmented_weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// assert!(res.pre_l2_augmented < res.pre_l2_scm);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments do not compile:
///
/// ```compile_fail
/// use marketing::geo_experiment::augmented_synthetic_control;
///
/// let _ = augmented_synthetic_control(
///     &[55.0],
///     &[&[15.0], &[30.0]],
///     &[35.0],
///     &[&[10.0], &[20.0]],
///     2.0,
/// );
/// ```
pub fn augmented_synthetic_control(
    input: &AugmentedScmInput<'_>,
) -> Result<AugmentedScmResult, Error> {
    let AugmentedScmInput {
        treated_pre: y1_pre,
        donors_pre: y0_donors_pre,
        treated_post: y1_post,
        donors_post: y0_donors_post,
        ridge_lambda,
    } = *input;
    if !ridge_lambda.is_finite() || ridge_lambda <= 0.0 {
        return Err(Error::invalid(
            "Ridge penalty ridge_lambda must be finite and strictly positive.",
        ));
    }

    let (mut result, order) = ordered(
        &SyntheticControlInput {
            treated_pre: y1_pre,
            donors_pre: y0_donors_pre,
            predictor_weights: None,
            treated_post: y1_post,
            donors_post: y0_donors_post,
        },
        |panel| augment(panel, ridge_lambda),
    )?;
    restore(&mut result.scm_weights, &order.donors);
    restore(&mut result.augmented_weights, &order.donors);
    restore(&mut result.pre_fitted_scm, &order.periods);
    restore(&mut result.pre_fitted_augmented, &order.periods);
    restore(&mut result.pre_imbalance_scm, &order.periods);
    restore(&mut result.pre_imbalance_augmented, &order.periods);
    Ok(result)
}

fn augment(
    panel: &SyntheticControlInput<'_>,
    ridge_lambda: f64,
) -> Result<AugmentedScmResult, Error> {
    let (base, base_weights) = fit_ordered_donors(panel)?;
    let SyntheticControlInput {
        treated_pre: y1_pre,
        donors_pre: y0_donors_pre,
        treated_post: y1_post,
        donors_post: y0_donors_post,
        ..
    } = *panel;
    let n0 = y0_donors_pre.len();
    let t0 = y1_pre.len();
    let t_post = y1_post.len();

    // Control-centered pre-treatment outcomes X_0^c and x_1^c (Ben-Michael et al. 2021, eq. 10).
    let mut x_bar = vec![(0.0_f64, 0.0_f64); t0];
    let mut col_buf = Vec::with_capacity(n0);
    for (t, xb) in x_bar.iter_mut().enumerate() {
        col_buf.clear();
        col_buf.extend(y0_donors_pre.iter().map(|row| row[t]));
        let mean = exact_mean(&col_buf, "Synthetic control sum overflowed binary64.")?;
        *xb = (
            mean,
            mean_rest(&col_buf, mean, "Synthetic control sum overflowed binary64.")?,
        );
    }

    let mut x_scale = ridge_lambda.sqrt();
    for row in y0_donors_pre {
        for (&v, &(mean, rest)) in row.iter().zip(&x_bar) {
            let d = v - mean - rest;
            if !d.is_finite() {
                return Err(Error::out_of_range(
                    "Control-centered pre-treatment outcome overflowed binary64.",
                ));
            }
            x_scale = x_scale.max(d.abs());
        }
    }
    // A power of two, so that scaling rounds nothing but terms too small to count.
    let x_scale = power_of_two_below(x_scale);

    // The step equals `(X X' + ridge_lambda I)^{-1} X imb` for the centered donor rows X. A small
    // ridge makes this matrix almost singular, so it is formed and solved in double-double
    // arithmetic, from differences that keep what rounding took from them.
    let gap = |x: f64, y: f64| {
        let d = dd::two_sum(x, -y);
        Dd {
            hi: d.hi / x_scale,
            lo: d.lo / x_scale,
        }
    };
    let x0_hat: Vec<Vec<Dd>> = y0_donors_pre
        .iter()
        .map(|row| {
            row.iter()
                .zip(&x_bar)
                .map(|(&v, &(mean, rest))| dd::sub_f64(gap(v, mean), rest / x_scale))
                .collect()
        })
        .collect();
    let mut imb_hat = vec![dd::ZERO; t0];
    for (&w, row) in base_weights.iter().zip(y0_donors_pre) {
        for ((dst, &y1t), &v) in imb_hat.iter_mut().zip(y1_pre).zip(*row) {
            *dst = dd::add(*dst, dd::mul(gap(y1t, v), w));
        }
    }
    for (imb, &left) in imb_hat.iter_mut().zip(&base.pre_gaps) {
        if left == 0.0 {
            *imb = dd::ZERO;
        }
    }
    let lam_hat = (ridge_lambda / x_scale) / x_scale;
    // Both sides are doubled, because `penalized_gram` returns twice the products.
    let gram = penalized_gram(&x0_hat, Dd::from_f64(lam_hat));
    let rhs: Vec<Dd> = x0_hat
        .iter()
        .map(|row| {
            let terms = row.iter().zip(&imb_hat);
            let sum = terms.fold(dd::ZERO, |sum, (&x, &im)| dd::add(sum, dd::mul(x, im)));
            dd::add(sum, sum)
        })
        .collect();
    // The smallest pivot is at least 2 * lam_hat. Below 1e-24 of the products, which reach about
    // t0, rounding in the double-double sums would show in the weights.
    let floor = 1e-24 * t0 as f64;
    let delta: Vec<Dd> = (2.0 * lam_hat > floor)
        .then(|| solve_positive(n0, |i, j| gram[i * n0 + j], &rhs, floor))
        .flatten()
        .ok_or_else(|| {
            Error::not_identified(
                "The ridge penalty is too small next to the outcomes to determine the weights.",
            )
        })?;

    let exact_weights: Vec<Dd> = (base_weights.iter().zip(&delta))
        .map(|(&w, &d)| dd::add(w, d))
        .collect();
    if exact_weights.iter().any(|w| !w.hi.is_finite()) {
        return Err(Error::out_of_range(
            "Ridge-augmented synthetic control weight overflowed binary64.",
        ));
    }
    let augmented_weights: Vec<f64> = (exact_weights.iter())
        .map(|w| normalize_zero(w.hi))
        .collect();

    let mut pre_fitted_augmented = Vec::with_capacity(t0);
    let mut pre_imbalance_augmented = Vec::with_capacity(t0);
    for (t, &y1t) in y1_pre.iter().enumerate() {
        let mut aug_fit = ExactSum::new();
        for (&w, row) in augmented_weights.iter().zip(y0_donors_pre) {
            aug_fit.add(w * row[t]);
        }
        let fit_a = aug_fit.sum("Synthetic control sum overflowed binary64.")?;
        let da = difference_left(&exact_weights, &|j| dd::two_sum(y1t, -y0_donors_pre[j][t]));
        if !fit_a.is_finite() || !da.is_finite() {
            return Err(Error::out_of_range(
                "Ridge-augmented pre-treatment fit or imbalance overflowed binary64.",
            ));
        }
        pre_fitted_augmented.push(normalize_zero(fit_a));
        pre_imbalance_augmented.push(normalize_zero(da));
    }

    let pre_imbalance_scm = base.pre_gaps;
    let pre_l2_scm = scaled_l2_norm(&pre_imbalance_scm)?;
    let pre_l2_augmented = scaled_l2_norm(&pre_imbalance_augmented)?;
    let sqrt_t0 = (t0 as f64).sqrt();
    let pre_rmse_scm = normalize_zero(pre_l2_scm / sqrt_t0);
    let pre_rmse_augmented = normalize_zero(pre_l2_augmented / sqrt_t0);
    let weight_l2_norm = scaled_l2_norm(&augmented_weights)?;

    let mut post_counterfactual_augmented = Vec::with_capacity(t_post);
    let mut post_effects = Vec::with_capacity(t_post);
    let mut ridge_post_adjustments = Vec::with_capacity(t_post);
    let mut augmented_cumulative_post_effects = Vec::with_capacity(t_post);
    let mut cumulative_acc = ExactSum::new();
    for (s, &y1s) in y1_post.iter().enumerate() {
        let mut cf_acc = ExactSum::new();
        for (&w, row) in augmented_weights.iter().zip(y0_donors_post) {
            cf_acc.add(w * row[s]);
        }
        let cf = cf_acc.sum("Synthetic control sum overflowed binary64.")?;
        let eff = difference_left(&exact_weights, &|j| dd::two_sum(y1s, -y0_donors_post[j][s]));
        let adj = eff - base.post_effects[s];
        if !cf.is_finite() || !eff.is_finite() || !adj.is_finite() {
            return Err(Error::out_of_range(
                "Ridge-augmented counterfactual overflowed binary64.",
            ));
        }
        cumulative_acc.add(eff);
        let running = cumulative_acc.sum("Synthetic control sum overflowed binary64.")?;
        if !running.is_finite() {
            return Err(Error::out_of_range(
                "Ridge-augmented cumulative counterfactual overflowed binary64.",
            ));
        }
        post_counterfactual_augmented.push(normalize_zero(cf));
        post_effects.push(normalize_zero(eff));
        ridge_post_adjustments.push(normalize_zero(adj));
        augmented_cumulative_post_effects.push(normalize_zero(running));
    }
    let cumulative_effect = augmented_cumulative_post_effects[t_post - 1];

    Ok(AugmentedScmResult {
        scm_weights: base.weights,
        augmented_weights,
        weight_l2_norm,
        ridge_lambda: normalize_zero(ridge_lambda),
        pre_fitted_scm: base.pre_fitted,
        pre_fitted_augmented,
        pre_imbalance_scm,
        pre_imbalance_augmented,
        pre_l2_scm,
        pre_l2_augmented,
        pre_rmse_scm,
        pre_rmse_augmented,
        post_counterfactual_scm: base.post_counterfactual,
        post_counterfactual_augmented,
        scm_post_effects: base.post_effects,
        post_effects,
        ridge_post_adjustments,
        scm_cumulative_post_effects: base.cumulative_post_effects,
        augmented_cumulative_post_effects,
        scm_average_effect: base.average_effect,
        average_effect: normalize_zero(cumulative_effect / (t_post as f64)),
        cumulative_effect: normalize_zero(cumulative_effect),
    })
}
