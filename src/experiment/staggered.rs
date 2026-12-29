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

//! Staggered-adoption difference-in-differences estimators for balanced panels.
//!
//! Implements two heterogeneity-robust estimators for irreversible staggered
//! rollouts on unconditional balanced panels. Both assume parallel trends without covariates
//! and no anticipation:
//!
//! - [`callaway_santanna_att`]: Group-time average treatment effects on the
//!   treated `ATT(g, t)` under either never-treated or not-yet-treated controls,
//!   together with the simple overall, group-specific, dynamic event-study, and
//!   calendar-time aggregations of Callaway and Sant'Anna (2021).
//! - [`sun_abraham_event_study`]: Interaction-weighted (IW) event-study
//!   estimator of Sun and Abraham (2021), estimating cohort-by-relative-time
//!   effects `CATT(e, l)` and aggregating them with cohort sample shares.

use std::collections::{BTreeMap, BTreeSet};

use super::typed::leveled;
use crate::Error;
use crate::close_fit::{SHARE, one_difference};
use crate::exact_sum::{ExactSum, centered_squares, exact_mean, exact_mean_diff};

/// Maximum panel observations admitted by staggered DiD routines.
pub const MAX_STAGGERED_OBSERVATIONS: usize = 1_000_000;

/// Maximum identified `(cohort, period)` cells admitted by staggered DiD routines.
pub const MAX_STAGGERED_CELLS: usize = 100_000;

/// Maximum unit-level delta evaluations across all `(cohort, period)` cells in staggered DiD routines.
pub const MAX_STAGGERED_CELL_WORK: usize = 5_000_000;

/// One unit-period observation in a staggered-adoption panel.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StaggeredObservation {
    /// Stable unit identifier.
    pub unit_id: u64,
    /// Calendar period index (balanced panels must span consecutive unit-step periods).
    pub period: i64,
    /// Observed finite outcome `Y_{i,t}`.
    pub outcome: f64,
    /// First period `g` at which the unit becomes treated, or `None` if never treated.
    ///
    /// Adoption is absorbing: once treated at period `g`, the unit stays treated for
    /// all `t >= g`. Always-treated cohorts (`g <= t_min`) have no pre-treatment base
    /// period and are refused with [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified).
    pub cohort: Option<i64>,
}

/// Comparison-group rule for [`callaway_santanna_att`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StaggeredControlGroup {
    /// Compare treated cohort `g` against never-treated units (`cohort == None`),
    /// per Callaway and Sant'Anna (2021), Theorem 1(i), eqs. (2.2)–(2.4).
    NeverTreated,
    /// Compare treated cohort `g` at period `t >= g` against all units not yet
    /// treated at period `t` (`cohort == None` or `cohort > t`), per Callaway
    /// and Sant'Anna (2021), Theorem 1(ii), eq. (2.5).
    NotYetTreated,
}

/// One identified group-time average treatment effect `ATT(g, t)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GroupTimeAtt {
    /// Adoption cohort `g`.
    pub cohort: i64,
    /// Evaluation calendar period `t` (`t >= g`).
    pub period: i64,
    /// Event time `e = t - g` (`>= 0`).
    pub event_time: i64,
    /// Reference pre-treatment base period `g - 1`.
    pub base_period: i64,
    /// Number of units in cohort `g`.
    pub treated_n: usize,
    /// Number of units in the comparison group for `(g, t)`.
    pub control_n: usize,
    /// Mean change `E[Y_t - Y_{g-1} | G = g]` for cohort `g`.
    pub treated_change: f64,
    /// Mean change `E[Y_t - Y_{g-1} | C]` for the comparison group.
    pub control_change: f64,
    /// Estimated group-time average treatment effect `ATT(g, t)`.
    pub att: f64,
    /// Analytical unit-level difference-in-means standard error when both
    /// `treated_n >= 2` and `control_n >= 2`, otherwise `None`. Also `None` when all units of both
    /// groups changed by the same amount as the others of their group, which does not show how far
    /// `att` can be off. One such group adds nothing to the error.
    pub standard_error: Option<f64>,
}

/// Cohort-level average treatment effect `theta_sel(g)` across all identified post periods.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CohortAggregateAtt {
    /// Adoption cohort `g`.
    pub cohort: i64,
    /// Number of units in cohort `g`.
    pub cohort_n: usize,
    /// Number of identified post-treatment periods averaged for cohort `g`.
    pub period_count: usize,
    /// Equal-time average `theta_sel(g)` across identified post-treatment periods for cohort `g`.
    pub att: f64,
}

/// Dynamic event-time average treatment effect `theta_es(e)` at exposure `e = t - g`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EventTimeAtt {
    /// Event time `e = t - g` (`>= 0`).
    pub event_time: i64,
    /// Number of cohorts with an identified effect at exposure `e`.
    pub cohort_count: usize,
    /// Total units across cohorts with an identified effect at exposure `e`.
    pub unit_count: usize,
    /// Cohort-size-weighted average `theta_es(e)` (Callaway and Sant'Anna 2021, eq. 3.4).
    pub att: f64,
}

/// Calendar-time average treatment effect `theta_c(t)` across cohorts treated by period `t`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CalendarTimeAtt {
    /// Calendar period `t`.
    pub period: i64,
    /// Number of cohorts with an identified effect at period `t`.
    pub cohort_count: usize,
    /// Total units across cohorts with an identified effect at period `t`.
    pub unit_count: usize,
    /// Cohort-size-weighted calendar average `theta_c(t)` (Callaway and Sant'Anna 2021, Table 1).
    pub att: f64,
    /// Cumulative sum `theta_c^cumu(t)` through calendar period `t` (eq. 3.9).
    pub cumulative_att: f64,
}

/// Complete output of [`callaway_santanna_att`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CallawaySantAnnaResult {
    /// Control-group definition used for identification.
    pub control_group: StaggeredControlGroup,
    /// Number of unique units in the balanced panel.
    pub unit_count: usize,
    /// Number of consecutive periods in the balanced panel.
    pub period_count: usize,
    /// Number of never-treated units in the panel.
    pub never_treated_count: usize,
    /// Sorted identified post-treatment `ATT(g, t)` cells (`t >= g`).
    pub group_time_effects: Vec<GroupTimeAtt>,
    /// Cohort-specific averages `theta_sel(g)` (Table 1).
    pub group_effects: Vec<CohortAggregateAtt>,
    /// Dynamic event-study path `theta_es(e)` for `e >= 0` (eq. 3.4).
    pub event_study: Vec<EventTimeAtt>,
    /// Calendar-time averages `theta_c(t)` and cumulative sums `theta_c^cumu(t)` (Table 1, eq. 3.9).
    pub calendar_effects: Vec<CalendarTimeAtt>,
    /// Simple overall weighted average `theta_W^O` across all identified `(g, t)` cells (eq. 3.10).
    pub simple_overall_att: f64,
    /// Group-weighted overall average `theta_sel^O` across ever-treated cohorts with identified
    /// effects (eq. 3.11).
    pub group_overall_att: f64,
}

/// Control-cohort choice used by [`sun_abraham_event_study`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SunAbrahamControl {
    /// Never-treated units (`cohort == None`), retaining all observed periods.
    NeverTreated,
    /// Latest-treated cohort `max(G)`, dropping periods `t >= max(G)` where no
    /// untreated control remains (Sun and Abraham 2021, Section 4.1, p. 22).
    LatestTreated(i64),
}

/// Cohort-by-relative-time effect `CATT(e, l)` estimated in Step 1 of Sun and Abraham (2021).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SunAbrahamCohortEffect {
    /// Adoption cohort `e`.
    pub cohort: i64,
    /// Event time `l = t - e` relative to adoption (`l != -1`).
    pub event_time: i64,
    /// Calendar period `t = e + l`.
    pub period: i64,
    /// Number of units in cohort `e`.
    pub cohort_n: usize,
    /// Cohort sample share weight `Pr(E = e | E in [-l, T - l])` at event time `l`.
    pub cohort_weight: f64,
    /// Estimated cohort-specific effect `delta_hat_{e, l}`.
    pub catt: f64,
}

/// Aggregated interaction-weighted (IW) event-study estimate at one event time `l`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SunAbrahamEventTimeEffect {
    /// Event time `l = t - e` relative to adoption (`l != -1`; negative values are pre-treatment leads).
    pub event_time: i64,
    /// Number of non-control cohorts observed at event time `l`.
    pub cohort_count: usize,
    /// Total units across non-control cohorts observed at event time `l`.
    pub unit_count: usize,
    /// Interaction-weighted estimate `nu_hat_l` (Sun and Abraham 2021, eq. 27).
    pub estimate: f64,
}

/// Complete output of [`sun_abraham_event_study`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SunAbrahamResult {
    /// Control cohort used by the interacted specification (eq. 26).
    pub control: SunAbrahamControl,
    /// Number of units in the control cohort `C`.
    pub control_unit_count: usize,
    /// Number of units in the retained sample (all units in the balanced panel).
    pub unit_count: usize,
    /// Number of periods retained for estimation (drops `t >= max(G)` when no never-treated
    /// cohort exists).
    pub retained_period_count: usize,
    /// Cohort-by-event-time estimates `delta_hat_{e, l}` sorted by `(event_time, cohort)`.
    pub cohort_effects: Vec<SunAbrahamCohortEffect>,
    /// Interaction-weighted event-study estimates `nu_hat_l` sorted by `event_time`.
    pub event_study: Vec<SunAbrahamEventTimeEffect>,
}

struct BalancedPanel {
    periods: Vec<i64>,
    // unit_id -> (cohort, outcomes aligned with `periods`)
    units: Vec<(Option<i64>, Vec<f64>)>,
    cohorts: BTreeMap<Option<i64>, Vec<usize>>,
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

const WEIGHT_SCALE_THRESH: f64 = f64::from_bits((1023_u64 + 400) << 52);
const WEIGHT_SCALE_DOWN: f64 = f64::from_bits((1023_u64 - 512) << 52);
const WEIGHT_SCALE_UP: f64 = f64::from_bits((1023_u64 + 512) << 52);

/// Computes `sum_i (w_i * v_i) / sum_i w_i` with `ExactSum`, scaling large values by an exact
/// power of two so `(w_i as f64) * v_i` never spuriously overflows when `v_i` is near `f64::MAX`.
fn weighted_exact_mean(
    pairs: impl IntoIterator<Item = (usize, f64)>,
    overflow_msg: &'static str,
) -> Result<f64, Error> {
    let mut items: Vec<(usize, f64)> = Vec::new();
    let mut max_abs = 0.0_f64;
    let mut total_w: usize = 0;
    for (w, v) in pairs {
        if !v.is_finite() {
            return Err(Error::out_of_range(overflow_msg));
        }
        total_w = total_w
            .checked_add(w)
            .ok_or_else(|| Error::out_of_range(overflow_msg))?;
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
        items.push((w, v));
    }
    if total_w == 0 {
        return Err(Error::out_of_range(overflow_msg));
    }
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let scaled = max_abs >= WEIGHT_SCALE_THRESH;
    let mut acc = ExactSum::new();
    for (w, v) in items {
        let term = if scaled {
            (w as f64) * (v * WEIGHT_SCALE_DOWN)
        } else {
            (w as f64) * v
        };
        if !term.is_finite() {
            return Err(Error::out_of_range(overflow_msg));
        }
        acc.add(term);
    }
    let avg = acc.div_by(total_w as f64, overflow_msg)?;
    let out = if scaled {
        normalize_zero(avg * WEIGHT_SCALE_UP)
    } else {
        normalize_zero(avg)
    };
    if !out.is_finite() {
        return Err(Error::out_of_range(overflow_msg));
    }
    Ok(out)
}

/// Computes the group mean and, when `n >= 2`, a scaled standard-error component
/// `(scale, factor)` representing `SE_arm = scale * sqrt(factor) = sqrt(s^2 / n)` without
/// intermediate overflow at `1e200` or underflow at `1e-200`.
fn mean_and_scaled_se_arm(values: &[f64]) -> Result<(f64, Option<(f64, f64)>), Error> {
    let n = values.len();
    debug_assert!(n >= 1);
    let mean = exact_mean(values, "Staggered DiD group mean overflowed binary64.")?;
    if n < 2 {
        return Ok((mean, None));
    }

    let mut max_dev = 0.0_f64;
    let mut dev_overflowed = false;
    for &x in values {
        let d = (x - mean).abs();
        if !d.is_finite() {
            dev_overflowed = true;
            break;
        }
        if d > max_dev {
            max_dev = d;
        }
    }

    if dev_overflowed {
        let mut max_half = 0.0_f64;
        for &x in values {
            let d = (0.5 * x - 0.5 * mean).abs();
            if d > max_half {
                max_half = d;
            }
        }
        if max_half == 0.0 {
            return Ok((mean, Some((0.0, 0.0))));
        }
        let ss = centered_squares(
            values.iter().map(|x| (0.5 * x - 0.5 * mean) / max_half),
            "Staggered DiD variance overflowed binary64.",
        )?;
        let factor = (ss / ((n - 1) as f64) / (n as f64)).max(0.0);
        // Scale is `2.0 * max_half`, but `2.0 * max_half` could overflow f64; absorb 4.0 into factor.
        return Ok((mean, Some((max_half, 4.0 * factor))));
    }

    if max_dev == 0.0 {
        return Ok((mean, Some((0.0, 0.0))));
    }
    let ss = centered_squares(
        values.iter().map(|x| (x - mean) / max_dev),
        "Staggered DiD variance overflowed binary64.",
    )?;
    let factor = (ss / ((n - 1) as f64) / (n as f64)).max(0.0);
    Ok((mean, Some((max_dev, factor))))
}

fn combine_arm_se(arm_a: (f64, f64), arm_b: (f64, f64)) -> Result<f64, Error> {
    let (sa, fa) = arm_a;
    let (sb, fb) = arm_b;
    let m = sa.max(sb);
    if m == 0.0 {
        return Ok(0.0);
    }
    let ra = sa / m;
    let rb = sb / m;
    let combined = ra * ra * fa + rb * rb * fb;
    let se = normalize_zero(m * combined.max(0.0).sqrt());
    if !se.is_finite() {
        return Err(Error::out_of_range(
            "Group-time ATT standard error overflowed binary64.",
        ));
    }
    Ok(se)
}

fn parse_balanced_panel(observations: &[StaggeredObservation]) -> Result<BalancedPanel, Error> {
    if observations.is_empty() {
        return Err(Error::invalid(
            "Staggered DiD requires at least one observation.",
        ));
    }
    if observations.len() > MAX_STAGGERED_OBSERVATIONS {
        return Err(Error::work_limit(
            "Staggered DiD observation count exceeds MAX_STAGGERED_OBSERVATIONS.",
        ));
    }

    let mut period_set = BTreeSet::new();
    let mut unit_cohort: BTreeMap<u64, Option<i64>> = BTreeMap::new();
    let mut unit_cells: BTreeMap<(u64, i64), f64> = BTreeMap::new();

    for obs in observations {
        if !obs.outcome.is_finite() {
            return Err(Error::invalid("Staggered DiD outcomes must be finite."));
        }
        period_set.insert(obs.period);
        match unit_cohort.get(&obs.unit_id) {
            Some(&existing) if existing != obs.cohort => {
                return Err(Error::invalid(
                    "Each unit must have a single consistent cohort across all periods.",
                ));
            }
            None => {
                unit_cohort.insert(obs.unit_id, obs.cohort);
            }
            _ => {}
        }
        if unit_cells
            .insert((obs.unit_id, obs.period), normalize_zero(obs.outcome))
            .is_some()
        {
            return Err(Error::invalid(
                "Duplicate (unit_id, period) observation in staggered DiD panel.",
            ));
        }
    }

    let periods: Vec<i64> = period_set.into_iter().collect();
    if periods.len() < 2 {
        return Err(Error::invalid(
            "Staggered DiD requires at least two distinct time periods.",
        ));
    }
    for win in periods.windows(2) {
        let step = win[1].checked_sub(win[0]).ok_or_else(|| {
            Error::invalid("Staggered DiD period indices overflowed i64 arithmetic.")
        })?;
        if step != 1 {
            return Err(Error::invalid(
                "Staggered DiD requires consecutive unit-step calendar periods without gaps.",
            ));
        }
    }

    let t_min = periods[0];
    let t_max = *periods.last().expect("at least 2 periods");

    let expected_obs = unit_cohort
        .len()
        .checked_mul(periods.len())
        .ok_or_else(|| Error::work_limit("Staggered DiD panel dimensions overflowed usize."))?;
    if observations.len() != expected_obs {
        return Err(Error::invalid(
            "Staggered DiD requires a balanced panel with every unit observed in every period.",
        ));
    }

    let mut units = Vec::new();
    units
        .try_reserve_exact(unit_cohort.len())
        .map_err(|_| Error::work_limit("Unable to allocate staggered DiD panel units."))?;
    let mut cohorts: BTreeMap<Option<i64>, Vec<usize>> = BTreeMap::new();

    for (unit_id, cohort) in unit_cohort {
        if let Some(g) = cohort {
            if g > t_max {
                return Err(Error::invalid(
                    "Cohort adoption period exceeds the last observed panel period; use None for never-treated units.",
                ));
            }
            if g <= t_min {
                return Err(Error::not_identified(
                    "Always-treated cohorts (cohort <= first period) have no pre-treatment base period (pass cohort: None for never-treated units, not Some(0)).",
                ));
            }
        }
        let mut row = Vec::new();
        row.try_reserve_exact(periods.len())
            .map_err(|_| Error::work_limit("Unable to allocate staggered DiD unit series."))?;
        for &p in &periods {
            let y = unit_cells.get(&(unit_id, p)).copied().ok_or_else(|| {
                Error::invalid(
                    "Staggered DiD requires a balanced panel with every unit observed in every period.",
                )
            })?;
            row.push(y);
        }
        let idx = units.len();
        units.push((cohort, row));
        cohorts.entry(cohort).or_default().push(idx);
    }

    Ok(BalancedPanel {
        periods,
        units,
        cohorts,
    })
}

fn period_index(periods: &[i64], target: i64) -> usize {
    (target - periods[0]) as usize
}

/// The change of each unit from the base period. Changes that differ by rounding alone are equal, and
/// they are zero when the outcomes of both periods are.
fn unit_deltas(
    panel: &BalancedPanel,
    unit_indices: &[usize],
    t_idx: usize,
    base_idx: usize,
) -> Result<Vec<f64>, Error> {
    let buffer = || {
        let mut out = Vec::new();
        out.try_reserve_exact(unit_indices.len())
            .map(|()| out)
            .map_err(|_| Error::work_limit("Unable to allocate staggered DiD delta buffer."))
    };
    let (mut now, mut base, mut out) = (buffer()?, buffer()?, buffer()?);
    for &u in unit_indices {
        now.push(panel.units[u].1[t_idx]);
        base.push(panel.units[u].1[base_idx]);
    }
    let [now, base] = leveled([&now, &base]);
    for (now, base) in now.iter().zip(base.iter()) {
        let d = normalize_zero(now - base);
        if !d.is_finite() {
            return Err(Error::out_of_range(
                "Staggered DiD outcome difference overflowed binary64.",
            ));
        }
        out.push(d);
    }
    let [out] = leveled([&out]);
    Ok(out.into_owned())
}

/// Whether all units changed by one amount, on paper or but for rounding. `changes` are the stored differences.
fn change_alike(
    panel: &BalancedPanel,
    unit_indices: &[usize],
    t_idx: usize,
    base_idx: usize,
    changes: &[f64],
) -> bool {
    let (low, high) = changes
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &d| {
            (low.min(d), high.max(d))
        });
    if low == high {
        return true;
    }
    let of = |t: usize| -> Vec<f64> { unit_indices.iter().map(|&u| panel.units[u].1[t]).collect() };
    let (now, base) = (of(t_idx), of(base_idx));
    let size = now.iter().chain(&base).fold(0.0_f64, |m, v| m.max(v.abs()));
    // Rounding explains no more than this, so most arms need no closer look.
    high - low <= (2.0 * SHARE * size).max(f64::MIN_POSITIVE)
        && one_difference(&now, &base).is_some()
}

/// Computes group-time average treatment effects `ATT(g, t)` and their
/// Callaway and Sant'Anna (2021) aggregations on an unconditional balanced panel
/// under irreversible staggered adoption, parallel trends and no anticipation (`delta = 0`).
///
/// For each adoption cohort `g` and post-treatment period `t >= g` with a
/// non-empty comparison group `C(g, t)`:
///
/// ```text
/// ATT(g, t) = (mean(Y_{i,t} - Y_{i,g-1} | G_i = g))
///           - (mean(Y_{i,t} - Y_{i,g-1} | i in C(g, t)))
/// ```
///
/// where `C(g, t)` is the never-treated group (`cohort == None`) under
/// [`StaggeredControlGroup::NeverTreated`] or all units with `cohort == None`
/// or `cohort > t` under [`StaggeredControlGroup::NotYetTreated`].
///
/// Aggregations follow Callaway and Sant'Anna (2021), Section 3, Table 1, and
/// equations (3.1), (3.4), (3.9), (3.10), and (3.11):
///
/// - `simple_overall_att`: cohort-size-weighted average over all identified
///   post-treatment `(g, t)` cells (`theta_W^O`, eq. 3.10).
/// - `group_effects` and `group_overall_att`: per-cohort time averages
///   `theta_sel(g)` and their cohort-share average `theta_sel^O` (eq. 3.11).
/// - `event_study`: dynamic exposure averages `theta_es(e)` for `e = t - g >= 0`
///   weighted by cohort shares among cohorts with an identified effect at `e` (eq. 3.4).
/// - `calendar_effects`: calendar-time averages `theta_c(t)` across active
///   cohorts with an identified effect at `t` and cumulative sum `theta_c^cumu(t)` (eq. 3.9).
///
/// # How far to trust the errors
///
/// A `standard_error` belongs to one cohort in one period. `att` give or take 1.96 of them missed the
/// true effect in 12, 7 and 5 of 100 simulated samples with 3, 10 and 30 units on each side: see
/// [How far to trust a small sample](crate#how-far-to-trust-a-small-sample). Nothing here corrects for looking at
/// many cells: see [Many tests at once](crate#many-tests-at-once).
///
/// # Units
///
/// - `observations[i].period` and `cohort`: consecutive integer time-period indices (e.g.,
///   months or weeks).
/// - `observations[i].outcome`: arbitrary consistent outcome units (e.g., revenue or conversions).
/// - Returned `att`, `treated_change`, `control_change`, `cumulative_att`, `simple_overall_att`,
///   `group_overall_att`, and `standard_error`: same outcome units as `outcome`.
///
/// # Limits
///
/// - At most [`MAX_STAGGERED_OBSERVATIONS`] (`1,000,000`) panel observations.
/// - At most [`MAX_STAGGERED_CELLS`] (`100,000`) identified `(cohort, period)` cells.
/// - At most [`MAX_STAGGERED_CELL_WORK`] (`5,000,000`) unit-level delta evaluations.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty input,
///   non-finite outcome, duplicate `(unit_id, period)`, inconsistent unit
///   cohort, fewer than two periods, non-consecutive period steps, unbalanced
///   panel, or a cohort period strictly greater than the last observed period.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): more than
///   [`MAX_STAGGERED_OBSERVATIONS`] observations, more than
///   [`MAX_STAGGERED_CELLS`] identified `(cohort, period)` cells, or more than
///   [`MAX_STAGGERED_CELL_WORK`] unit-level delta evaluations.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): any
///   always-treated cohort (`cohort <= first_period`), no treated cohorts,
///   missing never-treated controls under [`StaggeredControlGroup::NeverTreated`],
///   or zero identified post-treatment `(g, t)` cells under
///   [`StaggeredControlGroup::NotYetTreated`].
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): any difference,
///   sum, variance, or aggregation overflows finite binary64.
///
/// # Source
///
/// - B. Callaway and P. H. C. Sant'Anna (2021), "Difference-in-Differences with
///   Multiple Time Periods," *Journal of Econometrics* 225(2), 200–230,
///   [DOI: 10.1016/j.jeconom.2020.12.001](https://doi.org/10.1016/j.jeconom.2020.12.001)
///   (author manuscript <https://arxiv.org/pdf/1803.09015>: Section 2, Theorem 1
///   and eqs. (2.2)–(2.5), pp. 10–11; Section 3, eq. (3.1) p. 13, Table 1 and
///   eq. (3.4) p. 15, eqs. (3.9)–(3.11) p. 18).
///
/// # Examples
///
/// ```
/// use marketing::experiment::{
///     StaggeredControlGroup, StaggeredObservation, callaway_santanna_att,
/// };
///
/// let obs = [
///     // Cohort 2 (2 units)
///     StaggeredObservation { unit_id: 1, period: 1, outcome: 10.0, cohort: Some(2) },
///     StaggeredObservation { unit_id: 1, period: 2, outcome: 12.0, cohort: Some(2) },
///     StaggeredObservation { unit_id: 1, period: 3, outcome: 15.0, cohort: Some(2) },
///     StaggeredObservation { unit_id: 2, period: 1, outcome: 10.0, cohort: Some(2) },
///     StaggeredObservation { unit_id: 2, period: 2, outcome: 12.0, cohort: Some(2) },
///     StaggeredObservation { unit_id: 2, period: 3, outcome: 15.0, cohort: Some(2) },
///     // Cohort 3 (1 unit)
///     StaggeredObservation { unit_id: 3, period: 1, outcome: 9.0, cohort: Some(3) },
///     StaggeredObservation { unit_id: 3, period: 2, outcome: 10.0, cohort: Some(3) },
///     StaggeredObservation { unit_id: 3, period: 3, outcome: 13.0, cohort: Some(3) },
///     // Never-treated (1 unit)
///     StaggeredObservation { unit_id: 4, period: 1, outcome: 7.0, cohort: None },
///     StaggeredObservation { unit_id: 4, period: 2, outcome: 8.0, cohort: None },
///     StaggeredObservation { unit_id: 4, period: 3, outcome: 9.0, cohort: None },
/// ];
/// let res = callaway_santanna_att(&obs, StaggeredControlGroup::NeverTreated)?;
/// let cal_t3 = res.calendar_effects.iter().find(|c| c.period == 3).unwrap();
/// assert!((cal_t3.att - 8.0 / 3.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Swapping the argument order is rejected at compile time:
///
/// ```compile_fail
/// use marketing::experiment::{
///     StaggeredControlGroup, StaggeredObservation, callaway_santanna_att,
/// };
///
/// let obs = [StaggeredObservation { unit_id: 1, period: 1, outcome: 1.0, cohort: None }];
/// let _ = callaway_santanna_att(StaggeredControlGroup::NeverTreated, &obs);
/// ```
pub fn callaway_santanna_att(
    observations: &[StaggeredObservation],
    control_group: StaggeredControlGroup,
) -> Result<CallawaySantAnnaResult, Error> {
    let panel = parse_balanced_panel(observations)?;
    let never_treated_units = panel.cohorts.get(&None).map_or(&[][..], Vec::as_slice);
    let treated_cohorts: Vec<i64> = panel.cohorts.keys().filter_map(|&k| k).collect();

    if treated_cohorts.is_empty() {
        return Err(Error::not_identified(
            "Staggered DiD requires at least one treated adoption cohort.",
        ));
    }
    if control_group == StaggeredControlGroup::NeverTreated && never_treated_units.is_empty() {
        return Err(Error::not_identified(
            "Never-treated comparison requires at least one never-treated unit.",
        ));
    }

    // Precompute per-period comparison unit counts so work/cell limits fail fast before
    // building large intermediate buffers.
    let not_yet_counts: Vec<usize> = if control_group == StaggeredControlGroup::NotYetTreated {
        panel
            .periods
            .iter()
            .map(|&t| {
                panel
                    .cohorts
                    .iter()
                    .filter_map(|(&c_opt, idxs)| match c_opt {
                        None => Some(idxs.len()),
                        Some(cg) if cg > t => Some(idxs.len()),
                        _ => None,
                    })
                    .sum()
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut planned_cells = 0usize;
    let mut planned_work = 0usize;
    for &g in &treated_cohorts {
        let g_n = panel.cohorts[&Some(g)].len();
        let start_idx = period_index(&panel.periods, g);
        for (offset, _) in panel.periods[start_idx..].iter().enumerate() {
            let t_idx = start_idx + offset;
            let c_n = match control_group {
                StaggeredControlGroup::NeverTreated => never_treated_units.len(),
                StaggeredControlGroup::NotYetTreated => not_yet_counts[t_idx],
            };
            if c_n == 0 {
                continue;
            }
            planned_cells += 1;
            if planned_cells > MAX_STAGGERED_CELLS {
                return Err(Error::work_limit(
                    "Staggered DiD cell count exceeds MAX_STAGGERED_CELLS.",
                ));
            }
            planned_work = planned_work.saturating_add(g_n.saturating_add(c_n));
            if planned_work > MAX_STAGGERED_CELL_WORK {
                return Err(Error::work_limit(
                    "Staggered DiD cell work exceeds MAX_STAGGERED_CELL_WORK.",
                ));
            }
        }
    }

    if planned_cells == 0 {
        return Err(Error::not_identified(
            "No post-treatment (g, t) cell has a non-empty comparison group.",
        ));
    }

    // For NotYetTreated, materialize each period's comparison indices once rather than per cohort.
    let not_yet_by_period: Vec<Vec<usize>> =
        if control_group == StaggeredControlGroup::NotYetTreated {
            panel
                .periods
                .iter()
                .map(|&t| {
                    let mut c = Vec::new();
                    for (&c_opt, idxs) in &panel.cohorts {
                        match c_opt {
                            None => c.extend_from_slice(idxs),
                            Some(cg) if cg > t => c.extend_from_slice(idxs),
                            _ => {}
                        }
                    }
                    c
                })
                .collect()
        } else {
            Vec::new()
        };

    let mut group_time_effects = Vec::new();
    group_time_effects
        .try_reserve_exact(planned_cells)
        .map_err(|_| Error::work_limit("Unable to allocate staggered DiD cell buffer."))?;

    for &g in &treated_cohorts {
        let g_units = &panel.cohorts[&Some(g)];
        let base_period = g - 1;
        let base_idx = period_index(&panel.periods, base_period);
        let start_idx = period_index(&panel.periods, g);
        for (t_idx, &t) in panel.periods.iter().enumerate().skip(start_idx) {
            let control_units: &[usize] = match control_group {
                StaggeredControlGroup::NeverTreated => never_treated_units,
                StaggeredControlGroup::NotYetTreated => &not_yet_by_period[t_idx],
            };
            if control_units.is_empty() {
                continue;
            }
            let treated_d = unit_deltas(&panel, g_units, t_idx, base_idx)?;
            let control_d = unit_deltas(&panel, control_units, t_idx, base_idx)?;
            let (treated_change, treated_arm) = mean_and_scaled_se_arm(&treated_d)?;
            let (control_change, control_arm) = mean_and_scaled_se_arm(&control_d)?;
            let att = exact_mean_diff(
                &treated_d,
                &control_d,
                "Group-time ATT(g, t) overflowed binary64.",
            )?;
            let standard_error = match (treated_arm, control_arm) {
                (Some(arm_g), Some(arm_c)) => {
                    let alike = change_alike(&panel, g_units, t_idx, base_idx, &treated_d)
                        && change_alike(&panel, control_units, t_idx, base_idx, &control_d);
                    Some(combine_arm_se(arm_g, arm_c)?).filter(|&se| se > 0.0 && !alike)
                }
                _ => None,
            };

            group_time_effects.push(GroupTimeAtt {
                cohort: g,
                period: t,
                event_time: t - g,
                base_period,
                treated_n: g_units.len(),
                control_n: control_units.len(),
                treated_change,
                control_change,
                att,
                standard_error,
            });
        }
    }

    // Simple overall weighted average theta_W^O (eq. 3.10)
    let simple_overall_att = weighted_exact_mean(
        group_time_effects.iter().map(|c| (c.treated_n, c.att)),
        "Simple overall ATT overflowed binary64.",
    )?;

    // Group-specific averages theta_sel(g) and overall theta_sel^O (Table 1, eq. 3.11)
    let mut by_cohort: BTreeMap<i64, Vec<&GroupTimeAtt>> = BTreeMap::new();
    for cell in &group_time_effects {
        by_cohort.entry(cell.cohort).or_default().push(cell);
    }
    let mut group_effects = Vec::with_capacity(by_cohort.len());
    for (g, cells) in by_cohort {
        let avg = weighted_exact_mean(
            cells.iter().map(|c| (1usize, c.att)),
            "Cohort average ATT overflowed binary64.",
        )?;
        group_effects.push(CohortAggregateAtt {
            cohort: g,
            cohort_n: cells[0].treated_n,
            period_count: cells.len(),
            att: avg,
        });
    }
    let group_overall_att = weighted_exact_mean(
        group_effects.iter().map(|g| (g.cohort_n, g.att)),
        "Group overall ATT overflowed binary64.",
    )?;

    // Dynamic event-study averages theta_es(e) (eq. 3.4)
    let mut by_event: BTreeMap<i64, Vec<&GroupTimeAtt>> = BTreeMap::new();
    for cell in &group_time_effects {
        by_event.entry(cell.event_time).or_default().push(cell);
    }
    let mut event_study = Vec::with_capacity(by_event.len());
    for (e, cells) in by_event {
        let unit_count: usize = cells.iter().map(|c| c.treated_n).sum();
        let att = weighted_exact_mean(
            cells.iter().map(|c| (c.treated_n, c.att)),
            "Event-study ATT overflowed binary64.",
        )?;
        event_study.push(EventTimeAtt {
            event_time: e,
            cohort_count: cells.len(),
            unit_count,
            att,
        });
    }

    // Calendar-time averages theta_c(t) and cumulative theta_c^cumu(t) (Table 1, eq. 3.9)
    let mut by_period: BTreeMap<i64, Vec<&GroupTimeAtt>> = BTreeMap::new();
    for cell in &group_time_effects {
        by_period.entry(cell.period).or_default().push(cell);
    }
    let mut calendar_effects = Vec::with_capacity(by_period.len());
    let mut cum_acc = ExactSum::new();
    for (t, cells) in by_period {
        let unit_count: usize = cells.iter().map(|c| c.treated_n).sum();
        let att = weighted_exact_mean(
            cells.iter().map(|c| (c.treated_n, c.att)),
            "Calendar-time ATT overflowed binary64.",
        )?;
        cum_acc.add(att);
        let cumulative_att = cum_acc.sum("Cumulative calendar ATT overflowed binary64.")?;
        calendar_effects.push(CalendarTimeAtt {
            period: t,
            cohort_count: cells.len(),
            unit_count,
            att,
            cumulative_att,
        });
    }

    Ok(CallawaySantAnnaResult {
        control_group,
        unit_count: panel.units.len(),
        period_count: panel.periods.len(),
        never_treated_count: never_treated_units.len(),
        group_time_effects,
        group_effects,
        event_study,
        calendar_effects,
        simple_overall_att,
        group_overall_att,
    })
}

/// Computes the Sun and Abraham (2021) interaction-weighted (IW) event-study
/// estimator on an unconditional balanced panel.
///
/// Follows Section 4.1 (equations 26–27) and Section 4.2 (Definition 2, equation 28) of
/// Sun and Abraham (2021):
///
/// 1. Select the control cohort `C`: if never-treated units (`cohort == None`)
///    exist, set `C = NeverTreated` and retain all periods; otherwise set
///    `C = LatestTreated(max G)` and drop periods `t >= max G` where every
///    unit is treated.
/// 2. On an unconditional balanced panel with cohort-by-relative-time
///    interactions omitting `l = -1` and control cohort `C`, the interacted
///    two-way fixed effects OLS estimator (eq. 26) equals the closed-form
///    difference-in-differences estimator (Section 4.2, eq. 28):
///    `delta_hat_{e, l} = (mean(Y_{e, e+l} - Y_{e, e-1})) - (mean(Y_{C, e+l} - Y_{C, e-1}))`
///    for every non-control cohort `e` and every retained relative period
///    `l = t - e != -1` (covering both pre-treatment leads `l < -1` and
///    post-treatment lags `l >= 0`).
/// 3. Aggregate cohort-specific estimates at each relative period `l` using
///    sample cohort shares among non-control cohorts observed at `l` (eq. 27):
///    `nu_hat_l = sum_e (n_e / sum_{e'} n_{e'}) * delta_hat_{e, l}`.
///
/// # Units
///
/// - `observations[i].period` and `cohort`: consecutive integer time-period indices.
/// - `observations[i].outcome`: arbitrary consistent outcome units (e.g., revenue or conversions).
/// - Returned `catt` (`cohort_effects`) and `estimate` (`event_study`): same outcome units as
///   `outcome`; `event_time`: integer periods relative to adoption (`t - e`).
///
/// # Limits
///
/// - At most [`MAX_STAGGERED_OBSERVATIONS`] (`1,000,000`) panel observations.
/// - At most [`MAX_STAGGERED_CELLS`] (`100,000`) `(cohort, event_time)` cells.
/// - At most [`MAX_STAGGERED_CELL_WORK`] (`5,000,000`) unit-level delta evaluations.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty input,
///   non-finite outcome, duplicate `(unit_id, period)`, inconsistent unit
///   cohort, fewer than two periods, non-consecutive period steps, unbalanced
///   panel, or a cohort period strictly greater than the last observed period.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): more than
///   [`MAX_STAGGERED_OBSERVATIONS`] observations, more than
///   [`MAX_STAGGERED_CELLS`] `(cohort, relative_period)` cells, or more than
///   [`MAX_STAGGERED_CELL_WORK`] unit-level delta evaluations.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): any
///   always-treated cohort (`cohort <= first_period`), or no non-control treated
///   cohort remains after choosing `C`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): any intermediate
///   difference, sum, or aggregation overflows finite binary64.
///
/// # Source
///
/// - L. Sun and S. Abraham (2021), "Estimating Dynamic Treatment Effects in
///   Event Studies with Heterogeneous Treatment Effects," *Journal of
///   Econometrics* 225(2), 175–199,
///   [DOI: 10.1016/j.jeconom.2020.09.006](https://doi.org/10.1016/j.jeconom.2020.09.006)
///   (author manuscript <https://arxiv.org/pdf/1804.05785>: Section 4, eq. (25)
///   p. 21; Section 4.1, eq. (26) p. 22 and eq. (27) p. 23; Section 4.2, eq. (28) p. 23 and
///   Proposition 5, p. 24).
///
/// # Examples
///
/// ```
/// use marketing::experiment::{StaggeredObservation, sun_abraham_event_study};
///
/// let obs = [
///     StaggeredObservation { unit_id: 1, period: 1, outcome: 10.0, cohort: Some(2) },
///     StaggeredObservation { unit_id: 1, period: 2, outcome: 14.0, cohort: Some(2) },
///     StaggeredObservation { unit_id: 1, period: 3, outcome: 16.0, cohort: Some(2) },
///     StaggeredObservation { unit_id: 2, period: 1, outcome: 5.0, cohort: Some(3) },
///     StaggeredObservation { unit_id: 2, period: 2, outcome: 6.0, cohort: Some(3) },
///     StaggeredObservation { unit_id: 2, period: 3, outcome: 11.0, cohort: Some(3) },
///     StaggeredObservation { unit_id: 3, period: 1, outcome: 2.0, cohort: None },
///     StaggeredObservation { unit_id: 3, period: 2, outcome: 3.0, cohort: None },
///     StaggeredObservation { unit_id: 3, period: 3, outcome: 4.0, cohort: None },
/// ];
/// let res = sun_abraham_event_study(&obs)?;
/// let l0 = res.event_study.iter().find(|e| e.event_time == 0).unwrap();
/// assert!((l0.estimate - 3.5).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Passing raw parallel slices instead of named [`StaggeredObservation`] records is rejected
/// at compile time:
///
/// ```compile_fail
/// use marketing::experiment::sun_abraham_event_study;
///
/// let _ = sun_abraham_event_study(&[1u64, 1], &[1i64, 2], &[10.0, 14.0]);
/// ```
pub fn sun_abraham_event_study(
    observations: &[StaggeredObservation],
) -> Result<SunAbrahamResult, Error> {
    let panel = parse_balanced_panel(observations)?;
    let treated_cohorts: Vec<i64> = panel.cohorts.keys().filter_map(|&k| k).collect();

    if treated_cohorts.is_empty() {
        return Err(Error::not_identified(
            "Sun-Abraham event study requires at least one treated adoption cohort.",
        ));
    }

    let (control, control_units, retained_periods, active_cohorts) =
        if let Some(never_units) = panel.cohorts.get(&None) {
            (
                SunAbrahamControl::NeverTreated,
                never_units.as_slice(),
                panel.periods.clone(),
                treated_cohorts,
            )
        } else {
            let max_g = *treated_cohorts.last().expect("non-empty treated_cohorts");
            let retained: Vec<i64> = panel
                .periods
                .iter()
                .copied()
                .filter(|&t| t < max_g)
                .collect();
            let active: Vec<i64> = treated_cohorts.into_iter().filter(|&g| g < max_g).collect();
            (
                SunAbrahamControl::LatestTreated(max_g),
                panel.cohorts[&Some(max_g)].as_slice(),
                retained,
                active,
            )
        };

    if active_cohorts.is_empty() || retained_periods.len() < 2 {
        return Err(Error::not_identified(
            "No non-control cohort remains with an identifiable relative period.",
        ));
    }

    // Pre-check cell and unit-evaluation budgets before computing deltas.
    let mut planned_cells = 0usize;
    let mut planned_work = 0usize;
    for &g in &active_cohorts {
        let base_period = g - 1;
        if retained_periods.binary_search(&base_period).is_err() {
            continue;
        }
        let g_n = panel.cohorts[&Some(g)].len();
        let periods_for_g = retained_periods.len() - 1; // excludes rel == -1 (base_period)
        planned_cells = planned_cells.saturating_add(periods_for_g);
        if planned_cells > MAX_STAGGERED_CELLS {
            return Err(Error::work_limit(
                "Sun-Abraham cell count exceeds MAX_STAGGERED_CELLS.",
            ));
        }
        let work_for_g = periods_for_g.saturating_mul(g_n.saturating_add(control_units.len()));
        planned_work = planned_work.saturating_add(work_for_g);
        if planned_work > MAX_STAGGERED_CELL_WORK {
            return Err(Error::work_limit(
                "Sun-Abraham cell work exceeds MAX_STAGGERED_CELL_WORK.",
            ));
        }
    }

    // Group raw (cohort, period, cohort_n, catt) by relative_period `l != -1`.
    let mut by_rel: BTreeMap<i64, Vec<(i64, i64, usize, f64)>> = BTreeMap::new();

    for &g in &active_cohorts {
        let base_period = g - 1;
        // Ensure base period g - 1 is present in retained_periods.
        if retained_periods.binary_search(&base_period).is_err() {
            continue;
        }
        let g_units = &panel.cohorts[&Some(g)];
        let base_idx = period_index(&panel.periods, base_period);
        for &t in &retained_periods {
            let rel = t - g;
            if rel == -1 {
                continue;
            }
            let t_idx = period_index(&panel.periods, t);
            let treated_d = unit_deltas(&panel, g_units, t_idx, base_idx)?;
            let control_d = unit_deltas(&panel, control_units, t_idx, base_idx)?;
            let catt = exact_mean_diff(
                &treated_d,
                &control_d,
                "Sun-Abraham CATT(e, l) overflowed binary64.",
            )?;
            by_rel
                .entry(rel)
                .or_default()
                .push((g, t, g_units.len(), catt));
        }
    }

    if by_rel.is_empty() {
        return Err(Error::not_identified(
            "No relative period l != -1 is observed for any non-control cohort.",
        ));
    }

    let mut cohort_effects = Vec::new();
    cohort_effects
        .try_reserve_exact(planned_cells)
        .map_err(|_| Error::work_limit("Unable to allocate Sun-Abraham cohort effects buffer."))?;
    let mut event_study = Vec::with_capacity(by_rel.len());

    for (rel, entries) in by_rel {
        let unit_count: usize = entries.iter().map(|e| e.2).sum();
        let denom = unit_count as f64;
        let estimate = weighted_exact_mean(
            entries.iter().map(|e| (e.2, e.3)),
            "Sun-Abraham IW estimate overflowed binary64.",
        )?;
        for &(cohort, period, cohort_n, catt) in &entries {
            cohort_effects.push(SunAbrahamCohortEffect {
                cohort,
                event_time: rel,
                period,
                cohort_n,
                cohort_weight: (cohort_n as f64) / denom,
                catt,
            });
        }
        event_study.push(SunAbrahamEventTimeEffect {
            event_time: rel,
            cohort_count: entries.len(),
            unit_count,
            estimate,
        });
    }

    Ok(SunAbrahamResult {
        control,
        control_unit_count: control_units.len(),
        unit_count: panel.units.len(),
        retained_period_count: retained_periods.len(),
        cohort_effects,
        event_study,
    })
}
