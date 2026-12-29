//! Bounded smoothing-only likelihood estimation.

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

use super::*;

const EPS: f64 = 1e-4;
const RANGE: f64 = 1. - 2. * EPS;
const SCORE_STEP: f64 = 1e-5;
const SCORE_LIMIT: f64 = 1e-6;
const BOUND_DISTANCE: f64 = 1e-5;
const MAX_EVALUATIONS: usize = 20_000;
const MAX_WORK: usize = 400_000_000;
const STARTS: [[f64; 4]; 4] = [
    [0.2, 0.1, 0.1, 0.5],
    [0.5, 0.3, 0.3, 0.7],
    [0.8, 0.7, 0.5, 0.2],
    [0.35, 0.8, 0.8, 0.8],
];
// Starts of the second search, near the limits of the coefficients: each gain close
// to 0 and to its largest value, with the others in the middle of their ranges.
const LIMIT_STARTS: [[f64; 4]; 8] = [
    [0.05, 0.01, 0.01, 0.5],
    [0.3, 0.01, 0.01, 0.9],
    [0.65, 0.01, 0.01, 0.1],
    [0.95, 0.01, 0.01, 0.5],
    [0.1, 0.9, 0.1, 0.5],
    [0.3, 0.1, 0.9, 0.5],
    [0.05, 0.2, 0.9, 0.9],
    [0.6, 0.9, 0.01, 0.9],
];
// How much lower the second search has to end, relative to 1 + |cost|.
const KEEP_MARGIN: f64 = 1e-10;

/// Solver budget of the first search, across its four deterministic starts. A second
/// search from eight further starts has twice this budget, and a fit that ends at a
/// limit, or where the likelihood is not level, can go on for this budget once more (see
/// [`fit_smoothing`]); work admission counts neither. Qualification adds less than the
/// 1+4*k evaluations that admission counts for it.
/// [`fit_smoothing`] makes two fits, each with these budgets, and work admission
/// counts the first search of both.
/// For AAA and AAdA, every evaluation, every start and the qualification of
/// both fits also run the stability test of [`fit_smoothing`], whose work grows
/// with the seasonal period; admission does not count it.
#[derive(Debug, Clone, Copy)]
/// Evaluation budget for smoothing-only fitting with known initial states.
#[non_exhaustive]
pub struct FitOptions {
    /// Maximum solver evaluations across the four starts of the first search.
    pub max_evaluations: usize,
}
impl Default for FitOptions {
    fn default() -> Self {
        Self {
            max_evaluations: 4000,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Reason the local solver stopped.
#[non_exhaustive]
pub enum Termination {
    /// Simplex coordinate and objective spread met the stopping thresholds.
    Converged,
    /// The solver exhausted its evaluation budget.
    WorkLimit,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// A reason the fitted candidate cannot support a checked forecast.
#[non_exhaustive]
pub enum FitReason {
    /// The solver exhausted its evaluation budget, or it went on from its first end and could
    /// not use a slope that is still there: the search did not finish. The point can be almost
    /// level all the same, see [`fit_smoothing`].
    WorkLimit,
    /// At least one normalized coordinate is within the declared bound distance. Without
    /// [`FitReason::WorkLimit`] and [`FitReason::StabilityLimited`] the search ended there,
    /// and an inward slope of the mean log likelihood that is left there is at most 1e-6, apart
    /// from rounding, which counts as level. [`fit_smoothing`] says more about these numbers.
    BoundLimited,
    /// The mean likelihood objective has a score above the stationarity limit of 1e-6. A search
    /// that ended there within its budget has gone on first and found no point that meets the limit.
    Nonstationary,
    /// The independently recomputed objective is nonfinite or inconsistent.
    InvalidObjective,
    /// No fit gives this reason since version 0.5.0. Before, it said that scores by
    /// central differences did not agree at two step sizes. The score comes from the
    /// derivatives of the recursion now and has no step.
    UnstableScore,
    /// The data cannot determine the smoothing coefficients, and the forecast depends
    /// on the choice. At the fitted point some change of the coefficients, within
    /// their bounds, moves no fitted prediction error and does move the forecast. So
    /// other coefficients fit equally well and forecast something else.
    ///
    /// This happens when the series follows its initial states exactly until close to
    /// its end. An error changes the forecast at once, but it says something about a
    /// coefficient only through later errors. After a series of zeros one sale leaves
    /// every coefficient open, and two sales leave alpha and beta open: only
    /// `alpha + beta` counts for the second error. The seasonal coefficient stays open
    /// until a season comes back after the first error. In general `d` coefficients
    /// need at least `d` errors after the first one that is not zero.
    ///
    /// The derivatives of the recursion decide, at the fitted point. With `J` the
    /// derivatives of the errors and `F` those of the forecasts by the normalized
    /// coordinates (each from 0 to 1), the reason applies when some direction `v` has
    /// `J v = 0` and `F v` not zero, and `v` or `-v` leaves no bound. Zero means at
    /// most `16 * f64::EPSILON` times the largest derivative. An error of at most
    /// `8 * n * f64::EPSILON * scale` counts as zero, with `n` the number of
    /// observations and `scale` the largest magnitude among the caller's observations
    /// and initial states: that is the rounding of decimal data and binary64 initial
    /// states. A larger error is real, however small, and says what it says about the
    /// coefficients. When the forecast does not depend on the open direction either,
    /// the fit keeps its answer. Derived here from the recursion.
    ///
    /// The factor 8 is an observation with margin, not a proven bound. On the
    /// fixed sample of synthetic decimal histories that are flat in exact
    /// arithmetic, described in the module documentation and measured by the
    /// ignored test
    /// `decimal_flat_histories_stay_below_the_factor_where_the_recursion_is_stable`,
    /// the largest earlier error on qualified fits whose recursion is stable is
    /// 0.337 times `n * f64::EPSILON * scale` on Linux x86-64. The rule can miss
    /// flat totals that are themselves binary64 sums of very many amounts; such
    /// fits keep their forecast. Since [`fit_smoothing`] accepts AAA and AAdA
    /// candidates only where every root of the polynomial in the module
    /// documentation is proven inside the unit circle, the fitted recursion is
    /// always stable (see [`FitReason::StabilityLimited`]).
    Unidentified,
    /// AAA and AAdA only. The fitted coefficients, or a point next to
    /// them (each normalized coordinate moved
    /// by 1e-5, the score step, and by 5e-6 either way), are not proven to lie where the effect
    /// of a past observation on every forecast decays. The search never stops
    /// outside that region, so such a fit has stopped against its boundary and
    /// is not an interior stationary point. The score is not computed then. A
    /// better point can lie further along the boundary, see [`fit_smoothing`].
    StabilityLimited,
}
#[derive(Debug, Clone)]
/// Solver and independent qualification evidence for the returned candidate.
#[non_exhaustive]
pub struct Diagnostics {
    /// Solver stopping status.
    pub termination: Termination,
    /// Number of solver objective evaluations consumed by the returned fit (the
    /// fit as given or the centred fit, see [`fit_smoothing`]), in the search that
    /// found it: at most the budget in the first search and twice the budget in the
    /// second, and at most the budget more when it went on from there. The other
    /// searches used their own budgets besides. When the fit keeps the point where the
    /// search first ended, the steps tried from there are not counted.
    pub evaluations: usize,
    /// Normalized smoothing coordinates ordered alpha, u if trend, v if season, phi if damped.
    pub coordinates: Vec<f64>,
    /// Original-unit mean negative concentrated Gaussian log likelihood.
    pub mean_negative_log_likelihood: f64,
    /// Whether the independently recomputed objective is finite and consistent.
    pub finite_objective: bool,
    /// Bound-distance flags in the same order as the normalized coordinates.
    pub bound_limited: Vec<bool>,
    /// Unconstrained mean-objective gradient with respect to z, from the derivatives of the
    /// recursion, absent at computational bounds and, for AAA and AAdA, when
    /// [`FitReason::StabilityLimited`] applies.
    pub score: Option<Vec<f64>>,
    /// Every reason the candidate failed checked-forecast qualification.
    pub reasons: Vec<FitReason>,
}
impl Diagnostics {
    /// Whether qualification recorded no refusal reason.
    pub fn successful(&self) -> bool {
        self.reasons.is_empty()
    }
}

/// Private evidence prevents callers from manufacturing qualified fitted forecasts.
#[derive(Debug, Clone)]
/// Smoothing-only candidate with its independently checked diagnostics.
#[non_exhaustive]
pub struct Fit {
    result: Filter,
    diagnostics: Diagnostics,
}
impl Fit {
    /// Return the smoothing parameters.
    pub fn parameters(&self) -> Parameters {
        self.result.parameters
    }
    /// Return the fixed-parameter filter at the selected candidate.
    pub fn filter(&self) -> &Filter {
        &self.result
    }
    /// Return solver and qualification evidence.
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
    /// The first reason of [`Diagnostics::reasons`] as a shared status, or
    /// [`FitStatus::InteriorMaximum`](crate::FitStatus::InteriorMaximum) when there is none and the forecast
    /// checks pass: `WorkLimit` is
    /// [`FitStatus::Stalled`](crate::FitStatus::Stalled)`(`[`StallReason::SolverExhausted`](crate::StallReason::SolverExhausted)`)`,
    /// `BoundLimited` and `StabilityLimited` are
    /// [`FitStatus::BoxLimited`](crate::FitStatus::BoxLimited), `Unidentified` is
    /// [`FitStatus::NotIdentified`](crate::FitStatus::NotIdentified), `Nonstationary` is
    /// `Stalled(Nonstationary)`, `InvalidObjective` is `Stalled(NonfiniteObjective)` and `UnstableScore` is
    /// `Stalled(UnstableScore)`. A fit with no reason that still fails a forecast check, for example a variance
    /// that is not positive, is `Stalled(NonfiniteObjective)`.
    pub fn status(&self) -> crate::FitStatus {
        use crate::{FitStatus::*, StallReason};
        match self.diagnostics.reasons.first() {
            Some(FitReason::WorkLimit) => Stalled(StallReason::SolverExhausted),
            Some(FitReason::BoundLimited | FitReason::StabilityLimited) => BoxLimited,
            Some(FitReason::Unidentified) => NotIdentified,
            Some(FitReason::Nonstationary) => Stalled(StallReason::Nonstationary),
            Some(FitReason::InvalidObjective) => Stalled(StallReason::NonfiniteObjective),
            Some(FitReason::UnstableScore) => Stalled(StallReason::UnstableScore),
            None if self.qualified() => InteriorMaximum,
            None => Stalled(StallReason::NonfiniteObjective),
        }
    }
    /// Whether [`Fit::forecast`] answers: the status is
    /// [`FitStatus::InteriorMaximum`](crate::FitStatus::InteriorMaximum).
    pub fn is_qualified(&self) -> bool {
        self.status().is_qualified()
    }
    /// Whether the search ended at a maximum of the likelihood inside the limits, a local one
    /// ([`FitStatus::InteriorMaximum`](crate::FitStatus::InteriorMaximum)).
    pub fn converged(&self) -> bool {
        self.status() == crate::FitStatus::InteriorMaximum
    }
    // Whether a limit or a slope is the reason that refuses the fit: the search did finish.
    fn can_go_on(&self) -> bool {
        let d = &self.diagnostics;
        d.termination == Termination::Converged
            && (d.reasons.contains(&FitReason::BoundLimited)
                || d.reasons.contains(&FitReason::StabilityLimited)
                || d.reasons.contains(&FitReason::Nonstationary))
    }
    fn qualified(&self) -> bool {
        let d = &self.diagnostics;
        !(!d.successful()
            || d.termination != Termination::Converged
            || !d.finite_objective
            || !d.mean_negative_log_likelihood.is_finite()
            || self.result.log_likelihood.is_none()
            || self.result.variance <= 0.
            || d.bound_limited.iter().any(|b| *b)
            || d.score.as_ref().is_none_or(|s| {
                s.len() != d.coordinates.len()
                    || s.iter().any(|g| !g.is_finite() || g.abs() > SCORE_LIMIT)
            })
            || !decays_at(self.result.parameters, self.result.model))
    }
    /// Forecast from the final states; fitted forecasts require successful qualification.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::FitNotQualified`](crate::ErrorKind::FitNotQualified) when
    /// [`Fit::is_qualified`] is false (with reason-specific messages for
    /// [`FitReason::Unidentified`] and [`FitReason::StabilityLimited`]), and the errors of
    /// [`Filter::forecast`] (`InvalidInput`, `WorkLimit`, `OutOfRange`) when qualified.
    pub fn forecast(&self, horizon: usize) -> Result<Vec<f64>, Error> {
        if !self.qualified() {
            let d = &self.diagnostics;
            let status = self.status();
            if d.reasons.contains(&FitReason::Unidentified) {
                return Err(crate::Error::not_qualified_with(
                    "ets: the data cannot determine the smoothing coefficients; other coefficients fit equally well, up to rounding, and give a different forecast",
                    status,
                ));
            }
            if d.reasons.contains(&FitReason::StabilityLimited) {
                return Err(crate::Error::not_qualified_with(
                    "ets: the fitted AAA or AAdA coefficients are within the score step of the boundary of the region where the effect of a past observation on every forecast decays, so the fit is not an interior stationary point",
                    status,
                ));
            }
            return Err(crate::Error::not_qualified_with(
                "ets: fitted forecast requires a finite, interior, converged stationary positive-variance fit",
                status,
            ));
        }
        self.result.forecast(horizon)
    }
}
fn decode(z: [f64; 4], m: Model) -> Parameters {
    let alpha = EPS + RANGE * z[0];
    let mut i = 1;
    let beta = if m.has_trend() {
        let v = alpha * (EPS + RANGE * z[i]);
        i += 1;
        Some(v)
    } else {
        None
    };
    let gamma = if m.seasonal_period.is_some() {
        let v = (1. - alpha) * (EPS + RANGE * z[i]);
        i += 1;
        Some(v)
    } else {
        None
    };
    let phi = if m.trend == Trend::DampedAdditive {
        Some(0.8 + 0.18 * z[i])
    } else {
        None
    };
    Parameters {
        alpha,
        beta,
        gamma,
        phi,
    }
}
// AAA and AAdA: the forms whose fitted coefficients can let the effect of a
// past observation on the forecasts grow. For the four other forms that effect
// decays at every coefficient the fit can produce; see the module documentation.
fn stability_tested(m: Model) -> bool {
    m.has_trend() && m.seasonal_period.is_some()
}
// Whether the effect of a past observation on every forecast is proven to decay
// at these coefficients. Always true for the four other forms. The test is
// valid only for strictly positive gains, which `decode` always produces.
fn decays_at(p: Parameters, m: Model) -> bool {
    match (p.beta, p.gamma, m.seasonal_period) {
        (Some(beta), Some(gamma), Some(period)) if m.has_trend() => {
            stability::decays(p.alpha, beta, gamma, p.damping(), period)
        }
        _ => !stability_tested(m),
    }
}
// Bisection steps along the segment from an outside start to its anchor.
const START_BISECTIONS: usize = 30;
// A start that is not proven inside moves along the segment between it and an
// anchor that is: the start with its trend coordinate at 0 (the smallest beta,
// the other coordinates kept), else the smallest gains with the start's own phi
// coordinate, else the corner z = 0. Only the stability test runs here; no
// objective is evaluated. None when no anchor is proven inside.
fn inside_start(start: [f64; 4], m: Model) -> Option<[f64; 4]> {
    let inside = |z: [f64; 4]| decays_at(decode(z, m), m);
    if inside(start) {
        return Some(start);
    }
    let anchor = [
        [start[0], 0., start[2], start[3]],
        [0., 0., 0., start[3]],
        [0.; 4],
    ]
    .into_iter()
    .find(|&a| inside(a))?;
    Some(repaired_start(anchor, start, inside))
}
// Bisection on the segment from `anchor`, where `inside` holds, to `start`,
// where it does not, finds the fraction `lo` nearest the start at which it
// holds, to within 2^-START_BISECTIONS. The start becomes the point at lo / 2,
// halfway from the anchor to that point, or that point itself when the halfway
// point is not proven inside. Each start keeps its own direction from its
// anchor, so the starts stay apart, and keeps away from the boundary.
fn repaired_start(
    anchor: [f64; 4],
    start: [f64; 4],
    mut inside: impl FnMut([f64; 4]) -> bool,
) -> [f64; 4] {
    let along =
        |s: f64| -> [f64; 4] { std::array::from_fn(|i| anchor[i] + s * (start[i] - anchor[i])) };
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..START_BISECTIONS {
        let mid = 0.5 * (lo + hi);
        if inside(along(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let half = along(0.5 * lo);
    if inside(half) { half } else { along(lo) }
}
struct Objective<'a> {
    y: &'a [f64],
    model: Model,
    initial: &'a State,
    scratch: State,
}
impl<'a> Objective<'a> {
    fn new(y: &'a [f64], model: Model, initial: &'a State) -> Result<Self, Error> {
        Ok(Self {
            y,
            model,
            initial,
            scratch: copy_state(initial)?,
        })
    }
    fn evaluate(&mut self, z: [f64; 4]) -> Option<f64> {
        // A point not proven inside the stability region has no finite cost.
        let p = decode(z, self.model);
        if !decays_at(p, self.model) {
            return None;
        }
        self.scratch.level = self.initial.level;
        self.scratch.trend = self.initial.trend;
        self.scratch.phase = self.initial.phase;
        self.scratch.seasons.copy_from_slice(&self.initial.seasons);
        let mut squares = Squares::default();
        for &y in self.y {
            let (_, e, _) = advance(y, p, &mut self.scratch, 0.).ok()?;
            squares.add(e).ok()?;
        }
        let (variance, _) = likelihood(squares.sum, self.y.len()).ok()?;
        if variance <= 0. {
            return None;
        }
        let mean = 0.5 * ((2. * std::f64::consts::PI).ln() + 1. + variance.ln());
        mean.is_finite().then_some(mean)
    }
    // The slopes of the cost at `z`.
    fn slopes(&self, z: [f64; 4]) -> Result<Slopes, Error> {
        let p = decode(z, self.model);
        let mut state = copy_state(self.initial)?;
        let errors = self.y.iter().map(|&y| Ok(advance(y, p, &mut state, 0.)?.1));
        Slopes::new(self.model, p, self.initial.trend, errors)
    }
}
#[derive(Clone, Copy)]
struct Point {
    z: [f64; 4],
    cost: f64,
}
struct Solution {
    point: Point,
    termination: Termination,
    evaluations: usize,
}
struct Budget<'a, 'b> {
    objective: &'a mut Objective<'b>,
    calls: usize,
    limit: usize,
}
impl Budget<'_, '_> {
    fn point(&mut self, mut z: [f64; 4], k: usize) -> Option<Point> {
        if self.calls >= self.limit {
            return None;
        }
        for x in &mut z[..k] {
            *x = x.clamp(0., 1.);
        }
        self.calls += 1;
        Some(Point {
            z,
            cost: self.objective.evaluate(z).unwrap_or(f64::INFINITY),
        })
    }
}
// Further reading, not consulted for this implementation: Nelder and Mead (1965), The Computer
// Journal 7(4), https://doi.org/10.1093/comjnl/7.4.308. The bounded solver and box projection are
// stated in full in `README.md` and below, and checked against `tests/fixtures/ets`.
// Model-local bounded Nelder-Mead in at most four coordinates. Arrays hold the
// simplex and each reflection/expansion; no allocations inside this solver.
fn search(objective: &mut Objective<'_>, starts: &[[f64; 4]], limit: usize) -> Solution {
    let k = objective.model.dimensions();
    let mut budget = Budget {
        objective,
        calls: 0,
        limit,
    };
    let empty = Point {
        z: [0.; 4],
        cost: f64::INFINITY,
    };
    let mut best = empty;
    let mut best_converged = false;
    let mut exhausted = false;
    'starts: for &start in starts {
        let Some(start) = inside_start(start, budget.objective.model) else {
            continue;
        };
        let Some(first) = budget.point(start, k) else {
            exhausted = true;
            break;
        };
        let mut simplex = [empty; 5];
        simplex[0] = first;
        if first.cost < best.cost {
            best = first;
            best_converged = false;
        }
        for axis in 0..k {
            let mut z = start;
            z[axis] += 0.08;
            let Some(p) = budget.point(z, k) else {
                exhausted = true;
                break 'starts;
            };
            simplex[axis + 1] = p;
            if p.cost < best.cost {
                best = p;
                best_converged = false;
            }
        }
        let mut converged = false;
        // The evaluation budget bounds every iteration, including invalid objectives.
        loop {
            simplex[..=k].sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
            let first = simplex[0];
            let spread = simplex[..=k]
                .iter()
                .flat_map(|p| (0..k).map(move |i| (p.z[i] - first.z[i]).abs()))
                .fold(0., f64::max);
            if first.cost.is_finite()
                && spread < 1e-9
                && (simplex[k].cost - first.cost).abs() < 1e-12
            {
                converged = true;
                break;
            }
            let centroid: [f64; 4] = std::array::from_fn(|i| {
                simplex[..k].iter().map(|p| p.z[i]).sum::<f64>() / k as f64
            });
            let Some(reflection) = budget.point(
                std::array::from_fn(|i| 2. * centroid[i] - simplex[k].z[i]),
                k,
            ) else {
                exhausted = true;
                break;
            };
            if reflection.cost < best.cost {
                best = reflection;
                best_converged = false;
            }
            if reflection.cost < first.cost {
                let Some(expansion) = budget.point(
                    std::array::from_fn(|i| centroid[i] + 2. * (reflection.z[i] - centroid[i])),
                    k,
                ) else {
                    exhausted = true;
                    break;
                };
                if expansion.cost < best.cost {
                    best = expansion;
                    best_converged = false;
                }
                simplex[k] = if expansion.cost < reflection.cost {
                    expansion
                } else {
                    reflection
                };
            } else if reflection.cost < simplex[k - 1].cost {
                simplex[k] = reflection;
            } else {
                let target = if reflection.cost < simplex[k].cost {
                    reflection
                } else {
                    simplex[k]
                };
                let Some(contraction) = budget.point(
                    std::array::from_fn(|i| centroid[i] + 0.5 * (target.z[i] - centroid[i])),
                    k,
                ) else {
                    exhausted = true;
                    break;
                };
                if contraction.cost < best.cost {
                    best = contraction;
                    best_converged = false;
                }
                if contraction.cost < target.cost {
                    simplex[k] = contraction;
                } else {
                    for p in simplex.iter_mut().take(k + 1).skip(1) {
                        let Some(shrunk) = budget.point(
                            std::array::from_fn(|i| first.z[i] + 0.5 * (p.z[i] - first.z[i])),
                            k,
                        ) else {
                            exhausted = true;
                            break 'starts;
                        };
                        if shrunk.cost < best.cost {
                            best = shrunk;
                            best_converged = false;
                        }
                        *p = shrunk;
                    }
                }
            }
        }
        simplex[..=k].sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
        // Retain convergence only for the selected point, never a worse start.
        if simplex[0].cost <= best.cost {
            best = simplex[0];
            best_converged = converged;
        }
        if exhausted {
            break;
        }
    }
    Solution {
        point: best,
        termination: if best_converged && !exhausted {
            Termination::Converged
        } else {
            Termination::WorkLimit
        },
        evaluations: budget.calls,
    }
}
// Whether `keep` holds at the points next to `z`: each of the first k
// coordinates moved by SCORE_STEP and by SCORE_STEP / 2, up and down.
fn all_score_points(z: [f64; 4], k: usize, mut keep: impl FnMut([f64; 4]) -> bool) -> bool {
    for i in 0..k {
        for h in [SCORE_STEP, SCORE_STEP / 2.] {
            let (mut plus, mut minus) = (z, z);
            plus[i] += h;
            minus[i] -= h;
            if !keep(plus) || !keep(minus) {
                return false;
            }
        }
    }
    true
}
// The search from STARTS, and then one from LIMIT_STARTS with twice the budget. The
// second end counts only when its cost is lower by more than the margin, so a fit
// that the first search answers keeps its bits.
fn solve(objective: &mut Objective<'_>, limit: usize) -> Solution {
    let first = search(objective, &STARTS, limit);
    let second = search(objective, &LIMIT_STARTS, limit.saturating_mul(2));
    if second.point.cost < first.point.cost - KEEP_MARGIN * (1. + first.point.cost.abs()) {
        second
    } else {
        first
    }
}
// Sums over the periods of the errors e and the rows of their derivatives J.
#[derive(Clone, Copy, Default)]
struct Slopes {
    n: f64,
    // e'e, J'e and J'J.
    squares: f64,
    errors: [f64; 4],
    products: [[f64; 4]; 4],
}
impl Slopes {
    fn new(
        m: Model,
        p: Parameters,
        trend: Option<f64>,
        errors: impl Iterator<Item = Result<f64, Error>>,
    ) -> Result<Self, Error> {
        let k = m.dimensions();
        let mut derivatives = Derivatives::new(m, p, trend.unwrap_or(0.))?;
        let mut sums = Slopes::default();
        for e in errors {
            let e = e?;
            let row = derivatives.next(e);
            sums.n += 1.;
            sums.squares += e * e;
            for i in 0..k {
                sums.errors[i] += row[i] * e;
                for j in 0..k {
                    sums.products[i][j] += row[i] * row[j];
                }
            }
        }
        Ok(sums)
    }
    // The derivative of the cost by coordinate `i`.
    fn slope(&self, i: usize) -> f64 {
        self.errors[i] / self.squares
    }
    fn length(&self, i: usize) -> f64 {
        self.products[i][i].sqrt()
    }
    // Whether the slope by coordinate `i` is more than rounding. The series is divided by its largest magnitude, so an
    // error is known to within EPSILON, however small it is itself.
    fn is_real(&self, i: usize) -> bool {
        let rounding = 8. * f64::EPSILON * self.n * self.length(i) * (self.squares.sqrt() + 1.);
        self.errors[i].abs() > rounding
    }
    // Whether coordinate `i` can move: it lies on no bound, or the cost falls from there into the allowed area.
    fn is_free(&self, z: [f64; 4], i: usize) -> bool {
        self.length(i) > 0.
            && (z[i] > 0. || self.errors[i] < 0. && self.is_real(i))
            && (z[i] < 1. || self.errors[i] > 0. && self.is_real(i))
    }
    // The largest slope of a coordinate that can move, relative to the length of its derivatives. Half its square is what
    // the best step along that coordinate takes off the cost.
    fn steepest(&self, z: [f64; 4], k: usize) -> f64 {
        (0..k)
            .filter(|&i| self.is_free(z, i))
            .map(|i| self.errors[i].abs() / (self.length(i) * self.squares.sqrt()))
            .fold(0., f64::max)
    }
    // Whether the cost falls from a bound, or from within BOUND_DISTANCE of it, into the allowed area.
    fn leaves_bound(&self, z: [f64; 4], k: usize) -> bool {
        (0..k).any(|i| {
            self.is_free(z, i)
                && (z[i] <= BOUND_DISTANCE && self.slope(i) < 0.
                    || z[i] >= 1. - BOUND_DISTANCE && self.slope(i) > 0.)
        })
    }
    // Whether no coordinate that can move has a slope above `limit`.
    fn is_level(&self, z: [f64; 4], k: usize, limit: f64) -> bool {
        (0..k).all(|i| !self.is_free(z, i) || self.slope(i).abs() <= limit)
    }
    // The damped Gauss-Newton step from `z`, as the point it leads to: the least |e + J d|^2 + damping |D d|^2 with D the
    // lengths of the columns of J. A coordinate that would leave its range stops at the bound, and the others are solved
    // again.
    fn step(&self, z: [f64; 4], k: usize, damping: f64) -> [f64; 4] {
        let mut next = z;
        let mut free: [bool; 4] = std::array::from_fn(|i| i < k && self.is_free(z, i));
        loop {
            // The columns have length 1 here.
            let mut a = [[0.; 5]; 4];
            for i in 0..4 {
                if !free[i] {
                    a[i][i] = 1.;
                    continue;
                }
                next[i] = z[i];
                a[i][4] = -self.errors[i] / self.length(i);
                for j in 0..k {
                    let product = self.products[i][j] / self.length(i);
                    if free[j] {
                        a[i][j] = product / self.length(j);
                    } else {
                        a[i][4] -= product * (next[j] - z[j]);
                    }
                }
                a[i][i] += damping;
            }
            let d = solve_positive(a);
            let mut stopped = false;
            for i in 0..k {
                if !free[i] {
                    continue;
                }
                let x = z[i] + d[i] / self.length(i);
                next[i] = x.clamp(0., 1.);
                if next[i] != x {
                    free[i] = false;
                    stopped = true;
                }
            }
            if !stopped {
                return next;
            }
        }
    }
}
// Solves four equations with a symmetric positive definite matrix; the last column is the right-hand side.
fn solve_positive(mut a: [[f64; 5]; 4]) -> [f64; 4] {
    for i in 0..4 {
        for j in i + 1..4 {
            let share = a[j][i] / a[i][i];
            for c in i..5 {
                a[j][c] -= share * a[i][c];
            }
        }
    }
    let mut x = [0.; 4];
    for i in (0..4).rev() {
        x[i] = (a[i][4] - (i + 1..4).map(|j| a[i][j] * x[j]).sum::<f64>()) / a[i][i];
    }
    x
}
// The damping of the first step, and the largest one: such a step is too short to change the cost.
const DAMPING: f64 = 1e-4;
const MAX_DAMPING: f64 = 1e16;
// Where a bound alone refuses a fit, the exact slope by which the cost falls inwards there must be at most SCORE_LIMIT.
// Where it is larger, or where a coordinate inside its range is not level, damped Gauss-Newton steps go on (Levenberg
// 1944, Marquardt 1963). A step counts when it lowers the cost, or when the cost stays the same up to rounding and the
// slopes get smaller; otherwise it is shortened. The search has finished when no coordinate that can move has a slope above
// SCORE_LIMIT. When it runs out of evaluations, or no step is left that uses such a slope, it has not finished, but for the
// edge of the stability region, which no step may cross. The first end stays when no bound was left and the steps gained no
// more than the margin of `solve`: a coordinate inside its range can have a slope above SCORE_LIMIT there.
fn leave_limit(
    objective: &mut Objective<'_>,
    end: &Diagnostics,
    limit: usize,
) -> Result<Solution, Error> {
    let m = objective.model;
    let k = m.dimensions();
    let mut z = [0.; 4];
    z[..k].copy_from_slice(&end.coordinates);
    let mut cost = objective.evaluate(z).unwrap_or(f64::INFINITY);
    let mut slopes = objective.slopes(z)?;
    let at_bound = z[..k]
        .iter()
        .any(|v| *v <= BOUND_DISTANCE || *v >= 1. - BOUND_DISTANCE);
    let first = (z, cost, slopes.leaves_bound(z, k) || !at_bound);
    let (mut damping, mut calls) = (DAMPING, 0);
    let mut finished = slopes.is_level(z, k, SCORE_LIMIT);
    while !finished && damping <= MAX_DAMPING && calls + 2 <= limit {
        let next = slopes.step(z, k, damping);
        damping *= 10.;
        calls += 1;
        let Some(lower) = objective.evaluate(next) else {
            continue;
        };
        let error = (slopes.squares / slopes.n).sqrt();
        let same = 4. * f64::EPSILON * (1. + cost.abs() + 1. / error);
        if lower > cost + same {
            continue;
        }
        calls += 1;
        let there = objective.slopes(next)?;
        if lower < cost - same || there.steepest(next, k) < 0.9 * slopes.steepest(z, k) {
            (z, cost, slopes) = (next, lower, there);
            damping = (damping / 100.).max(f64::EPSILON);
            finished = slopes.is_level(z, k, 0.1 * SCORE_LIMIT);
        }
    }
    let inside = |z: [f64; 4]| decays_at(decode(z, m), m);
    let at_edge = stability_tested(m) && !all_score_points(z, k, inside);
    let converged = finished || at_edge && calls + 2 <= limit || slopes.is_level(z, k, SCORE_LIMIT);
    // The steps only moved along the limit, and by no more than the margin of `solve`: the first end stays.
    if converged && !first.2 && cost >= first.1 - KEEP_MARGIN * (1. + first.1.abs()) {
        (z, cost, calls) = (first.0, first.1, 0);
    }
    Ok(Solution {
        point: Point { z, cost },
        termination: if converged {
            Termination::Converged
        } else {
            Termination::WorkLimit
        },
        evaluations: end.evaluations + calls,
    })
}
// The flat-history tolerance, FLAT_FACTOR * n * EPSILON * scale. FLAT_FACTOR *
// EPSILON is a power of two and n is below 2^53, so the only rounding is the
// final product with the scale. The factor is an observation with margin, not
// a proven bound; see FitReason::Unidentified.
const FLAT_FACTOR: f64 = 8.;
fn flat_tolerance(n: usize, scale: f64) -> f64 {
    FLAT_FACTOR * f64::EPSILON * n as f64 * scale
}
// The derivatives of the errors and states by the normalized coordinates z. They follow from the recursion by the chain
// rule, one period after the other.
struct Derivatives {
    k: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    phi: f64,
    // gains[j]: alpha, beta, gamma and phi by coordinate j, as `decode` forms them.
    gains: [[f64; 4]; 4],
    trend: f64,
    d_level: [f64; 4],
    d_trend: [f64; 4],
    d_seasons: Vec<[f64; 4]>,
    phase: usize,
}
impl Derivatives {
    fn new(m: Model, p: Parameters, trend: f64) -> Result<Self, Error> {
        let (beta, gamma) = (p.beta.unwrap_or(0.), p.gamma.unwrap_or(0.));
        let mut gains = [[0.; 4]; 4];
        gains[0][0] = RANGE;
        let mut j = 1;
        if m.has_trend() {
            gains[0][1] = RANGE * beta / p.alpha;
            gains[j][1] = RANGE * p.alpha;
            j += 1;
        }
        if m.seasonal_period.is_some() {
            gains[0][2] = -RANGE * gamma / (1. - p.alpha);
            gains[j][2] = RANGE * (1. - p.alpha);
            j += 1;
        }
        if m.trend == Trend::DampedAdditive {
            gains[j][3] = 0.18;
        }
        let period = m.seasonal_period.unwrap_or(1);
        let mut d_seasons = buffer(period)?;
        d_seasons.resize(period, [0.; 4]);
        Ok(Self {
            k: m.dimensions(),
            alpha: p.alpha,
            beta,
            gamma,
            phi: p.damping(),
            gains,
            trend,
            d_level: [0.; 4],
            d_trend: [0.; 4],
            d_seasons,
            phase: 0,
        })
    }
    // The derivatives of the next error, which is `error`. The states move on.
    fn next(&mut self, error: f64) -> [f64; 4] {
        let mut row = [0.; 4];
        let season = &mut self.d_seasons[self.phase];
        for j in 0..self.k {
            let gains = &self.gains[j];
            let slope = self.phi * self.d_trend[j] + gains[3] * self.trend;
            let base = self.d_level[j] + slope;
            row[j] = -(base + season[j]);
            self.d_level[j] = base + gains[0] * error + self.alpha * row[j];
            self.d_trend[j] = slope + gains[1] * error + self.beta * row[j];
            season[j] += gains[2] * error + self.gamma * row[j];
        }
        self.trend = self.phi * self.trend + self.beta * error;
        self.phase = (self.phase + 1) % self.d_seasons.len();
        row
    }
}
// Whether the data leave a direction of the coefficients open that moves the
// forecast; see FitReason::Unidentified.
//
// See `Derivatives` for the derivatives. An error within the flat-history tolerance counts as zero, so
// rounding in the data opens and closes no direction. All numbers are divided
// by the scale. The errors' derivatives are one row for each period. Givens
// rotations keep only their triangular factor R, which has the same null space;
// a sum of squares would lose errors below 1e-8 of the scale.
//
// A direction v of length 1 is open when |R v| is rounding, at most OPEN_ROUNDING
// times the longest column of R, and v or -v leaves no bound. An open direction
// rests on few errors (no more than there are coefficients, or on none), so this
// rounding is that of a few operations and does not grow with the series. Every allowed direction is a sum of allowed directions of
// smallest support with the same signs, so it is enough to look at the smallest
// singular vector of each subset of the coordinates.
fn leaves_forecast_open(
    r: &Filter,
    initial_trend: Option<f64>,
    z: &[f64],
    bound: &[bool],
    scale: f64,
) -> Result<bool, Error> {
    let k = z.len();
    let period = r.model.seasonal_period.unwrap_or(1);
    let zero = flat_tolerance(r.residuals.len(), scale);
    let mut d = Derivatives::new(r.model, r.parameters, initial_trend.unwrap_or(0.) / scale)?;
    let mut factor = [[0.; 4]; 4];
    for &error in &r.residuals {
        let error = if error.abs() <= zero {
            0.
        } else {
            error / scale
        };
        let row = d.next(error);
        add_row(&mut factor, row, k);
    }
    let rounding = OPEN_ROUNDING
        * (0..k)
            .map(|j| factor.iter().fold(0., |size: f64, row| size.hypot(row[j])))
            .fold(0., f64::max);
    let mut open = [[0.; 4]; 15];
    let mut count = 0;
    for subset in 1..1_usize << k {
        let (size, v) = smallest_singular(&factor, subset);
        let inside = |sign: f64| {
            (0..k).all(|i| {
                let step = if z[i] < 0.5 {
                    sign * v[i]
                } else {
                    -sign * v[i]
                };
                !bound[i] || step >= -f64::EPSILON
            })
        };
        if size <= rounding && (inside(1.) || inside(-1.)) {
            open[count] = v;
            count += 1;
        }
    }
    // Two horizons beyond one season show every change: after a full season a
    // forecast's derivative moves only by the trend's and phi's part.
    let (mut climb, mut power) = ([0.; 4], 1.);
    for h in 1..=period + 2 {
        let forecast: [f64; 4] = std::array::from_fn(|j| {
            climb[j] += d.phi * power * d.d_trend[j] + h as f64 * power * d.gains[j][3] * d.trend;
            d.d_level[j] + climb[j] + d.d_seasons[(d.phase + h - 1) % period][j]
        });
        power *= d.phi;
        let moves = |v: &[f64; 4]| (0..k).map(|j| forecast[j] * v[j]).sum::<f64>();
        let rounding = OPEN_ROUNDING * forecast.iter().fold(0., |size: f64, d| size.max(d.abs()));
        if open[..count].iter().any(|v| moves(v).abs() > rounding) {
            return Ok(true);
        }
    }
    Ok(false)
}
// The rounding of the derivatives, relative to their size.
const OPEN_ROUNDING: f64 = 16. * f64::EPSILON;
// Rotates one row into the triangular factor of the rows before it.
fn add_row(factor: &mut [[f64; 4]; 4], mut row: [f64; 4], k: usize) {
    for i in 0..k {
        if row[i] == 0. {
            continue;
        }
        let length = factor[i][i].hypot(row[i]);
        let (c, s) = (factor[i][i] / length, row[i] / length);
        for (x, y) in factor[i][i..k].iter_mut().zip(&mut row[i..k]) {
            let (a, b) = (*x, *y);
            *x = c * a + s * b;
            *y = c * b - s * a;
        }
    }
}
// The smallest singular value of the columns in `subset`, a set of bits, and its
// right singular vector. One-sided Jacobi rotations turn the columns until they
// are orthogonal; the same rotations of the unit matrix give the vectors.
fn smallest_singular(factor: &[[f64; 4]; 4], subset: usize) -> (f64, [f64; 4]) {
    let dot = |a: &[f64; 4], b: &[f64; 4]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut columns = [([0.; 4], [0.; 4]); 4];
    let mut size = 0;
    for j in (0..4).filter(|j| subset >> j & 1 == 1) {
        columns[size].0 = std::array::from_fn(|i| factor[i][j]);
        columns[size].1[j] = 1.;
        size += 1;
    }
    for _ in 0..30 {
        let mut turned = false;
        for a in 0..size {
            for b in a + 1..size {
                let (x, y) = (columns[a], columns[b]);
                let (xx, yy, xy) = (dot(&x.0, &x.0), dot(&y.0, &y.0), dot(&x.0, &y.0));
                if xy.abs() <= f64::EPSILON * (xx * yy).sqrt() {
                    continue;
                }
                turned = true;
                let half = (yy - xx) / (2. * xy);
                let tan = half.signum() / (half.abs() + half.hypot(1.));
                let c = 1. / tan.hypot(1.);
                let s = c * tan;
                let turn = |x: [f64; 4], y: [f64; 4], c: f64, s: f64| -> [f64; 4] {
                    std::array::from_fn(|i| c * x[i] + s * y[i])
                };
                columns[a] = (turn(x.0, y.0, c, -s), turn(x.1, y.1, c, -s));
                columns[b] = (turn(x.0, y.0, s, c), turn(x.1, y.1, s, c));
            }
        }
        if !turned {
            break;
        }
    }
    let mut best = (f64::INFINITY, [0.; 4]);
    for (column, vector) in &columns[..size] {
        let length = dot(column, column).sqrt();
        if length < best.0 {
            best = (length, *vector);
        }
    }
    best
}
fn finish(
    y: &[f64],
    m: Model,
    initial: &State,
    solution: Solution,
    scale: f64,
) -> Result<Fit, Error> {
    let z = solution.point.z;
    let k = m.dimensions();
    if !solution.point.cost.is_finite() {
        return Err(crate::Error::likelihood(
            "ets: no finite positive-variance likelihood candidate",
        ));
    }
    // Full independent original-unit filter supplies SSE, likelihood and forecasts.
    let result = filter_within(y, m, decode(z, m), initial, 0.)?;
    let Some(ll) = result.log_likelihood else {
        return Err(crate::Error::not_identified(
            "ets: zero SSE has no finite positive-variance Gaussian ML",
        ));
    };
    let mean = -ll / y.len() as f64;
    let finite = mean.is_finite()
        && (mean - (solution.point.cost + scale.ln())).abs() <= 1e-9 * (1. + mean.abs());
    let bound: Vec<_> = z[..k]
        .iter()
        .map(|v| *v <= BOUND_DISTANCE || *v >= 1. - BOUND_DISTANCE)
        .collect();
    let mut reasons = Vec::new();
    if solution.termination != Termination::Converged {
        reasons.push(FitReason::WorkLimit);
    }
    if !finite {
        reasons.push(FitReason::InvalidObjective);
    }
    // AAA and AAdA: the fitted point and the points next to it must be proven
    // inside the stability region.
    let inside = |x: [f64; 4]| decays_at(decode(x, m), m);
    let stability_limited = stability_tested(m) && !(inside(z) && all_score_points(z, k, inside));
    let mut score = None;
    if bound.iter().any(|b| *b) {
        reasons.push(FitReason::BoundLimited);
    }
    if stability_limited {
        reasons.push(FitReason::StabilityLimited);
    }
    if !bound.iter().any(|b| *b) && !stability_limited && finite {
        // The errors of the final filter, independently of the solver.
        let errors = result.residuals.iter().map(|e| Ok(e / scale));
        let trend = initial.trend.map(|b| b / scale);
        let slopes = Slopes::new(m, result.parameters, trend, errors)?;
        score = Some((0..k).map(|i| slopes.slope(i)).collect::<Vec<_>>());
        if score
            .as_ref()
            .is_none_or(|s| s.iter().any(|g| !g.is_finite() || g.abs() > SCORE_LIMIT))
        {
            reasons.push(FitReason::Nonstationary);
        }
    }
    if leaves_forecast_open(&result, initial.trend, &z[..k], &bound, scale)? {
        reasons.push(FitReason::Unidentified);
    }
    Ok(Fit {
        result,
        diagnostics: Diagnostics {
            termination: solution.termination,
            evaluations: solution.evaluations,
            coordinates: z[..k].to_vec(),
            mean_negative_log_likelihood: mean,
            finite_objective: finite,
            bound_limited: bound,
            score,
            reasons,
        },
    })
}
/// Unpenalized bounded ML of smoothing parameters only for the six additive-error forms
/// (`ANN` no trend/no season, `AAN` additive trend/no season, `AAdN` damped additive trend/no
/// season, `ANA` no trend/additive season, `AAA` additive trend/additive season, and `AAdA`
/// damped additive trend/additive season). All initial states and seasonal phase stay fixed.
/// Requires `n > free smoothing parameters` and at least two cycles for seasonal models.
/// Computational bounds are narrower than fixed filtering domains. A bound-limited, exhausted,
/// or nonstationary finite candidate remains inspectable but cannot provide a checked fitted
/// forecast. At a point inside, an answer means that the slope of the mean log likelihood by
/// every coefficient, each on a scale from 0 to 1, is at most 1e-6. The slopes come from the
/// derivatives of the recursion. A search that ends inside within its budget, but with a larger
/// slope, goes on as it does at a limit, see below.
///
/// A candidate is refused the same way with [`FitReason::Unidentified`] when other
/// coefficients fit equally well and forecast something else. This happens when the
/// series follows its initial states until close to its end, for example a product
/// with zeros and then one or two sales. The reason's page states the rule and its
/// tolerance, `8 * n * f64::EPSILON * scale`, where `scale` is the largest magnitude
/// among the caller's observations and initial states. The errors are the returned
/// fit's, in the caller's units. The rule can miss a history whose values are
/// binary64 sums of very many amounts. [`Fit::forecast`] then refuses at every
/// horizon, including 0, with the message "ets: the data cannot determine the
/// smoothing coefficients; other coefficients fit equally well, up to rounding, and
/// give a different forecast". [`Fit::filter`] still forecasts at the fitted
/// coefficients for a caller who chooses them.
///
/// Each fit searches from four fixed starts and then from eight more near the limits of the
/// coefficients, and keeps the best end. When the fit that would be returned ends at a limit
/// (the bound of a coefficient or, for `AAA` and `AAdA`, the edge of the stability region
/// below), the slopes of the likelihood are worked out there from the derivatives of the
/// recursion, not from differences. Where a slope points into the allowed area, the search
/// goes on with damped Gauss-Newton steps and at most `max_evaluations` further evaluations.
///
/// So [`FitReason::BoundLimited`] with neither [`FitReason::StabilityLimited`] nor
/// [`FitReason::WorkLimit`] among the reasons means that the search ended at a bound where the
/// likelihood is level or falls when a coefficient at a bound moves inwards. In numbers, for the
/// slopes of the mean log likelihood with every coefficient on a scale from 0 to 1:
///
/// - At a bound the slope points out, or it points inwards and is at most 1e-6, which counts as
///   level. The likelihood can still be a little higher close by. A slope no larger than the
///   rounding of its own sum counts as zero (the module documentation gives the size).
/// - Along a coefficient inside its range the slope is at most 1e-6, or the further steps gained
///   no more than `1e-10 * (1 + |cost|)` in the mean log likelihood, with `cost` the mean
///   negative log likelihood that the search lowers. The fit then keeps the point where the
///   search first ended.
///
/// When a larger slope is left and the evaluations run out or no further step counts, the reason
/// is [`FitReason::WorkLimit`]: the search did not finish. That can happen at a point that is
/// almost level. Inside the limits, a slope above 1e-6 also gives [`FitReason::Nonstationary`]. A
/// larger [`FitOptions::max_evaluations`] can finish the search.
///
/// At the edge of the stability region less is known. The search has stopped there because no
/// step it tried stays inside and fits better. It does not search along the edge, and a better
/// point can lie close by. A coefficient can lie on a bound there too. Then
/// [`FitReason::BoundLimited`] is among the reasons as well and says nothing about the slope.
///
/// This test is local, and so is the answer. The likelihood can have separate peaks: with a
/// trend often one where the trend hardly changes and one with the largest trend share. The
/// fit reports the peak that its search reaches. On simulated histories fewer than 1 of 200 answers
/// had a point elsewhere that is higher by more than 0.01 in log likelihood. The table in
/// [How the fits end](crate::ets#how-the-fits-end) has the counts, also for the refusals.
///
/// Two fits are made. The fit as given works on the caller's series. The centred
/// fit works on the series with the initial level subtracted from every
/// observation and from the level, divided by the largest power of two `s` at or
/// below the largest remaining magnitude (floored at the smallest normal value,
/// considering observations, trend and seasonal
/// states); in exact arithmetic the two have the same best coefficients. The
/// centred fit then returns to the caller's units. It forms fitted values
/// and levels as `level + s * x`, multiplies prediction errors, trends and seasonal
/// states by `s`, and recomputes the sum of squares from the converted errors.
/// The variance, the log likelihood and the mean negative log likelihood
/// use this sum. Coordinates, coefficients, bound flags,
/// score, termination, evaluations and the objective check are those of the
/// centred fit: its solver divides the centred series by that series' largest
/// magnitude, and its score and objective check are made in the centred units.
/// Its test for open coefficients is made in the caller's units, with the caller's
/// `scale`.
///
/// If only one fit succeeds, it is returned. With both likelihoods present, the centred
/// fit wins if `l_C - l_A > 4 * n * f64::EPSILON * max(|l_A|, n)`. It also wins when
/// the original objective check fails, the centred fit qualifies and the reverse test
/// (using `l_C` for the scale) does not give the original a win. With a missing
/// likelihood the centred fit wins only if it alone has a likelihood. The
/// margin reduces sensitivity to small differences. Its factor 4 is empirical. The module
/// documentation gives the sample. Far from zero relative to its spread, a
/// series fitted as given rounds at the size of the offset and can be refused
/// for rounding alone. The rule compares reported values, and rounding can raise
/// the reported log likelihood of the fit as given. That fit is kept if its
/// advantage exceeds the margin, even when refused. The module documentation counts how often
/// that happened on series moved far from zero.
///
/// For `AAA` and `AAdA` the search of both fits stops only at coefficients where
/// the effect of a past observation on every forecast is proven to decay: every
/// root of the polynomial given in the module documentation lies strictly
/// inside the unit circle, shown by a Schur-Cohn reduction in outward-rounded
/// binary64 interval arithmetic. The coefficients have no units, so the test is
/// the same for the fit as given and the centred fit. A point that is not
/// proven inside has no finite cost. A start that is not proven inside moves
/// toward smaller gains, mainly a smaller beta, as the module documentation
/// describes, so the search can end at another point than it would without the
/// test, with a lower or a higher likelihood, and a fit that qualified at a
/// point inside the region can become refused. A candidate whose coefficients,
/// or any point within the score step of 1e-5 of a coordinate, are not proven inside has
/// stopped against the boundary of that region. When no step from there stays inside
/// and fits better, it is refused with
/// [`FitReason::StabilityLimited`] and no score, and
/// [`Fit::forecast`] refuses at every horizon with the message "ets: the fitted
/// AAA or AAdA coefficients are within the score step of the boundary of the
/// region where the effect of a past observation on every forecast decays, so
/// the fit is not an interior stationary point". `ANN`, `AAN`, `AAdN` and `ANA` never
/// run the test: their fitted coefficients always let that effect decay.
///
/// Observations that differ from `initial.level` and from each other only by
/// [rounding](crate::panel#predictor-precision) are read as equal to it when the initial trend and
/// seasons are zero, so such a flat history is refused.
///
/// # Errors
///
/// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `y`, `m`, or
/// `initial` fails validation, `y.len() <= m.dimensions()`, `y.len() < 2 * period`, or
/// `!(4..=20_000).contains(&options.max_evaluations)`;
/// [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) if `y.len() > MAX_OBSERVATIONS`,
/// `2 * y.len() * (options.max_evaluations + 1 + 4 * m.dimensions()) > 400_000_000`, or
/// buffer allocation fails; [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if
/// `scale == 0` or the selected fit has zero SSE;
/// [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) on normalization, unit-conversion,
/// residual-square, or variance underflow; [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange)
/// on nonfinite shifted/rescaled residuals or filter arithmetic; and
/// [`ErrorKind::LikelihoodNotComputable`](crate::ErrorKind::LikelihoodNotComputable) when the
/// solver finds no finite positive-variance candidate.
pub fn fit_smoothing(
    y: &[f64],
    m: Model,
    initial: &State,
    options: FitOptions,
) -> Result<Fit, Error> {
    validate_data(y)?;
    m.validate()?;
    initial.validate(m)?;
    if y.len() <= m.dimensions() || m.seasonal_period.is_some_and(|p| y.len() < 2 * p) {
        return Err(input(
            "ets: known-state fitting requires n > smoothing dimensions and two seasonal cycles",
        ));
    }
    if !(4..=MAX_EVALUATIONS).contains(&options.max_evaluations) {
        return Err(input(
            "ets: invalid evaluation budget or observation-work ceiling exceeded",
        ));
    }
    if !admitted(y.len(), m.dimensions(), options.max_evaluations) {
        return Err(crate::Error::work_limit(
            "ets: invalid evaluation budget or observation-work ceiling exceeded",
        ));
    }
    // Rounding alone is no prediction error: such a flat history is refused like one of equal values.
    let no_change =
        initial.trend.is_none_or(|b| b == 0.) && initial.seasons.iter().all(|&s| s == 0.);
    let flat = no_change
        && crate::close_fit::constant(y.iter().copied().chain(std::iter::once(initial.level)));
    let equal;
    let y = if flat {
        equal = vec![initial.level; y.len()];
        equal.as_slice()
    } else {
        y
    };
    let mut as_given = fit_as_given(y, m, initial, options);
    let mut centred = fit_centred(y, m, initial, options);
    let chosen = if keeps_centred(&as_given, &centred, y.len()) {
        &centred
    } else {
        &as_given
    };
    // Only a fit that a limit or a slope would refuse is looked at again.
    if chosen.as_ref().is_ok_and(Fit::can_go_on) {
        as_given = beyond_limit(as_given, |end| {
            as_given_from(y, m, initial, options, Some(end))
        });
        centred = beyond_limit(centred, |end| {
            centred_from(y, m, initial, options, Some(end))
        });
    }
    choose(as_given, centred, y.len())
}
// A fit that a limit or a slope would refuse after the steps of `leave_limit`, or the fit itself.
fn beyond_limit(
    fit: Result<Fit, Error>,
    go_on: impl FnOnce(&Diagnostics) -> Result<Fit, Error>,
) -> Result<Fit, Error> {
    let fit = fit?;
    if fit.can_go_on() {
        go_on(&fit.diagnostics)
    } else {
        Ok(fit)
    }
}
// Both fits run, each with the caller's budget and its own qualification, so the
// observation visits of two full budgets are counted, at most MAX_WORK.
fn admitted(n: usize, dimensions: usize, max_evaluations: usize) -> bool {
    (4..=MAX_EVALUATIONS).contains(&max_evaluations)
        && n.checked_mul(max_evaluations + 1 + 4 * dimensions)
            .and_then(|w| w.checked_mul(2))
            .is_some_and(|w| w <= MAX_WORK)
}
// Whether the log likelihood of the centred fit is larger than that of the fit as
// given by more than 4 * n * EPSILON * max(|as_given|, n), computed in binary64
// as written. `choose` says which fit a tie keeps.
fn centred_wins(as_given: f64, centred: f64, n: usize) -> bool {
    let n = n as f64;
    centred - as_given > CENTRED_MARGIN * n * f64::EPSILON * as_given.abs().max(n)
}
const CENTRED_MARGIN: f64 = 4.;
fn choose(
    as_given: Result<Fit, Error>,
    centred: Result<Fit, Error>,
    n: usize,
) -> Result<Fit, Error> {
    if keeps_centred(&as_given, &centred, n) {
        centred
    } else {
        as_given
    }
}
fn keeps_centred(as_given: &Result<Fit, Error>, centred: &Result<Fit, Error>, n: usize) -> bool {
    match (as_given, centred) {
        (Ok(a), Ok(c)) => match (a.result.log_likelihood, c.result.log_likelihood) {
            (Some(la), Some(lc)) => {
                // An invalid raw objective has not reproduced the solver's own
                // likelihood. At a numerical tie prefer an independently qualified
                // centred fit. Never displace a meaningfully higher likelihood here.
                centred_wins(la, lc, n)
                    || (!a.diagnostics.finite_objective
                        && c.diagnostics.successful()
                        && !centred_wins(lc, la, n))
            }
            (None, Some(_)) => true,
            _ => false,
        },
        (Err(_), Ok(_)) => true,
        (_, Err(_)) => false,
    }
}
// The largest magnitude among the observations and the initial states.
fn magnitude(y: &[f64], initial: &State) -> f64 {
    y.iter()
        .chain(std::iter::once(&initial.level))
        .chain(initial.trend.iter())
        .chain(&initial.seasons)
        .map(|v| v.abs())
        .fold(0., f64::max)
}
// The fit of the series in the caller's units. The solver sees the data divided
// by their largest magnitude; qualification works in the caller's units.
fn fit_as_given(y: &[f64], m: Model, initial: &State, options: FitOptions) -> Result<Fit, Error> {
    as_given_from(y, m, initial, options, None)
}
// The same, or from the end of an earlier fit that can go on when there is one.
fn as_given_from(
    y: &[f64],
    m: Model,
    initial: &State,
    options: FitOptions,
    end: Option<&Diagnostics>,
) -> Result<Fit, Error> {
    let scale = magnitude(y, initial);
    if scale == 0. {
        return Err(crate::Error::not_identified(
            "ets: zero SSE has no finite positive-variance Gaussian ML",
        ));
    }
    let normalize = |v: f64| -> Result<f64, Error> {
        let q = v / scale;
        if v != 0. && q == 0. {
            Err(crate::Error::below_normal_unvalued(
                "ets: normalization underflow",
            ))
        } else {
            Ok(q)
        }
    };
    let mut values = buffer(y.len())?;
    for &v in y {
        values.push(normalize(v)?);
    }
    let mut state = copy_state(initial)?;
    state.level = normalize(state.level)?;
    state.trend = state.trend.map(normalize).transpose()?;
    for v in &mut state.seasons {
        *v = normalize(*v)?;
    }
    let mut objective = Objective::new(&values, m, &state)?;
    let solution = match end {
        None => solve(&mut objective, options.max_evaluations),
        Some(end) => leave_limit(&mut objective, end, options.max_evaluations)?,
    };
    finish(y, m, initial, solution, scale)
}
// The largest power of two at or below a positive radius, or the smallest normal
// number for a radius below it. Dividing by it changes only the exponent of a normal
// number.
fn power_of_two_scale(radius: f64) -> f64 {
    f64::from_bits(radius.max(f64::MIN_POSITIVE).to_bits() & 0x7ff0_0000_0000_0000)
}
fn exact_scale(before: f64, after: f64) -> Result<f64, Error> {
    if before != 0. && after == 0. {
        Err(crate::Error::below_normal_unvalued(
            "ets: unit conversion underflow",
        ))
    } else {
        finite(after)
    }
}
// The fit of the centred series: the initial level is subtracted from every
// observation and from the level, and everything is divided by a power of two s.
// The trend and seasonal states are differences and are only divided by s. The
// fit as given (with its own solver normalisation and its qualification in the
// centred units) runs on that series, and every field is brought back to the
// caller's units.
fn fit_centred(y: &[f64], m: Model, initial: &State, options: FitOptions) -> Result<Fit, Error> {
    centred_from(y, m, initial, options, None)
}
fn centred_from(
    y: &[f64],
    m: Model,
    initial: &State,
    options: FitOptions,
    end: Option<&Diagnostics>,
) -> Result<Fit, Error> {
    let centre = initial.level;
    let mut values = buffer(y.len())?;
    for &v in y {
        values.push(finite(v - centre)?);
    }
    let radius = values
        .iter()
        .chain(initial.trend.iter())
        .chain(&initial.seasons)
        .map(|v| v.abs())
        .fold(0., f64::max);
    if radius == 0. {
        return Err(crate::Error::not_identified(
            "ets: zero SSE has no finite positive-variance Gaussian ML",
        ));
    }
    let s = power_of_two_scale(radius);
    let shrink = |v: f64| exact_scale(v, v / s);
    for v in &mut values {
        *v = shrink(*v)?;
    }
    let mut state = copy_state(initial)?;
    state.level = 0.;
    state.trend = state.trend.map(shrink).transpose()?;
    for v in &mut state.seasons {
        *v = shrink(*v)?;
    }
    let fit = as_given_from(&values, m, &state, options, end)?;
    to_caller_units(fit, initial, s, magnitude(y, initial))
}
// Locations (fitted values and levels) regain the centre; differences (residuals,
// trends and seasons) are multiplied by s, exactly unless the product is
// subnormal. The sum of squares, variance and likelihood are recomputed from the
// converted residuals with the checks of `filter`. Coordinates, bounds, score,
// termination and evaluations are dimensionless and stay as they are; the
// objective check and the score were made in the centred units. The test for open
// coefficients is made again on the converted residuals with the caller's scale.
fn to_caller_units(mut fit: Fit, initial: &State, s: f64, scale: f64) -> Result<Fit, Error> {
    let centre = initial.level;
    let location = |v: f64| finite(centre + s * v);
    let difference = |v: f64| exact_scale(v, v * s);
    let r = &mut fit.result;
    for v in &mut r.fitted {
        *v = location(*v)?;
    }
    for u in &mut r.updates {
        u.level = location(u.level)?;
        u.trend = u.trend.map(difference).transpose()?;
        u.season = u.season.map(difference).transpose()?;
    }
    r.final_state.level = location(r.final_state.level)?;
    r.final_state.trend = r.final_state.trend.map(difference).transpose()?;
    for v in &mut r.final_state.seasons {
        *v = difference(*v)?;
    }
    let mut squares = Squares::default();
    for e in &mut r.residuals {
        *e = difference(*e)?;
        squares.add(*e)?;
    }
    r.sse = squares.sum;
    let (variance, log_likelihood) = likelihood(r.sse, r.residuals.len())?;
    let Some(ll) = log_likelihood else {
        return Err(crate::Error::not_identified(
            "ets: zero SSE has no finite positive-variance Gaussian ML",
        ));
    };
    r.variance = variance;
    r.log_likelihood = log_likelihood;
    let d = &mut fit.diagnostics;
    d.mean_negative_log_likelihood = -ll / r.residuals.len() as f64;
    d.reasons
        .retain(|reason| *reason != FitReason::Unidentified);
    if leaves_forecast_open(r, initial.trend, &d.coordinates, &d.bound_limited, scale)? {
        d.reasons.push(FitReason::Unidentified);
    }
    Ok(fit)
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/ets_stability_exact.rs"]
mod stability_exact;
#[cfg(all(test, repository_tests))]
include!("../../tests/support/ets_checks.rs");
