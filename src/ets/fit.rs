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

/// Total solver budget across four deterministic starts. Qualification adds at
/// most 1+4*k independent evaluations. [`fit_smoothing`] makes two fits, each
/// with this budget, and work admission counts the evaluations of both.
/// For AAA and AAdA, every evaluation, every start and the qualification of
/// both fits also run the stability test of [`fit_smoothing`], whose work grows
/// with the seasonal period; admission does not count it.
#[derive(Debug, Clone, Copy)]
/// Evaluation budget for smoothing-only fitting with known initial states.
#[non_exhaustive]
pub struct FitOptions {
    /// Maximum solver evaluations across all four deterministic starts.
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
    /// The solver exhausted its evaluation budget.
    WorkLimit,
    /// At least one normalized coordinate is within the declared bound distance.
    BoundLimited,
    /// The mean likelihood objective has a score above the stationarity limit.
    Nonstationary,
    /// The independently recomputed objective is nonfinite or inconsistent.
    InvalidObjective,
    /// Central-difference scores do not agree at the two step sizes.
    UnstableScore,
    /// The data cannot determine the level smoothing coefficient: at the fitted
    /// point every prediction error before the last is at most the tolerance
    /// `8 * n * f64::EPSILON * scale`, and the last error is larger. `n` is the
    /// number of observations and `scale` the largest magnitude among the
    /// caller's observations and initial states. The errors are those of the
    /// returned fit in the caller's units, for either of the two fits that
    /// `fit_smoothing` makes. Derived here from the recursion: when every earlier
    /// error is zero, every update before the last period adds zero, so those
    /// errors and states are the same for every level, trend and seasonal
    /// coefficient at the fitted damping. Every such coefficient then fits equally
    /// well, while the last level is the previous level plus alpha times the last
    /// error, so the forecast moves with alpha. The tolerance treats earlier errors
    /// at the rounding level of decimal data and binary64 initial states as zero.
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
    /// AAA and AAdA only. The fitted coefficients, or a point of the
    /// central-difference score around them (each normalized coordinate moved
    /// by 1e-5 and by 5e-6 either way), are not proven to lie where the effect
    /// of a past observation on every forecast decays. The search never stops
    /// outside that region, so such a fit has stopped against its boundary and
    /// is not an interior stationary point. The score is not computed then.
    StabilityLimited,
}
#[derive(Debug, Clone)]
/// Solver and independent qualification evidence for the returned candidate.
#[non_exhaustive]
pub struct Diagnostics {
    /// Solver stopping status.
    pub termination: Termination,
    /// Number of solver objective evaluations consumed by the returned fit (the
    /// fit as given or the centred fit, see [`fit_smoothing`]), at most the
    /// budget. The fit that was not returned used its own budget besides.
    pub evaluations: usize,
    /// Normalized smoothing coordinates ordered alpha, u if trend, v if season, phi if damped.
    pub coordinates: Vec<f64>,
    /// Original-unit mean negative concentrated Gaussian log likelihood.
    pub mean_negative_log_likelihood: f64,
    /// Whether the independently recomputed objective is finite and consistent.
    pub finite_objective: bool,
    /// Bound-distance flags in the same order as the normalized coordinates.
    pub bound_limited: Vec<bool>,
    /// Unconstrained mean-objective gradient with respect to z (central differences `h = 1e-5`,
    /// verified at `h / 2`), absent at computational bounds and, for AAA and AAdA, when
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
    /// Whether the search reached an interior minimum
    /// ([`FitStatus::InteriorMaximum`](crate::FitStatus::InteriorMaximum)).
    pub fn converged(&self) -> bool {
        self.status() == crate::FitStatus::InteriorMaximum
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
                    "ets: every prediction error before the last is within rounding of zero and only the last is larger, so the data cannot determine the level smoothing coefficient; every level coefficient fits equally well up to rounding and gives a different forecast",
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
        let p = decode(z, self.model);
        // A point not proven inside the stability region has no finite cost.
        if !decays_at(p, self.model) {
            return None;
        }
        self.scratch.level = self.initial.level;
        self.scratch.trend = self.initial.trend;
        self.scratch.phase = self.initial.phase;
        self.scratch.seasons.copy_from_slice(&self.initial.seasons);
        let mut squares = Squares::default();
        for &y in self.y {
            let (_, e, _) = advance(y, p, &mut self.scratch).ok()?;
            squares.add(e).ok()?;
        }
        let (variance, _) = likelihood(squares.sum, self.y.len()).ok()?;
        if variance <= 0. {
            return None;
        }
        let mean = 0.5 * ((2. * std::f64::consts::PI).ln() + 1. + variance.ln());
        mean.is_finite().then_some(mean)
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
fn solve(objective: &mut Objective<'_>, limit: usize) -> Solution {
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
    'starts: for start in STARTS {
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
// Whether `keep` holds at every point the central-difference score evaluates:
// each of the first k coordinates moved by SCORE_STEP and by SCORE_STEP / 2,
// up and down, exactly as `gradient` moves them.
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
fn gradient(objective: &mut Objective<'_>, z: [f64; 4], h: f64) -> Option<Vec<f64>> {
    let mut score = Vec::with_capacity(objective.model.dimensions());
    for i in 0..objective.model.dimensions() {
        let (mut plus, mut minus) = (z, z);
        plus[i] += h;
        minus[i] -= h;
        let g = (objective.evaluate(plus)? - objective.evaluate(minus)?) / (2. * h);
        if !g.is_finite() {
            return None;
        }
        score.push(g);
    }
    Some(score)
}
// The flat-history tolerance, FLAT_FACTOR * n * EPSILON * scale. FLAT_FACTOR *
// EPSILON is a power of two and n is below 2^53, so the only rounding is the
// final product with the scale. The factor is an observation with margin, not
// a proven bound; see FitReason::Unidentified.
const FLAT_FACTOR: f64 = 8.;
fn flat_tolerance(n: usize, scale: f64) -> f64 {
    FLAT_FACTOR * f64::EPSILON * n as f64 * scale
}
// Every error before the last is at most the tolerance and the last exceeds it.
fn only_last_error_exceeds(residuals: &[f64], tolerance: f64) -> bool {
    residuals.split_last().is_some_and(|(last, before)| {
        last.abs() > tolerance && before.iter().all(|e| e.abs() <= tolerance)
    })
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
    let result = filter(y, m, decode(z, m), initial)?;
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
    // AAA and AAdA: the fitted point and every point the score evaluates must be
    // proven inside the stability region.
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
        // Re-evaluate original-unit objective, independently of normalized solver costs.
        let mut objective = Objective::new(y, m, initial)?;
        score = gradient(&mut objective, z, SCORE_STEP);
        let check = gradient(&mut objective, z, SCORE_STEP / 2.);
        let stable = score
            .as_ref()
            .zip(check.as_ref())
            .is_some_and(|(a, b)| a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1e-7));
        if !stable {
            reasons.push(FitReason::UnstableScore);
        }
        if score
            .as_ref()
            .is_none_or(|s| s.iter().any(|g| g.abs() > SCORE_LIMIT))
        {
            reasons.push(FitReason::Nonstationary);
        }
    }
    if only_last_error_exceeds(result.residuals(), flat_tolerance(y.len(), scale)) {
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
/// forecast. Qualification also verifies central-difference score stability between `h = 1e-5`
/// and `h / 2 = 5e-6` within `1e-7`; with small level coefficients (`0.01` to `0.05`) in
/// realistic tests, 6 of 126 fits refused as
/// [`FitStatus::Stalled`](crate::FitStatus::Stalled)`(`[`StallReason::UnstableScore`](crate::StallReason::UnstableScore)`)`
/// (reason [`FitReason::UnstableScore`]) despite being true interior maxima and 2 of 126 ended
/// [`FitStatus::BoxLimited`](crate::FitStatus::BoxLimited) despite a better interior point; refusal with either reason does not
/// show the series has no maximum.
///
/// A candidate whose prediction errors before the last period are all at most
/// `8 * n * f64::EPSILON * scale`, while the last error is larger, is refused the
/// same way with [`FitReason::Unidentified`]: the data cannot determine its level
/// coefficient. `scale` is the largest magnitude among the caller's observations
/// and initial states, and the errors are the returned fit's, in the caller's
/// units. The factor 8 is an observation with margin, not a proven bound, and the
/// check can miss a flat history whose values are binary64 sums of very many
/// amounts; the module documentation describes the sample. A flat history whose
/// fitted `AAA` or `AAdA` recursion would be unstable, which the check could also
/// miss, is not returned: the search below stops only where that recursion is
/// proven stable.
/// [`Fit::forecast`] then refuses at every horizon, including 0, with the message
/// "ets: every prediction error before the last is within rounding of zero and
/// only the last is larger, so the data cannot determine the level smoothing
/// coefficient; every level coefficient fits equally well up to rounding and
/// gives a different forecast". [`Fit::filter`] still forecasts at the fitted
/// coefficients for a caller who chooses them.
///
/// Two fits are made. The fit as given works on the caller's series. The centred
/// fit works on the series with the initial level subtracted from every
/// observation and from the level, divided by the largest power of two `s` at or
/// below the largest remaining magnitude (floored at the smallest normal value,
/// considering observations, trend and seasonal
/// states); in exact arithmetic the two have the same likelihood surface. The
/// centred fit then returns to the caller's units. It forms fitted values
/// and levels as `level + s * x`, multiplies prediction errors, trends and seasonal
/// states by `s`, and recomputes the sum of squares from the converted errors.
/// The variance, the log likelihood and the mean negative log likelihood
/// use this sum. Coordinates, coefficients, bound flags,
/// score, termination, evaluations and the objective check are those of the
/// centred fit: its solver divides the centred series by that series' largest
/// magnitude, and its score and objective check are made in the centred units.
/// Its flat-history test above is made in the caller's units, with the caller's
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
/// advantage exceeds the margin, even when refused. Before the tie rule above,
/// on the sample shifted by one
/// million, the fit as given was refused and the centred fit qualified in 945
/// fits; 542 of them (57.4%) returned the qualified centred fit and 403 kept the
/// refused fit as given.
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
/// or any point at which its score would be computed, are not proven inside has
/// stopped against the boundary of that region; it is refused with
/// [`FitReason::StabilityLimited`] and no score, and
/// [`Fit::forecast`] refuses at every horizon with the message "ets: the fitted
/// AAA or AAdA coefficients are within the score step of the boundary of the
/// region where the effect of a past observation on every forecast decays, so
/// the fit is not an interior stationary point". `ANN`, `AAN`, `AAdN` and `ANA` never
/// run the test: their fitted coefficients always let that effect decay.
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
    let as_given = fit_as_given(y, m, initial, options);
    let centred = fit_centred(y, m, initial, options);
    choose(as_given, centred, y.len())
}
// Both fits run, each with the caller's budget and its own qualification, so the
// combined observation-visit work is twice that of one fit and bounded by MAX_WORK.
fn admitted(n: usize, dimensions: usize, max_evaluations: usize) -> bool {
    (4..=MAX_EVALUATIONS).contains(&max_evaluations)
        && n.checked_mul(max_evaluations + 1 + 4 * dimensions)
            .and_then(|w| w.checked_mul(2))
            .is_some_and(|w| w <= MAX_WORK)
}
// The centred fit replaces the fit as given only when its log likelihood is
// larger by more than 4 * n * EPSILON * max(|as_given|, n), computed in binary64
// as written. A tie or a smaller gain keeps the fit as given.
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
    match (as_given, centred) {
        (Ok(a), Ok(c)) => {
            let wins = match (a.result.log_likelihood, c.result.log_likelihood) {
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
            };
            Ok(if wins { c } else { a })
        }
        (Err(_), Ok(c)) => Ok(c),
        (a, Err(_)) => a,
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
    let solution = solve(&mut objective, options.max_evaluations);
    finish(y, m, initial, solution, scale)
}
// The largest power of two at or below a positive radius, and at least the
// smallest normal number. Dividing by it changes only the exponent of a normal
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
    let fit = fit_as_given(&values, m, &state, options)?;
    to_caller_units(fit, centre, s, magnitude(y, initial))
}
// Locations (fitted values and levels) regain the centre; differences (residuals,
// trends and seasons) are multiplied by s, exactly unless the product is
// subnormal. The sum of squares, variance and likelihood are recomputed from the
// converted residuals with the checks of `filter`. Coordinates, bounds, score,
// termination and evaluations are dimensionless and stay as they are; the
// objective check and the score were made in the centred units. The flat-history
// test is made again on the converted residuals with the caller's scale.
fn to_caller_units(mut fit: Fit, centre: f64, s: f64, scale: f64) -> Result<Fit, Error> {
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
    if only_last_error_exceeds(&r.residuals, flat_tolerance(r.residuals.len(), scale)) {
        d.reasons.push(FitReason::Unidentified);
    }
    Ok(fit)
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/ets_stability_exact.rs"]
mod stability_exact;
#[cfg(all(test, repository_tests))]
include!("../../tests/support/ets_checks.rs");
