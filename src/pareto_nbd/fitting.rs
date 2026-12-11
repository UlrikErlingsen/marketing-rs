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

use super::{
    Error, History, Parameters, Prediction, TOTAL_ABOVE_LIMIT, error, finite, log_likelihood,
    predict,
};
use crate::optimizer;
use crate::{FitStatus, StallReason};

const BOUNDS: (f64, f64) = (-9., 9.);
const STARTS: [[f64; 4]; 4] = [
    [0.5, 0.2, 0.5, 0.2],
    [1., 1., 1., 1.],
    [2., 0.5, 2., 0.5],
    [0.8, 2., 0.8, 2.],
];
const MAX_EVALUATIONS: usize = 40_000;
const MAX_ROW_EVALUATIONS: usize = 100_000_000;
const NO_REPEAT_PURCHASE: &str = "Pareto/NBD fit needs at least one customer with a repeat purchase: \
     with no repeat purchase the data cannot separate the purchase rate from dropout. \
     Wait until some customers have bought again.";
/// The total limit `r + x + s <= 10000` met at a point of the central differences around the search's best point,
/// where the objective itself is finite. See the module documentation.
const CHECK_PAST_LIMIT: &str = "Pareto/NBD fit cannot check its result: at the best point the search found, \
     shape r plus shape s plus the largest repeat purchase count x is so close to 10,000, the largest total for \
     which this crate evaluates the model, that the fit's numerical check of that point goes past it. Either a \
     customer has nearly 10,000 repeat purchases, or r + s is so large that the fitted purchase rates or dropout \
     rates barely vary between customers. The Pareto/NBD fit is experimental in this version; another model of \
     this crate, such as BG/NBD, can be tried.";
/// The total limit met at the point the fit qualifies itself. That happens only when the search found no point
/// with a finite objective and returned its first start, where `r = s = 0.5`; a row of positive weight then has
/// `0.5 + x + 0.5 > 10000`, so `x >= 10000`, and every point of the search region breaks the limit for that row.
const NO_POINT_WITHIN_LIMIT: &str = "Pareto/NBD fit cannot evaluate the model on these data: a customer with a \
     positive weight has 10,000 or more repeat purchases, so shape r plus that count plus shape s is above 10,000, \
     the largest total for which this crate evaluates the model, at every point the search can try. Check that x \
     counts one customer's repeat purchases.";
/// The total limit met by a history given to [`Fit::predict`] or [`Fit::discounted_expected_purchases`], whose
/// shapes the fit chose. A fit's shapes are at least `exp(-9)`, so the two shape limits never refuse there.
const FITTED_TOTAL_ABOVE_LIMIT: &str = "Pareto/NBD fitted shapes r and s plus this customer's repeat purchase count \
     x exceed 10,000, the largest total for which this crate evaluates the model. Check that x counts one \
     customer's repeat purchases.";

/// Replace the caller-oriented text of the total limit by the fit's own `text`; every other error is kept.
fn fit_text(e: Error, text: &'static str) -> Error {
    if e == crate::Error::precision(TOTAL_ABOVE_LIMIT) {
        crate::Error::precision(text)
    } else {
        e
    }
}

/// The search diagnostics of a Pareto/NBD fit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Diagnostics {
    /// The side of the search box of each log parameter, `ln r`, `ln alpha`, `ln s` and `ln beta`, with the
    /// rates scaled by the largest observation age; a coordinate less than 1e-3 inside a bound counts as at it.
    pub bounds: [crate::Bound; 4],
    /// Maximum absolute derivative of the mean negative log likelihood in the log parameters.
    pub score_max: f64,
    /// Number of solver objective calls, including the final restart.
    ///
    /// This count is a diagnostic of this implementation, not part of the model.
    /// It depends on the solver's details, for example on how it handles a
    /// start where every point of the first simplex is outside numerical
    /// support. Another implementation of the same model can report a different
    /// count for the same parameters and likelihood.
    pub evaluations: usize,
}

/// Bounded unpenalized ML candidate. Fields are private so a checked forecast
/// cannot be manufactured by editing public diagnostics or deserializing a fit.
///
/// ```compile_fail
/// let mut fit = marketing::pareto_nbd::fit(&[marketing::pareto_nbd::History::new(1, 2., 4.)])?;
/// fit.status = marketing::FitStatus::InteriorMaximum;
/// # Ok::<(), marketing::Error>(())
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Fit {
    parameters: Parameters,
    log_likelihood: f64,
    status: FitStatus,
    diagnostics: Diagnostics,
}
impl Fit {
    /// Parameters in the caller's original time unit.
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }
    /// Total weighted ordered-history log likelihood in the caller's units.
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }
    /// How the search ended: [`FitStatus::BoxLimited`] when a log parameter is less than 1e-3 inside a bound,
    /// otherwise [`FitStatus::Stalled`]`(`[`StallReason::SolverExhausted`]`)` when the solver did not converge,
    /// otherwise [`FitStatus::Stalled`]`(`[`StallReason::Nonstationary`]`)` when the largest score is above
    /// 2e-5, otherwise [`FitStatus::InteriorMaximum`].
    pub fn status(&self) -> FitStatus {
        self.status
    }
    /// The bound sides, the largest score and the evaluation count.
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
    /// Whether the status is [`FitStatus::InteriorMaximum`], so that the checked methods answer.
    pub fn is_qualified(&self) -> bool {
        self.status.is_qualified()
    }
    /// Whether the search reached an interior maximum ([`FitStatus::InteriorMaximum`]).
    pub fn converged(&self) -> bool {
        self.status == FitStatus::InteriorMaximum
    }
    /// Predict only when this immutable candidate has qualified as converged.
    ///
    /// Returns "checked forecast requires a converged interior stationary fit" for
    /// a candidate that did not qualify, and otherwise every error of
    /// [`super::predict`] with one change of text: a history whose `r + x + s`
    /// with the fitted shapes is above 10,000 refuses with "Pareto/NBD fitted
    /// shapes r and s plus this customer's repeat purchase count x exceed 10,000,
    /// the largest total for which this crate evaluates the model. Check that x
    /// counts one customer's repeat purchases." The same inputs refuse and
    /// answer as in [`super::predict`], with the same bits.
    pub fn predict(&self, h: History, horizon: f64) -> Result<Prediction, Error> {
        if !self.is_qualified() {
            return Err(crate::Error::not_qualified_with(
                "checked forecast requires a converged interior stationary fit",
                self.status,
            ));
        }
        predict(self.parameters, h, horizon).map_err(|e| fit_text(e, FITTED_TOTAL_ABOVE_LIMIT))
    }
    /// Discounted expected transactions only when this candidate has qualified as converged.
    ///
    /// Returns "checked forecast requires a converged interior stationary fit" for
    /// a candidate that did not qualify, and otherwise every error of
    /// [`super::discounted_expected_purchases`] with one change of text: a
    /// history whose `r + x + s` with the fitted shapes is above 10,000 refuses
    /// with "Pareto/NBD fitted shapes r and s plus this customer's repeat purchase
    /// count x exceed 10,000, the largest total for which this crate evaluates the
    /// model. Check that x counts one customer's repeat purchases." The same inputs
    /// refuse and answer as in [`super::discounted_expected_purchases`], with
    /// the same bits.
    pub fn discounted_expected_purchases(
        &self,
        h: History,
        continuous_rate: f64,
    ) -> Result<f64, Error> {
        if !self.is_qualified() {
            return Err(crate::Error::not_qualified_with(
                "checked forecast requires a converged interior stationary fit",
                self.status,
            ));
        }
        super::discounted_expected_purchases(self.parameters, h, continuous_rate)
            .map_err(|e| fit_text(e, FITTED_TOTAL_ABOVE_LIMIT))
    }
}
fn objective(z: [f64; 4], rows: &[History], total: f64) -> Result<f64, Error> {
    let p = Parameters::from_log(z);
    let mut sum = 0.;
    let mut correction = 0.;
    for &h in rows {
        if h.weight == 0. {
            continue;
        }
        let term = -(h.weight / total) * log_likelihood(p, h)?;
        let next = sum + term;
        correction += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    finite(sum + correction)
}
fn qualify(
    z: [f64; 4],
    converged: bool,
    rows: &[History],
    total: f64,
) -> Result<(FitStatus, f64, f64), Error> {
    let cost = objective(z, rows, total).map_err(|e| fit_text(e, NO_POINT_WITHIN_LIMIT))?;
    let mut score: f64 = 0.;
    // Two central-difference scales must agree. This is a separate evaluation
    // of the actual objective, never the solver's nonfinite objective value.
    for axis in 0..4 {
        let mut derivatives = [0.; 2];
        for (j, step) in [1e-4, 5e-5].into_iter().enumerate() {
            let (mut plus, mut minus) = (z, z);
            plus[axis] += step;
            minus[axis] -= step;
            let check = |z| objective(z, rows, total).map_err(|e| fit_text(e, CHECK_PAST_LIMIT));
            derivatives[j] = (check(plus)? - check(minus)?) / (2. * step);
        }
        if (derivatives[0] - derivatives[1]).abs() > 2e-6 {
            return Err(crate::Error::precision("fit score accuracy unsupported"));
        }
        score = score.max(derivatives[1].abs());
    }
    let status = if z
        .iter()
        .any(|v| *v < BOUNDS.0 + 1e-3 || *v > BOUNDS.1 - 1e-3)
    {
        FitStatus::BoxLimited
    } else if !converged {
        FitStatus::Stalled(StallReason::SolverExhausted)
    } else if score > 2e-5 {
        FitStatus::Stalled(StallReason::Nonstationary)
    } else {
        FitStatus::InteriorMaximum
    };
    Ok((status, score, cost))
}

/// The checks of [`fit`] before its search, in its order, with the total weight, the time scale and the
/// scaled rows they produce.
fn admit(rows: &[History]) -> Result<(f64, f64, Vec<History>), Error> {
    if rows.is_empty() {
        return Err(error("fit requires customers"));
    }
    if rows.len() > 20_000 {
        return Err(crate::Error::work_limit(
            "fit customer resource limit exceeded",
        ));
    }
    let mut total = 0.;
    let mut scale: f64 = 0.;
    for &h in rows {
        h.validate()?;
        total += h.weight;
        if h.weight > 0. {
            scale = scale.max(h.observed_age);
        }
    }
    if !total.is_finite() || total <= 0. {
        return Err(error("fit weights require finite positive total"));
    }
    let scaled: Vec<_> = rows
        .iter()
        .map(|h| History {
            observed_age: h.observed_age / scale,
            last_repeat_age: h.last_repeat_age / scale,
            ..*h
        })
        .collect();
    // Even zero-weight rows must be valid. Scaling a positive time to zero is
    // an unsupported numeric range, never an instruction to drop the row.
    for h in &scaled {
        h.validate()?;
    }
    // With no repeat purchase the likelihood rises toward one as the purchase rate
    // falls to zero, whatever the dropout parameters, so it has no interior maximum.
    if !rows.iter().any(|h| h.weight > 0. && h.repeat_purchases > 0) {
        return Err(error(NO_REPEAT_PURCHASE));
    }
    Ok((total, scale, scaled))
}

/// Run the checks that [`fit`] runs before its search, in its order: at least one row and at most 20,000
/// ([`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit) above that), every row valid by
/// [`History::validate`], a finite positive total weight, every row still valid after the times are divided
/// by the largest observation age, and a repeat purchase in some row with a positive weight. The other
/// refusals are [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput).
pub fn validate_histories(rows: &[History]) -> Result<(), Error> {
    admit(rows).map(|_| ())
}

/// The total weighted log likelihood of `rows` at `p`, summed as [`fit`] sums [`Fit::log_likelihood`]: the
/// weight times [`log_likelihood`](super::log_likelihood) for every row with a positive weight, in the order
/// of the rows. At the parameters of a fit it equals [`Fit::log_likelihood`] bit for bit.
///
/// It refuses invalid parameters, no rows, a row that [`History::validate`] refuses, and rows of which none
/// has a positive weight, with [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput); a row whose
/// likelihood refuses, with that error; and a total that is not finite, with
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision). It does not run the
/// further checks of [`validate_histories`], which concern the search.
pub fn total_log_likelihood(p: Parameters, rows: &[History]) -> Result<f64, Error> {
    p.validate()?;
    if rows.is_empty() {
        return Err(error("fit requires customers"));
    }
    for &h in rows {
        h.validate()?;
    }
    if !rows.iter().any(|h| h.weight > 0.) {
        return Err(error("fit weights require finite positive total"));
    }
    caller_total(p, rows)
}

/// The weighted total in the caller's units, as the fit reports it.
fn caller_total(p: Parameters, rows: &[History]) -> Result<f64, Error> {
    let mut ll = 0.;
    for &h in rows {
        if h.weight > 0. {
            ll += h.weight * log_likelihood(p, h)?;
        }
    }
    finite(ll)
}

/// Four deterministic starts, with max observation age scaled to one. Bounds
/// exp(-9)..exp(9) apply to shapes and scaled rate parameters. A returned
/// candidate can fail qualification; only `Fit::predict` accepts qualified fits.
///
/// Identical customer histories (`(x, tx, T)`) can be pooled into one [`History`] whose
/// [`weight`](History::weight) is their count: in exact arithmetic a weighted row equals
/// separate unit-weight rows, so pooling changes the fit only by rounding while keeping row
/// counts within the 20,000-row limit.
///
/// This fit is experimental in this version; the module documentation, under
/// [Status of the fit](super#status-of-the-fit), says what its statuses mean
/// and how often each occurred on synthetic customer bases.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `rows`, any invalid
///   row (including zero-weight rows), non-positive or nonfinite total weight, time scaling
///   underflow, or no positive-weight row with a repeat purchase.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `rows.len() > 20_000` including
///   zero-weight rows (returned with `"fit customer resource limit exceeded"`; pool identical
///   histories to stay within this row limit), evaluation count exceeding
///   `min(40_000, 100_000_000 / rows.len())`, or the likelihood's quadrature at a checked point
///   exhausting its work budget.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): the likelihood's quadrature
///   interval or result at a checked point leaves its supported range.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): the
///   likelihood at a checked point refuses for precision (for `r + x + s` above 10,000 with
///   one of the two messages quoted in the [module documentation](super#fitting)),
///   central-difference score steps disagree beyond `2e-6`, the re-evaluation or the
///   time-scaling likelihood check disagrees, or the time-rescaled parameters, the total log
///   likelihood or the time-scaling check value is not finite.
pub fn fit(rows: &[History]) -> Result<Fit, Error> {
    let (total, scale, scaled) = admit(rows)?;
    let mut evaluations = 0;
    let mut exhausted = false;
    // The shared counted search, as in the other fitted models. Its overflow-edge
    // refusal does not apply: the objective sums `(weight / total) * ll`, so no
    // weight can make an evaluated value overflow. Scaling every weight by the
    // same power of two leaves every evaluated value unchanged while each scaled
    // weight stays a normal number and the total and the reported likelihood
    // stay finite.
    let (mut solution, _) =
        optimizer::minimize_counted(&STARTS.map(|s| s.map(f64::ln)), BOUNDS, |z| {
            evaluations += 1;
            if evaluations > MAX_EVALUATIONS || evaluations > MAX_ROW_EVALUATIONS / rows.len() {
                exhausted = true;
                return f64::INFINITY;
            }
            objective(z, &scaled, total).unwrap_or(f64::INFINITY)
        });
    if exhausted {
        return Err(crate::Error::work_limit(
            "fit work resource limit exhausted",
        ));
    }
    // Re-start around the best point to escape a collapsed/clipped simplex.
    // This uses the same immutable bounds and objective, without a regularisation
    // penalty.
    let (polish, _) = optimizer::minimize_counted(&[solution.x], BOUNDS, |z| {
        evaluations += 1;
        if evaluations > MAX_EVALUATIONS || evaluations > MAX_ROW_EVALUATIONS / rows.len() {
            exhausted = true;
            return f64::INFINITY;
        }
        objective(z, &scaled, total).unwrap_or(f64::INFINITY)
    });
    if exhausted {
        return Err(crate::Error::work_limit(
            "fit work resource limit exhausted",
        ));
    }
    if polish.cost < solution.cost {
        solution = polish;
    }
    let (status, score_max, cost) = qualify(solution.x, solution.converged, &scaled, total)?;
    let bounds = crate::Bound::of(solution.x, BOUNDS, 1e-3, false);
    if (cost - solution.cost).abs() > 1e-10 * (1. + cost.abs()) {
        return Err(crate::Error::precision(
            "solver objective re-evaluation disagrees",
        ));
    }
    let scaled_p = Parameters::from_log(solution.x);
    let parameters = Parameters {
        alpha: finite(scaled_p.alpha * scale)?,
        beta: finite(scaled_p.beta * scale)?,
        ..scaled_p
    };
    parameters.validate()?;
    // Re-evaluate in caller units and retain the density Jacobian. Do not
    // substitute the optimizer's normalized objective for total likelihood.
    let ll = caller_total(parameters, rows)?;
    let expected = finite(
        -total * cost
            - rows
                .iter()
                .map(|h| h.weight * f64::from(h.repeat_purchases) * scale.ln())
                .sum::<f64>(),
    )?;
    if (ll - expected).abs() > 1e-9 * (1. + ll.abs()) {
        return Err(crate::Error::precision(
            "fit likelihood time scaling disagrees",
        ));
    }
    Ok(Fit {
        parameters,
        log_likelihood: ll,
        status,
        diagnostics: Diagnostics {
            bounds,
            score_max,
            evaluations,
        },
    })
}

#[cfg(all(test, repository_tests))]
#[path = "../../tests/support/pareto_nbd_fitting.rs"]
mod tests;
