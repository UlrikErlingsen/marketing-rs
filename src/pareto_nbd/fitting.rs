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

use super::derivatives::{self, Jet};
use super::limit_forecast;
use super::limits::{self, LimitModel};
use super::screen::{self, SEARCH_BOX, Screen, WALL_MARGIN};
use super::{Error, History, Parameters, Prediction, TOTAL_ABOVE_LIMIT, error, finite, predict};
use crate::parallel;
use crate::{FitStatus, ModelLimit, StallReason};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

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
const ALL_REPEAT_AT_ZERO_RECENCY: &str = "Pareto/NBD fit needs at least one positive-weight customer \
     with a repeat purchase at a positive last_repeat_age: when every repeat purchase occurs at age zero, \
     the continuous-time purchase-rate scale alpha has no positive maximum.";
const NO_POINT_WITHIN_LIMIT: &str = "Pareto/NBD fit cannot evaluate the model on these data: a customer with a \
     positive weight has 10,000 or more repeat purchases, so shape r plus that count plus shape s is above 10,000, \
     the largest total that this crate's forecasts accept, at every point the search can try. Check that x \
     counts one customer's repeat purchases.";
const FITTED_TOTAL_ABOVE_LIMIT: &str = "Pareto/NBD fitted shapes r and s plus this customer's repeat purchase count \
     x exceed 10,000, the largest total that this crate's forecasts accept. Check that x counts one \
     customer's repeat purchases.";

/// Replace the caller-oriented text of the total limit by the fit's own `text`; every other error is kept.
fn fit_text(e: Error, text: &'static str) -> Error {
    if e == crate::Error::precision(TOTAL_ABOVE_LIMIT) {
        crate::Error::precision(text)
    } else {
        e
    }
}

/// Checked forecast returned by [`Fit::predict`] and [`Fit::discounted_expected_purchases`].
///
/// Under [`FitStatus::InteriorMaximum`], `value` is evaluated from [`Fit::parameters`] and
/// `warning` is `None`. Under [`FitStatus::AtModelLimit`], `value` is evaluated from
/// [`Fit::limit_model`] and `warning` names the [`ModelLimit`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FitForecast<T> {
    /// Forecast value (a [`Prediction`] or discounted expected purchases `f64`).
    pub value: T,
    /// `None` at an interior maximum; `Some(limit)` when answered from [`Fit::limit_model`].
    pub warning: Option<ModelLimit>,
}

/// The search diagnostics of a Pareto/NBD fit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Diagnostics {
    /// The side of the search box of each log parameter, `ln r`, `ln alpha`, `ln s` and `ln beta`,
    /// with the rates scaled by the largest observation age; a coordinate less than `1e-3` inside
    /// a bound counts as at it.
    pub bounds: [crate::Bound; 4],
    /// Maximum absolute analytic derivative of the mean log likelihood in the log parameters at
    /// the returned full-model search point.
    pub score_max: f64,
    /// Number of solver objective calls across the search phases.
    ///
    /// This count is a diagnostic of this implementation, not part of the model.
    pub evaluations: usize,
}

/// Bounded maximum-likelihood fit of the continuous-time Pareto/NBD model, with analytic-derivative
/// Newton screening and five competing limit models.
///
/// Fields are private so a checked forecast cannot be manufactured by editing public diagnostics
/// or deserializing a fit.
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
    search_log_likelihood: f64,
    status: FitStatus,
    limit_model: Option<LimitModel>,
    diagnostics: Diagnostics,
}

impl Fit {
    /// Full-model search parameters in the caller's original time unit.
    ///
    /// When [`Fit::status`] is [`FitStatus::AtModelLimit`], these are the point where the full-model
    /// search stopped, not the kept model's estimates; inspect [`Fit::limit_model`] for the kept
    /// limit model's parameters.
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }

    /// Total frequency-weighted ordered-history log likelihood in caller time units of what the fit
    /// keeps: the kept [`LimitModel`]'s total log likelihood under [`FitStatus::AtModelLimit`], or
    /// the full-model total log likelihood at [`Fit::parameters`] otherwise.
    pub fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// Total frequency-weighted ordered-history log likelihood at [`Fit::parameters`], the point
    /// where the full-model search stopped. Equals [`Fit::log_likelihood`] whenever
    /// [`Fit::limit_model`] is `None`.
    pub fn search_log_likelihood(&self) -> f64 {
        self.search_log_likelihood
    }

    /// How the fit ended: [`FitStatus::AtModelLimit`] when one of the five limit models achieves a
    /// strictly higher weighted mean log likelihood than the full-model search point; otherwise
    /// [`FitStatus::InteriorMaximum`] when the analytic-derivative Newton screen passes; otherwise
    /// [`FitStatus::BoxLimited`] when the wall test accepts a boundary point; otherwise
    /// [`FitStatus::Stalled`] with the matching [`StallReason`].
    pub fn status(&self) -> FitStatus {
        self.status
    }

    /// The kept limit model in caller time units when [`Fit::status`] is
    /// [`FitStatus::AtModelLimit`], or `None` otherwise.
    pub fn limit_model(&self) -> Option<LimitModel> {
        self.limit_model
    }

    /// The bound sides, the largest exact score magnitude, and the evaluation count.
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// Whether the checked forecast methods ([`Fit::predict`] and
    /// [`Fit::discounted_expected_purchases`]) answer: `true` for [`FitStatus::InteriorMaximum`]
    /// and [`FitStatus::AtModelLimit`].
    pub fn is_qualified(&self) -> bool {
        self.status.is_qualified()
    }

    /// Whether the search reached an interior maximum ([`FitStatus::InteriorMaximum`]).
    pub fn converged(&self) -> bool {
        self.status == FitStatus::InteriorMaximum
    }

    /// Checked forecast for one customer history over `horizon` time units.
    ///
    /// An interior maximum uses [`Fit::parameters`] and carries no warning. At a model
    /// limit the value comes from [`Fit::limit_model`] and the warning names the limit.
    ///
    /// # Errors
    ///
    /// - [`FitNotQualified`](crate::ErrorKind::FitNotQualified) before input validation
    ///   for any other fit status.
    /// - [`InvalidInput`](crate::ErrorKind::InvalidInput) for an invalid history or
    ///   a negative or nonfinite horizon.
    /// - [`InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if arithmetic
    ///   is nonfinite or integration fails its accuracy check. At an interior maximum
    ///   this also covers unsupported time ratios and `(r + repeat_purchases) + s > 10_000`,
    ///   including every count of 10,000 or more. The limit models have no such count cap.
    /// - [`WorkLimit`](crate::ErrorKind::WorkLimit) if the interior likelihood integral
    ///   exhausts its panel budget. Limit forecasts use a different integral.
    /// - [`BelowNormal`](crate::ErrorKind::BelowNormal) at an interior maximum when
    ///   the active probability or a positive-horizon purchase mean rounds to zero.
    pub fn predict(&self, h: History, horizon: f64) -> Result<FitForecast<Prediction>, Error> {
        match (self.status, self.limit_model) {
            (FitStatus::InteriorMaximum, None) => {
                let value = predict(self.parameters, h, horizon)
                    .map_err(|e| fit_text(e, FITTED_TOTAL_ABOVE_LIMIT))?;
                Ok(FitForecast {
                    value,
                    warning: None,
                })
            }
            (FitStatus::AtModelLimit(limit), Some(model)) => {
                let value = limit_forecast::predict(model, h, horizon)?;
                Ok(FitForecast {
                    value,
                    warning: Some(limit),
                })
            }
            _ => Err(crate::Error::not_qualified_with(
                "checked forecast requires a qualified interior or limit-model fit",
                self.status,
            )),
        }
    }

    /// Checked continuous-time discounted expected transactions (DET) for one customer history at
    /// continuous discount rate `continuous_rate > 0`.
    ///
    /// An interior maximum uses [`Fit::parameters`] and carries no warning. At a model
    /// limit the value comes from [`Fit::limit_model`] and the warning names the limit.
    ///
    /// # Errors
    ///
    /// - [`FitNotQualified`](crate::ErrorKind::FitNotQualified) before input validation
    ///   for any other fit status.
    /// - [`InvalidInput`](crate::ErrorKind::InvalidInput) for an invalid history or
    ///   a nonpositive or nonfinite continuous rate.
    /// - [`InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if arithmetic
    ///   is nonfinite or integration fails its accuracy check. At an interior maximum
    ///   this also covers unsupported time ratios and `(r + repeat_purchases) + s > 10_000`,
    ///   including every count of 10,000 or more. The limit models have no such count cap.
    /// - [`WorkLimit`](crate::ErrorKind::WorkLimit) if the interior likelihood integral
    ///   exhausts its panel budget. Limit forecasts use a different integral.
    /// - [`OutOfRange`](crate::ErrorKind::OutOfRange) for an unsupported exponential
    ///   integral argument, including a finite `rate * (beta + observed_age)` outside
    ///   `2^-1000..=2^1000` for a gamma dropout rate. At an interior maximum this
    ///   also covers overflow of the product and a result outside the positive normal range.
    pub fn discounted_expected_purchases(
        &self,
        h: History,
        continuous_rate: f64,
    ) -> Result<FitForecast<f64>, Error> {
        match (self.status, self.limit_model) {
            (FitStatus::InteriorMaximum, None) => {
                let value =
                    super::discounted_expected_purchases(self.parameters, h, continuous_rate)
                        .map_err(|e| fit_text(e, FITTED_TOTAL_ABOVE_LIMIT))?;
                Ok(FitForecast {
                    value,
                    warning: None,
                })
            }
            (FitStatus::AtModelLimit(limit), Some(model)) => {
                let value =
                    limit_forecast::discounted_expected_purchases(model, h, continuous_rate)?;
                Ok(FitForecast {
                    value,
                    warning: Some(limit),
                })
            }
            _ => Err(crate::Error::not_qualified_with(
                "checked forecast requires a qualified interior or limit-model fit",
                self.status,
            )),
        }
    }
}

/// Pool identical `(repeat_purchases, last_repeat_age, observed_age)` rows with positive weights
/// in deterministic sorted order, returning `(pooled_scaled_rows, normalized_shares)`.
///
/// The stable sort preserves the deterministic order from admission within each
/// scaled history. Pooling reduces the work but can change rounding.
fn pool_scaled(scaled: &[History]) -> Result<(Vec<History>, Vec<f64>), Error> {
    let mut active: Vec<History> = scaled.iter().copied().filter(|h| h.weight > 0.0).collect();
    active.sort_by(|a, b| {
        a.repeat_purchases
            .cmp(&b.repeat_purchases)
            .then_with(|| a.last_repeat_age.total_cmp(&b.last_repeat_age))
            .then_with(|| a.observed_age.total_cmp(&b.observed_age))
    });
    let mut pooled: Vec<History> = Vec::with_capacity(active.len());
    for h in active {
        if let Some(last) = pooled.last_mut()
            && last.repeat_purchases == h.repeat_purchases
            && last.last_repeat_age.to_bits() == h.last_repeat_age.to_bits()
            && last.observed_age.to_bits() == h.observed_age.to_bits()
        {
            last.weight += h.weight;
        } else {
            pooled.push(h);
        }
    }
    let max_w = pooled.iter().map(|h| h.weight).fold(0.0_f64, f64::max);
    if !max_w.is_finite() || max_w <= 0.0 {
        return Err(error("fit weights require finite positive total"));
    }
    let ratios: Vec<f64> = pooled.iter().map(|h| h.weight / max_w).collect();
    let ratio_sum: f64 = ratios.iter().sum();
    if !ratio_sum.is_finite() || ratio_sum <= 0.0 {
        return Err(error("fit weights require finite positive total"));
    }
    let shares: Vec<f64> = ratios.into_iter().map(|r| r / ratio_sum).collect();
    Ok((pooled, shares))
}

fn ordered_histories(rows: &[History]) -> Result<Vec<History>, Error> {
    let mut rows = rows.to_vec();
    for h in &rows {
        h.validate()?;
    }
    rows.sort_unstable_by(|a, b| {
        a.repeat_purchases
            .cmp(&b.repeat_purchases)
            .then_with(|| a.last_repeat_age.total_cmp(&b.last_repeat_age))
            .then_with(|| a.observed_age.total_cmp(&b.observed_age))
            .then_with(|| a.weight.total_cmp(&b.weight))
    });
    Ok(rows)
}

// Keep the same order for admission, pooling and both caller-unit totals.
fn admit(rows: &[History]) -> Result<(Vec<History>, f64, Vec<History>), Error> {
    if rows.is_empty() {
        return Err(error("fit requires customers"));
    }
    if rows.len() > 20_000 {
        return Err(crate::Error::work_limit(
            "fit customer resource limit exceeded",
        ));
    }
    let rows = ordered_histories(rows)?;
    let mut total = 0.;
    let mut scale: f64 = 0.;
    for h in &rows {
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
    // Even zero-weight rows must be valid, also after the division by `scale`.
    for h in &scaled {
        h.validate()?;
    }
    // Check per-customer time-ratio support and 10,000 repeat count limit on positive-weight rows.
    for &h in &scaled {
        if h.weight > 0. {
            if h.repeat_purchases >= 10_000 {
                return Err(crate::Error::precision(NO_POINT_WITHIN_LIMIT));
            }
            if h.observed_age < 1e-150 {
                return Err(crate::Error::precision(
                    "time ratios exceed supported numerical accuracy",
                ));
            }
        }
    }
    // With no repeat purchase the likelihood rises toward one as the purchase rate
    // falls to zero, whatever the dropout parameters, so it has no interior maximum.
    if !rows.iter().any(|h| h.weight > 0. && h.repeat_purchases > 0) {
        return Err(error(NO_REPEAT_PURCHASE));
    }
    // When every positive-weight repeat purchase occurs at last_repeat_age == 0,
    // the likelihood grows without bound as alpha and beta fall to zero together, so
    // no finite positive maximum exists.
    if !scaled
        .iter()
        .any(|h| h.weight > 0. && h.repeat_purchases > 0 && h.last_repeat_age > 0.)
    {
        return Err(crate::Error::not_identified(ALL_REPEAT_AT_ZERO_RECENCY));
    }
    Ok((rows, scale, scaled))
}

/// Check the histories in the order used before [`fit`] starts its search.
///
/// The last purchase is [compared as stored](crate#numbers-as-stored) with the end of the
/// observation.
///
/// # Errors
///
/// - [`InvalidInput`](crate::ErrorKind::InvalidInput) for empty input, an invalid row
///   before or after scaling by the largest positive-weight observation age, a nonfinite
///   or nonpositive total weight, or no repeat purchase among positive-weight rows.
/// - [`WorkLimit`](crate::ErrorKind::WorkLimit) for more than 20,000 rows, including zero weights.
/// - [`InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) if a positive-weight
///   row has at least 10,000 repeats or a scaled observation age below `1e-150`.
/// - [`NotIdentified`](crate::ErrorKind::NotIdentified) when positive-weight repeat
///   purchasers exist but all their scaled last repeat ages are zero.
pub fn validate_histories(rows: &[History]) -> Result<(), Error> {
    admit(rows).map(|_| ())
}

/// The total weighted log likelihood of `rows` at `p`, summed over every row with a positive
/// weight, in the same history and weight order as [`fit`].
///
/// This function skips the search checks of [`validate_histories`].
///
/// The last purchase is [compared as stored](crate#numbers-as-stored) with the end of the
/// observation.
///
/// # Errors
///
/// - [`InvalidInput`](crate::ErrorKind::InvalidInput) for invalid parameters, an empty
///   slice, any invalid row or no positive weight.
/// - [`InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) for a nonfinite
///   total or a positive-weight row outside the shape, time or accuracy limits of [`log_likelihood`](super::log_likelihood).
/// - [`WorkLimit`](crate::ErrorKind::WorkLimit) if the likelihood integral for a
///   positive-weight row exhausts its panel budget.
pub fn total_log_likelihood(p: Parameters, rows: &[History]) -> Result<f64, Error> {
    p.validate()?;
    if rows.is_empty() {
        return Err(error("fit requires customers"));
    }
    let rows = ordered_histories(rows)?;
    if !rows.iter().any(|h| h.weight > 0.) {
        return Err(error("fit weights require finite positive total"));
    }
    let max_x = rows
        .iter()
        .filter(|h| h.weight > 0.)
        .map(|h| h.repeat_purchases)
        .max()
        .unwrap_or(0);
    let cache = super::LikelihoodCache::new(p, max_x);
    let mut ll = 0.;
    derivatives::fold_weighted(
        &rows,
        derivatives::LIKELIHOOD_COST,
        |h| super::row_ll_cached(&cache, h),
        |w, v| ll += w * v,
    )?;
    finite(ll)
}

/// Fit the continuous-time Pareto/NBD model with analytic-derivative trust-region Newton screening
/// and five competing limit models (`NoDropout`, `CommonPurchaseRate`, `CommonDropout`,
/// `CommonPurchaseAndNoDropout`, and `CommonPurchaseAndCommonDropout`).
///
/// Observation ages are scaled by the largest positive-weight `observed_age` during search so
/// the objective has the same maximizer in rescaled units in exact arithmetic. Identical
/// scaled histories are pooled before the search. Rows are sorted by history and then by
/// weight before summing. Customers with the same `(x, tx, T)` history can also share one
/// [`History`] whose [`weight`](History::weight) is their count: in exact arithmetic a weighted
/// row equals separate unit-weight rows, so pooling can help meet the 20,000-row limit.
/// The search box in scaled log parameters is `[-16, 8.5]`, accommodating short-session
/// (minutes-apart) histories while letting the five limit models handle diverging purchase or
/// dropout shapes (`r -> infinity`, `s -> infinity`) and zero dropout (`s / beta -> 0`)
/// analytically.
///
/// Checked forecasts ([`Fit::predict`] and [`Fit::discounted_expected_purchases`]) answer at both
/// [`FitStatus::InteriorMaximum`] and [`FitStatus::AtModelLimit`] (with a warning naming the
/// limit) and refuse all other statuses.
///
/// The last purchase is [compared as stored](crate#numbers-as-stored) with the end of the
/// observation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): empty `rows`, any invalid
///   row (including zero-weight rows), non-positive or nonfinite total weight, time scaling
///   underflow, no positive-weight row with a repeat purchase, or time-rescaled interior parameters
///   falling outside [`Parameters::validate`] range.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): every positive-weight repeat
///   purchaser has a `last_repeat_age` of zero, as supplied or after the ages are divided by the
///   largest `observed_age` among the positive-weight rows (a positive subnormal age can scale
///   to zero).
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `rows.len() > 20_000` including
///   zero-weight rows (returned with `"fit customer resource limit exceeded"`; pool identical
///   histories to stay within this row limit), or evaluation count exceeding
///   `min(40_000, 100_000_000 / pooled.len().max(1))`.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision): any
///   positive-weight row has `repeat_purchases >= 10_000`, scaled `observed_age < 1e-150`, rescaled
///   `alpha` or `beta` overflows `f64`, or the search derivatives or either total log likelihood in
///   caller units cannot be evaluated to finite precision.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): the time-rescaled winning limit-model
///   parameters leave positive finite `f64` range.
pub fn fit(rows: &[History]) -> Result<Fit, Error> {
    let (rows, scale, scaled) = admit(rows)?;
    let (pooled, shares) = pool_scaled(&scaled)?;

    // 1. Fit all five exact limit models on the pooled scaled histories.
    let limit_fits = limits::fit_all_limits(&pooled, &shares);

    // 2. Build deterministic multi-start seeds: classic starts, data-scaled inter-purchase gap
    //    starts (covering short-session / minutes-apart bases without crawling across 10+ log
    //    units), and near-limit warm starts from the five fitted limit models.
    let mut sum_w_tx = 0.0;
    let mut sum_w_x = 0.0;
    for (&h, &w) in pooled.iter().zip(&shares) {
        if w > 0.0 && h.repeat_purchases > 0 {
            sum_w_tx += w * h.last_repeat_age;
            sum_w_x += w * f64::from(h.repeat_purchases);
        }
    }
    let gap0 = (sum_w_tx / sum_w_x.max(1e-12)).clamp(1e-6, 1.0);
    let mut newton_seeds: Vec<[f64; 4]> = STARTS.iter().map(|s| s.map(f64::ln)).collect();
    newton_seeds.push([
        0.8_f64.ln(),
        gap0.ln(),
        0.8_f64.ln(),
        (gap0 * 3.0).min(1.0).ln(),
    ]);
    newton_seeds.push([
        0.5_f64.ln(),
        (gap0 * 0.5).max(1e-6).ln(),
        0.5_f64.ln(),
        (gap0 * 0.5).max(1e-6).ln(),
    ]);
    newton_seeds.extend(limits::near_limit_starts(&limit_fits, SEARCH_BOX));

    let eval_budget = MAX_EVALUATIONS.min(MAX_ROW_EVALUATIONS / pooled.len().max(1));
    // The seeds share the count. Its total over all of them exceeds the budget exactly when it would with the seeds
    // run one after the other, so the refusal does not depend on the threads.
    let evaluations = AtomicUsize::new(0);
    let exhausted = AtomicBool::new(false);
    let bump_eval = || -> bool {
        let next = evaluations.fetch_add(1, Relaxed) + 1;
        if next > eval_budget {
            exhausted.store(true, Relaxed);
            false
        } else {
            true
        }
    };

    let eval_val = |z: [f64; 4]| -> Option<f64> {
        if !bump_eval() {
            return None;
        }
        derivatives::eval_full_mean_ll(&pooled, &shares, z)
    };
    let eval_jet = |z: [f64; 4]| -> Option<Jet<4>> {
        if !bump_eval() {
            return None;
        }
        let (v, d) = derivatives::eval_full_mean_jet(&pooled, &shares, z)?;
        Some(Jet {
            v,
            g: d.score,
            h: d.hessian,
        })
    };

    let mut best_z = newton_seeds[0];
    let mut best_mean = f64::NEG_INFINITY;
    let evaluation = derivatives::LIKELIHOOD_COST.saturating_mul(pooled.len() as u64);
    let ends = parallel::map(
        newton_seeds.len(),
        evaluation.saturating_mul(10),
        || (),
        |(), i| {
            if exhausted.load(Relaxed) {
                return None;
            }
            limits::newton_maximize(newton_seeds[i], SEARCH_BOX, 35, &eval_val, &eval_jet)
        },
    );
    for (z_pol, mean_pol) in ends.into_iter().flatten() {
        if mean_pol.is_finite() && mean_pol > best_mean {
            best_z = z_pol;
            best_mean = mean_pol;
        }
    }
    if exhausted.load(Relaxed) {
        return Err(crate::Error::work_limit(
            "fit work resource limit exhausted",
        ));
    }

    // 3. If Newton did not reach either a limit-model winner or a point that the screen and the wall
    //    test accept, run a bounded Nelder-Mead fallback from the best point and polish once more.
    let needs_nm = if best_mean.is_finite() {
        let lim_wins = limits::choose_limit(&limit_fits, best_mean).is_some();
        if lim_wins {
            false
        } else if let Some((_, d_chk)) = derivatives::eval_full_mean_jet(&pooled, &shares, best_z) {
            let on_wall = screen::on_a_wall(best_z, &d_chk);
            let scr = screen::newton(best_z, &d_chk, &[0, 1, 2, 3]);
            on_wall || scr != Screen::Pass
        } else {
            true
        }
    } else {
        true
    };

    if needs_nm {
        let nm_starts = [best_z, [0.8_f64.ln(), gap0.ln(), 0.8_f64.ln(), gap0.ln()]];
        let solution = parallel::minimize(
            &nm_starts,
            SEARCH_BOX,
            evaluation.saturating_mul(100),
            || (),
            |(), z| eval_val(z).map_or(f64::INFINITY, |ll| -ll),
        )
        .solution;
        if exhausted.load(Relaxed) {
            return Err(crate::Error::work_limit(
                "fit work resource limit exhausted",
            ));
        }
        let polish = limits::newton_maximize(solution.x, SEARCH_BOX, 25, &eval_val, &eval_jet);
        if exhausted.load(Relaxed) {
            return Err(crate::Error::work_limit(
                "fit work resource limit exhausted",
            ));
        }
        if let Some((z_pol, mean_pol)) = polish
            && mean_pol.is_finite()
            && mean_pol > best_mean
        {
            best_z = z_pol;
        } else if let Some(nm_mean) = derivatives::eval_full_mean_ll(&pooled, &shares, solution.x)
            && nm_mean.is_finite()
            && nm_mean > best_mean
        {
            best_z = solution.x;
        }
    }
    let evaluations = evaluations.into_inner();

    // 4. Evaluate exact derivatives at the winning full-model point.
    let (best_mean, derivs) = derivatives::eval_full_mean_jet(&pooled, &shares, best_z)
        .ok_or_else(|| {
            crate::Error::precision(
                "Pareto/NBD exact derivatives could not be evaluated at fit point",
            )
        })?;

    let score_max = derivs.score.iter().map(|g| g.abs()).fold(0.0_f64, f64::max);
    let bounds = crate::Bound::of(best_z, SEARCH_BOX, WALL_MARGIN, false);

    // 5. Compete the best full-model point against all five fitted limit models.
    let kept_limit = limits::choose_limit(&limit_fits, best_mean);

    let scaled_p = Parameters::from_log(best_z);
    let parameters = Parameters {
        alpha: finite(scaled_p.alpha * scale)?,
        beta: finite(scaled_p.beta * scale)?,
        ..scaled_p
    };
    parameters.validate()?;

    let search_log_likelihood = derivatives::caller_total_ll(parameters, &rows)?;

    let (status, limit_model, log_likelihood) = if let Some(lf) = kept_limit {
        let unscaled = lf.model.unscale(scale);
        if !unscaled.is_finite_valid() {
            return Err(crate::Error::out_of_range(
                "Pareto/NBD limit model parameters overflowed finite binary64 in caller units",
            ));
        }
        let lim_ll = limits::caller_total_limit_ll(unscaled, &rows).ok_or_else(|| {
            crate::Error::precision("Pareto/NBD limit model log likelihood could not be evaluated")
        })?;
        (
            FitStatus::AtModelLimit(unscaled.limit()),
            Some(unscaled),
            lim_ll,
        )
    } else {
        // 6. Screen the full-model point with the shared exact Newton screen and wall test.
        let status = match screen::newton(best_z, &derivs, &[0, 1, 2, 3]) {
            Screen::Pass => FitStatus::InteriorMaximum,
            Screen::NotFinite => FitStatus::Stalled(StallReason::NonfiniteObjective),
            Screen::Unreliable => {
                if screen::on_a_wall(best_z, &derivs) {
                    FitStatus::BoxLimited
                } else {
                    FitStatus::Stalled(StallReason::UnstableScore)
                }
            }
            Screen::Indefinite | Screen::Moves => {
                if screen::on_a_wall(best_z, &derivs) {
                    FitStatus::BoxLimited
                } else {
                    FitStatus::Stalled(StallReason::Nonstationary)
                }
            }
        };
        (status, None, search_log_likelihood)
    };

    Ok(Fit {
        parameters,
        log_likelihood,
        search_log_likelihood,
        status,
        limit_model,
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
