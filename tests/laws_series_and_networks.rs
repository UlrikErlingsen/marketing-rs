// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Laws of the additive ETS forms, logistic regression and the co-occurrence networks: how each
//! output follows a change of unit or origin of its inputs, that reordering or replicating the
//! data changes nothing, that probabilities stay in `[0, 1]`, that forecasts over two horizons
//! agree, and that a fit or a community search never ends below its start. Each law is derived
//! here from the definition the module documentation cites. A comparison that is exact in
//! binary64 is checked bit for bit; every tolerance states where it comes from.
//!
//! Sources cited below by author and year:
//!
//! - Rob J. Hyndman, Anne B. Koehler, Ralph D. Snyder and Simone Grose (2002), "A state space
//!   framework for automatic forecasting using exponential smoothing methods", *International
//!   Journal of Forecasting* 18(3), 439-454, doi:10.1016/S0169-2070(01)00110-8.
//! - M. E. J. Newman and M. Girvan (2004), "Finding and evaluating community structure in
//!   networks", *Physical Review E* 69, 026113, doi:10.1103/PhysRevE.69.026113.
//! - M. E. J. Newman (2004), "Analysis of weighted networks", *Physical Review E* 70, 056131,
//!   doi:10.1103/PhysRevE.70.056131.

use marketing::{ets, logistic, networks};
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

#[path = "support/law_checks.rs"]
mod law_checks;
#[path = "support/property_config.rs"]
mod property_config;
use law_checks::{EPS, Rng, ascending, close, same, seed, shuffled, two};
use property_config::{CASES, config};

/// One of the six additive ETS forms with valid parameters, a valid initial state and a series.
#[derive(Debug, Clone)]
struct EtsCase {
    model: ets::Model,
    parameters: ets::Parameters,
    initial: ets::State,
    y: Vec<f64>,
}

fn ets_case(lengths: std::ops::Range<usize>) -> impl Strategy<Value = EtsCase> {
    (
        (0usize..3, prop::option::of(2usize..=4)),
        (0.0f64..=1., 0.0f64..=1., 0.0f64..=1., 0.5f64..=1.),
        (-50.0f64..50., -5.0f64..5., vec(-10.0f64..10., 4), 0usize..4),
        vec(-100.0f64..100., lengths),
    )
        .prop_map(
            |(
                (trend, period),
                (alpha, trend_share, season_share, phi),
                (level, slope, seasons, phase),
                y,
            )| {
                let trend = [
                    ets::Trend::None,
                    ets::Trend::Additive,
                    ets::Trend::DampedAdditive,
                ][trend];
                let model = ets::Model {
                    trend,
                    seasonal_period: period,
                };
                let has_trend = trend != ets::Trend::None;
                let parameters = ets::Parameters {
                    alpha,
                    beta: has_trend.then_some(trend_share * alpha),
                    gamma: period.map(|_| season_share * (1. - alpha)),
                    phi: (trend == ets::Trend::DampedAdditive).then_some(phi),
                };
                let initial = ets::State {
                    level,
                    trend: has_trend.then_some(slope),
                    seasons: period.map_or_else(Vec::new, |m| seasons[..m].to_vec()),
                    phase: period.map_or(0, |m| phase % m),
                };
                EtsCase {
                    model,
                    parameters,
                    initial,
                    y,
                }
            },
        )
}

/// The initial state in a new unit `k` and origin `d`: the level moves, trend and seasons scale.
fn transformed_state(state: &ets::State, k: f64, d: f64) -> ets::State {
    ets::State {
        level: k * state.level + d,
        trend: state.trend.map(|t| k * t),
        seasons: state.seasons.iter().map(|s| k * s).collect(),
        phase: state.phase,
    }
}

/// The largest magnitude a filter run handles: series, states, one-step fits and forecasts.
fn magnitude(filter: &ets::Filter, y: &[f64], initial: &ets::State) -> f64 {
    let states = filter
        .updates()
        .iter()
        .flat_map(|u| [u.level, u.trend.unwrap_or(0.), u.season.unwrap_or(0.)]);
    y.iter()
        .copied()
        .chain(filter.fitted().iter().copied())
        .chain(states)
        .chain([initial.level, initial.trend.unwrap_or(0.)])
        .chain(initial.seasons.iter().copied())
        .fold(0., |m: f64, v| m.max(v.abs()))
}

/// The starting points of `fit_smoothing`, decoded as its documentation describes: the
/// normalized coordinates are mapped into the admissible smoothing domain in the order alpha,
/// trend share, seasonal share, damping.
fn ets_starts(model: ets::Model) -> Vec<ets::Parameters> {
    const EDGE: f64 = 1e-4;
    let range = 1. - 2. * EDGE;
    let has_trend = model.trend != ets::Trend::None;
    [
        [0.2, 0.1, 0.1, 0.5],
        [0.5, 0.3, 0.3, 0.7],
        [0.8, 0.7, 0.5, 0.2],
        [0.35, 0.8, 0.8, 0.8],
    ]
    .into_iter()
    .map(|z| {
        let alpha = EDGE + range * z[0];
        let mut i = 1;
        let beta = has_trend.then(|| {
            i += 1;
            alpha * (EDGE + range * z[i - 1])
        });
        let gamma = model.seasonal_period.map(|_| {
            i += 1;
            (1. - alpha) * (EDGE + range * z[i - 1])
        });
        let phi = (model.trend == ets::Trend::DampedAdditive).then(|| 0.8 + 0.18 * z[i]);
        ets::Parameters {
            alpha,
            beta,
            gamma,
            phi,
        }
    })
    .collect()
}

proptest! {
    #![proptest_config(config(CASES))]

    /// The additive ETS recursions (Hyndman, Koehler, Snyder and Grose 2002) are linear, so the
    /// series `k y + d` with level `k l + d` and trend and seasons times `k` gives one-step fits,
    /// levels and forecasts `k * old + d`, innovations, trends and seasons `k * old`, the SSE and
    /// variance `k^2 * old` and the Gaussian log likelihood `old - n ln k`; model, parameters and
    /// phases stay. Derived here by substitution into one step and induction. Each run rounds a
    /// few times per step on values of the run's largest magnitude `M`, so the tolerance is
    /// `64 (n + 1) EPS M`. A power-of-two unit scales every rounded operation exactly.
    #[test]
    fn law_ets_filter_follows_the_unit_and_origin(
        case in ets_case(1..30), k in 0.01f64..100., d in -1e3f64..1e3, power in -20i32..=20,
    ) {
        let EtsCase { model, parameters, initial, y } = case;
        prop_assert!(model.validate().is_ok() && parameters.validate(model).is_ok() && initial.validate(model).is_ok());
        let base = ets::filter(&y, model, parameters, &initial)?;
        prop_assert_eq!(base.model(), model);
        prop_assert_eq!(base.parameters(), parameters);
        let n = y.len();
        for (unit, origin, exact) in [(k, d, false), (two(power), 0., true)] {
            let changed_y: Vec<f64> = y.iter().map(|v| unit * v + origin).collect();
            let changed_initial = transformed_state(&initial, unit, origin);
            let changed = ets::filter(&changed_y, model, parameters, &changed_initial)?;
            let tolerance = 64. * (n + 1) as f64 * EPS * magnitude(&changed, &changed_y, &changed_initial)
                .max(unit * magnitude(&base, &y, &initial));
            let check = |actual: f64, expected: f64| -> Result<(), TestCaseError> {
                if exact { same(actual, expected) } else { close(actual, expected, 0., tolerance) }
            };
            for (a, e) in changed.fitted().iter().zip(base.fitted()) {
                check(*a, unit * e + origin)?;
            }
            for (a, e) in changed.residuals().iter().zip(base.residuals()) {
                check(*a, unit * e)?;
            }
            for (a, e) in changed.updates().iter().zip(base.updates()) {
                check(a.level, unit * e.level + origin)?;
                check(a.trend.unwrap_or(0.), unit * e.trend.unwrap_or(0.))?;
                check(a.season.unwrap_or(0.), unit * e.season.unwrap_or(0.))?;
                prop_assert_eq!(a.phase, e.phase);
            }
            let (a, e) = (changed.final_state(), transformed_state(base.final_state(), unit, origin));
            check(a.level, e.level)?;
            check(a.trend.unwrap_or(0.), e.trend.unwrap_or(0.))?;
            for (x, y) in a.seasons.iter().zip(&e.seasons) {
                check(*x, *y)?;
            }
            prop_assert_eq!(a.phase, e.phase);
            for (a, e) in changed.forecast(8)?.iter().zip(base.forecast(8)?) {
                check(*a, unit * e + origin)?;
            }
            let largest = changed.residuals().iter().fold(0., |m: f64, v| m.max(v.abs()));
            let sse_tolerance = 2. * n as f64 * tolerance * (largest + tolerance) + 4. * n as f64 * EPS * changed.sse();
            if exact {
                same(changed.sse(), unit * unit * base.sse())?;
                same(changed.innovation_variance(), unit * unit * base.innovation_variance())?;
            } else {
                close(changed.sse(), unit * unit * base.sse(), 0., sse_tolerance)?;
                close(changed.innovation_variance(), unit * unit * base.innovation_variance(), 0., sse_tolerance / n as f64)?;
            }
            match (changed.log_likelihood(), base.log_likelihood()) {
                (Some(a), Some(e)) if sse_tolerance < 1e-3 * changed.sse() => close(a, e - n as f64 * unit.ln(), 0.,
                    n as f64 * sse_tolerance / changed.sse() + 1e-12 * (1. + e.abs()))?,
                (None, None) | (Some(_), Some(_)) => {}
                (a, e) => prop_assert!(!exact, "log likelihood {a:?} against {e:?}"),
            }
        }
    }

    /// Filtering is causal and restartable: a forecast over a longer horizon extends the shorter
    /// one, the filter's own forecast is the forecast from its final state, and filtering two
    /// chunks, the second from the final state of the first, gives the one-pass fits bit for bit.
    #[test]
    fn law_ets_horizons_and_chunks_agree(
        case in ets_case(2..30), split in any::<prop::sample::Index>(), (first, second) in (0usize..12, 0usize..12),
    ) {
        let EtsCase { model, parameters, initial, y } = case;
        let full = ets::filter(&y, model, parameters, &initial)?;
        let long = full.forecast(first + second)?;
        prop_assert_eq!(&long[..first], &full.forecast(first)?[..]);
        prop_assert_eq!(&long, &ets::forecast(model, parameters, full.final_state(), first + second)?);
        let split = 1 + split.index(y.len() - 1);
        let head = ets::filter(&y[..split], model, parameters, &initial)?;
        let tail = ets::filter(&y[split..], model, parameters, head.final_state())?;
        let stitched: Vec<f64> = head.fitted().iter().chain(tail.fitted()).copied().collect();
        prop_assert_eq!(&stitched[..], full.fitted());
        prop_assert_eq!(tail.final_state(), full.final_state());
    }
}

proptest! {
    #![proptest_config(config(128))]

    /// `fit_smoothing` normalizes the series and the initial state by their largest magnitude
    /// before its search, so a power-of-two unit leaves the search unchanged: the parameters,
    /// coordinates, termination, evaluation count and qualification keep their bits and the SSE
    /// scales by the square of the unit. The search keeps the best of four start points, so its
    /// SSE is at most the SSE at each. A qualified fit stays qualified when the data change unit
    /// and origin, at the same SSE in the new unit.
    #[test]
    fn law_ets_fit_follows_the_unit_and_beats_its_starts(
        case in ets_case(12..30), power in -20i32..=20, k in 0.1f64..10., d in -100.0f64..100.,
    ) {
        let EtsCase { model, initial, y, .. } = case;
        let options = ets::FitOptions::default();
        let fit = ets::fit_smoothing(&y, model, &initial, options)?;
        let scaled_y: Vec<f64> = y.iter().map(|v| two(power) * v).collect();
        let scaled = ets::fit_smoothing(&scaled_y, model, &transformed_state(&initial, two(power), 0.), options)?;
        prop_assert_eq!(scaled.parameters(), fit.parameters());
        let (a, e) = (scaled.diagnostics(), fit.diagnostics());
        prop_assert_eq!(&a.coordinates, &e.coordinates);
        prop_assert_eq!(a.termination, e.termination);
        prop_assert_eq!(a.evaluations, e.evaluations);
        prop_assert_eq!(&a.bound_limited, &e.bound_limited);
        prop_assert_eq!(&a.reasons, &e.reasons);
        prop_assert_eq!(a.successful(), e.successful());
        same(scaled.filter().sse(), two(2 * power) * fit.filter().sse())?;
        close(a.mean_negative_log_likelihood, e.mean_negative_log_likelihood + f64::from(power) * std::f64::consts::LN_2,
            0., 1e-12 * (1. + e.mean_negative_log_likelihood.abs()))?;

        for start in ets_starts(model) {
            let at_start = ets::filter(&y, model, start, &initial)?.sse();
            prop_assert!(fit.filter().sse() <= at_start * (1. + 1e-10), "fit {:e} above start {:e}", fit.filter().sse(), at_start);
        }
        if e.successful() {
            let moved_y: Vec<f64> = y.iter().map(|v| k * v + d).collect();
            let moved = ets::fit_smoothing(&moved_y, model, &transformed_state(&initial, k, d), options)?;
            prop_assert!(moved.diagnostics().successful(), "the moved data lost a qualified fit: {:?}", moved.diagnostics().reasons);
            // Named allowances, not derived bounds: both fits stop at a simplex spread below
            // `1e-9` and pass the score limit `1e-6` of qualification, on SSE surfaces that are
            // equal up to the factor `k^2`; how far apart that leaves two stationary points
            // depends on the curvature of the surface. SSE at `1e-6` relative: largest share used
            // at the nine seeds `5.1e-10`. Forecasts at `1e-3 k max|y|`: largest share used
            // `5.8e-5`.
            close(moved.filter().sse(), k * k * fit.filter().sse(), 1e-6, 0.)?;
            let (a, e) = (moved.forecast(4)?, fit.forecast(4)?);
            let spread = y.iter().fold(0., |m: f64, v| m.max(v.abs()));
            for (a, e) in a.iter().zip(&e) {
                close(*a, k * e + d, 0., 1e-3 * k * spread)?;
            }
        }
    }
}

/// A logistic data set drawn from `seed`: one or two numeric predictors with two decimals and
/// outcomes drawn from a logistic model, with the platform-independent `exp` of the support file.
fn logistic_data(seed: u64, rows: usize, second: bool) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
    let mut rng = Rng::new(seed);
    let (b0, b1, b2) = (
        rng.uniform() * 2. - 1.,
        rng.uniform() * 3. - 1.5,
        rng.uniform() * 3. - 1.5,
    );
    let mut draw = || ((rng.uniform() * 1000.).floor() - 500.) / 100.;
    let first: Vec<f64> = (0..rows).map(|_| draw()).collect();
    let other: Vec<f64> = (0..rows)
        .map(|_| if second { draw() } else { 0. })
        .collect();
    let outcomes = first
        .iter()
        .zip(&other)
        .map(|(x, z)| rng.uniform() < 1. / (1. + law_checks::exp(-(b0 + b1 * x + b2 * z))))
        .collect();
    (first, other, outcomes)
}

fn logistic_fit(
    first: &[f64],
    other: &[f64],
    outcomes: &[bool],
    second: bool,
) -> Result<(logistic::Fit, logistic::Prepared), marketing::Error> {
    let first: Vec<Option<f64>> = first.iter().copied().map(Some).collect();
    let other: Vec<Option<f64>> = other.iter().copied().map(Some).collect();
    let outcomes: Vec<Option<bool>> = outcomes.iter().copied().map(Some).collect();
    let mut columns = vec![logistic::Column {
        name: "x",
        data: logistic::Data::Numeric(&first),
    }];
    if second {
        columns.push(logistic::Column {
            name: "z",
            data: logistic::Data::Numeric(&other),
        });
    }
    let prepared = logistic::prepare(&columns, &outcomes)?;
    Ok((logistic::fit(&prepared)?, prepared))
}

fn probabilities(fit: &logistic::Fit) -> Vec<f64> {
    fit.predictions
        .iter()
        .map(|p| p.unwrap_or(f64::NAN))
        .collect()
}

proptest! {
    #![proptest_config(config(256))]

    /// Logistic regression under a change of unit `k` and origin `d` of a predictor: the linear
    /// predictor is unchanged when the slope becomes `slope / k` and the intercept
    /// `intercept - d slope / k`, so the maximum likelihood fit has those coefficients, the
    /// standard error of the slope divided by `k`, the same Wald statistic and odds ratio of
    /// `exp(slope / k)`, and every fitted probability and likelihood unchanged. Derived here from
    /// the invariance of the likelihood. The fit stops after a full Newton step below `1e-8` on
    /// the standardized scale, so its coefficients lie far within `1e-6` standard errors of the
    /// maximum. The fit standardizes each column, so a power-of-two unit changes no bit of the
    /// intercept, the probabilities or the likelihood and scales the slope exactly.
    #[test]
    fn law_logistic_fit_follows_the_unit_and_origin_of_a_predictor(
        seed in seed(), rows in 15usize..40, second in any::<bool>(), k in 0.01f64..100.,
        d in -1e3f64..1e3, power in -10i32..=10,
    ) {
        let (first, other, outcomes) = logistic_data(seed, rows, second);
        let Ok((base, prepared)) = logistic_fit(&first, &other, &outcomes, second) else {
            return Ok(());
        };
        prop_assert_eq!(prepared.design().len(), rows);
        prop_assert_eq!(prepared.terms().len(), base.coefficients.len());
        prop_assert_eq!(prepared.outcomes(), &outcomes[..]);
        prop_assert_eq!(prepared.valid_indices(), &(0..rows).collect::<Vec<_>>()[..]);
        prop_assert_eq!(prepared.original_rows(), rows);
        prop_assert_eq!(prepared.definitions(), &base.preparation[..]);

        let moved: Vec<f64> = first.iter().map(|x| k * x + d).collect();
        let (changed, _) = logistic_fit(&moved, &other, &outcomes, second)?;
        let (b, c) = (&base.coefficients, &changed.coefficients);
        let slope_error = b[1].std_error;
        close(k * c[1].coefficient, b[1].coefficient, 0., 1e-6 * slope_error)?;
        close(c[0].coefficient, b[0].coefficient - d * b[1].coefficient / k, 0.,
            1e-6 * (b[0].std_error + d.abs() * slope_error / k))?;
        close(k * c[1].std_error, slope_error, 1e-6, 0.)?;
        // The Wald statistic is `(coefficient / standard error)^2` of the standardized fit, which
        // the moved predictor changes only by the rounding of its standardization. `1e-5`
        // relative plus `1e-9` is a named allowance, largest share used at the nine seeds `7.3e-8`.
        close(c[1].wald, b[1].wald, 1e-5, 1e-9)?;
        if let (Some(x), Some(y)) = (c[1].odds_ratio, b[1].odds_ratio) {
            close(x.ln() * k, y.ln(), 0., 1e-6 * slope_error)?;
        }
        if second {
            close(c[2].coefficient, b[2].coefficient, 0., 1e-6 * b[2].std_error)?;
        }
        // Probabilities at `1e-9`: Newton converges quadratically, so after a full step below
        // `1e-8` the coefficients on the standardized scale sit at the maximum up to rounding. A
        // probability moves by at most a quarter of the change in its linear predictor, whose
        // standardized entries are below `sqrt(n) < 6.4`, so what remains is the rounding of the
        // moved predictor. Named allowance, largest share used at the nine seeds `3.3e-5`. The
        // likelihood at `1e-10` relative is a named allowance for a sum of at most 39 such terms,
        // largest share used `5.9e-4`. The null likelihood keeps its bits, so the likelihood-ratio
        // statistic `2 (LL - LL0)` moves by at most `2e-10 |LL|`, within its `1e-9 (1 + |LL|)`;
        // largest share used `7.4e-5`.
        for (x, y) in probabilities(&changed).into_iter().zip(probabilities(&base)) {
            close(x, y, 0., 1e-9)?;
        }
        close(changed.log_likelihood, base.log_likelihood, 1e-10, 0.)?;
        same(changed.null_log_likelihood, base.null_log_likelihood)?;
        close(changed.lr_statistic, base.lr_statistic, 0., 1e-9 * (1. + base.log_likelihood.abs()))?;
        prop_assert_eq!(changed.lr_df, base.lr_df);
        same(changed.base_rate, base.base_rate)?;

        let scaled: Vec<f64> = first.iter().map(|x| two(power) * x).collect();
        let (exact, _) = logistic_fit(&scaled, &other, &outcomes, second)?;
        same(exact.coefficients[0].coefficient, b[0].coefficient)?;
        same(two(power) * exact.coefficients[1].coefficient, b[1].coefficient)?;
        for (x, y) in probabilities(&exact).into_iter().zip(probabilities(&base)) {
            same(x, y)?;
        }
        same(exact.log_likelihood, base.log_likelihood)?;
    }

    /// The likelihood of a logistic model is a sum over rows, so reordering the rows reorders the
    /// fitted probabilities and keeps the coefficients, and `w` copies of every row keep the
    /// coefficients, multiply both likelihoods by `w` and divide the standard errors by the
    /// square root of `w`. The fit starts from the null model of the intercept, and the
    /// intercept-only model is nested in it, so its likelihood is at least the null likelihood,
    /// which is at least `-n ln 2`. Probabilities lie in `[0, 1]`, `predict` on the prepared
    /// design reproduces them, and `classify` is the strict comparison with the cutoff.
    #[test]
    fn law_logistic_fit_ignores_row_order_and_replication(
        seed in seed(), rows in 15usize..40, second in any::<bool>(), copies in 2usize..=4,
        cutoff in 0.0f64..=1.,
    ) {
        let (first, other, outcomes) = logistic_data(seed, rows, second);
        let Ok((base, prepared)) = logistic_fit(&first, &other, &outcomes, second) else {
            return Ok(());
        };
        let n = rows as f64;
        prop_assert!(base.log_likelihood >= base.null_log_likelihood - 1e-12 * n);
        prop_assert!(base.null_log_likelihood >= -n * std::f64::consts::LN_2 - 1e-12 * n);
        same(base.minus_two_log_likelihood, -2. * base.log_likelihood)?;
        prop_assert_eq!(base.observations, rows);
        let coefficients: Vec<f64> = base.coefficients.iter().map(|c| c.coefficient).collect();
        let replayed = logistic::predict(&coefficients, prepared.design())?;
        for (x, y) in replayed.iter().zip(probabilities(&base)) {
            prop_assert!((0. ..=1.).contains(x) && (0. ..=1.).contains(&y));
            close(*x, y, 0., 1e-12)?;
        }
        let decisions = logistic::classify(&base.predictions, cutoff)?;
        for (decision, p) in decisions.iter().zip(&base.predictions) {
            prop_assert_eq!(*decision, p.map(|p| p > cutoff));
        }

        let order = shuffled(seed, rows);
        let pick = |values: &[f64]| order.iter().map(|&i| values[i]).collect::<Vec<f64>>();
        let picked_outcomes: Vec<bool> = order.iter().map(|&i| outcomes[i]).collect();
        let (reordered, _) = logistic_fit(&pick(&first), &pick(&other), &picked_outcomes, second)?;
        for (x, y) in reordered.coefficients.iter().zip(&base.coefficients) {
            close(x.coefficient, y.coefficient, 0., 1e-6 * y.std_error)?;
            close(x.std_error, y.std_error, 1e-6, 0.)?;
        }
        // As in the law above, probabilities at `1e-9` and likelihoods at `1e-10` relative are
        // named allowances, here for fits that differ only in the order of their sums. Largest
        // shares used at the nine seeds: `3.2e-6` (reordered probabilities), `1.9e-5` (reordered
        // likelihood), `3.4e-5` (likelihood of the copies).
        let base_probabilities = probabilities(&base);
        for (position, &i) in order.iter().enumerate() {
            close(reordered.predictions[position].unwrap_or(f64::NAN), base_probabilities[i], 0., 1e-9)?;
        }
        close(reordered.log_likelihood, base.log_likelihood, 1e-10, 0.)?;

        let repeat = |values: &[f64]| values.repeat(copies);
        let (replicated, _) = logistic_fit(&repeat(&first), &repeat(&other), &outcomes.repeat(copies), second)?;
        let w = copies as f64;
        for (x, y) in replicated.coefficients.iter().zip(&base.coefficients) {
            close(x.coefficient, y.coefficient, 0., 1e-6 * y.std_error)?;
            close(x.std_error * w.sqrt(), y.std_error, 1e-6, 0.)?;
        }
        close(replicated.log_likelihood, w * base.log_likelihood, 1e-10, 0.)?;
        close(replicated.null_log_likelihood, w * base.null_log_likelihood, 1e-12, 0.)?;
        prop_assert_eq!(replicated.observations, copies * rows);
    }
}

proptest! {
    #![proptest_config(config(CASES))]

    /// `predict` is the logistic function of the linear predictor, so moving a predictor's origin
    /// by `d` and the intercept by `-slope d` leaves every probability unchanged, and the
    /// decisions of `classify` with it. The rounding of the moved inputs and of the dot product is
    /// a few units in the last place of the terms, and the logistic function's slope is at most
    /// one quarter.
    #[test]
    fn law_logistic_predictions_ignore_a_compensated_origin(
        intercept in -3.0f64..3., slope in -5.0f64..5., xs in vec(-10.0f64..10., 1..20),
        d in -1e3f64..1e3, cutoff in 0.0f64..=1.,
    ) {
        let design: Vec<Vec<f64>> = xs.iter().map(|&x| vec![1., x]).collect();
        let moved: Vec<Vec<f64>> = xs.iter().map(|&x| vec![1., x + d]).collect();
        let base = logistic::predict(&[intercept, slope], &design)?;
        let changed = logistic::predict(&[intercept - slope * d, slope], &moved)?;
        for ((a, b), x) in changed.iter().zip(&base).zip(&xs) {
            close(*a, *b, 0., 4. * EPS * (1. + intercept.abs() + slope.abs() * (d.abs() + x.abs())))?;
            prop_assert!((0. ..=1.).contains(a));
        }
        let known: Vec<Option<f64>> = base.iter().copied().map(Some).collect();
        let decisions = logistic::classify(&known, cutoff)?;
        for (decision, p) in decisions.iter().zip(&base) {
            prop_assert_eq!(*decision, Some(*p > cutoff));
        }
    }
}

/// A small weighted graph: node identifiers, distinct undirected edges and positive weights.
#[derive(Debug, Clone)]
struct GraphCase {
    nodes: Vec<u32>,
    edges: Vec<networks::Edge>,
    labels: Vec<usize>,
}

fn graph_case() -> impl Strategy<Value = GraphCase> {
    (2usize..12).prop_flat_map(|n| {
        (
            vec((0..n, 0..n, 0.1f64..10.), 1..30),
            vec(0..n, n),
            0u32..100,
        )
            .prop_map(move |(pairs, labels, base)| {
                let nodes: Vec<u32> = (0..n as u32).map(|i| base + 5 * i).collect();
                let mut seen = std::collections::BTreeSet::new();
                let mut edges = Vec::new();
                for (u, v, w) in pairs {
                    if u != v && seen.insert((u.min(v), u.max(v))) {
                        edges.push(networks::Edge::new(nodes[u], nodes[v], w));
                    }
                }
                if edges.is_empty() {
                    edges.push(networks::Edge::new(nodes[0], nodes[1], 1.));
                }
                GraphCase {
                    nodes,
                    edges,
                    labels,
                }
            })
    })
}

fn partition_of(nodes: &[u32], labels: &[usize]) -> Vec<Vec<u32>> {
    let mut groups: std::collections::BTreeMap<usize, Vec<u32>> = std::collections::BTreeMap::new();
    for (&node, &label) in nodes.iter().zip(labels) {
        groups.entry(label).or_default().push(node);
    }
    groups.into_values().collect()
}

proptest! {
    #![proptest_config(config(CASES))]

    /// `Graph::new` sorts the nodes and the edges and orients every edge from its smaller end, so
    /// the order of the nodes, the order of the edges and the direction of each edge change no
    /// bit of the graph, of its modularity or of either community search.
    #[test]
    fn law_network_graph_ignores_input_order(
        case in graph_case(), order_seed in seed(), resolution in 0.25f64..4.,
    ) {
        let graph = networks::Graph::new(&case.nodes, &case.edges)?;
        let node_order = shuffled(order_seed, case.nodes.len());
        let edge_order = shuffled(order_seed.rotate_left(7), case.edges.len());
        let nodes: Vec<u32> = node_order.iter().map(|&i| case.nodes[i]).collect();
        let edges: Vec<networks::Edge> = edge_order.iter()
            .map(|&i| { let e = case.edges[i]; if i % 2 == 0 { networks::Edge::new(e.v, e.u, e.weight) } else { e } })
            .collect();
        let other = networks::Graph::new(&nodes, &edges)?;
        prop_assert_eq!(&other, &graph);
        let partition = partition_of(&case.nodes, &case.labels);
        same(networks::modularity(&other, &partition, resolution)?, networks::modularity(&graph, &partition, resolution)?)?;
        let mut settings = networks::GreedySettings::default();
        settings.resolution = resolution;
        prop_assert_eq!(networks::greedy(&other, settings)?, networks::greedy(&graph, settings)?);
        let mut shuffled_visits = networks::LouvainSettings::default();
        shuffled_visits.resolution = resolution;
        prop_assert_eq!(networks::louvain(&other, shuffled_visits)?, networks::louvain(&graph, shuffled_visits)?);
    }

    /// Modularity `sum over communities of L/m - gamma (K/(2m))^2` (Newman and Girvan 2004;
    /// Newman 2004) is homogeneous of degree zero in the edge weights. The crate divides every
    /// weight by the total before any other step, and a power-of-two factor passes through every
    /// rounded operation, so it changes no bit of a modularity or a community search, and scales
    /// degrees and total weight exactly. Any other factor keeps modularity within a few roundings
    /// per edge of the normalized weights.
    #[test]
    fn law_network_weight_unit_cancels(
        case in graph_case(), power in -20i32..=20, k in 1e-3f64..1e3, resolution in 0.25f64..4.,
    ) {
        let graph = networks::Graph::new(&case.nodes, &case.edges)?;
        let scale = |factor: f64| case.edges.iter()
            .map(|e| networks::Edge::new(e.u, e.v, factor * e.weight)).collect::<Vec<_>>();
        let exact = networks::Graph::new(&case.nodes, &scale(two(power)))?;
        prop_assert_eq!(exact.nodes(), graph.nodes());
        same(exact.total_weight(), two(power) * graph.total_weight())?;
        for (a, b) in exact.degrees().iter().zip(graph.degrees()) {
            same(*a, two(power) * b)?;
        }
        for (a, b) in exact.edges().iter().zip(graph.edges()) {
            prop_assert_eq!((a.u, a.v), (b.u, b.v));
            same(a.weight, two(power) * b.weight)?;
        }
        for &node in graph.nodes() {
            let (a, b) = (exact.neighbors(node).unwrap_or(&[]), graph.neighbors(node).unwrap_or(&[]));
            prop_assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                prop_assert_eq!(x.node, y.node);
                same(x.weight, two(power) * y.weight)?;
            }
        }
        let partition = partition_of(&case.nodes, &case.labels);
        let q = networks::modularity(&graph, &partition, resolution)?;
        same(networks::modularity(&exact, &partition, resolution)?, q)?;
        let mut settings = networks::GreedySettings::default();
        settings.resolution = resolution;
        prop_assert_eq!(networks::greedy(&exact, settings)?, networks::greedy(&graph, settings)?);
        prop_assert_eq!(networks::louvain(&exact, ascending(resolution))?, networks::louvain(&graph, ascending(resolution))?);

        let general = networks::Graph::new(&case.nodes, &scale(k))?;
        let edges = graph.edges().len() as f64;
        close(networks::modularity(&general, &partition, resolution)?, q, 0., 8. * (edges + 4.) * EPS * (1. + resolution))?;
    }

    /// A positive change of the weight unit keeps every modularity gain's sign in exact
    /// arithmetic, so both searches return the same communities. Checked on weights and
    /// resolutions drawn from continuous ranges, where an exact tie between different moves, or a
    /// gain of exactly zero, occurs with probability zero. Such ties do occur on other inputs: a
    /// star at resolution exactly 2 gains exactly zero from merging its centre with any leaf, for
    /// any weights.
    #[test]
    fn law_network_communities_ignore_the_weight_unit(
        case in graph_case(), k in 1e-3f64..1e3, resolution in 0.25f64..4.,
    ) {
        let graph = networks::Graph::new(&case.nodes, &case.edges)?;
        let scaled: Vec<networks::Edge> = case.edges.iter().map(|e| networks::Edge::new(e.u, e.v, k * e.weight)).collect();
        let general = networks::Graph::new(&case.nodes, &scaled)?;
        let mut settings = networks::GreedySettings::default();
        settings.resolution = resolution;
        prop_assert_eq!(networks::greedy(&general, settings)?.partition, networks::greedy(&graph, settings)?.partition);
        prop_assert_eq!(networks::louvain(&general, ascending(resolution))?.partition,
            networks::louvain(&graph, ascending(resolution))?.partition);
    }

    /// Renaming the nodes by an increasing map keeps their order, which is all the searches and
    /// their tie rules see, so every partition is renamed and every modularity keeps its bits.
    #[test]
    fn law_network_increasing_renaming_renames_the_communities(
        case in graph_case(), stretch in 1u32..1000, shift in 0u32..1_000_000, resolution in 0.25f64..4.,
    ) {
        let rename = |node: u32| stretch * node + shift;
        let graph = networks::Graph::new(&case.nodes, &case.edges)?;
        let nodes: Vec<u32> = case.nodes.iter().map(|&n| rename(n)).collect();
        let edges: Vec<networks::Edge> = case.edges.iter().map(|e| networks::Edge::new(rename(e.u), rename(e.v), e.weight)).collect();
        let renamed = networks::Graph::new(&nodes, &edges)?;
        let map = |partition: &[Vec<u32>]| partition.iter().map(|g| g.iter().map(|&n| rename(n)).collect()).collect::<Vec<Vec<u32>>>();
        let partition = partition_of(&case.nodes, &case.labels);
        same(networks::modularity(&renamed, &map(&partition), resolution)?, networks::modularity(&graph, &partition, resolution)?)?;
        let mut settings = networks::GreedySettings::default();
        settings.resolution = resolution;
        let (a, b) = (networks::greedy(&renamed, settings)?, networks::greedy(&graph, settings)?);
        prop_assert_eq!(a.partition, map(&b.partition));
        same(a.modularity, b.modularity)?;
        let (a, b) = (networks::louvain(&renamed, ascending(resolution))?, networks::louvain(&graph, ascending(resolution))?);
        prop_assert_eq!(a.partition, map(&b.partition));
        same(a.modularity, b.modularity)?;
    }

    /// Greedy merging accepts only merges of nonnegative gain and Louvain only moves of positive
    /// gain, so neither ends below the modularity of the singletons it starts from, and Louvain's
    /// levels never lose modularity. Every reported modularity is the modularity of its partition,
    /// which covers each node once, and any modularity lies between `-gamma` and 1.
    #[test]
    fn law_network_searches_never_end_below_their_start(case in graph_case(), resolution in 0.25f64..4.) {
        let graph = networks::Graph::new(&case.nodes, &case.edges)?;
        let tolerance = 8. * (graph.edges().len() as f64 + 4.) * EPS * (1. + resolution);
        let singletons: Vec<Vec<u32>> = graph.nodes().iter().map(|&n| vec![n]).collect();
        let start = networks::modularity(&graph, &singletons, resolution)?;
        let check = |partition: &[Vec<u32>], reported: f64| -> Result<(), TestCaseError> {
            let mut members: Vec<u32> = partition.iter().flatten().copied().collect();
            members.sort_unstable();
            prop_assert_eq!(&members[..], graph.nodes());
            close(reported, networks::modularity(&graph, partition, resolution)?, 0., tolerance)?;
            prop_assert!(reported >= start - tolerance && reported <= 1. + tolerance && reported >= -resolution - tolerance);
            Ok(())
        };
        let mut greedy_settings = networks::GreedySettings::default();
        greedy_settings.resolution = resolution;
        let greedy = networks::greedy(&graph, greedy_settings)?;
        check(&greedy.partition, greedy.modularity)?;
        let mut shuffled_settings = networks::LouvainSettings::default();
        shuffled_settings.resolution = resolution;
        for settings in [ascending(resolution), shuffled_settings] {
            let result = networks::louvain(&graph, settings)?;
            check(&result.partition, result.modularity)?;
            close(result.levels[0].starting_modularity, start, 0., tolerance)?;
            let mut previous = start;
            for level in &result.levels {
                prop_assert!(level.modularity >= previous - tolerance);
                prop_assert!(level.modularity >= level.starting_modularity - tolerance);
                previous = level.modularity;
            }
        }
        let q = networks::modularity(&graph, &partition_of(&case.nodes, &case.labels), resolution)?;
        prop_assert!((-resolution - tolerance..=1. + tolerance).contains(&q));
    }

    /// Each post counts once for a term or a pair. Repeating every post `r` times and multiplying
    /// both thresholds by `r` keeps every filter decision, so terms, identifiers and distinct
    /// counts stay, and every post count, pair count, edge weight and post total is multiplied by
    /// `r`. Derived here by summing the per-post indicators.
    #[test]
    fn law_network_repeated_posts_scale_every_count(
        records in vec(vec(0usize..5, 0..9), 1..16), repeats in 1u64..=5,
        (term_threshold, pair_threshold) in (1u64..4, 1u64..4), keep in any::<bool>(),
    ) {
        let vocabulary = ["ad", "brand", "coffee", "deal", "email"];
        let tokens: Vec<Vec<&str>> = records.iter().map(|row| row.iter().map(|&i| vocabulary[i]).collect()).collect();
        let posts: Vec<&[&str]> = tokens.iter().map(Vec::as_slice).collect();
        let repeated: Vec<&[&str]> = posts.iter().copied().cycle().take(posts.len() * repeats as usize).collect();
        let isolates = if keep { networks::Isolates::Retain } else { networks::Isolates::Drop };
        let mut settings = networks::BuildSettings::default();
        settings.min_term_posts = term_threshold;
        settings.min_pair_posts = pair_threshold;
        settings.isolates = isolates;
        let mut scaled_settings = networks::BuildSettings::default();
        scaled_settings.min_term_posts = repeats * term_threshold;
        scaled_settings.min_pair_posts = repeats * pair_threshold;
        scaled_settings.isolates = isolates;
        let (Ok(base), Ok(more)) = (networks::build(&posts, settings), networks::build(&repeated, scaled_settings)) else {
            prop_assert_eq!(networks::build(&posts, settings).is_ok(), networks::build(&repeated, scaled_settings).is_ok());
            return Ok(());
        };
        prop_assert_eq!(base.terms.len(), more.terms.len());
        for (a, b) in more.terms.iter().zip(&base.terms) {
            prop_assert_eq!((a.node, &a.token, a.post_count), (b.node, &b.token, repeats * b.post_count));
        }
        prop_assert_eq!(base.pairs.len(), more.pairs.len());
        for (a, b) in more.pairs.iter().zip(&base.pairs) {
            prop_assert_eq!((a.u, a.v, a.post_count), (b.u, b.v, repeats * b.post_count));
        }
        prop_assert_eq!(more.graph.nodes(), base.graph.nodes());
        for (a, b) in more.graph.edges().iter().zip(base.graph.edges()) {
            same(a.weight, repeats as f64 * b.weight)?;
        }
        let r = repeats as usize;
        let (a, b) = (&more.coverage, &base.coverage);
        prop_assert_eq!(
            (a.supplied_posts, a.nonempty_posts, a.retained_term_posts, a.retained_edge_posts, a.pair_expansions),
            (r * b.supplied_posts, r * b.nonempty_posts, r * b.retained_term_posts, r * b.retained_edge_posts, r * b.pair_expansions)
        );
        prop_assert_eq!(
            (a.observed_terms, a.observed_pairs, a.retained_terms, a.retained_pairs),
            (b.observed_terms, b.observed_pairs, b.retained_terms, b.retained_pairs)
        );
    }
}
