// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Regression cases for unit changes, likelihoods, weights and cancellation.
//! Each example records a hard input and the mathematical property that the
//! result must satisfy. Where the published 0.2.2 or 0.3.0 gives a different
//! result on the input, the example says so.
//!
//! Sources cited below by author and year:
//!
//! - Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "Counting Your Customers" the
//!   Easy Way: An Alternative to the Pareto/NBD Model, *Marketing Science* 24(2), 275-284,
//!   doi:10.1287/mksc.1040.0098.
//! - Peter S. Fader and Bruce G. S. Hardie (2007), "How to Project Customer Retention",
//!   *Journal of Interactive Marketing* 21(1), 76-90, doi:10.1002/dir.20074.
//! - Donald G. Morrison and David C. Schmittlein (1980), "Jobs, Strikes, and Wars: Probability
//!   Models for Duration", *Organizational Behavior and Human Performance* 25(2), 224-251,
//!   doi:10.1016/0030-5073(80)90065-3.
//! - Rob J. Hyndman, Anne B. Koehler, Ralph D. Snyder and Simone Grose (2002), "A state space
//!   framework for automatic forecasting using exponential smoothing methods", *International
//!   Journal of Forecasting* 18(3), 439-454, doi:10.1016/S0169-2070(01)00110-8.
//! - M. E. J. Newman and M. Girvan (2004), "Finding and evaluating community structure in
//!   networks", *Physical Review E* 69, 026113, doi:10.1103/PhysRevE.69.026113.
//! - M. E. J. Newman (2004), "Analysis of weighted networks", *Physical Review E* 70, 056131,
//!   doi:10.1103/PhysRevE.70.056131.

use marketing::{bgnbd, ets, exponential_gamma, logistic, networks, sbg};
use proptest::prelude::*;

#[path = "support/law_checks.rs"]
mod law_checks;
#[path = "support/property_config.rs"]
#[allow(dead_code)]
mod property_config;
use law_checks::{EPS, ascending, bgnbd_rows, close, seed, two};
use property_config::config;

// Independently evaluate a kept limit as a mixture of two event densities. The search
// parameters need not describe this model. These generated histories have small counts.
fn limit_log_density(model: bgnbd::LimitModel, h: bgnbd::History) -> f64 {
    use bgnbd::{Dropout, PurchaseRates};
    let n = h.repeat_purchases;
    let density = |t: f64| match model.purchase {
        PurchaseRates::Common { rate } => rate.powi(n as i32) * (-rate * t).exp(),
        PurchaseRates::Gamma { r, alpha } => {
            let mut v = (-r * (t / alpha).ln_1p()).exp();
            for j in 0..n {
                v *= (r + f64::from(j)) / (alpha + t);
            }
            v
        }
        _ => unreachable!(),
    };
    if n == 0 {
        return density(h.observed_age).ln();
    }
    let survive = |x: u32| match model.dropout {
        Dropout::Never => 1.,
        Dropout::Immediate => {
            if x == 0 {
                1.
            } else {
                0.
            }
        }
        Dropout::Common { p } => (1. - p).powi(x as i32),
        Dropout::Polarized { share } => {
            if x == 0 {
                1.
            } else {
                1. - share
            }
        }
        Dropout::Beta { a, b } => (0..x)
            .map(|j| (b + f64::from(j)) / (a + b + f64::from(j)))
            .product(),
        _ => unreachable!(),
    };
    let alive = survive(n);
    let left = survive(n - 1) - alive;
    (alive * density(h.observed_age) + left * density(h.last_repeat_age)).ln()
}

proptest! {
    #![proptest_config(config(16))]

    /// Check both reported likelihoods against independently scored histories, including
    /// fits that select a limit model in place of the four search parameters.
    #[test]
    fn law_bgnbd_fit_reports_the_likelihood_of_its_parameters(seed in seed(), customers in 30usize..90) {
        let rows = bgnbd_rows(seed, customers);
        let fit = bgnbd::fit(&rows)?;
        let own: f64 = rows.iter().map(|&h| h.weight * bgnbd::log_likelihood(fit.parameters(), h).unwrap_or(f64::NAN)).sum();
        close(fit.search_log_likelihood(), own, 1e-10, 0.)?;
        let selected = match fit.limit_model() {
            None => own,
            Some(model) => rows.iter().map(|&h| h.weight * limit_log_density(model, h)).sum(),
        };
        close(fit.log_likelihood(), selected, 1e-10, 0.)?;
    }
}

/// A converged BG/NBD fit stays converged when the times change unit, even where the
/// corresponding maximum lies well inside the search box.
///
/// In 0.2.2, the fit of the four histories `(0, 0, 76.46, 1)`, `(1, 7.91, 46.43, 3.79)`,
/// `(39, 0.39, 1.54, 1)` and `(25, 1, 1.03, 1)` converges in the original unit and does not when
/// every time is multiplied by 24; the search stops near the upper bound on `b` below a higher
/// interior maximum.
#[test]
fn law_bgnbd_fit_in_hours_keeps_the_fit_in_days() {
    let rows = |unit: f64| {
        [
            (0, 0., 76.46, 1.),
            (1, 7.91, 46.43, 3.79),
            (39, 0.39, 1.54, 1.),
            (25, 1., 1.03, 1.),
        ]
        .map(|(x, tx, t, weight)| bgnbd::History {
            repeat_purchases: x,
            last_repeat_age: unit * tx,
            observed_age: unit * t,
            weight,
        })
    };
    let base = bgnbd::fit(&rows(1.)).expect("fit");
    assert!(base.converged());
    assert!(bgnbd::fit(&rows(24.)).expect("fit").converged());
}

/// In 0.2.2, the fit in weeks of the pooled histories below stops at the lower bound on `a`.
/// Both time units select the no-dropout limit. This is a qualified forecast
/// with no four-parameter covariance. Compare the selected models at equal horizons.
#[test]
fn law_bgnbd_fit_in_weeks_keeps_the_fit_in_days() {
    const HISTORIES: [(u32, f64, f64, f64); 43] = [
        (0, 0., 22.75, 1.),
        (0, 0., 25.5, 1.),
        (0, 0., 29.5, 1.),
        (0, 0., 30.25, 1.),
        (0, 0., 33., 1.),
        (0, 0., 33.25, 1.),
        (0, 0., 38.25, 1.),
        (0, 0., 40.25, 1.),
        (0, 0., 40.75, 1.),
        (0, 0., 44.75, 1.),
        (0, 0., 48.75, 1.),
        (0, 0., 50., 2.),
        (0, 0., 51.25, 1.),
        (0, 0., 51.5, 1.),
        (1, 2.75, 35.5, 1.),
        (1, 5.75, 37.25, 1.),
        (1, 9.25, 41., 1.),
        (1, 10., 43.75, 1.),
        (1, 17.75, 26.75, 1.),
        (1, 20.5, 24.75, 1.),
        (1, 30.25, 32., 1.),
        (1, 37.75, 48.75, 1.),
        (2, 28.25, 41.75, 1.),
        (2, 29.25, 30.75, 1.),
        (2, 39., 43.75, 1.),
        (2, 45.25, 51.25, 1.),
        (3, 5.75, 35.5, 1.),
        (3, 27.75, 39.5, 1.),
        (3, 33.75, 41.5, 1.),
        (3, 36., 44.75, 1.),
        (3, 36.5, 50.25, 1.),
        (3, 42.5, 43.25, 1.),
        (4, 21.75, 31.25, 1.),
        (4, 33.5, 38., 1.),
        (4, 34.5, 40.25, 1.),
        (5, 31.25, 37.5, 1.),
        (6, 34.25, 34.25, 1.),
        (6, 35.5, 36., 1.),
        (6, 46.25, 49., 1.),
        (8, 32., 33.5, 1.),
        (8, 45.75, 48., 1.),
        (9, 44.25, 48.75, 1.),
        (12, 34.75, 36., 1.),
    ];
    let rows = |unit: f64| {
        HISTORIES.map(|(x, tx, t, weight)| bgnbd::History {
            repeat_purchases: x,
            last_repeat_age: unit * tx,
            observed_age: unit * t,
            weight,
        })
    };
    let drawn = bgnbd_rows(3_533_097_078_008_596_362, 44);
    assert_eq!(drawn.len(), HISTORIES.len());
    for (h, &(x, tx, t, weight)) in drawn.iter().zip(&HISTORIES) {
        assert_eq!(
            (
                h.repeat_purchases,
                h.last_repeat_age,
                h.observed_age,
                h.weight
            ),
            (x, tx, t, weight)
        );
    }
    let days = bgnbd::fit(&rows(1.)).expect("fit");
    let weeks = bgnbd::fit(&rows(1. / 7.)).expect("fit");
    for fit in [&days, &weeks] {
        assert_eq!(
            fit.status(),
            marketing::FitStatus::AtModelLimit(marketing::ModelLimit::NoDropout)
        );
        assert!(!fit.converged() && fit.log_covariance().is_none());
    }
    for (d, w) in rows(1.).into_iter().zip(rows(1. / 7.)) {
        let a = days.predict(d, 28.).unwrap();
        let b = weeks.predict(w, 4.).unwrap();
        assert_eq!(a.warning, Some(marketing::ModelLimit::NoDropout));
        assert_eq!(a.warning, b.warning);
        assert_eq!(a.prediction.probability_active, 1.);
        assert_eq!(b.prediction.probability_active, 1.);
        let expected = a.prediction.expected_purchases;
        assert!((expected - b.prediction.expected_purchases).abs() <= 1e-8 * expected);
    }
}

/// Multiplying every weight by a power of two keeps the BG/NBD covariance, divided by that
/// power, as the module documentation states under "Weighted fits".
#[test]
fn law_bgnbd_power_of_two_weights_keep_the_covariance() {
    let rows = |factor: f64| {
        [(0, 0., 320., 4.), (6, 560., 640., 1.), (2, 160., 640., 1.)].map(|(x, tx, t, weight)| {
            bgnbd::History {
                repeat_purchases: x,
                last_repeat_age: tx,
                observed_age: t,
                weight: factor * weight,
            }
        })
    };
    let base = bgnbd::fit(&rows(1.)).expect("fit");
    let small = bgnbd::fit(&rows(two(-18))).expect("fit");
    assert_eq!(
        base.parameters().alpha.to_bits(),
        small.parameters().alpha.to_bits()
    );
    let full = base.log_covariance().expect("full weights");
    let scaled = small.log_covariance().expect("scaled weights");
    for (a, b) in full.iter().flatten().zip(scaled.iter().flatten()) {
        assert_eq!(*a, *b * two(-18));
    }
}

// sBG and exponential-gamma, from `tests/laws_lifetimes.rs`.

#[path = "support/sbg_fit_contract.rs"]
mod sbg_fit_contract;

/// Replicating a cohort keeps the maximizer of its likelihood, so it keeps whether the expected
/// lifetime is finite (`alpha > 1`).
///
/// Survivors `[15, 12, 10]` have the exact maximizer `alpha = 1, beta = 4`, where the mean
/// diverges. In 0.3.0 the fit returns `alpha = 1.0000002` and a finite mean of about 19.6 million
/// periods; five copies, `[75, 60, 50]`, return `alpha = 0.99999996` and an unbounded mean. Both
/// fits report convergence, and both are `InteriorMaximum` by the exact rule for two periods at
/// risk, which meets the status contract of `tests/support/sbg_fit_contract.rs`. A fit that lands
/// on the boundary `alpha = 1` within its tolerance decides finiteness by rounding.
#[test]
fn law_sbg_replicated_cohort_keeps_finiteness_of_the_lifetime() {
    let base = sbg::fit(&[15, 12, 10]).expect("fit");
    let copies = sbg::fit(&[75, 60, 50]).expect("fit");
    assert!(base.converged() && copies.converged());
    for fit in [&base, &copies] {
        assert_eq!(fit.parameters().alpha, 1.);
        assert_eq!(fit.parameters().beta, 4.);
        assert_eq!(fit.expected_lifetime().unwrap().value, None);
    }
    for (fit, label) in [(&base, "[15, 12, 10]"), (&copies, "[75, 60, 50]")] {
        sbg_fit_contract::check(fit, label);
        assert_eq!(
            fit.parameters(),
            sbg::Parameters {
                alpha: 1.,
                beta: 4.
            }
        );
        assert!(fit.expected_lifetime().unwrap().value.is_none());
        assert_eq!(
            fit.status(),
            marketing::FitStatus::InteriorMaximum,
            "{label}"
        );
    }
    assert_eq!(
        base.expected_lifetime().expect("forecast").value.is_some(),
        copies
            .expected_lifetime()
            .expect("forecast")
            .value
            .is_some()
    );
}

/// A change of time unit keeps the maximizer of the exponential-gamma likelihood in corresponding
/// units, so it keeps whether the expected remaining lifetime is finite (`r > 1`).
///
/// The input is six cancellations at age 1 and one at age 55.7040412, as two rows of weights 6
/// and 1. In 0.3.0 the fit in the original unit returns `r = 1.0000001764` and a finite mean at
/// age 7 of about 47.5 million; with every time multiplied by 7 it returns `r = 0.9999998490` and
/// no finite mean. Both fits report convergence. A change of unit only adds a constant to the log
/// likelihood, so the exact maximizer has the same `r` in both units and finiteness cannot
/// depend on the unit; those two fits stop within their tolerance on either side of `r = 1`.
#[test]
fn law_exponential_gamma_time_unit_keeps_finiteness_of_the_lifetime() {
    let rows = |unit: f64| {
        [(1., 6.), (55.7040412, 1.)].map(|(t, weight)| exponential_gamma::History {
            t: unit * t,
            cancelled: true,
            weight,
        })
    };
    let base = exponential_gamma::fit(&rows(1.)).expect("fit");
    let weeks = exponential_gamma::fit(&rows(7.)).expect("fit");
    assert!(base.converged() && weeks.converged());
    // Solving both score equations at 52 decimal places gives r = 1.0000000572267658.
    for fit in [&base, &weeks] {
        assert!((fit.parameters().r - 1.000_000_057_226_765_8).abs() < 1e-12);
    }
    assert!(
        base.expected_remaining_lifetime(7.)
            .unwrap()
            .value
            .is_some()
    );
    assert_eq!(
        base.expected_remaining_lifetime(7.)
            .expect("forecast")
            .value
            .is_some(),
        weeks
            .expected_remaining_lifetime(49.)
            .expect("forecast")
            .value
            .is_some()
    );
}

// ETS, logistic regression and co-occurrence networks, from `tests/laws_series_and_networks.rs`.

/// A qualified ETS fit stays qualified when the series and the initial level move by a common
/// offset: the innovations, and so the SSE surface and its unique minimum, do not change.
///
/// The input is a level-only model, initial level 10 and observations `[13, 11]`, where the SSE
/// `9 + (1 - 3 alpha)^2` has its unique minimum at `alpha = 1/3` for every offset. In 0.3.0 the
/// fit qualifies; with `1e9` added to both observations and the level it reports
/// `InvalidObjective` and refuses its forecast.
#[test]
fn law_ets_fit_offset_keeps_a_qualified_fit() {
    let model = ets::Model {
        trend: ets::Trend::None,
        seasonal_period: None,
    };
    let fit = |offset: f64| {
        let initial = ets::State {
            level: 10. + offset,
            trend: None,
            seasons: vec![],
            phase: 0,
        };
        ets::fit_smoothing(
            &[13. + offset, 11. + offset],
            model,
            &initial,
            ets::FitOptions::default(),
        )
        .expect("fit")
    };
    assert!(fit(0.).diagnostics().successful());
    let moved = fit(1e9);
    assert!(
        moved.diagnostics().successful(),
        "{:?}",
        moved.diagnostics().reasons
    );
}

/// `predict` is unchanged when a predictor's origin moves by `d` and the intercept by
/// `-slope d`, so a decision at a fixed cutoff is unchanged too.
///
/// Intercept 0, slope 13/16 and predictor 3/8 give the probability
/// `1 / (1 + exp(-39/128)) = 0.5755880133...`. With `d = 1e15`, the intercept `-13e15/16`, the
/// predictor `1e15 + 3/8` and the same slope are all exact binary64 numbers, and the linear
/// predictor is exactly `39/128` again; in 0.3.0 `predict` returns 0.5621765..., and `classify`
/// at the cutoff 0.575 turns `true` into `false`. The rounded products cancel.
#[test]
fn law_logistic_compensated_origin_keeps_the_decision() {
    let d = 1e15;
    let exact = 1. / (1. + (-39f64 / 128.).exp());
    let moved = logistic::predict(&[-13. * d / 16., 13. / 16.], &[vec![1., d + 0.375]])
        .expect("predict")[0];
    assert!((moved - exact).abs() <= 4. * EPS, "{moved} against {exact}");
    assert_eq!(
        logistic::classify(&[Some(moved)], 0.575).expect("classify"),
        logistic::classify(&[Some(exact)], 0.575).expect("classify")
    );
}

/// A positive change of the weight unit keeps Louvain's communities (the law
/// `law_network_communities_ignore_the_weight_unit` of `tests/laws_series_and_networks.rs`),
/// including when the graph has exact ties that the documented tie rule decides.
///
/// The input is five nodes, edges `0-1: 4`, `0-2: 1`, `0-4: 4`, `1-3: 1`, resolution 1,
/// ascending visits. The crate returns `[[0, 2, 4], [1, 3]]` with modularity 1/50, which exact
/// arithmetic confirms; with every weight multiplied by 0.001, 0.3.0 returns one community. Each
/// weight ratio survives the conversion exactly, but a gain that is exactly zero in real
/// arithmetic comes out of the rounded normalized weights on the other side of the threshold.
#[test]
fn law_network_louvain_ties_ignore_the_weight_unit() {
    let graph = |unit: f64| {
        let edges = [(0, 1, 4.), (0, 2, 1.), (0, 4, 4.), (1, 3, 1.)]
            .map(|(u, v, w)| networks::Edge::new(u, v, unit * w));
        networks::Graph::new(&[0, 1, 2, 3, 4], &edges).expect("graph")
    };
    let base = networks::louvain(&graph(1.), ascending(1.)).expect("louvain");
    assert_eq!(base.partition, vec![vec![0, 2, 4], vec![1, 3]]);
    assert_eq!(
        networks::louvain(&graph(0.001), ascending(1.))
            .expect("louvain")
            .partition,
        base.partition
    );
}

/// A positive change of the weight unit keeps greedy merging's communities, including the
/// documented choice among merges of exactly equal gain.
///
/// The input is three nodes, edges `0-1: 2` and `0-2: 19`, resolution 2. The center's degree is
/// the whole edge weight, so merging it with either leaf gains exactly zero for any weights, and
/// the tie rule merges `0` with `1`. With every weight multiplied by 0.001, 0.3.0 returns three
/// singletons.
#[test]
fn law_network_greedy_ties_ignore_the_weight_unit() {
    let graph = |unit: f64| {
        let edges = [(0, 1, 2.), (0, 2, 19.)].map(|(u, v, w)| networks::Edge::new(u, v, unit * w));
        networks::Graph::new(&[0, 1, 2], &edges).expect("graph")
    };
    let mut settings = networks::GreedySettings::default();
    settings.resolution = 2.;
    let base = networks::greedy(&graph(1.), settings).expect("greedy");
    assert_eq!(base.partition, vec![vec![0, 1], vec![2]]);
    assert_eq!(
        networks::greedy(&graph(0.001), settings)
            .expect("greedy")
            .partition,
        base.partition
    );
}
