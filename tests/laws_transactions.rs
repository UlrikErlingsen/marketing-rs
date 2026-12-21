// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Laws of the continuous-time purchase models BG/NBD and Pareto/NBD. For BG/NBD this crate cites
//! Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "Counting Your Customers" the Easy
//! Way: An Alternative to the Pareto/NBD Model, *Marketing Science* 24(2), 275-284,
//! doi:10.1287/mksc.1040.0098. For Pareto/NBD it cites David C. Schmittlein, Donald G. Morrison
//! and Richard Colombo (1987), "Counting Your Customers: Who-Are They and What Will They Do
//! Next?", *Management Science* 33(1), 1-24, doi:10.1287/mnsc.33.1.1 (not opened). Write a
//! history as `(x, tx, T, w)`. A change of time unit by `c`
//! multiplies `tx`, `T`, the horizon and the rate parameters `alpha` (and Pareto/NBD's `beta`) by
//! `c`, divides a continuous discount rate by `c`, and keeps every shape. The ordered event
//! density has one rate factor per repeat purchase, so a single history's log density loses
//! `x ln c`, while activity probabilities and expected counts over the corresponding horizon are
//! unchanged. These identities follow from the model definitions. Pooling identical
//! customers into a weight, reordering customers, probability bounds, forecasts over two horizons
//! and the start points of each fit complete the laws.

use marketing::{bgnbd, pareto_nbd};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;

#[path = "support/law_checks.rs"]
mod law_checks;
#[path = "support/property_config.rs"]
mod property_config;
use law_checks::{EPS, bgnbd_rows, close, pooled, same, seed, shuffled, two};
use property_config::{CASES, config};

fn time_unit() -> impl Strategy<Value = f64> {
    prop_oneof![
        Just(7.),
        Just(1. / 7.),
        Just(24.),
        Just(1440.),
        1e-3f64..1e3
    ]
}

fn pareto_rows(seed: u64, customers: usize) -> Vec<pareto_nbd::History> {
    pooled(law_checks::pareto_nbd_histories(
        seed,
        customers,
        (20., 52.),
    ))
    .into_iter()
    .map(|(x, tx, t, weight)| pareto_nbd::History::new(x, tx, t).with_weight(weight))
    .collect()
}

fn same_bgnbd_fit(
    actual: &bgnbd::Fit,
    expected: &bgnbd::Fit,
    power: i32,
) -> Result<(), TestCaseError> {
    let (a, e) = (actual.parameters(), expected.parameters());
    for (x, y) in [(a.r, e.r), (a.alpha, e.alpha), (a.a, e.a), (a.b, e.b)] {
        same(x, y)?;
    }
    prop_assert_eq!(actual.converged(), expected.converged());
    same(
        actual.log_likelihood(),
        two(power) * expected.log_likelihood(),
    )?;
    prop_assert_eq!(
        actual.log_covariance().is_some(),
        expected.log_covariance().is_some()
    );
    if let (Some(a), Some(e)) = (actual.log_covariance(), expected.log_covariance()) {
        for (row_a, row_e) in a.iter().zip(&e) {
            for (&x, &y) in row_a.iter().zip(row_e) {
                same(x, y / two(power))?;
            }
        }
    }
    Ok(())
}

proptest! {
    #![proptest_config(config(CASES))]

    /// A single-history BG/NBD or Pareto/NBD calculation ignores the frequency weight, which only
    /// pools rows in a fit: any valid weight gives the same bits.
    #[test]
    fn law_single_history_calls_ignore_the_weight(
        (r, alpha, a, b) in (0.1f64..4., 0.5f64..50., 0.2f64..4., 0.5f64..10.),
        (s, beta) in (0.2f64..4., 0.5f64..50.), x in 0u32..30, age in 1.0f64..100.,
        fraction in 0.05f64..=1., horizon in 0.0f64..100., delta in 0.001f64..0.2, exponent in -300i32..300,
    ) {
        let tx = if x == 0 { 0. } else { age * fraction };
        let weight = 10f64.powi(exponent);
        let p = bgnbd::Parameters { r, alpha, a, b };
        prop_assert!(p.validate().is_ok());
        let h = bgnbd::History::new(x, tx, age);
        for w in [0., weight] {
            let weighted = h.with_weight(w);
            prop_assert!(weighted.validate().is_ok());
            same(bgnbd::log_likelihood(p, weighted)?, bgnbd::log_likelihood(p, h)?)?;
            let (one, other) = (bgnbd::predict(p, weighted, horizon), bgnbd::predict(p, h, horizon));
            prop_assert_eq!(one.is_ok(), other.is_ok());
            if let (Ok(one), Ok(other)) = (one, other) {
                same(one.probability_active, other.probability_active)?;
                same(one.expected_purchases, other.expected_purchases)?;
            }
        }
        let q = pareto_nbd::Parameters { r, alpha, s, beta };
        prop_assert!(q.validate().is_ok());
        let h = pareto_nbd::History::new(x, tx, age);
        for w in [0., weight] {
            let weighted = h.with_weight(w);
            prop_assert!(weighted.validate().is_ok());
            same(pareto_nbd::log_likelihood(q, weighted)?, pareto_nbd::log_likelihood(q, h)?)?;
            let (one, other) = (pareto_nbd::predict(q, weighted, horizon)?, pareto_nbd::predict(q, h, horizon)?);
            same(one.probability_active, other.probability_active)?;
            same(one.expected_purchases, other.expected_purchases)?;
            same(pareto_nbd::discounted_expected_purchases(q, weighted, delta)?,
                pareto_nbd::discounted_expected_purchases(q, h, delta)?)?;
        }
    }

    /// BG/NBD under a change of time unit `c`. Each forecast is within `1e-9` of the exact value
    /// of its inputs (module documentation), and the rounding of the converted `alpha`, `tx` and
    /// `T` moves the exact forecast by about `(r + x) u` relative. The log density loses `x ln c`.
    /// The activity probability lies in `[0, 1]`, and expected purchases are that probability
    /// times the expected purchases of an active customer.
    #[test]
    fn law_bgnbd_follows_the_time_unit(
        (r, alpha, a, b) in (0.1f64..4., 0.5f64..50., 0.2f64..4., 0.5f64..10.),
        x in 0u32..30, age in 1.0f64..100., fraction in 0.05f64..=1., horizon in 0.0f64..100.,
        c in time_unit(),
    ) {
        let tx = if x == 0 { 0. } else { age * fraction };
        let p = bgnbd::Parameters { r, alpha, a, b };
        let h = bgnbd::History::new(x, tx, age);
        let q = bgnbd::Parameters { alpha: c * alpha, ..p };
        let g = bgnbd::History::new(x, c * tx, c * age);
        let (base, changed) = (bgnbd::predict(p, h, horizon)?, bgnbd::predict(q, g, c * horizon)?);
        let tolerance = 2e-9 + 64. * EPS * (1. + r + f64::from(x));
        close(changed.probability_active, base.probability_active, tolerance, 0.)?;
        close(changed.expected_purchases, base.expected_purchases, tolerance, 1e-300)?;
        close(changed.expected_if_active, base.expected_if_active, tolerance, 1e-300)?;
        prop_assert!((0. ..=1.).contains(&base.probability_active));
        close(base.expected_purchases, base.probability_active * base.expected_if_active, 4. * EPS, 1e-300)?;
        let density = bgnbd::log_likelihood(p, h)?;
        let size = 1. + density.abs() + (r + f64::from(x)) * ((alpha + age).ln().abs() + c.ln().abs());
        close(bgnbd::log_likelihood(q, g)?, density - f64::from(x) * c.ln(), 0., 1e-12 * size)?;
        // A customer without a repeat purchase has had no dropout opportunity: the density is
        // `(alpha / (alpha + T))^r` whatever the dropout shapes.
        let quiet = bgnbd::History::new(0, 0., age);
        close(bgnbd::log_likelihood(p, quiet)?, -r * (age / alpha).ln_1p(), 0., 1e-12 * size)?;
    }

    /// `Predictor` answers each lane bit for bit as `predict` answers that horizon (module
    /// documentation), leaves the lanes past `count` untouched, and reports the activity
    /// probability of horizon zero.
    #[test]
    fn law_bgnbd_lanes_match_single_forecasts(
        (r, alpha, a, b) in (0.1f64..4., 0.5f64..50., 0.2f64..4., 0.5f64..10.),
        x in 0u32..30, age in 1.0f64..100., fraction in 0.05f64..=1.,
        horizons in prop::array::uniform8(prop_oneof![Just(0.), 0.0f64..200.]), count in 0usize..=8,
    ) {
        let tx = if x == 0 { 0. } else { age * fraction };
        let p = bgnbd::Parameters { r, alpha, a, b };
        let h = bgnbd::History::new(x, tx, age);
        let mut predictor = bgnbd::Predictor::new(p, h)?;
        same(predictor.probability_active(), bgnbd::predict(p, h, 0.)?.probability_active)?;
        let unset = bgnbd::predict(p, h, -1.).unwrap_err();
        let mut out = [Err(unset); bgnbd::LANES];
        predictor.predict_lanes(&horizons, count, &mut out);
        for (lane, result) in out.iter().enumerate() {
            if lane >= count {
                prop_assert_eq!(result.err(), Some(unset));
                continue;
            }
            match (result, bgnbd::predict(p, h, horizons[lane])) {
                (Ok(lane), Ok(single)) => {
                    same(lane.probability_active, single.probability_active)?;
                    same(lane.expected_if_active, single.expected_if_active)?;
                    same(lane.expected_purchases, single.expected_purchases)?;
                }
                (Err(lane), Err(single)) => prop_assert_eq!(*lane, single),
                (lane, single) => prop_assert!(false, "lane {lane:?} and single forecast {single:?} differ"),
            }
        }
    }

    /// Expected purchases over two horizons add up to at least those over the joined horizon,
    /// and the joined horizon never expects fewer than the first alone: the purchase rate of a
    /// customer given the history only falls with time, because the indicator of being active can
    /// only fall (both models). Each forecast is within `1e-9` relative of its exact value
    /// (BG/NBD) or qualified to `1e-9` (Pareto/NBD). Pareto/NBD's discounted expected
    /// transactions fall as the discount rate rises.
    #[test]
    fn law_forecasts_over_two_horizons_are_subadditive(
        (r, alpha, a, b) in (0.1f64..4., 0.5f64..50., 0.2f64..4., 0.5f64..10.),
        (s, beta) in (0.2f64..4., 0.5f64..50.), x in 0u32..30, age in 1.0f64..100.,
        fraction in 0.05f64..=1., (first, second) in (0.0f64..100., 0.0f64..100.), delta in 0.001f64..0.2,
    ) {
        let tx = if x == 0 { 0. } else { age * fraction };
        let bg = bgnbd::Parameters { r, alpha, a, b };
        let h = bgnbd::History::new(x, tx, age);
        let expected = |horizon| bgnbd::predict(bg, h, horizon).map(|p| p.expected_purchases);
        let (one, other, joined) = (expected(first)?, expected(second)?, expected(first + second)?);
        let tolerance = 4e-9 * (one + other) + 1e-300;
        prop_assert!(joined >= one - tolerance && joined <= one + other + tolerance,
            "BG/NBD: {one:e} + {other:e} against {joined:e}");

        let pareto = pareto_nbd::Parameters { r, alpha, s, beta };
        let h = pareto_nbd::History::new(x, tx, age);
        let expected = |horizon| pareto_nbd::predict(pareto, h, horizon).map(|p| p.expected_purchases);
        let (one, other, joined) = (expected(first)?, expected(second)?, expected(first + second)?);
        let tolerance = 4e-9 * (one + other) + 1e-300;
        prop_assert!(joined >= one - tolerance && joined <= one + other + tolerance,
            "Pareto/NBD: {one:e} + {other:e} against {joined:e}");
        let prediction = pareto_nbd::predict(pareto, h, first)?;
        prop_assert!((0. ..=1.).contains(&prediction.probability_active));
        let det = pareto_nbd::discounted_expected_purchases(pareto, h, delta)?;
        prop_assert!(pareto_nbd::discounted_expected_purchases(pareto, h, 2. * delta)? <= det * (1. + 2e-9));
    }

    /// Pareto/NBD under a change of time unit `c`: activity and expected counts are unchanged at
    /// the corresponding horizon, discounted expected transactions are unchanged at the discount
    /// rate `delta / c`, and the log density loses `x ln c`. Forecasts carry the documented `1e-9`
    /// budget each, plus the rounding of the converted inputs.
    #[test]
    fn law_pareto_nbd_follows_the_time_unit(
        (r, alpha, s, beta) in (0.1f64..4., 0.5f64..50., 0.2f64..4., 0.5f64..50.),
        x in 0u32..30, age in 1.0f64..100., fraction in 0.05f64..=1., horizon in 0.0f64..100.,
        delta in 0.001f64..0.2, c in time_unit(),
    ) {
        let tx = if x == 0 { 0. } else { age * fraction };
        let p = pareto_nbd::Parameters { r, alpha, s, beta };
        let h = pareto_nbd::History::new(x, tx, age);
        let q = pareto_nbd::Parameters { alpha: c * alpha, beta: c * beta, ..p };
        let g = pareto_nbd::History::new(x, c * tx, c * age);
        let (base, changed) = (pareto_nbd::predict(p, h, horizon)?, pareto_nbd::predict(q, g, c * horizon)?);
        let tolerance = 2e-9 + 64. * EPS * (1. + r + s + f64::from(x));
        close(changed.probability_active, base.probability_active, tolerance, 0.)?;
        close(changed.expected_if_active, base.expected_if_active, tolerance, 1e-300)?;
        close(changed.expected_purchases, base.expected_purchases, tolerance, 1e-300)?;
        close(pareto_nbd::discounted_expected_purchases(q, g, delta / c)?,
            pareto_nbd::discounted_expected_purchases(p, h, delta)?, tolerance, 0.)?;
        let density = pareto_nbd::log_likelihood(p, h)?;
        let size = 1. + density.abs() + (r + s + f64::from(x)) * ((alpha + age).ln().abs() + c.ln().abs());
        close(pareto_nbd::log_likelihood(q, g)?, density - f64::from(x) * c.ln(), 0., 1e-11 * size)?;
    }
}

proptest! {
    #![proptest_config(config(16))]

    /// The BG/NBD fit (module documentation, "Weighted fits"): a row of weight zero changes no
    /// bit; a power-of-two factor on every weight keeps the parameters and `converged` bit for
    /// bit, multiplies the likelihood by it and divides the covariance by it; equal weights of any
    /// size give the unit-weight fit. With unit weights the search starts from four points built
    /// on the median observation age, and the fit is at least as likely as each. When a fit that
    /// converged with a covariance has its data only re-expressed (a weight of `w` as `w` copies,
    /// the rows in another order, or the times in another unit) and the re-expressed fit converges
    /// too, it has the same maximum (the likelihood less `ln c` times the weighted repeat
    /// purchases) within `1e-8` relative, and the same activity probabilities and 13-period
    /// forecasts within `1e-5` relative, the size of the row-order changes the documentation
    /// reports for ordinary bases. The law does not ask the re-expressed fit to converge: the
    /// documentation of `Fit::converged` says that the flag is decided at a knife edge when the
    /// likelihood keeps rising toward the edge of the search box, and that it can depend on the
    /// order of the rows and on how the weights round.
    #[test]
    fn law_bgnbd_fit_follows_weights_order_and_units(
        seed in seed(), customers in 30usize..90, power in -10i32..=10, equal in 1.0f64..1000.,
        c in time_unit(),
    ) {
        let rows = bgnbd_rows(seed, customers);
        let fit = bgnbd::fit(&rows)?;
        let mut padded = rows.clone();
        padded.insert(rows.len() / 2, bgnbd::History::new(1, 1., 2.).with_weight(0.));
        same_bgnbd_fit(&bgnbd::fit(&padded)?, &fit, 0)?;
        let scaled: Vec<_> = rows.iter().map(|h| h.with_weight(two(power) * h.weight)).collect();
        same_bgnbd_fit(&bgnbd::fit(&scaled)?, &fit, power)?;

        let unit: Vec<_> = rows.iter().map(|h| h.with_weight(1.)).collect();
        let level: Vec<_> = rows.iter().map(|h| h.with_weight(equal)).collect();
        let unit_fit = bgnbd::fit(&unit)?;
        let level_fit = bgnbd::fit(&level)?;
        let (a, e) = (level_fit.parameters(), unit_fit.parameters());
        for (x, y) in [(a.r, e.r), (a.alpha, e.alpha), (a.a, e.a), (a.b, e.b)] {
            same(x, y)?;
        }
        prop_assert_eq!(level_fit.converged(), unit_fit.converged());
        same(level_fit.log_likelihood(), unit_fit.log_likelihood() * equal)?;
        if let (Some(l), Some(u)) = (level_fit.log_covariance(), unit_fit.log_covariance()) {
            for (row_l, row_u) in l.iter().zip(&u) {
                for (&x, &y) in row_l.iter().zip(row_u) {
                    same(x, y / equal)?;
                }
            }
        }
        let mut ages: Vec<f64> = unit.iter().map(|h| h.observed_age).collect();
        ages.sort_by(f64::total_cmp);
        let median = if ages.len() % 2 == 1 { ages[ages.len() / 2] } else { (ages[ages.len() / 2 - 1] + ages[ages.len() / 2]) / 2. };
        for [r, alpha, a, b] in [[0.5, median / 2., 1.5, 3.], [1., median, 2., 4.], [0.2, median / 10., 0.8, 2.], [2., median * 2., 3., 3.]] {
            let start = bgnbd::Parameters { r, alpha, a, b };
            let total: f64 = unit.iter().map(|&h| bgnbd::log_likelihood(start, h).unwrap_or(f64::NEG_INFINITY)).sum();
            prop_assert!(unit_fit.log_likelihood() >= total - 1e-9 * (1. + total.abs()));
        }
        if fit.converged() && fit.log_covariance().is_some() {
            let purchases: f64 = rows.iter().map(|h| h.weight * f64::from(h.repeat_purchases)).sum();
            let copies: Vec<_> = rows.iter().flat_map(|h| std::iter::repeat_n(h.with_weight(1.), h.weight as usize)).collect();
            let order = shuffled(seed, rows.len());
            let reordered: Vec<_> = order.iter().map(|&i| rows[i]).collect();
            let units: Vec<_> = rows.iter().map(|h| bgnbd::History { last_repeat_age: c * h.last_repeat_age, observed_age: c * h.observed_age, ..*h }).collect();
            for (data, unit) in [(copies, 1.), (reordered, 1.), (units, c)] {
                let other = bgnbd::fit(&data)?;
                if !other.converged() {
                    continue;
                }
                close(other.log_likelihood() + unit.ln() * purchases, fit.log_likelihood(), 1e-8, 0.)?;
                for &h in &rows {
                    let g = bgnbd::History { last_repeat_age: unit * h.last_repeat_age, observed_age: unit * h.observed_age, ..h };
                    let (a, b) = (fit.predict(h, 13.)?.prediction, other.predict(g, 13. * unit)?.prediction);
                    close(b.probability_active, a.probability_active, 1e-5, 0.)?;
                    close(b.expected_purchases, a.expected_purchases, 1e-5, 1e-12)?;
                }
            }
        }
    }
}

/// A converged BG/NBD fit with a covariance stays converged when the times change unit from days
/// to seconds. The histories `(x, tx, T, w)` `(0, 0, 320, 4)`, `(6, 560, 640, 1)` and
/// `(2, 160, 640, 1)` in days fit with `alpha` near 126.3. In seconds the corresponding `alpha`,
/// about 10.9 million, lies beyond `e^16`, the top of the search box in the caller's unit; the
/// fit searches on the times divided by the pooled gap between repeat purchases, 90 days here,
/// where `alpha` lies near 1.4, so the fit in seconds converges too (the module documentation of
/// `bgnbd`, "The time unit of the search").
#[test]
fn law_bgnbd_fit_in_seconds_keeps_the_fit_in_days() {
    let rows = |unit: f64| {
        [(0, 0., 320., 4.), (6, 560., 640., 1.), (2, 160., 640., 1.)].map(|(x, tx, t, weight)| {
            bgnbd::History::new(x, unit * tx, unit * t).with_weight(weight)
        })
    };
    let days = bgnbd::fit(&rows(1.)).expect("fit");
    assert!(days.converged() && days.log_covariance().is_some());
    assert!(bgnbd::fit(&rows(86_400.)).expect("fit").converged());
}

fn same_pareto_fit(
    actual: &pareto_nbd::Fit,
    expected: &pareto_nbd::Fit,
    time: i32,
    weight: i32,
) -> Result<(), TestCaseError> {
    let (a, e) = (actual.parameters(), expected.parameters());
    same(a.r, e.r)?;
    same(a.s, e.s)?;
    same(a.alpha, two(time) * e.alpha)?;
    same(a.beta, two(time) * e.beta)?;
    prop_assert_eq!(actual.status(), expected.status());
    prop_assert_eq!(actual.is_qualified(), expected.is_qualified());
    same(
        actual.diagnostics().score_max,
        expected.diagnostics().score_max,
    )?;
    prop_assert_eq!(
        actual.diagnostics().evaluations,
        expected.diagnostics().evaluations
    );
    if time == 0 {
        same(
            actual.log_likelihood(),
            two(weight) * expected.log_likelihood(),
        )?;
    }
    Ok(())
}

proptest! {
    #![proptest_config(config(8))]

    /// The Pareto/NBD fit divides every time by the largest observation age of a positive weight
    /// and every weight by their total before its search (module documentation). A power-of-two
    /// time unit therefore leaves the search unchanged: the shapes, status, score and evaluation
    /// count keep their bits and `alpha`, `beta` scale exactly. A power-of-two factor on the
    /// weights keeps every bit and multiplies the likelihood exactly, and a row of weight zero is
    /// skipped. The fit is at least as likely as each of its four start points, which are given in
    /// the scaled unit. A converged fit stays converged when its data are only re-expressed (as
    /// copies, in another order, in another time unit), with the same maximum less `ln c` times
    /// the weighted repeat purchases and the same forecasts.
    #[test]
    fn law_pareto_nbd_fit_follows_weights_order_and_units(
        seed in seed(), customers in 20usize..60, time in -10i32..=10, weight in -10i32..=10,
        c in prop_oneof![Just(7.), Just(1. / 7.), Just(24.)],
    ) {
        let rows = pareto_rows(seed, customers);
        let fit = match pareto_nbd::fit(&rows) {
            Ok(fit) => fit,
            Err(error) => {
                // Refusals are part of the contract; the laws apply to an answered fit.
                prop_assume!(false, "fit refused: {}", error);
                unreachable!()
            }
        };
        let times: Vec<_> = rows.iter().map(|h| pareto_nbd::History { last_repeat_age: two(time) * h.last_repeat_age, observed_age: two(time) * h.observed_age, ..*h }).collect();
        same_pareto_fit(&pareto_nbd::fit(&times)?, &fit, time, 0)?;
        let weights: Vec<_> = rows.iter().map(|h| h.with_weight(two(weight) * h.weight)).collect();
        same_pareto_fit(&pareto_nbd::fit(&weights)?, &fit, 0, weight)?;
        let mut padded = rows.clone();
        padded.insert(rows.len() / 2, pareto_nbd::History::new(1, 1., 2.).with_weight(0.));
        same_pareto_fit(&pareto_nbd::fit(&padded)?, &fit, 0, 0)?;

        let scale = rows.iter().map(|h| h.observed_age).fold(0., f64::max);
        for [r, alpha, s, beta] in [[0.5, 0.2, 0.5, 0.2], [1., 1., 1., 1.], [2., 0.5, 2., 0.5], [0.8, 2., 0.8, 2.]] {
            let start = pareto_nbd::Parameters { r, alpha: alpha * scale, s, beta: beta * scale };
            let total: f64 = rows.iter().map(|&h| h.weight * pareto_nbd::log_likelihood(start, h).unwrap_or(f64::NEG_INFINITY)).sum();
            prop_assert!(fit.log_likelihood() >= total - 1e-9 * (1. + total.abs()));
        }
        let own: f64 = rows.iter().map(|&h| h.weight * pareto_nbd::log_likelihood(fit.parameters(), h).unwrap_or(f64::NAN)).sum();
        close(fit.search_log_likelihood(), own, 1e-12, 0.)?;
        prop_assert!(fit.log_likelihood() >= fit.search_log_likelihood() - 1e-12 * (1. + fit.search_log_likelihood().abs()));
        prop_assert_eq!(fit.predict(rows[0], 4.).is_ok(), fit.is_qualified());

        if fit.is_qualified() {
            let purchases: f64 = rows.iter().map(|h| h.weight * f64::from(h.repeat_purchases)).sum();
            let copies: Vec<_> = rows.iter().flat_map(|h| std::iter::repeat_n(h.with_weight(1.), h.weight as usize)).collect();
            let order = shuffled(seed, rows.len());
            let reordered: Vec<_> = order.iter().map(|&i| rows[i]).collect();
            let units: Vec<_> = rows.iter().map(|h| pareto_nbd::History { last_repeat_age: c * h.last_repeat_age, observed_age: c * h.observed_age, ..*h }).collect();
            for (name, data, unit) in [("copies", copies, 1.), ("reordered", reordered, 1.), ("time unit", units, c)] {
                let other = pareto_nbd::fit(&data)?;
                prop_assert!(other.is_qualified(), "{} lost the converged fit", name);
                close(other.log_likelihood() + unit.ln() * purchases, fit.log_likelihood(), 1e-8, 0.)?;
                for &h in &rows {
                    let g = pareto_nbd::History { last_repeat_age: unit * h.last_repeat_age, observed_age: unit * h.observed_age, ..h };
                    let (a, b) = (fit.predict(h, 13.)?.value, other.predict(g, 13. * unit)?.value);
                    close(b.probability_active, a.probability_active, 1e-5, 0.)?;
                    close(b.expected_purchases, a.expected_purchases, 1e-5, 1e-12)?;
                    close(other.discounted_expected_purchases(g, 0.01 / unit)?.value,
                        fit.discounted_expected_purchases(h, 0.01)?.value, 1e-5, 0.)?;
                }
            }
        }
    }
}
