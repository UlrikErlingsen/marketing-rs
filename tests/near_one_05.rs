// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! A mean that exists only for a shape above 1 divides by the shape less 1. A search knows its shape to the place where
//! it stops, so a fitted shape within one billionth of 1 counts as 1. The answer is then the same for every order and
//! unit of the same data.

use marketing::exponential_gamma as lifetimes;
use marketing::gamma_gamma as spend;
use marketing::{Error, ErrorKind};

const UNITS: [f64; 4] = [1.0, 100.0, 7.0, 1.0 / 12.0];

/// The weight between `low` and `high` at which `above` changes from false to true.
fn turning_point(mut low: f64, mut high: f64, above: impl Fn(f64) -> bool) -> f64 {
    assert!(!above(low) && above(high));
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if above(middle) {
            high = middle;
        } else {
            low = middle;
        }
    }
    high
}

/// The same rows in both orders, in several units and with every weight multiplied.
fn again<T: Copy>(rows: &[(T, f64, f64)], check: impl Fn(&[(T, f64, f64)])) {
    for unit in UNITS {
        for times in [1.0, 3.0, 0.1] {
            let mut rows: Vec<_> = (rows.iter())
                .map(|&(x, value, weight)| (x, value * unit, weight * times))
                .collect();
            check(&rows);
            rows.reverse();
            check(&rows);
        }
    }
}

fn lifetimes_of(rows: &[(bool, f64, f64)]) -> lifetimes::Fit {
    let rows: Vec<_> = (rows.iter())
        .map(|&(cancelled, t, weight)| lifetimes::History {
            t,
            cancelled,
            weight,
        })
        .collect();
    let fit = lifetimes::fit(&rows).unwrap();
    assert!(fit.status().is_interior(), "{:?}", fit.status());
    fit
}

fn spend_of(rows: &[(u32, f64, f64)]) -> spend::Fit {
    let rows: Vec<_> = (rows.iter())
        .map(|&(x, m, weight)| spend::History { x, m, weight })
        .collect();
    let fit = spend::fit(&rows).unwrap();
    assert!(fit.status().is_interior(), "{:?}", fit.status());
    fit
}

#[test]
fn a_fitted_dropout_shape_of_one_has_no_mean_lifetime() {
    for (first, last) in [(800.0, 818.0), (80.0, 90.0), (8.0e6, 7.0e6)] {
        for still_here in [0.0, 0.1] {
            let rows = |weight: f64| {
                let mut rows = vec![(true, 0.1, first), (true, 1.0, weight), (true, 9.0, last)];
                if still_here > 0.0 {
                    rows.push((false, 4.0, still_here * first));
                }
                rows
            };
            let shape = |weight: f64| lifetimes_of(&rows(weight)).parameters().r;
            let one = turning_point(0.5 * first, 10.0 * first, |w| shape(w) > 1.0);
            again(&rows(one), |rows| {
                let fit = lifetimes_of(rows);
                assert!((fit.parameters().r - 1.0).abs() < 1e-10);
                assert_eq!(fit.expected_remaining_lifetime(0.0).unwrap().value, None);
                assert_eq!(fit.expected_remaining_lifetime(5.0).unwrap().value, None);
                assert!(fit.median_remaining_lifetime(0.0).unwrap().value > 0.0);
            });
            // Above that the answer is the one of the fitted numbers.
            for above in [1.0 + 2e-9, 1.0 + 2e-6, 1.001] {
                let weight = turning_point(one, 10.0 * first, |w| shape(w) > above);
                let fit = lifetimes_of(&rows(weight));
                let mean = lifetimes::expected_remaining_lifetime(fit.parameters(), 5.0).unwrap();
                assert!(mean.is_some());
                assert_eq!(fit.expected_remaining_lifetime(5.0).unwrap().value, mean);
            }
        }
    }
}

#[test]
fn a_fitted_spend_shape_of_one_has_no_population_mean() {
    let refused = |r: Result<spend::FitMean, Error>| {
        assert_eq!(r.unwrap_err().kind(), ErrorKind::NotConvergent);
    };
    for size in [1.0, 100.0] {
        let rows = |weight: f64| {
            let rows = [
                (1, 2.0, 20.0),
                (1, 8.0, 20.0),
                (1, 30.0, 15.0),
                (1, 200.0, weight),
                (2, 4.0, 25.0),
                (2, 15.0, 20.0),
                (2, 80.0, 10.0),
                (3, 6.0, 20.0),
                (3, 18.0, 15.0),
                (5, 8.0, 20.0),
                (5, 14.0, 20.0),
            ];
            rows.map(|(x, m, w)| (x, m, w * size))
        };
        let shape = |weight: f64| spend_of(&rows(weight)).parameters().q;
        // More of the large purchases lower the shape.
        let one = turning_point(-60.0, -10.0, |w| shape(-w) > 1.0);
        again(&rows(-one), |rows| {
            let fit = spend_of(rows);
            assert!((fit.parameters().q - 1.0).abs() < 1e-10);
            refused(fit.population_mean());
            // A customer with purchases has a mean of their own.
            assert!(fit.conditional_mean(2, 10.0).is_ok());
        });
        for above in [1.0 + 2e-9, 1.0 + 2e-6, 1.001] {
            let weight = turning_point(one, -10.0, |w| shape(-w) > above);
            let fit = spend_of(&rows(-weight));
            let mean = spend::population_mean(fit.parameters()).unwrap();
            assert_eq!(fit.population_mean().unwrap().mean, mean);
        }
    }
}

/// The example in the documentation of `Fit::expected_remaining_lifetime`.
#[test]
fn one_customer_decides_a_mean_near_a_shape_of_one() {
    let fit = |cancelled| {
        lifetimes_of(&[
            (true, 0.1, 800.0),
            (true, 1.0, cancelled),
            (true, 9.0, 818.0),
        ])
    };
    let mean = |cancelled| {
        let mean = fit(cancelled).expected_remaining_lifetime(0.0).unwrap();
        mean.value.map(f64::round)
    };
    assert_eq!((mean(1_114.0), mean(1_115.0)), (None, Some(3_569.0)));
    for cancelled in [1_114.0, 1_115.0] {
        let median = fit(cancelled).median_remaining_lifetime(0.0).unwrap().value;
        assert!((median - 1.0).abs() < 0.005, "{median}");
    }
}
