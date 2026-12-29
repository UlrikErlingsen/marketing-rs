// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! `converged` says that a search came to rest, not that the data say anything about every parameter. Three customers
//! with the same number of repeat purchases each show no difference between customers. The small model says so. The
//! three larger models can report `converged` with a parameter at a wall that their documentation names.
//!
//! The likelihood hardly changes there. Whether one search comes to rest then hangs on the last digits of `ln` and `exp`,
//! which differ between operating systems. So each model gets twelve small files, and one is enough.

use marketing::{FitStatus, bgcnbdk, bgnbd, bgnbd_complaints as complaints};

/// The last purchases of three customers who were all seen for 50 weeks.
const LAST: [[f64; 3]; 12] = [
    [10.0, 20.0, 30.0],
    [5.0, 15.0, 25.0],
    [8.0, 16.0, 24.0],
    [12.0, 24.0, 36.0],
    [15.0, 25.0, 35.0],
    [20.0, 30.0, 40.0],
    [6.0, 18.0, 42.0],
    [10.0, 30.0, 45.0],
    [4.0, 22.0, 31.0],
    [7.0, 19.0, 44.0],
    [11.0, 23.0, 37.0],
    [14.0, 28.0, 41.0],
];
const AGE: f64 = 50.0;

/// Whether one of the files gives a converged fit with a parameter at a wall of the search, `exp(low)` or `exp(high)`.
/// Stops at the first.
fn one_rests_at_a_wall(low: f64, high: f64, fit: impl Fn([f64; 3]) -> (bool, Vec<f64>)) -> bool {
    LAST.iter().any(|&last| {
        let (converged, parameters) = fit(last);
        converged
            && (parameters.iter())
                .any(|p| (p.ln() - low).abs() < 0.01 || (p.ln() - high).abs() < 0.01)
    })
}

#[test]
fn a_converged_search_can_end_at_its_wall() {
    for last in LAST {
        let small = bgnbd::fit(&last.map(|last| bgnbd::History::new(1, last, AGE)));
        let status = small.unwrap().status();
        assert_ne!(status, FitStatus::InteriorMaximum, "{last:?}: {status:?}");
    }

    // With one repeat purchase each this model does not know the size of `a` and `b`, so here they bought twice.
    for k in [1, 2] {
        let found = one_rests_at_a_wall(-12.0, 16.0, |last| {
            let rows = last.map(|last| bgcnbdk::CustomerHistory::new(2, last, AGE).unwrap());
            let fit = bgcnbdk::fit(&rows, k).unwrap();
            let p = fit.params;
            // Two purchases per customer in 20 weeks on average.
            (fit.converged, vec![p.r, p.alpha / 10.0, p.a, p.b])
        });
        assert!(found, "k = {k}");
    }

    let found = one_rests_at_a_wall(-12.0, 12.0, |last| {
        let rows = last.map(|last| complaints::MbgNbdHistory::new(1, last, AGE).unwrap());
        let fit = complaints::fit_mbgnbd(&rows).unwrap();
        let p = fit.params;
        (fit.converged, vec![p.r, p.alpha / AGE, p.u_p, p.v_p])
    });
    assert!(found, "without complaints");

    // Three purchases and two later complaints each: without complaints this model does not know the size of `u_c` and `v_c`.
    let found = one_rests_at_a_wall(-12.0, 12.0, |last| {
        let rows =
            last.map(|last| complaints::ComplaintHistory::new(3, 0, 2, true, last, AGE).unwrap());
        let fit = complaints::fit(&rows).unwrap();
        let p = fit.params;
        let p = vec![p.r, p.alpha / AGE, p.a, p.b, p.s, p.beta / AGE];
        (fit.converged, p)
    });
    assert!(found, "with complaints");
}
