// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// The contract of bgbb::discounted_expected_purchases and its checked Fit method: every refusal it documents, the
// work budget it shares with predict, and its series bound. Values are checked against the small-beta key in
// tests/bgbb_small_beta.rs and against closed forms in tests/bgbb_source_regressions.rs.
use marketing::bgbb::{self, History, Parameters};

// The BG/BB estimates of Peter S. Fader, Bruce G. S. Hardie and Jen Shang, 2010, Customer-Base Analysis in a
// Discrete-Time Noncontractual Setting, Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580, Table 4,
// p. 1093 (1.204, 0.750, 0.657, 2.783), rounded to two decimals.
const P: Parameters = Parameters {
    alpha: 1.2,
    beta: 0.75,
    gamma: 0.66,
    delta: 2.78,
};
fn h(n: u32, tx: u32, x: u32) -> History {
    History {
        opportunities: n,
        last_repeat_opportunity: tx,
        repeat_purchases: x,
        weight: 1.,
    }
}
fn message(r: Result<bgbb::DiscountedTransactions, marketing::Error>) -> String {
    r.unwrap_err().to_string()
}

#[test]
fn refusals_for_invalid_input_a_lost_discount_and_the_work_budget() {
    let bad = Parameters { beta: 0., ..P };
    assert_eq!(
        message(bgbb::discounted_expected_purchases(bad, h(6, 4, 2), 0.1)),
        "BG/BB parameters must be positive and finite."
    );
    assert!(bgbb::discounted_expected_purchases(P, h(6, 4, 0), 0.1).is_err());
    for d in [0., -0.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            message(bgbb::discounted_expected_purchases(P, h(6, 4, 2), d)),
            "BG/BB discounted remaining transactions require a positive finite per-period discount."
        );
    }
    // 1 / (1 + d) rounds to one.
    assert_eq!(
        message(bgbb::discounted_expected_purchases(P, h(6, 4, 2), 1e-17)),
        "The per-period discount is below floating-point precision."
    );
    // The budget of predict with no future periods: 2 (n - tx) <= 1,000,000.
    assert!(bgbb::discounted_expected_purchases(P, h(500_001, 1, 1), 0.1).is_ok());
    assert_eq!(
        message(bgbb::discounted_expected_purchases(
            P,
            h(500_002, 1, 1),
            0.1
        )),
        "BG/BB forecast exceeds the 1000000-step work budget."
    );
    assert!(bgbb::predict(P, h(500_002, 1, 1), 0).is_err());
    // Small discounts that exceeded the 1,000,000-term series cap in 0.3.0 now answer via the
    // Euler Beta-integral evaluator, with an error bound of at most 2e-14 of the value.
    let slow = Parameters {
        gamma: 1e-6,
        delta: 1e6,
        ..P
    };
    let answered = bgbb::discounted_expected_purchases(slow, h(6, 4, 2), 1e-7).unwrap();
    assert!(answered.value.is_finite() && answered.value > 0.);
    assert_eq!(answered.series_terms, 0);
    assert!(answered.remaining_upper_bound <= 2e-14 * answered.value);
}

#[test]
fn the_series_stops_within_its_bound() {
    for (n, tx, x) in [(6, 6, 6), (6, 5, 3), (6, 0, 0), (52, 40, 12)] {
        for d in [0.002, 0.1, 2.] {
            let r = bgbb::discounted_expected_purchases(P, h(n, tx, x), d).unwrap();
            assert!(r.value > 0. && r.series_terms >= 2);
            assert!(r.remaining_upper_bound >= 0.);
            assert!(
                r.remaining_upper_bound <= 2e-14 * r.value * (1. + 1e-12),
                "{r:?}"
            );
        }
    }
}

#[test]
fn the_term_count_includes_the_first_term() {
    // With discount 1e10, z = 1 / (1 + 1e10): after the second term the bound on the rest, about 1e-20 of the sum,
    // is below 2e-14 of it, so the series stops with two terms.
    let r = bgbb::discounted_expected_purchases(P, h(6, 4, 2), 1e10).unwrap();
    assert_eq!(r.series_terms, 2);
}
