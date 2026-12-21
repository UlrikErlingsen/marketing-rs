// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Bit-identity regression tests for the BG/NBD forecast and cached multi-horizon [`Predictor`].
//!
//! Verifies that scalar [`bgnbd::predict`], single-lane [`Predictor::predict`], and multi-lane
//! [`Predictor::predict_lanes`] agree bit for bit (`f64::to_bits()`) on all three prediction fields, and
//! give the same error kind and message on each refusal, across ordinary, loyal, corner
//! (`ln a < -9, ln b > 13`), near-one (`|a - 1| <= 1/64`), zero-repeat, single-repeat, large-repeat,
//! equal-recency, lapsed, near-pole, and extreme BG/NBD inputs, on 22 horizons taken in four orders
//! (increasing, reversed, scrambled, and with repeats).
//!
//! The ordinary parameters `r = 0.243`, `alpha = 4.414`, `a = 0.793`, `b = 2.426` are the CDNOW estimates
//! of Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to the
//! Pareto/NBD Model, Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098, Table 2, p. 281.

use marketing::bgnbd::{self, History, LANES, Parameters, Prediction, Predictor};

fn assert_same_outcome(
    label: &str,
    a: Result<Prediction, marketing::Error>,
    b: Result<Prediction, marketing::Error>,
) {
    match (a, b) {
        (Ok(a), Ok(b)) => {
            assert_eq!(
                a.probability_active.to_bits(),
                b.probability_active.to_bits(),
                "{label}: probability_active bit mismatch ({a:?} vs {b:?})"
            );
            assert_eq!(
                a.expected_if_active.to_bits(),
                b.expected_if_active.to_bits(),
                "{label}: expected_if_active bit mismatch ({a:?} vs {b:?})"
            );
            assert_eq!(
                a.expected_purchases.to_bits(),
                b.expected_purchases.to_bits(),
                "{label}: expected_purchases bit mismatch ({a:?} vs {b:?})"
            );
        }
        (Err(a), Err(b)) => {
            assert_eq!(
                a.kind(),
                b.kind(),
                "{label}: error kind mismatch ({a:?} vs {b:?})"
            );
            assert_eq!(
                a.to_string(),
                b.to_string(),
                "{label}: error message mismatch ({a:?} vs {b:?})"
            );
        }
        (a, b) => panic!("{label}: outcome mismatch ({a:?} vs {b:?})"),
    }
}

fn parameter_regimes() -> Vec<(&'static str, Parameters)> {
    vec![
        (
            "ordinary_cdnow",
            Parameters {
                r: 0.243,
                alpha: 4.414,
                a: 0.793,
                b: 2.426,
            },
        ),
        (
            "ordinary_a_above_one",
            Parameters {
                r: 1.5,
                alpha: 8.2,
                a: 2.3,
                b: 5.1,
            },
        ),
        (
            "loyal_low_dropout",
            Parameters {
                r: 0.9,
                alpha: 12.0,
                a: 0.02,
                b: 80.0,
            },
        ),
        (
            "corner_ln_a_neg10p5_ln_b_14",
            Parameters {
                r: 1.25,
                alpha: 35.0,
                a: (-10.5_f64).exp(),
                b: (14.0_f64).exp(),
            },
        ),
        (
            "corner_ln_a_neg11p95_ln_b_15p99",
            Parameters {
                r: 1.2838525894071249,
                alpha: 39.16728682077722,
                a: 6.459333634743313e-6,
                b: 8816587.779812155,
            },
        ),
        (
            "corner_deep_ln_a_neg13_ln_b_16",
            Parameters {
                r: 0.65,
                alpha: 20.0,
                a: (-13.0_f64).exp(),
                b: (16.0_f64).exp(),
            },
        ),
        (
            "corner_small_r",
            Parameters {
                r: 0.15,
                alpha: 5.0,
                a: (-9.5_f64).exp(),
                b: (13.5_f64).exp(),
            },
        ),
        (
            "near_one_exact",
            Parameters {
                r: 1.1,
                alpha: 5.25,
                a: 1.0,
                b: 2.8,
            },
        ),
        (
            "near_one_above",
            Parameters {
                r: 1.1,
                alpha: 5.25,
                a: 1.0 + 1.0 / 128.0,
                b: 2.8,
            },
        ),
        (
            "near_one_below",
            Parameters {
                r: 1.1,
                alpha: 5.25,
                a: 1.0 - 1.0 / 128.0,
                b: 2.8,
            },
        ),
        (
            "just_outside_near_one_above",
            Parameters {
                r: 1.1,
                alpha: 5.25,
                a: 1.0 + 1.0 / 64.0 + 1e-6,
                b: 2.8,
            },
        ),
        (
            "just_outside_near_one_below",
            Parameters {
                r: 1.1,
                alpha: 5.25,
                a: 1.0 - 1.0 / 64.0 - 1e-6,
                b: 2.8,
            },
        ),
        (
            "large_r",
            Parameters {
                r: 200.0,
                alpha: 200.0,
                a: 0.8,
                b: 2.5,
            },
        ),
        (
            "tiny_b_x1_sensitive",
            Parameters {
                r: 0.5,
                alpha: 10.0,
                a: 0.2,
                b: 1e-17,
            },
        ),
        (
            "pole_a_plus_b_eq_1",
            Parameters {
                r: 0.7,
                alpha: 5.0,
                a: 0.4,
                b: 0.6,
            },
        ),
        (
            "near_pole",
            Parameters {
                r: 0.7,
                alpha: 5.0,
                a: 0.4,
                b: 0.6 + 1e-12,
            },
        ),
        (
            "divergent_posterior_regime",
            Parameters {
                r: 5.0,
                alpha: 2.0,
                a: 0.8,
                b: 1.5,
            },
        ),
        (
            "extreme_alpha_overflow_edge",
            Parameters {
                r: 1.0,
                alpha: 1e308,
                a: 2.0,
                b: 3.0,
            },
        ),
        (
            "extreme_subnormal_params",
            Parameters {
                r: f64::from_bits(1),
                alpha: f64::from_bits(1),
                a: f64::from_bits(1),
                b: f64::from_bits(1),
            },
        ),
    ]
}

fn history_regimes() -> Vec<(&'static str, History)> {
    vec![
        ("x0_short", History::new(0, 0.0, 10.0)),
        ("x0_standard", History::new(0, 0.0, 39.0)),
        ("x1_early", History::new(1, 1.0, 39.0)),
        ("x1_mid", History::new(1, 20.0, 39.0)),
        ("x1_equal_recency", History::new(1, 39.0, 39.0)),
        ("x3_active", History::new(3, 8.0, 12.0)),
        ("x7_standard", History::new(7, 27.5, 39.0)),
        ("x25_heavy", History::new(25, 30.0, 52.0)),
        ("x200_lapsed", History::new(200, 10.0, 50.0)),
        ("x1000_deep_lapsed", History::new(1000, 5.0, 100.0)),
    ]
}

const HORIZONS: [f64; 22] = [
    0.0,
    -0.0,
    -1.0,
    f64::NAN,
    f64::INFINITY,
    1e-12,
    1e-6,
    0.01,
    0.25,
    1.0,
    4.0,
    13.0,
    26.0,
    52.0,
    104.0,
    260.0,
    520.0,
    1000.0,
    5000.0,
    20000.0,
    1e6,
    1e300,
];

fn untouched() -> Result<Prediction, marketing::Error> {
    bgnbd::predict(
        Parameters {
            r: 1.0,
            alpha: 1.0,
            a: 1.0,
            b: 1.0,
        },
        History::new(0, 0.0, 1.0),
        -1.0,
    )
}

#[test]
fn predictor_matches_scalar_bit_for_bit_across_listed_regimes_and_four_orders() {
    let init = untouched();
    let increasing: Vec<usize> = (0..HORIZONS.len()).collect();
    let reversed: Vec<usize> = (0..HORIZONS.len()).rev().collect();
    let scrambled: Vec<usize> = (0..HORIZONS.len())
        .map(|i| (i * 7 + 3) % HORIZONS.len())
        .collect();
    let repeated: Vec<usize> = (0..HORIZONS.len()).map(|i| (i % 5) * 4).collect();

    let mut total_checks = 0usize;
    let mut answered = 0usize;
    let mut refused = 0usize;

    for (pname, p) in parameter_regimes() {
        for (hname, h) in history_regimes() {
            let scalar_results: Vec<_> = HORIZONS
                .iter()
                .map(|&hor| bgnbd::predict(p, h, hor))
                .collect();

            let mut pred_lanes = Predictor::new(p, h).unwrap();
            let mut pred_single = Predictor::new(p, h).unwrap();

            // Check single-lane Predictor::predict on every horizon.
            for (idx, &hor) in HORIZONS.iter().enumerate() {
                let got = pred_single.predict(hor);
                assert_same_outcome(
                    &format!("{pname}/{hname}/single[{idx}]({hor:e})"),
                    got,
                    scalar_results[idx],
                );
                total_checks += 1;
                if got.is_ok() {
                    answered += 1;
                } else {
                    refused += 1;
                }
            }

            // Check multi-lane Predictor::predict_lanes across increasing, reversed, scrambled, and repeated orders.
            for (order, seq) in [
                ("inc", &increasing[..]),
                ("rev", &reversed[..]),
                ("scr", &scrambled[..]),
                ("rep", &repeated[..]),
            ] {
                for chunk in seq.chunks(LANES) {
                    let mut lanes = [0.0; LANES];
                    for (l, &idx) in chunk.iter().enumerate() {
                        lanes[l] = HORIZONS[idx];
                    }
                    let mut out = [init; LANES];
                    pred_lanes.predict_lanes(&lanes, chunk.len(), &mut out);
                    for (l, &idx) in chunk.iter().enumerate() {
                        assert_same_outcome(
                            &format!("{pname}/{hname}/lanes-{order}({:e})", HORIZONS[idx]),
                            out[l],
                            scalar_results[idx],
                        );
                        total_checks += 1;
                    }
                }
            }
        }
    }

    assert!(total_checks >= 20_000, "checked {total_checks}");
    assert!(answered > 0 && refused > 0, "({answered}, {refused})");
}

#[test]
fn corner_whole_life_walk_matches_scalar_bit_for_bit_and_stays_monotone() {
    let month = 365.25 / 12.0 / 7.0;
    let corners = [
        (
            "corner_ln_a_neg10p5_ln_b_14",
            Parameters {
                r: 1.25,
                alpha: 35.0,
                a: (-10.5_f64).exp(),
                b: (14.0_f64).exp(),
            },
        ),
        (
            "corner_ln_a_neg11p95_ln_b_15p99",
            Parameters {
                r: 1.2838525894071249,
                alpha: 39.16728682077722,
                a: 6.459333634743313e-6,
                b: 8816587.779812155,
            },
        ),
    ];
    let histories = [
        History::new(0, 0.0, 32.0),
        History::new(1, 18.3, 32.0),
        History::new(2, 24.0, 40.0),
        History::new(5, 28.0, 32.0),
        History::new(15, 45.0, 52.0),
    ];
    let init = untouched();

    let mut checked = 0usize;
    for (cname, p) in corners {
        for (hi, &h) in histories.iter().enumerate() {
            let mut predictor = Predictor::new(p, h).unwrap();
            let mut previous = 0.0;
            // Walk 120 monthly horizons (10 years) in LANES-wide batches.
            for start in (1..=120u32).step_by(LANES) {
                let count = ((120 - start + 1) as usize).min(LANES);
                let mut horizons = [0.0; LANES];
                for (l, slot) in horizons.iter_mut().enumerate().take(count) {
                    *slot = f64::from(start + l as u32) * month;
                }
                let mut out = [init; LANES];
                predictor.predict_lanes(&horizons, count, &mut out);
                for l in 0..count {
                    let hor = horizons[l];
                    let scalar = bgnbd::predict(p, h, hor);
                    assert_same_outcome(
                        &format!("{cname}/h{hi}/m{}", start + l as u32),
                        out[l],
                        scalar,
                    );
                    let v = out[l].unwrap();
                    assert!(
                        v.expected_purchases >= previous,
                        "{cname}/h{hi}/m{}: cumulative forecast fell ({} < {previous})",
                        start + l as u32,
                        v.expected_purchases
                    );
                    if h.repeat_purchases == 0 {
                        assert_eq!(v.probability_active.to_bits(), 1.0_f64.to_bits());
                        assert_eq!(
                            v.expected_if_active.to_bits(),
                            v.expected_purchases.to_bits()
                        );
                    }
                    previous = v.expected_purchases;
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 1200);
}

#[test]
fn disproved_direct_retry_cases_preserve_exact_outcomes() {
    // Cases where the Euler candidate is disproved and the direct candidate qualifies, alongside corner
    // cases where the direct candidate cannot certify. Both scalar and cached paths must agree bit for bit.
    let cases = [
        (
            "direct_qualifies_high_r",
            Parameters {
                r: 26.8,
                alpha: 4.19e11,
                a: 9.68_f64.exp(),
                b: 2.80_f64.exp(),
            },
            History::new(7239, 0.0273, 0.0761),
            1768.0,
        ),
        (
            "direct_qualifies_very_high_x",
            Parameters {
                r: 2.1e11,
                alpha: 2.73e10,
                a: 10.24_f64.exp(),
                b: 11.67_f64.exp(),
            },
            History::new(575_479_218, 185.0, 185.0),
            1.607,
        ),
        (
            "corner_direct_impossible_x1",
            Parameters {
                r: 1.2838525894071249,
                alpha: 39.16728682077722,
                a: 6.459333634743313e-6,
                b: 8816587.779812155,
            },
            History::new(1, 18.3, 32.0),
            4.348214285714286,
        ),
        (
            "corner_direct_impossible_x0",
            Parameters {
                r: 1.2838525894071249,
                alpha: 39.16728682077722,
                a: 6.459333634743313e-6,
                b: 8816587.779812155,
            },
            History::new(0, 0.0, 32.0),
            2608.9285714285716,
        ),
    ];

    for (label, p, h, hor) in cases {
        let scalar = bgnbd::predict(p, h, hor);
        let mut pred = Predictor::new(p, h).unwrap();
        let cached = pred.predict(hor);
        assert_same_outcome(label, cached, scalar);
        // Repeat the same horizon through the warm predictor and check identical bits again.
        let repeat = pred.predict(hor);
        assert_same_outcome(&format!("{label}_repeat"), repeat, scalar);
    }
}
