// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
use marketing::sbg::{self as duration, Parameters};
use serde_json::Value;
#[test]
fn subnormal_series_witness_and_rounded_threshold_refuse() {
    let p = Parameters {
        alpha: 0.5,
        beta: 4.859409973523e-311,
    };
    assert!(duration::discounted_series(p, 2., Some(1), 2e-14, 1_000_000).is_err());
    for beta in [4.7388342003762e-311, 1e-309, 1e-310, 1e-320] {
        assert!(
            duration::discounted_series(Parameters { alpha: 0.5, beta }, 2., Some(1), 2e-14, 4096)
                .is_err()
        );
    }
}
#[test]
fn immutable_series_keys_meet_the_requested_stricter_tolerance() {
    let cases: Value =
        serde_json::from_str(include_str!("fixtures/sbg_duration/cases.json")).unwrap();
    let mut count = 0;
    for c in cases.as_array().unwrap() {
        if c["operation"] != "discounted_series" {
            continue;
        }
        let number = |x: &Value| x.as_str().unwrap().parse::<f64>().unwrap();
        let p = Parameters {
            alpha: number(&c["parameters"][0]),
            beta: number(&c["parameters"][1]),
        };
        let d = number(&c["discount"]);
        let got = duration::discounted_series(
            p,
            d,
            c["renewal"].as_u64().map(|n| n as u32),
            2e-14,
            1_000_000,
        )
        .unwrap();
        let lower = number(&c["expected_interval"][0]);
        let upper = number(&c["expected_interval"][1]);
        assert!(
            got.value >= lower - 2e-14 * lower && got.value <= upper + 2e-14 * upper,
            "{}",
            c["id"]
        );
        if d == 0. {
            assert_eq!(got.series_terms, 0);
            assert_eq!(got.remaining_upper_bound, 0.);
        } else {
            assert!(got.remaining_upper_bound > 0.);
        }
        count += 1;
    }
    assert_eq!(count, 140);
}
#[test]
fn unresolvable_requested_tolerance_refuses_without_relaxation() {
    let p = Parameters {
        alpha: 2.,
        beta: 3.,
    };
    assert!(duration::discounted_series(p, 0.25, Some(1), 1e-30, 4096).is_err());
    assert_eq!(
        duration::discounted_series(p, 0., Some(1), 1e-30, 4096)
            .unwrap()
            .value,
        3.
    );
    assert!(duration::discounted_series(p, 0.25, Some(1), 2e-14, 1).is_err());
    assert!(duration::discounted_series(p, 0.25, Some(0), 2e-14, 4096).is_err());
}
