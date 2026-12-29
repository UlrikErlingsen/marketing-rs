// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Synthetic DiD with more earlier periods than control markets. Only the tiny penalty of
//! footnote 3 (Arkhangelsky et al. 2021) then chooses the period weights, and a solver that loses
//! it to rounding returns other weights and another estimate.

use marketing::geo_experiment::{SdidInput, SdidResult, synthetic_did};
use sha2::{Digest, Sha256};

#[derive(serde::Deserialize)]
struct Case {
    name: String,
    pre_periods: usize,
    control_outcomes: Vec<Vec<f64>>,
    treated_outcomes: Vec<Vec<f64>>,
    estimate: f64,
    unit_weights: Vec<f64>,
    time_weights: Vec<f64>,
}

fn cases() -> Vec<Case> {
    let raw = std::fs::read("tests/fixtures/sdid/few_controls.json").unwrap();
    let seal = std::fs::read_to_string("tests/fixtures/sdid/few_controls.seal.json").unwrap();
    let digest = Sha256::digest(&raw);
    let hash: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert!(seal.contains(&hash), "the keys do not match their seal");
    serde_json::from_slice(&raw).unwrap()
}

fn run(controls: &[Vec<f64>], treated: &[Vec<f64>], pre_periods: usize) -> SdidResult {
    let controls: Vec<&[f64]> = controls.iter().map(Vec::as_slice).collect();
    let treated: Vec<&[f64]> = treated.iter().map(Vec::as_slice).collect();
    synthetic_did(&SdidInput {
        control_outcomes: &controls,
        treated_outcomes: &treated,
        pre_periods,
    })
    .unwrap()
}

#[test]
fn exact_weights_with_few_controls() {
    for c in cases() {
        let r = run(&c.control_outcomes, &c.treated_outcomes, c.pre_periods);
        let gap = r.estimate - c.estimate;
        assert!(gap.abs() < 1e-9, "{}: estimate off by {gap:e}", c.name);
        for (x, y) in r.unit_weights.iter().zip(&c.unit_weights) {
            assert!((x - y).abs() < 1e-12, "{}: unit {x} {y}", c.name);
        }
        for (x, y) in r.time_weights.iter().zip(&c.time_weights) {
            assert!((x - y).abs() < 1e-12, "{}: period {x} {y}", c.name);
        }
    }
}

/// The next number up in every other outcome changes the estimate by rounding only.
#[test]
fn the_last_digit_does_not_matter() {
    // The last panel is left out. Two of its periods are equal but for a constant, so there the
    // penalty weighs any difference between them, however small.
    let mut cases = cases();
    assert_eq!(cases.pop().unwrap().name, "two_periods_a_constant_apart");
    for c in cases {
        let nudge = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let next = |(i, x): (usize, &f64)| if i % 2 == 0 { x.next_up() } else { *x };
            rows.iter()
                .map(|r| r.iter().enumerate().map(next).collect())
                .collect()
        };
        let before = run(&c.control_outcomes, &c.treated_outcomes, c.pre_periods);
        let after = run(
            &nudge(&c.control_outcomes),
            &nudge(&c.treated_outcomes),
            c.pre_periods,
        );
        let moved = after.estimate - before.estimate;
        assert!(moved.abs() < 1e-9, "{}: moved by {moved:e}", c.name);
    }
}
