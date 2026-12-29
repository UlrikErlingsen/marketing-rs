// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::tracking::randomized_response_prevalence`] and
//! [`marketing::tracking::randomized_response_power`].

use marketing::ErrorKind;
use marketing::tracking::{
    RandomizedResponseDesign, RandomizedResponseInput, RandomizedResponsePowerInput,
    randomized_response_power, randomized_response_prevalence,
};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "c56e5d47eb751352bfcce4040f062ba4d8b58e0467b900d81b9abdffea766319";
const EXPECTED_PAYLOAD_SHA256: &str =
    "145ae7522f89cf4f5ec3242cb6ea0922f245db17885d3993b8c6d1ad4f5d642e";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/randomized_response/expected.json");
    let actual_raw: String = Sha256::digest(raw.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(actual_raw, EXPECTED_RAW_SHA256, "raw SHA-256 mismatch");
    let data: Value = serde_json::from_str(raw).unwrap();
    assert_eq!(
        data["payload_sha256"].as_str().unwrap(),
        EXPECTED_PAYLOAD_SHA256,
        "payload_sha256 mismatch"
    );
    data
}

fn parse_design(v: &Value) -> RandomizedResponseDesign {
    match v["kind"].as_str().unwrap() {
        "mirrored" => RandomizedResponseDesign::Mirrored {
            p: v["p"].as_f64().unwrap(),
        },
        "disguised" => RandomizedResponseDesign::Disguised {
            p: v["p"].as_f64().unwrap(),
        },
        "forced" => RandomizedResponseDesign::Forced {
            p_forced_yes: v["p_forced_yes"].as_f64().unwrap(),
            p_forced_no: v["p_forced_no"].as_f64().unwrap(),
        },
        "unrelated" => RandomizedResponseDesign::UnrelatedQuestion {
            p_sensitive: v["p_sensitive"].as_f64().unwrap(),
            p_unrelated_yes: v["p_unrelated_yes"].as_f64().unwrap(),
        },
        other => panic!("unknown design {other}"),
    }
}

fn assert_close(label: &str, got: f64, exp: f64, abs_tol: f64, rel_tol: f64) {
    let diff = (got - exp).abs();
    let limit = abs_tol.max(rel_tol * exp.abs());
    assert!(
        diff <= limit,
        "{label}: got {got:.15e}, expected {exp:.15e}, diff {diff:.3e} > limit {limit:.3e}"
    );
}

#[test]
fn randomized_response_sealed_independent_keys() {
    let data = load_sealed_fixture();

    for case in data["prevalence_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let design = parse_design(&case["design"]);
        let got = randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: case["yes_count"].as_u64().unwrap() as usize,
            total_count: case["total_count"].as_u64().unwrap() as usize,
            design,
            confidence_level: case["confidence_level"].as_f64().unwrap(),
        })
        .unwrap();
        let exp = &case["expected"];
        assert_eq!(
            got.in_bounds,
            exp["in_bounds"].as_bool().unwrap(),
            "{name}.in_bounds"
        );
        assert_close(
            &format!("{name}.observed_yes_rate"),
            got.observed_yes_rate,
            exp["observed_yes_rate"].as_f64().unwrap(),
            1e-14,
            1e-14,
        );
        assert_close(
            &format!("{name}.design_c"),
            got.design_c,
            exp["design_c"].as_f64().unwrap(),
            1e-14,
            1e-14,
        );
        assert_close(
            &format!("{name}.design_d"),
            got.design_d,
            exp["design_d"].as_f64().unwrap(),
            1e-14,
            1e-14,
        );
        assert_close(
            &format!("{name}.prevalence_unconstrained"),
            got.prevalence_unconstrained,
            exp["prevalence_unconstrained"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.prevalence_mle"),
            got.prevalence_mle,
            exp["prevalence_mle"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.standard_error"),
            got.standard_error,
            exp["std_error"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        match (
            got.fisher_information_per_obs,
            exp["fisher_information_per_obs"].as_f64(),
        ) {
            (None, None) => {}
            (Some(g), Some(e)) => assert_close(&format!("{name}.fisher"), g, e, 1e-12, 1e-12),
            (g, e) => panic!("{name}.fisher mismatch: {g:?} vs {e:?}"),
        }
        assert_close(
            &format!("{name}.unconstrained_ci_lower"),
            got.unconstrained_ci_lower,
            exp["unconstrained_ci_lower"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.unconstrained_ci_upper"),
            got.unconstrained_ci_upper,
            exp["unconstrained_ci_upper"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        match (got.ci_lower, exp["ci_lower"].as_f64()) {
            (None, None) => {}
            (Some(g), Some(e)) => assert_close(&format!("{name}.ci_lower"), g, e, 1e-12, 1e-12),
            (g, e) => panic!("{name}.ci_lower mismatch: {g:?} vs {e:?}"),
        }
        match (got.ci_upper, exp["ci_upper"].as_f64()) {
            (None, None) => {}
            (Some(g), Some(e)) => assert_close(&format!("{name}.ci_upper"), g, e, 1e-12, 1e-12),
            (g, e) => panic!("{name}.ci_upper mismatch: {g:?} vs {e:?}"),
        }
    }

    for case in data["power_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let design = parse_design(&case["design"]);
        let got = randomized_response_power(&RandomizedResponsePowerInput {
            design,
            sample_size: case["n"].as_u64().unwrap() as usize,
            null_prevalence: case["null_prevalence"].as_f64().unwrap(),
            alt_prevalence: case["alt_prevalence"].as_f64().unwrap(),
            alpha: case["alpha"].as_f64().unwrap(),
        })
        .unwrap();
        assert_close(
            &format!("{name}.power"),
            got,
            case["expected"]["power"].as_f64().unwrap(),
            1e-11,
            1e-11,
        );
    }
}

#[test]
fn randomized_response_refusals() {
    assert_eq!(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 0,
            total_count: 0,
            design: RandomizedResponseDesign::Mirrored { p: 0.75 },
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 11,
            total_count: 10,
            design: RandomizedResponseDesign::Mirrored { p: 0.75 },
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 5,
            total_count: 10,
            design: RandomizedResponseDesign::Mirrored { p: 0.5 },
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 5,
            total_count: 10,
            design: RandomizedResponseDesign::Disguised { p: 0.5 },
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 5,
            total_count: 10,
            design: RandomizedResponseDesign::Forced {
                p_forced_yes: 0.5,
                p_forced_no: 0.5,
            },
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 5,
            total_count: 10,
            design: RandomizedResponseDesign::UnrelatedQuestion {
                p_sensitive: 0.0,
                p_unrelated_yes: 0.5,
            },
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
}

#[test]
fn randomized_response_out_of_bounds_avoids_zero_width_ci() {
    let forced = RandomizedResponseDesign::Forced {
        p_forced_yes: 0.2,
        p_forced_no: 0.2,
    };
    // Entire mapped Wilson interval lies strictly below 0: constrained CI is None (not [0, 0]),
    // while unconstrained CI remains finite with strictly positive width.
    let low = randomized_response_prevalence(&RandomizedResponseInput {
        yes_count: 20,
        total_count: 200,
        design: forced,
        confidence_level: 0.95,
    })
    .unwrap();
    assert!(!low.in_bounds);
    assert!(low.ci_lower.is_none() && low.ci_upper.is_none());
    assert!(low.unconstrained_ci_lower < low.unconstrained_ci_upper);
    assert!(low.unconstrained_ci_upper < 0.0);

    // Entire mapped Wilson interval lies strictly above 1: constrained CI is None (not [1, 1]).
    let high = randomized_response_prevalence(&RandomizedResponseInput {
        yes_count: 180,
        total_count: 200,
        design: forced,
        confidence_level: 0.95,
    })
    .unwrap();
    assert!(!high.in_bounds);
    assert!(high.ci_lower.is_none() && high.ci_upper.is_none());
    assert!(high.unconstrained_ci_lower < high.unconstrained_ci_upper);
    assert!(high.unconstrained_ci_lower > 1.0);

    // Slightly out-of-bounds estimate whose Wilson interval still overlaps (0, 1):
    // constrained CI is [0.0, hi] with strictly positive width.
    let partial = randomized_response_prevalence(&RandomizedResponseInput {
        yes_count: 38,
        total_count: 200,
        design: forced,
        confidence_level: 0.95,
    })
    .unwrap();
    assert!(!partial.in_bounds);
    assert_eq!(partial.ci_lower, Some(0.0));
    assert!(partial.ci_upper.unwrap() > 0.0);
    assert!(partial.unconstrained_ci_lower < 0.0 && partial.unconstrained_ci_upper > 0.0);
}

#[test]
fn randomized_response_power_refusals() {
    assert_eq!(
        randomized_response_power(&RandomizedResponsePowerInput {
            design: RandomizedResponseDesign::Mirrored { p: 0.75 },
            sample_size: 100,
            null_prevalence: 0.2,
            alt_prevalence: 0.2,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        randomized_response_power(&RandomizedResponsePowerInput {
            design: RandomizedResponseDesign::Mirrored { p: 1.0 },
            sample_size: 100,
            null_prevalence: 0.2,
            alt_prevalence: 0.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
}

proptest! {
    #[test]
    fn forced_and_unrelated_equivalence_holds_exactly(
        y in 0_usize..=200,
        p in 0.2_f64..0.95,
        q in 0.05_f64..0.95,
    ) {
        let p1 = (1.0 - p) * q;
        let p0 = (1.0 - p) * (1.0 - q);
        let r_forced = randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: y,
            total_count: 200,
            design: RandomizedResponseDesign::Forced {
                p_forced_yes: p1,
                p_forced_no: p0,
            },
            confidence_level: 0.95,
        }).unwrap();
        let r_unrel = randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: y,
            total_count: 200,
            design: RandomizedResponseDesign::UnrelatedQuestion {
                p_sensitive: p,
                p_unrelated_yes: q,
            },
            confidence_level: 0.95,
        }).unwrap();
        prop_assert!((r_forced.prevalence_unconstrained - r_unrel.prevalence_unconstrained).abs() <= 1e-12);
        prop_assert!((r_forced.standard_error - r_unrel.standard_error).abs() <= 1e-12);
        prop_assert!((r_forced.unconstrained_ci_lower - r_unrel.unconstrained_ci_lower).abs() <= 1e-12);
        prop_assert!((r_forced.unconstrained_ci_upper - r_unrel.unconstrained_ci_upper).abs() <= 1e-12);
        prop_assert!(r_forced.unconstrained_ci_lower < r_forced.unconstrained_ci_upper);
        match (
            r_forced.ci_lower,
            r_forced.ci_upper,
            r_unrel.ci_lower,
            r_unrel.ci_upper,
        ) {
            (Some(fl), Some(fu), Some(ul), Some(uu)) => {
                prop_assert!((fl - ul).abs() <= 1e-12);
                prop_assert!((fu - uu).abs() <= 1e-12);
                prop_assert!(fl < fu);
                prop_assert!(fl <= r_forced.prevalence_mle + 1e-12);
                prop_assert!(r_forced.prevalence_mle <= fu + 1e-12);
            }
            (None, None, None, None) => {
                prop_assert!(
                    r_forced.unconstrained_ci_upper <= 0.0
                        || r_forced.unconstrained_ci_lower >= 1.0
                );
            }
            other => prop_assert!(false, "CI presence mismatch: {other:?}"),
        }
    }
}
