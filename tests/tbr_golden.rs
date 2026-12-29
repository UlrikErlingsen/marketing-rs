// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for `geo_experiment::time_based_regression`.

use marketing::ErrorKind;
use marketing::geo_experiment::{TimeBasedRegressionInput, time_based_regression};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "a02fe31cf8b9a195e0cc5578adcad07c1b1b7afab167bd0769602bd506349cac";
const EXPECTED_PAYLOAD_SHA256: &str =
    "5b508e15cabb64c503eda0d8e58fc397e22e19d6e3b6bc1332f38ecda5499ebc";

#[derive(Debug, Deserialize)]
struct Seal {
    raw_sha256: String,
    payload_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    pre_control: Vec<f64>,
    pre_treated: Vec<f64>,
    post_control: Vec<f64>,
    post_treated: Vec<f64>,
    confidence: f64,
    incremental_cost: Option<f64>,
    expected: Expected,
}

#[derive(Debug, Deserialize)]
struct Expected {
    pre_periods: usize,
    post_periods: usize,
    intercept: f64,
    slope: f64,
    residual_std: f64,
    pre_r_squared: f64,
    degrees_of_freedom: usize,
    counterfactual: Vec<f64>,
    pointwise_effect: Vec<f64>,
    cumulative_observed: f64,
    cumulative_counterfactual: f64,
    cumulative_effect: f64,
    cumulative_scale: f64,
    ci_lower: f64,
    ci_upper: f64,
    prob_positive: f64,
    iroas: Option<f64>,
    iroas_scale: Option<f64>,
    iroas_ci_lower: Option<f64>,
    iroas_ci_upper: Option<f64>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = 1.0_f64.max(expected.abs());
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:?}, expected={expected:?}, err={err:e} > tol={:e}",
        tol * scale
    );
}

#[test]
fn tbr_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/tbr/expected.json").expect("read tbr expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/tbr/expected.seal.json").expect("read tbr seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse tbr fixture");
    assert_eq!(fixture.cases.len(), 4);

    for case in &fixture.cases {
        let res = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &case.pre_control,
            pre_treated: &case.pre_treated,
            post_control: &case.post_control,
            post_treated: &case.post_treated,
            confidence_level: case.confidence,
            incremental_cost: case.incremental_cost,
        })
        .unwrap_or_else(|e| panic!("case {} failed: {e}", case.name));

        assert_eq!(res.pre_periods, case.expected.pre_periods);
        assert_eq!(res.post_periods, case.expected.post_periods);
        assert_eq!(res.df, case.expected.degrees_of_freedom);
        assert_close(
            res.intercept,
            case.expected.intercept,
            1e-11,
            &format!("{}.intercept", case.name),
        );
        assert_close(
            res.slope,
            case.expected.slope,
            1e-11,
            &format!("{}.slope", case.name),
        );
        assert_close(
            res.residual_std,
            case.expected.residual_std,
            1e-11,
            &format!("{}.residual_std", case.name),
        );
        assert_close(
            res.pre_r_squared,
            case.expected.pre_r_squared,
            1e-11,
            &format!("{}.pre_r_squared", case.name),
        );
        assert_close(
            res.cumulative_observed,
            case.expected.cumulative_observed,
            1e-11,
            &format!("{}.cum_obs", case.name),
        );
        assert_close(
            res.cumulative_counterfactual,
            case.expected.cumulative_counterfactual,
            1e-11,
            &format!("{}.cum_cf", case.name),
        );
        assert_close(
            res.cumulative_effect,
            case.expected.cumulative_effect,
            1e-11,
            &format!("{}.cum_eff", case.name),
        );
        // The key works out the formula. Where the line fits perfectly, its scale is zero and the function gives none.
        let perfect = case.expected.cumulative_scale == 0.0;
        for (label, actual, expected, tol) in [
            (
                "cum_scale",
                res.cumulative_scale,
                case.expected.cumulative_scale,
                1e-11,
            ),
            ("ci_lower", res.ci_lower, case.expected.ci_lower, 1e-10),
            ("ci_upper", res.ci_upper, case.expected.ci_upper, 1e-10),
            (
                "prob_pos",
                res.prob_positive,
                case.expected.prob_positive,
                1e-10,
            ),
        ] {
            let name = format!("{}.{label}", case.name);
            match actual {
                Some(actual) => assert_close(actual, expected, tol, &name),
                None => assert!(perfect, "{name}"),
            }
            assert_eq!(actual.is_none(), perfect, "{name}");
        }

        assert_eq!(
            res.post_counterfactual.len(),
            case.expected.counterfactual.len()
        );
        for (idx, (&a, &e)) in res
            .post_counterfactual
            .iter()
            .zip(case.expected.counterfactual.iter())
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.cf[{idx}]", case.name));
        }
        for (idx, (&a, &e)) in res
            .pointwise_effects
            .iter()
            .zip(case.expected.pointwise_effect.iter())
            .enumerate()
        {
            assert_close(a, e, 1e-11, &format!("{}.phi[{idx}]", case.name));
        }

        for (label, actual, expected) in [
            ("iroas", res.iroas, case.expected.iroas),
            ("iroas_scale", res.iroas_scale, case.expected.iroas_scale),
            (
                "iroas_ci_lower",
                res.iroas_ci_lower,
                case.expected.iroas_ci_lower,
            ),
            (
                "iroas_ci_upper",
                res.iroas_ci_upper,
                case.expected.iroas_ci_upper,
            ),
        ] {
            match (actual, expected) {
                (Some(a), Some(e)) => assert_close(a, e, 1e-10, &format!("{}.{label}", case.name)),
                (None, None) => {}
                (None, Some(_)) if perfect && label != "iroas" => {}
                other => panic!("{}.{label} mismatch: {other:?}", case.name),
            }
        }
    }
}

#[test]
fn tbr_refusals_and_invariance() {
    // Fewer than 3 pre-periods
    assert_eq!(
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[1.0, 2.0],
            pre_treated: &[2.0, 4.0],
            post_control: &[3.0],
            post_treated: &[6.0],
            confidence_level: 0.95,
            incremental_cost: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Empty post-period
    assert_eq!(
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[1.0, 2.0, 3.0],
            pre_treated: &[2.0, 4.0, 6.0],
            post_control: &[],
            post_treated: &[],
            confidence_level: 0.95,
            incremental_cost: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Mismatched pre lengths
    assert_eq!(
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[1.0, 2.0, 3.0],
            pre_treated: &[2.0, 4.0],
            post_control: &[3.0],
            post_treated: &[6.0],
            confidence_level: 0.95,
            incremental_cost: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Mismatched post lengths
    assert_eq!(
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[1.0, 2.0, 3.0],
            pre_treated: &[2.0, 4.0, 6.0],
            post_control: &[3.0, 4.0],
            post_treated: &[6.0],
            confidence_level: 0.95,
            incremental_cost: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Constant pre-period control -> not identified
    assert_eq!(
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[5.0, 5.0, 5.0],
            pre_treated: &[1.0, 2.0, 3.0],
            post_control: &[5.0],
            post_treated: &[4.0],
            confidence_level: 0.95,
            incremental_cost: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Invalid confidence
    assert_eq!(
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[1.0, 2.0, 3.0],
            pre_treated: &[2.0, 4.0, 6.0],
            post_control: &[3.0],
            post_treated: &[7.0],
            confidence_level: 0.0,
            incremental_cost: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Non-positive incremental cost
    assert_eq!(
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[1.0, 2.0, 3.0],
            pre_treated: &[2.0, 4.0, 6.0],
            post_control: &[3.0],
            post_treated: &[7.0],
            confidence_level: 0.95,
            incremental_cost: Some(0.0),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Non-finite input
    assert_eq!(
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[1.0, f64::INFINITY, 3.0],
            pre_treated: &[2.0, 4.0, 6.0],
            post_control: &[3.0],
            post_treated: &[7.0],
            confidence_level: 0.95,
            incremental_cost: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn tbr_control_volume_scaling_invariance(
        kappa in 0.25f64..=10.0,
        lift in -5.0f64..=10.0,
        pre_x in proptest::collection::vec(10.0f64..=100.0, 8),
        noise in proptest::collection::vec(-2.0f64..=2.0, 8),
    ) {
        // Skip near-constant pre_x
        let min_x = pre_x.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let max_x = pre_x.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        prop_assume!(max_x - min_x > 1.0);

        let pre_y: Vec<f64> = pre_x.iter().zip(&noise).map(|(&x, &e)| 5.0 + 1.5 * x + e).collect();
        let post_x = [40.0, 55.0, 70.0];
        let post_y: Vec<f64> = post_x.iter().map(|&x| 5.0 + 1.5 * x + lift).collect();

        let pre_x_scaled: Vec<f64> = pre_x.iter().map(|&x| kappa * x).collect();
        let post_x_scaled: Vec<f64> = post_x.iter().map(|&x| kappa * x).collect();

        // Kerman et al. (2017) Sec. 9.6: scaling control volume x by kappa leaves Delta(T),
        // cumulative scale, and iROAS invariant!
        let r1 = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &pre_x,
            pre_treated: &pre_y,
            post_control: &post_x,
            post_treated: &post_y,
            confidence_level: 0.95,
            incremental_cost: Some(10.0),
        })
        .unwrap();
        let r2 = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &pre_x_scaled,
            pre_treated: &pre_y,
            post_control: &post_x_scaled,
            post_treated: &post_y,
            confidence_level: 0.95,
            incremental_cost: Some(10.0),
        })
        .unwrap();

        prop_assert!((r1.cumulative_effect - r2.cumulative_effect).abs() <= 1e-9 * (1.0 + r1.cumulative_effect.abs()));
        prop_assert!((r1.cumulative_scale.unwrap() - r2.cumulative_scale.unwrap()).abs() <= 1e-9 * (1.0 + r1.cumulative_scale.unwrap().abs()));
        prop_assert!((r1.iroas.unwrap() - r2.iroas.unwrap()).abs() <= 1e-9 * (1.0 + r1.iroas.unwrap().abs()));
    }
}
