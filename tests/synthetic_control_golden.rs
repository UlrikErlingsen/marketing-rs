// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for `geo_experiment`
//! Synthetic Control and Ridge Augmented Synthetic Control.

use marketing::ErrorKind;
use marketing::geo_experiment::{
    AugmentedScmInput, SyntheticControlInput, augmented_synthetic_control, synthetic_control,
};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "eb32979f02327a033bf3823a9722301cad2329617c8bbca91903fd0ce88623c9";
const EXPECTED_PAYLOAD_SHA256: &str =
    "571abfb510a95cb1ab82604602e0a288ea9862c94b5cdefe88291a4ade8cb780";

#[derive(Debug, Deserialize)]
struct Seal {
    raw_sha256: String,
    payload_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    scm_cases: Vec<ScmCase>,
    ascm_cases: Vec<AscmCase>,
}

#[derive(Debug, Deserialize)]
struct ScmCase {
    name: String,
    x1_pre: Vec<f64>,
    x0_donors_pre: Vec<Vec<f64>>,
    v_weights: Option<Vec<f64>>,
    y1_post: Vec<f64>,
    y0_donors_post: Vec<Vec<f64>>,
    expected: ExpectedScm,
}

#[derive(Debug, Deserialize)]
struct ExpectedScm {
    weights: Vec<f64>,
    pre_fit_values: Vec<f64>,
    pre_weighted_sse: f64,
    pre_rmse: f64,
    post_synthetic: Vec<f64>,
    post_effects: Vec<f64>,
    average_effect: f64,
    cumulative_effect: f64,
}

#[derive(Debug, Deserialize)]
struct AscmCase {
    name: String,
    y1_pre: Vec<f64>,
    y0_donors_pre: Vec<Vec<f64>>,
    y1_post: Vec<f64>,
    y0_donors_post: Vec<Vec<f64>>,
    ridge_lambda: f64,
    expected: ExpectedAscm,
}

#[derive(Debug, Deserialize)]
struct ExpectedAscm {
    scm_weights: Vec<f64>,
    augmented_weights: Vec<f64>,
    pre_imbalance_scm: Vec<f64>,
    pre_imbalance_augmented: Vec<f64>,
    pre_l2_scm: f64,
    pre_l2_augmented: f64,
    post_counterfactual_scm: Vec<f64>,
    post_counterfactual_augmented: Vec<f64>,
    post_effects: Vec<f64>,
    average_effect: f64,
    cumulative_effect: f64,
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
fn synthetic_control_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/synthetic_control/expected.json")
        .expect("read synthetic_control expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/synthetic_control/expected.seal.json")
            .expect("read seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse fixture");

    for case in &fixture.scm_cases {
        let x0_refs: Vec<&[f64]> = case.x0_donors_pre.iter().map(Vec::as_slice).collect();
        let y0_refs: Vec<&[f64]> = case.y0_donors_post.iter().map(Vec::as_slice).collect();
        let res = synthetic_control(&SyntheticControlInput {
            treated_pre: &case.x1_pre,
            donors_pre: &x0_refs,
            predictor_weights: case.v_weights.as_deref(),
            treated_post: &case.y1_post,
            donors_post: &y0_refs,
        })
        .unwrap_or_else(|e| panic!("scm case {} failed: {e}", case.name));

        for (i, (&a, &e)) in res.weights.iter().zip(&case.expected.weights).enumerate() {
            assert_close(a, e, 1e-10, &format!("{}.w[{i}]", case.name));
        }
        for (i, (&a, &e)) in res
            .pre_fitted
            .iter()
            .zip(&case.expected.pre_fit_values)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.pre_fit[{i}]", case.name));
        }
        assert_close(
            res.pre_weighted_sse,
            case.expected.pre_weighted_sse,
            1e-10,
            &format!("{}.sse", case.name),
        );
        assert_close(
            res.pre_rmse,
            case.expected.pre_rmse,
            1e-10,
            &format!("{}.rmse", case.name),
        );
        for (i, (&a, &e)) in res
            .post_counterfactual
            .iter()
            .zip(&case.expected.post_synthetic)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.post_syn[{i}]", case.name));
        }
        for (i, (&a, &e)) in res
            .post_effects
            .iter()
            .zip(&case.expected.post_effects)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.eff[{i}]", case.name));
        }
        assert_close(
            res.average_effect,
            case.expected.average_effect,
            1e-10,
            &format!("{}.avg", case.name),
        );
        assert_close(
            res.cumulative_effect,
            case.expected.cumulative_effect,
            1e-10,
            &format!("{}.cum", case.name),
        );
    }

    for case in &fixture.ascm_cases {
        let y0_pre_refs: Vec<&[f64]> = case.y0_donors_pre.iter().map(Vec::as_slice).collect();
        let y0_post_refs: Vec<&[f64]> = case.y0_donors_post.iter().map(Vec::as_slice).collect();
        let res = augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &case.y1_pre,
            donors_pre: &y0_pre_refs,
            treated_post: &case.y1_post,
            donors_post: &y0_post_refs,
            ridge_lambda: case.ridge_lambda,
        })
        .unwrap_or_else(|e| panic!("ascm case {} failed: {e}", case.name));

        for (i, (&a, &e)) in res
            .scm_weights
            .iter()
            .zip(&case.expected.scm_weights)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.scm_w[{i}]", case.name));
        }
        for (i, (&a, &e)) in res
            .augmented_weights
            .iter()
            .zip(&case.expected.augmented_weights)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.aug_w[{i}]", case.name));
        }
        for (i, (&a, &e)) in res
            .pre_imbalance_scm
            .iter()
            .zip(&case.expected.pre_imbalance_scm)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.imb_scm[{i}]", case.name));
        }
        for (i, (&a, &e)) in res
            .pre_imbalance_augmented
            .iter()
            .zip(&case.expected.pre_imbalance_augmented)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.imb_aug[{i}]", case.name));
        }
        assert_close(
            res.pre_l2_scm,
            case.expected.pre_l2_scm,
            1e-10,
            &format!("{}.l2_scm", case.name),
        );
        assert_close(
            res.pre_l2_augmented,
            case.expected.pre_l2_augmented,
            1e-10,
            &format!("{}.l2_aug", case.name),
        );
        for (i, (&a, &e)) in res
            .post_counterfactual_scm
            .iter()
            .zip(&case.expected.post_counterfactual_scm)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.cf_scm[{i}]", case.name));
        }
        for (i, (&a, &e)) in res
            .post_counterfactual_augmented
            .iter()
            .zip(&case.expected.post_counterfactual_augmented)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.cf_aug[{i}]", case.name));
        }
        for (i, (&a, &e)) in res
            .post_effects
            .iter()
            .zip(&case.expected.post_effects)
            .enumerate()
        {
            assert_close(a, e, 1e-10, &format!("{}.eff[{i}]", case.name));
        }
        assert_close(
            res.average_effect,
            case.expected.average_effect,
            1e-10,
            &format!("{}.avg", case.name),
        );
        assert_close(
            res.cumulative_effect,
            case.expected.cumulative_effect,
            1e-10,
            &format!("{}.cum", case.name),
        );
    }
}

#[test]
fn synthetic_control_refusals() {
    // Tied pre-treatment fit with conflicting post-treatment predictions must refuse NotIdentified
    let err = synthetic_control(&SyntheticControlInput {
        treated_pre: &[1.0, 2.0],
        donors_pre: &[&[1.0, 2.0], &[1.0, 2.0]],
        predictor_weights: None,
        treated_post: &[4.0],
        donors_post: &[&[3.0], &[5.0]],
    })
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotIdentified);

    // Invalid inputs
    assert_eq!(
        synthetic_control(&SyntheticControlInput {
            treated_pre: &[],
            donors_pre: &[&[1.0]],
            predictor_weights: None,
            treated_post: &[2.0],
            donors_post: &[&[2.0]],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        synthetic_control(&SyntheticControlInput {
            treated_pre: &[1.0],
            donors_pre: &[&[1.0]],
            predictor_weights: Some(&[0.0]),
            treated_post: &[2.0],
            donors_post: &[&[2.0]],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &[1.0],
            donors_pre: &[&[1.0]],
            treated_post: &[2.0],
            donors_post: &[&[2.0]],
            ridge_lambda: 0.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &[1.0],
            donors_pre: &[&[1.0]],
            treated_post: &[2.0],
            donors_post: &[&[2.0]],
            ridge_lambda: -1.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #[test]
    fn ascm_weights_sum_to_one_and_reduce_pre_imbalance(
        shift in 2.0_f64..15.0_f64,
        lambda in 0.5_f64..20.0_f64,
    ) {
        let d1 = [10.0, 12.0, 14.0, 15.0];
        let d2 = [15.0, 18.0, 20.0, 23.0];
        let d3 = [12.0, 14.0, 18.0, 20.0];
        let y1_pre = [15.0 + shift, 18.0 + shift, 20.0 + shift, 23.0 + shift];
        let res = augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &y1_pre,
            donors_pre: &[&d1, &d2, &d3],
            treated_post: &[30.0 + shift],
            donors_post: &[&[16.0], &[25.0], &[22.0]],
            ridge_lambda: lambda,
        })
        .unwrap();
        let w_sum: f64 = res.augmented_weights.iter().sum();
        prop_assert!((w_sum - 1.0).abs() <= 1e-11);
        prop_assert!(res.pre_l2_augmented <= res.pre_l2_scm + 1e-11);
    }
}
