// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::experiment`] sequential A/B inference (`mSPRT` and confidence sequences).

use marketing::ErrorKind;
use marketing::experiment::{
    BoundedCsInput, MsprtNormalStepInput, MsprtNormalTrajectoryInput, MsprtTwoSampleInput,
    NormalMixtureCsInput, OptimalRhoInput, bounded_confidence_sequence, msprt_normal_step,
    msprt_normal_trajectory, msprt_two_sample_trajectory, normal_mixture_confidence_sequence,
    optimal_normal_mixture_rho,
};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "bffd3e8545f8a57b1266ee5c1dc84d09187bf8e9d8e8480b5b360ec50643960c";
const EXPECTED_PAYLOAD_SHA256: &str =
    "4d47cd0c78054928629e6a89f0160cacd4af46663e4c8448f2b25a2248cc3d7e";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/sequential_ab/expected.json");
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

fn assert_close(label: &str, got: f64, exp: f64, abs_tol: f64, rel_tol: f64) {
    let diff = (got - exp).abs();
    let limit = abs_tol.max(rel_tol * exp.abs());
    assert!(
        diff <= limit,
        "{label}: got {got:.15e}, expected {exp:.15e}, diff {diff:.3e} > limit {limit:.3e}"
    );
}

#[test]
fn sequential_ab_sealed_independent_keys() {
    let data = load_sealed_fixture();

    for case in data["optimal_rho_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let m = case["target_variance_time"].as_f64().unwrap();
        let alpha = case["alpha"].as_f64().unwrap();
        let got = optimal_normal_mixture_rho(&OptimalRhoInput {
            target_variance_time: m,
            alpha,
        })
        .unwrap();
        let exp = case["expected"]["rho"].as_f64().unwrap();
        assert_close(&format!("{name}.rho"), got, exp, 1e-12, 1e-12);
    }

    for case in data["msprt_single_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let obs: Vec<f64> = case["observations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let got = msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: &obs,
            null_mean: case["null_mean"].as_f64().unwrap(),
            variance: case["variance"].as_f64().unwrap(),
            mixing_variance: case["mixing_variance"].as_f64().unwrap(),
            alpha: case["alpha"].as_f64().unwrap(),
        })
        .unwrap();
        let exp = &case["expected"];
        assert_eq!(
            got.first_rejection_step,
            exp["first_rejection_step"].as_u64().map(|v| v as usize),
            "{name}.first_rejection_step"
        );
        assert_close(
            &format!("{name}.final_p_value"),
            got.final_p_value,
            exp["final_p_value"].as_f64().unwrap(),
            1e-13,
            1e-12,
        );
        assert_close(
            &format!("{name}.final_ci_lower"),
            got.final_ci_lower,
            exp["final_ci_lower"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.final_ci_upper"),
            got.final_ci_upper,
            exp["final_ci_upper"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        for (st, est) in got.steps.iter().zip(exp["steps"].as_array().unwrap()) {
            assert_eq!(st.n, est["n"].as_u64().unwrap() as usize);
            assert_close(
                &format!("{name}[{}].log_lr", st.n),
                st.log_likelihood_ratio,
                est["log_likelihood_ratio"].as_f64().unwrap(),
                1e-12,
                1e-12,
            );
            assert_close(
                &format!("{name}[{}].running_p", st.n),
                st.running_p_value,
                est["running_p_value"].as_f64().unwrap(),
                1e-13,
                1e-12,
            );
            assert_close(
                &format!("{name}[{}].half_width", st.n),
                st.half_width,
                est["half_width"].as_f64().unwrap(),
                1e-12,
                1e-12,
            );
        }
    }

    for case in data["msprt_two_sample_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let ctrl: Vec<f64> = case["control"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let trt: Vec<f64> = case["treatment"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let got = msprt_two_sample_trajectory(&MsprtTwoSampleInput {
            control: &ctrl,
            treatment: &trt,
            null_diff: case["null_diff"].as_f64().unwrap(),
            variance: case["variance"].as_f64().unwrap(),
            mixing_variance: case["mixing_variance"].as_f64().unwrap(),
            alpha: case["alpha"].as_f64().unwrap(),
        })
        .unwrap();
        let exp = &case["expected"];
        assert_eq!(
            got.first_rejection_step,
            exp["first_rejection_step"].as_u64().map(|v| v as usize),
            "{name}.first_rejection_step"
        );
        assert_close(
            &format!("{name}.final_p_value"),
            got.final_p_value,
            exp["final_p_value"].as_f64().unwrap(),
            1e-13,
            1e-12,
        );
        assert_close(
            &format!("{name}.final_ci_lower"),
            got.final_ci_lower,
            exp["final_ci_lower"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.final_ci_upper"),
            got.final_ci_upper,
            exp["final_ci_upper"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
    }

    for case in data["confidence_sequence_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let obs: Vec<f64> = case["observations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let rho = case["rho"].as_f64().unwrap();
        let alpha = case["alpha"].as_f64().unwrap();
        let got = if let Some(lo) = case.get("lower_bound").and_then(|v| v.as_f64()) {
            let hi = case["upper_bound"].as_f64().unwrap();
            bounded_confidence_sequence(&BoundedCsInput {
                observations: &obs,
                lower_bound: lo,
                upper_bound: hi,
                rho,
                alpha,
            })
            .unwrap()
        } else {
            let sigma = case["sub_gaussian_scale"].as_f64().unwrap();
            normal_mixture_confidence_sequence(&NormalMixtureCsInput {
                observations: &obs,
                sub_gaussian_scale: sigma,
                rho,
                alpha,
            })
            .unwrap()
        };
        let exp = &case["expected"];
        assert_close(
            &format!("{name}.final_mean"),
            got.final_mean,
            exp["final_mean"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.final_ci_lower"),
            got.final_ci_lower,
            exp["final_lower"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.final_ci_upper"),
            got.final_ci_upper,
            exp["final_upper"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        for (st, est) in got.steps.iter().zip(exp["steps"].as_array().unwrap()) {
            assert_close(
                &format!("{name}[{}].lower", st.n),
                st.ci_lower,
                est["lower"].as_f64().unwrap(),
                1e-12,
                1e-12,
            );
            assert_close(
                &format!("{name}[{}].upper", st.n),
                st.ci_upper,
                est["upper"].as_f64().unwrap(),
                1e-12,
                1e-12,
            );
        }
    }
}

#[test]
fn sequential_ab_refusals() {
    assert_eq!(
        optimal_normal_mixture_rho(&OptimalRhoInput {
            target_variance_time: 0.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimal_normal_mixture_rho(&OptimalRhoInput {
            target_variance_time: 10.0,
            alpha: 0.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimal_normal_mixture_rho(&OptimalRhoInput {
            target_variance_time: 10.0,
            alpha: 1.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        msprt_normal_step(&MsprtNormalStepInput {
            sample_mean: 0.0,
            sample_size: 0,
            null_mean: 0.0,
            variance: 1.0,
            mixing_variance: 1.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        msprt_normal_step(&MsprtNormalStepInput {
            sample_mean: 0.0,
            sample_size: 5,
            null_mean: 0.0,
            variance: 0.0,
            mixing_variance: 1.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        msprt_normal_step(&MsprtNormalStepInput {
            sample_mean: 0.0,
            sample_size: 5,
            null_mean: 0.0,
            variance: 1.0,
            mixing_variance: 0.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: &[],
            null_mean: 0.0,
            variance: 1.0,
            mixing_variance: 1.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        msprt_two_sample_trajectory(&MsprtTwoSampleInput {
            control: &[1.0, 2.0],
            treatment: &[1.0],
            null_diff: 0.0,
            variance: 1.0,
            mixing_variance: 1.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        normal_mixture_confidence_sequence(&NormalMixtureCsInput {
            observations: &[],
            sub_gaussian_scale: 1.0,
            rho: 1.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bounded_confidence_sequence(&BoundedCsInput {
            observations: &[0.5, 1.1],
            lower_bound: 0.0,
            upper_bound: 1.0,
            rho: 1.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bounded_confidence_sequence(&BoundedCsInput {
            observations: &[0.5],
            lower_bound: 1.0,
            upper_bound: 1.0,
            rho: 1.0,
            alpha: 0.05,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #[test]
    fn howard_cs_matches_johari_ci_under_exact_rho_tau_duality(
        obs in prop::collection::vec(-10.0_f64..10.0, 2..25),
        sigma in 0.2_f64..5.0,
        tau in 0.2_f64..5.0,
        alpha in 0.005_f64..0.25,
    ) {
        let var = sigma * sigma;
        let tau2 = tau * tau;
        let rho = var * var / tau2;
        let msprt = msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: &obs,
            null_mean: 0.0,
            variance: var,
            mixing_variance: tau2,
            alpha,
        }).unwrap();
        let cs = normal_mixture_confidence_sequence(&NormalMixtureCsInput {
            observations: &obs,
            sub_gaussian_scale: sigma,
            rho,
            alpha,
        }).unwrap();
        prop_assert!((msprt.final_ci_lower - cs.final_ci_lower).abs() <= 1e-11 * msprt.final_ci_lower.abs().max(1.0));
        prop_assert!((msprt.final_ci_upper - cs.final_ci_upper).abs() <= 1e-11 * msprt.final_ci_upper.abs().max(1.0));
        // The running p-value never rises and the running limits never widen.
        for w in msprt.steps.windows(2) {
            prop_assert!(w[1].running_p_value <= w[0].running_p_value + 1e-15);
            prop_assert!(w[1].running_ci_lower >= w[0].running_ci_lower - 1e-15);
            prop_assert!(w[1].running_ci_upper <= w[0].running_ci_upper + 1e-15);
        }
    }
}
