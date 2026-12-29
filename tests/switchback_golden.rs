// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::experiment::switchback_zero_carryover`].

use marketing::ErrorKind;
use marketing::experiment::{SwitchbackArm, SwitchbackInput, switchback_zero_carryover};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "c6fae9af57b60a98c65d4e53e4a61aa60db80e16a38082bb9d3752ddde0053c1";
const EXPECTED_PAYLOAD_SHA256: &str =
    "e259a86329fcfda805938d58a53126885aec4bff432507effe7049396d65d1ec";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/switchback/expected.json");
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

fn parse_arms(v: &Value) -> Vec<SwitchbackArm> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| match x.as_str().unwrap() {
            "T" => SwitchbackArm::Treatment,
            "C" => SwitchbackArm::Control,
            other => panic!("unexpected arm label {other}"),
        })
        .collect()
}

fn parse_outcomes(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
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
fn switchback_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 10);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let arms = parse_arms(&case["assignments"]);
        let outcomes = parse_outcomes(&case["outcomes"]);
        let m = case["carryover_order"].as_u64().unwrap() as usize;
        let p = case["assignment_probability"].as_f64().unwrap();

        let res = switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &outcomes,
            carryover_order: m,
            assignment_probability: p,
        });
        let exp = &case["expected"];
        match exp["status"].as_str().unwrap() {
            "invalid" => {
                let err = res.expect_err(&format!("{name}: expected InvalidInput"));
                assert_eq!(err.kind(), ErrorKind::InvalidInput, "{name}: {err}");
                continue;
            }
            "not_identified" => {
                let err = res.expect_err(&format!("{name}: expected NotIdentified"));
                assert_eq!(err.kind(), ErrorKind::NotIdentified, "{name}: {err}");
                continue;
            }
            _ => {}
        }

        let got = res.unwrap_or_else(|e| panic!("{name}: unexpected error {e}"));
        assert_eq!(
            got.treatment_blocks,
            exp["treatment_blocks"].as_u64().unwrap() as usize
        );
        assert_eq!(
            got.control_blocks,
            exp["control_blocks"].as_u64().unwrap() as usize
        );
        assert_eq!(
            got.total_blocks,
            exp["total_blocks"].as_u64().unwrap() as usize
        );
        assert_close(
            &format!("{name}.treatment_mean"),
            got.treatment_mean,
            exp["treatment_mean"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.control_mean"),
            got.control_mean,
            exp["control_mean"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.effect"),
            got.effect,
            exp["effect"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.variance"),
            got.variance.unwrap(),
            exp["variance"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.standard_error"),
            got.standard_error.unwrap(),
            exp["standard_error"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
    }
}

#[test]
fn switchback_refuses_all_unverified_or_malformed_designs() {
    let arms = [SwitchbackArm::Treatment, SwitchbackArm::Control];
    let outcomes = [10.0, 6.0];

    // Non-zero carryover
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &outcomes,
            carryover_order: 1,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &outcomes,
            carryover_order: 2,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Out-of-domain assignment probabilities
    for &bad_p in &[0.0, 1.0, -0.1, 1.2, f64::NAN, f64::INFINITY] {
        assert_eq!(
            switchback_zero_carryover(&SwitchbackInput {
                assignments: &arms,
                outcomes: &outcomes,
                carryover_order: 0,
                assignment_probability: bad_p,
            })
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
    }
    // Empty, single-block, length mismatch, non-finite outcome
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[],
            outcomes: &[],
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[SwitchbackArm::Treatment],
            outcomes: &[10.0],
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &[10.0],
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &[f64::INFINITY, 6.0],
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Single-arm realization (no contrast) -> NotIdentified
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[
                SwitchbackArm::Treatment,
                SwitchbackArm::Treatment,
                SwitchbackArm::Treatment,
            ],
            outcomes: &[1.0, 2.0, 3.0],
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
}

#[test]
fn switchback_accepts_unequal_splits_and_reports_conservative_variance() {
    // 3 treated, 1 control under Bernoulli(0.5): valid zero-carryover realization.
    // Exact Horvitz-Thompson effect = (1/4) * (2*(12 + 14 + 13) - 2*9) = 15.0.
    // Conservative variance = (4 / 16) * (12^2 + 14^2 + 13^2 + 9^2) = 590 / 4 = 147.5.
    let res = switchback_zero_carryover(&SwitchbackInput {
        assignments: &[
            SwitchbackArm::Treatment,
            SwitchbackArm::Treatment,
            SwitchbackArm::Treatment,
            SwitchbackArm::Control,
        ],
        outcomes: &[12.0, 14.0, 13.0, 9.0],
        carryover_order: 0,
        assignment_probability: 0.5,
    })
    .expect("unequal split of Bernoulli(0.5) blocks must be accepted");
    assert_eq!(res.treatment_blocks, 3);
    assert_eq!(res.control_blocks, 1);
    assert_close("unequal.effect", res.effect, 15.0, 1e-12, 1e-12);
    assert_close(
        "unequal.variance",
        res.variance.unwrap(),
        147.5,
        1e-12,
        1e-12,
    );
    assert_close(
        "unequal.se",
        res.standard_error.unwrap(),
        147.5_f64.sqrt(),
        1e-12,
        1e-12,
    );

    // Goes through all 2^T assignments (T = 6) for q = 0.5 and q = 0.35 and checks, up to rounding,
    // that E[effect] == tau_0 and E[variance] == Var(effect) + (1/T^2) * sum_t tau_t^2 >= Var(effect),
    // with equality under the sharp null Y_t(1) = Y_t(0).
    let y0 = [10.0, 12.0, 8.0, 15.0, 9.0, 11.0];
    for &(label, y1) in &[
        ("sharp_null", [10.0, 12.0, 8.0, 15.0, 9.0, 11.0]),
        ("nonzero_effect", [13.0, 14.0, 10.5, 19.0, 11.0, 15.5]),
    ] {
        let t = y0.len();
        let true_tau: f64 = (0..t).map(|i| y1[i] - y0[i]).sum::<f64>() / (t as f64);
        let sq_tau_bias: f64 =
            (0..t).map(|i| (y1[i] - y0[i]).powi(2)).sum::<f64>() / ((t * t) as f64);
        for &q in &[0.5_f64, 0.35_f64] {
            let mut e_tau = 0.0_f64;
            let mut e_tau2 = 0.0_f64;
            let mut e_var_hat = 0.0_f64;
            for mask in 0..(1usize << t) {
                let mut prob = 1.0_f64;
                let mut arms = Vec::with_capacity(t);
                let mut obs = Vec::with_capacity(t);
                let mut n_t = 0usize;
                for i in 0..t {
                    if ((mask >> i) & 1) == 1 {
                        prob *= q;
                        arms.push(SwitchbackArm::Treatment);
                        obs.push(y1[i]);
                        n_t += 1;
                    } else {
                        prob *= 1.0 - q;
                        arms.push(SwitchbackArm::Control);
                        obs.push(y0[i]);
                    }
                }
                let (eff, var_u) = if n_t > 0 && n_t < t {
                    let r = switchback_zero_carryover(&SwitchbackInput {
                        assignments: &arms,
                        outcomes: &obs,
                        carryover_order: 0,
                        assignment_probability: q,
                    })
                    .unwrap();
                    (r.effect, r.variance.unwrap())
                } else {
                    // Single-arm realizations (refused in API) included in the exact 2^T theoretical expectation.
                    let z: Vec<f64> = arms
                        .iter()
                        .zip(&obs)
                        .map(|(a, &y)| match a {
                            SwitchbackArm::Treatment => y / q,
                            SwitchbackArm::Control => -y / (1.0 - q),
                        })
                        .collect();
                    let eff = z.iter().sum::<f64>() / (t as f64);
                    let var_u = z.iter().map(|v| v * v).sum::<f64>() / ((t * t) as f64);
                    (eff, var_u)
                };
                e_tau += prob * eff;
                e_tau2 += prob * eff * eff;
                e_var_hat += prob * var_u;
            }
            let true_var = e_tau2 - e_tau * e_tau;
            assert_close(
                &format!("{label}_q{q}_unbiased"),
                e_tau,
                true_tau,
                1e-11,
                1e-11,
            );
            assert_close(
                &format!("{label}_q{q}_var_identity"),
                e_var_hat,
                true_var + sq_tau_bias,
                1e-10,
                1e-10,
            );
            assert!(e_var_hat + 1e-11 >= true_var);
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn switchback_matches_ht_formula_and_is_shift_scale_equivariant(
        t_vals in prop::collection::vec(-1e4f64..1e4f64, 1..12),
        c_vals in prop::collection::vec(-1e4f64..1e4f64, 1..12),
        shift in -1e4f64..1e4f64,
        scale in 0.1f64..10.0f64,
        q in 0.15f64..0.85f64,
    ) {
        // Unequal splits (t_vals.len() != c_vals.len() allowed) at general q in (0, 1).
        let mut arms = Vec::with_capacity(t_vals.len() + c_vals.len());
        let mut outcomes = Vec::with_capacity(t_vals.len() + c_vals.len());
        for &y in &t_vals {
            arms.push(SwitchbackArm::Treatment);
            outcomes.push(y);
        }
        for &y in &c_vals {
            arms.push(SwitchbackArm::Control);
            outcomes.push(y);
        }
        let n_tot = outcomes.len();

        let res = switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &outcomes,
            carryover_order: 0,
            assignment_probability: q,
        })
        .unwrap();
        let z_vec: Vec<f64> = arms
            .iter()
            .zip(outcomes.iter())
            .map(|(a, &y)| match a {
                SwitchbackArm::Treatment => y / q,
                SwitchbackArm::Control => -y / (1.0 - q),
            })
            .collect();
        let ht: f64 = z_vec.iter().sum::<f64>() / (n_tot as f64);
        let var_u: f64 = z_vec.iter().map(|z| z * z).sum::<f64>() / ((n_tot * n_tot) as f64);
        assert_close("ht_equivalence", res.effect, ht, 1e-9, 1e-10);
        assert_close("var_u_equivalence", res.variance.unwrap(), var_u, 1e-8, 1e-10);
        assert_close("se_sqrt_var", res.standard_error.unwrap(), res.variance.unwrap().sqrt(), 1e-12, 1e-12);

        // Multiplicative scaling equivariance: effect scales by s, variance by s^2, SE by s.
        let scaled: Vec<f64> = outcomes.iter().map(|&v| v * scale).collect();
        let res_scale = switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &scaled,
            carryover_order: 0,
            assignment_probability: q,
        })
        .unwrap();
        assert_close("scale_equivariance", res_scale.effect, res.effect * scale, 1e-8, 1e-9);
        assert_close(
            "scale_variance",
            res_scale.variance.unwrap(),
            res.variance.unwrap() * scale * scale,
            1e-7,
            1e-9,
        );

        // In a balanced design with q = 0.5, adding a constant to every outcome keeps the effect.
        let k = t_vals.len().min(c_vals.len());
        let mut bal_arms = Vec::with_capacity(2 * k);
        let mut bal_y = Vec::with_capacity(2 * k);
        for i in 0..k {
            bal_arms.push(SwitchbackArm::Treatment);
            bal_y.push(t_vals[i]);
            bal_arms.push(SwitchbackArm::Control);
            bal_y.push(c_vals[i]);
        }
        let bal = switchback_zero_carryover(&SwitchbackInput {
            assignments: &bal_arms,
            outcomes: &bal_y,
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap();
        let shifted: Vec<f64> = bal_y.iter().map(|&v| v + shift).collect();
        let bal_shift = switchback_zero_carryover(&SwitchbackInput {
            assignments: &bal_arms,
            outcomes: &shifted,
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap();
        assert_close("shift_invariance", bal_shift.effect, bal.effect, 1e-8, 1e-8);
    }
}
