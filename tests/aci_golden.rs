// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and Lemma 4.1 / Proposition 4.1 property tests
//! for [`marketing::conformal::aci_step`] and [`marketing::conformal::aci_trajectory`].

use marketing::ErrorKind;
use marketing::conformal::{AciRegime, AciStepInput, AciTrajectoryInput, aci_step, aci_trajectory};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "90c3245b421103f19c3edf8aad407ab0ce4757ff563f063b9b608935c407ce4a";
const EXPECTED_PAYLOAD_SHA256: &str =
    "f71546848dc171dd6b02d229442e727b3bea6f05c1e20ce3b3527e3e9672fe4c";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/aci/expected.json");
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
fn aci_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 5);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let init_a = case["initial_alpha"].as_f64().unwrap();
        let target_a = case["target_alpha"].as_f64().unwrap();
        let gamma = case["gamma"].as_f64().unwrap();
        let missed: Vec<bool> = case["missed_history"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect();

        let traj = aci_trajectory(&AciTrajectoryInput {
            initial_alpha: init_a,
            target_alpha: target_a,
            gamma,
            missed_history: &missed,
        })
        .unwrap();
        let exp = &case["expected"];
        let exp_levels: Vec<f64> = exp["levels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(traj.levels.len(), exp_levels.len());
        for (t, (&gv, &ev)) in traj.levels.iter().zip(exp_levels.iter()).enumerate() {
            assert_close(&format!("{name}.level[{t}]"), gv, ev, 1e-13, 1e-13);
        }
        assert_close(
            &format!("{name}.final_alpha"),
            traj.final_alpha,
            exp["final_alpha"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.realized"),
            traj.realized_miscoverage,
            exp["realized_miscoverage"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        match (traj.long_run_bound, exp["long_run_bound"].as_f64()) {
            (Some(gb), Some(eb)) => {
                assert_close(&format!("{name}.bound"), gb, eb, 1e-13, 1e-13);
            }
            (None, None) => {}
            other => panic!("{name}: bound mismatch {other:?}"),
        }
    }
}

#[test]
fn aci_refuses_invalid_inputs_and_classifies_regimes() {
    assert_eq!(
        aci_step(&AciStepInput {
            alpha_t: f64::NAN,
            target_alpha: 0.1,
            gamma: 0.05,
            missed: true,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        aci_step(&AciStepInput {
            alpha_t: 0.1,
            target_alpha: 0.0,
            gamma: 0.05,
            missed: true,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        aci_step(&AciStepInput {
            alpha_t: 0.1,
            target_alpha: 1.0,
            gamma: 0.05,
            missed: true,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        aci_step(&AciStepInput {
            alpha_t: 0.1,
            target_alpha: 0.1,
            gamma: 0.0,
            missed: true,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        aci_step(&AciStepInput {
            alpha_t: 0.1,
            target_alpha: 0.1,
            gamma: -0.1,
            missed: false,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        aci_trajectory(&AciTrajectoryInput {
            initial_alpha: 0.1,
            target_alpha: 0.1,
            gamma: 0.05,
            missed_history: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    let to_cover_all = aci_step(&AciStepInput {
        alpha_t: 0.05,
        target_alpha: 0.1,
        gamma: 0.1,
        missed: true,
    })
    .unwrap();
    assert!(to_cover_all.next_alpha < 0.0);
    assert_eq!(to_cover_all.next_regime, AciRegime::CoverAll);

    let to_empty = aci_step(&AciStepInput {
        alpha_t: 0.95,
        target_alpha: 0.5,
        gamma: 0.2,
        missed: false,
    })
    .unwrap();
    assert!(to_empty.next_alpha > 1.0);
    assert_eq!(to_empty.next_regime, AciRegime::EmptySet);
}

#[test]
fn aci_long_run_bound_requires_boundary_consistent_history() {
    // Impossible miss when alpha_t <= 0 (CoverAll cannot miss): Proposition 4.1 bound does not apply.
    let bad_cover_all = aci_trajectory(&AciTrajectoryInput {
        initial_alpha: 0.0,
        target_alpha: 0.1,
        gamma: 0.05,
        missed_history: &[true],
    })
    .unwrap();
    assert_eq!(bad_cover_all.cover_all_steps, 1);
    assert!(
        bad_cover_all.long_run_bound.is_none(),
        "CoverAll with missed=true must not report a Proposition 4.1 long_run_bound"
    );

    // Impossible cover when alpha_t >= 1 (EmptySet must miss): Proposition 4.1 bound does not apply.
    let bad_empty_set = aci_trajectory(&AciTrajectoryInput {
        initial_alpha: 0.85,
        target_alpha: 0.25,
        gamma: 0.8,
        missed_history: &[false, false, true],
    })
    .unwrap();
    // alpha_1 = 0.85 -> alpha_2 = 1.05 (EmptySet), step 2 has missed = false (impossible).
    assert_eq!(bad_empty_set.empty_set_steps, 2);
    assert!(
        bad_empty_set.long_run_bound.is_none(),
        "EmptySet with missed=false must not report a Proposition 4.1 long_run_bound"
    );

    // Mid-trajectory excursion below zero followed by impossible miss: also None.
    let mid_bad = aci_trajectory(&AciTrajectoryInput {
        initial_alpha: 0.1,
        target_alpha: 0.1,
        gamma: 0.2,
        missed_history: &[true, true, true],
    })
    .unwrap();
    assert!(mid_bad.levels[1] < 0.0);
    assert!(mid_bad.long_run_bound.is_none());

    // Valid excursions that obey CoverAll => missed=false and EmptySet => missed=true keep the bound.
    let valid_empty = aci_trajectory(&AciTrajectoryInput {
        initial_alpha: 0.85,
        target_alpha: 0.25,
        gamma: 0.8,
        missed_history: &[false, true, false],
    })
    .unwrap();
    assert_eq!(valid_empty.empty_set_steps, 1);
    assert!(valid_empty.long_run_bound.is_some());
    assert!(
        (valid_empty.realized_miscoverage - valid_empty.target_alpha).abs()
            <= valid_empty.long_run_bound.unwrap() + 1e-12
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn aci_closed_loop_satisfies_lemma_4_1_and_proposition_4_1(
        alpha1 in 0.01f64..0.99f64,
        target in 0.01f64..0.99f64,
        gamma in 0.01f64..0.5f64,
        threshold_draws in prop::collection::vec(0.0f64..1.0f64, 1..64),
    ) {
        // Simulate a history of misses that follows the boundary rules of Gibbs & Candes:
        // err_t = 0 when alpha_t <= 0 (CoverAll), err_t = 1 when alpha_t >= 1 (EmptySet), and
        // otherwise a miss when the draw is below 1 - alpha_t.
        let mut cur = alpha1;
        let mut misses = Vec::with_capacity(threshold_draws.len());
        for &u in &threshold_draws {
            let err = if cur <= 0.0 {
                false
            } else if cur >= 1.0 {
                true
            } else {
                u < (1.0 - cur)
            };
            misses.push(err);
            cur = aci_step(&AciStepInput {
                alpha_t: cur,
                target_alpha: target,
                gamma,
                missed: err,
            })
            .unwrap()
            .next_alpha;
        }
        let traj = aci_trajectory(&AciTrajectoryInput {
            initial_alpha: alpha1,
            target_alpha: target,
            gamma,
            missed_history: &misses,
        })
        .unwrap();
        // Lemma 4.1: all iterates lie in [-gamma, 1 + gamma].
        for &a in &traj.levels {
            assert!(
                a >= -gamma - 1e-12 && a <= 1.0 + gamma + 1e-12,
                "Lemma 4.1 violated: alpha_t={a} outside [-{gamma}, 1+{gamma}]"
            );
        }
        // Proposition 4.1: |mean(err_t) - target| <= (max{alpha1, 1 - alpha1} + gamma) / (T * gamma).
        let bound = traj.long_run_bound.unwrap();
        let diff = (traj.realized_miscoverage - target).abs();
        assert!(
            diff <= bound + 1e-11,
            "Prop. 4.1 violated: |{:.6} - {:.6}| = {:.6} > bound {:.6}",
            traj.realized_miscoverage,
            target,
            diff,
            bound
        );
    }
}
