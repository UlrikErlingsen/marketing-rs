// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, tie-splitting tests, refusal checks, and property tests of the order of the
//! bounds, arm swaps, shifts and scaling for [`marketing::experiment::lee_bounds`].

use marketing::ErrorKind;
use marketing::experiment::{LeeBoundsInput, TrimmedArm, lee_bounds};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "d3034df5dc4691eed39b926f89a19fe04036d4777e9dc417ff7beef0444feb65";
const EXPECTED_PAYLOAD_SHA256: &str =
    "1dce9450b7a83d596ef366f484db4299c19ca802c5f63d993c32b211b9351af5";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/lee_bounds/expected.json");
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

fn parse_f64_vec(v: &Value) -> Vec<f64> {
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
fn lee_bounds_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 6);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let nt = case["treatment_invited"].as_u64().unwrap() as usize;
        let nc = case["control_invited"].as_u64().unwrap() as usize;
        let yt = parse_f64_vec(&case["treatment_outcomes"]);
        let yc = parse_f64_vec(&case["control_outcomes"]);

        let res = lee_bounds(&LeeBoundsInput {
            control_invited: nc,
            control_outcomes: &yc,
            treatment_invited: nt,
            treatment_outcomes: &yt,
        });
        let exp = &case["expected"];
        if exp["status"].as_str().unwrap() == "not_identified" {
            let err = res.expect_err(&format!("{name}: expected NotIdentified"));
            assert_eq!(err.kind(), ErrorKind::NotIdentified, "{name}: {err}");
            continue;
        }

        let got = res.unwrap();
        let exp_arm = match exp["trimmed_arm"].as_str().unwrap() {
            "Treatment" => TrimmedArm::Treatment,
            "Control" => TrimmedArm::Control,
            "None" => TrimmedArm::None,
            other => panic!("unknown arm {other}"),
        };
        assert_eq!(got.trimmed_arm, exp_arm, "{name}.trimmed_arm");
        assert_close(
            &format!("{name}.trimmed_share"),
            got.trimmed_share,
            exp["p_0"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.retained_share"),
            got.retained_share,
            exp["retained_share"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.trimmed_lower"),
            got.trimmed_arm_lower_mean,
            exp["trimmed_arm_lower_mean"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.trimmed_upper"),
            got.trimmed_arm_upper_mean,
            exp["trimmed_arm_upper_mean"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.lower_bound"),
            got.lower_bound,
            exp["lower_bound"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.upper_bound"),
            got.upper_bound,
            exp["upper_bound"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
    }
}

#[test]
fn lee_bounds_refuses_invalid_inputs_and_handles_ties_permutationally() {
    assert_eq!(
        lee_bounds(&LeeBoundsInput {
            control_invited: 5,
            control_outcomes: &[1.0],
            treatment_invited: 0,
            treatment_outcomes: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lee_bounds(&LeeBoundsInput {
            control_invited: 0,
            control_outcomes: &[],
            treatment_invited: 5,
            treatment_outcomes: &[1.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lee_bounds(&LeeBoundsInput {
            control_invited: 2,
            control_outcomes: &[1.0],
            treatment_invited: 2,
            treatment_outcomes: &[1.0, 2.0, 3.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lee_bounds(&LeeBoundsInput {
            control_invited: 5,
            control_outcomes: &[1.0],
            treatment_invited: 5,
            treatment_outcomes: &[1.0, f64::NAN],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lee_bounds(&LeeBoundsInput {
            control_invited: 5,
            control_outcomes: &[1.0],
            treatment_invited: 5,
            treatment_outcomes: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );

    // Explicitly verify heavy ties at cutoff across permutations:
    let a = lee_bounds(&LeeBoundsInput {
        control_invited: 5,
        control_outcomes: &[2.0, 4.0, 6.0],
        treatment_invited: 5,
        treatment_outcomes: &[2.0, 2.0, 2.0, 8.0],
    })
    .unwrap();
    let b = lee_bounds(&LeeBoundsInput {
        control_invited: 5,
        control_outcomes: &[6.0, 2.0, 4.0],
        treatment_invited: 5,
        treatment_outcomes: &[8.0, 2.0, 2.0, 2.0],
    })
    .unwrap();
    assert_eq!(a.trimmed_arm_lower_mean, 2.0);
    assert_eq!(a.trimmed_arm_upper_mean, 4.0);
    assert_eq!(a.lower_bound, -2.0);
    assert_eq!(a.upper_bound, 0.0);
    assert_close("perm.lb", a.lower_bound, b.lower_bound, 1e-14, 1e-14);
    assert_close("perm.ub", a.upper_bound, b.upper_bound, 1e-14, 1e-14);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn lee_bounds_satisfies_sharpness_symmetry_and_affine_equivariance(
        extra_t in 0usize..5usize,
        extra_c in 0usize..5usize,
        yt in prop::collection::vec(-1e3f64..1e3f64, 2..12),
        yc in prop::collection::vec(-1e3f64..1e3f64, 2..12),
        shift in -500.0f64..500.0f64,
        scale in 0.25f64..4.0f64,
    ) {
        let nt = yt.len() + extra_t;
        let nc = yc.len() + extra_c;
        let b = lee_bounds(&LeeBoundsInput {
            control_invited: nc,
            control_outcomes: &yc,
            treatment_invited: nt,
            treatment_outcomes: &yt,
        })
        .unwrap();

        // The trimmed share is a fraction and the bounds are in order:
        prop_assert!(b.trimmed_share >= 0.0 && b.trimmed_share < 1.0);
        assert_close("p0_retained_sum", b.trimmed_share + b.retained_share, 1.0, 1e-13, 1e-13);
        prop_assert!(b.lower_bound <= b.upper_bound + 1e-12);
        prop_assert!(b.trimmed_arm_lower_mean <= b.trimmed_arm_upper_mean + 1e-12);

        // Swapping treatment and control negates and swaps [LB, UB] -> [-UB, -LB].
        let swapped = lee_bounds(&LeeBoundsInput {
            control_invited: nt,
            control_outcomes: &yt,
            treatment_invited: nc,
            treatment_outcomes: &yc,
        })
        .unwrap();
        assert_close("swap.lb", swapped.lower_bound, -b.upper_bound, 1e-10, 1e-10);
        assert_close("swap.ub", swapped.upper_bound, -b.lower_bound, 1e-10, 1e-10);

        // Shifting all outcomes leaves both lower_bound and upper_bound invariant.
        let yt_sh: Vec<f64> = yt.iter().map(|v| v + shift).collect();
        let yc_sh: Vec<f64> = yc.iter().map(|v| v + shift).collect();
        let shifted = lee_bounds(&LeeBoundsInput {
            control_invited: nc,
            control_outcomes: &yc_sh,
            treatment_invited: nt,
            treatment_outcomes: &yt_sh,
        })
        .unwrap();
        assert_close("shift.lb", shifted.lower_bound, b.lower_bound, 1e-8, 1e-9);
        assert_close("shift.ub", shifted.upper_bound, b.upper_bound, 1e-8, 1e-9);

        // Positive scaling scales bounds by `scale` while leaving `trimmed_share` invariant.
        let yt_sc: Vec<f64> = yt.iter().map(|v| v * scale).collect();
        let yc_sc: Vec<f64> = yc.iter().map(|v| v * scale).collect();
        let scaled = lee_bounds(&LeeBoundsInput {
            control_invited: nc,
            control_outcomes: &yc_sc,
            treatment_invited: nt,
            treatment_outcomes: &yt_sc,
        })
        .unwrap();
        assert_close("scale.p0", scaled.trimmed_share, b.trimmed_share, 1e-13, 1e-13);
        assert_close("scale.lb", scaled.lower_bound, b.lower_bound * scale, 1e-9, 1e-9);
        assert_close("scale.ub", scaled.upper_bound, b.upper_bound * scale, 1e-9, 1e-9);
    }
}
