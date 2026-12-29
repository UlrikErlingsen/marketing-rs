// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::tracking::ppi_mean`].

use marketing::ErrorKind;
use marketing::tracking::{PpiMeanInput, ppi_mean};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "4ac4847389c06523e6f38ef3b06930164dd6645e9bcb3f887869db793c56f67d";
const EXPECTED_PAYLOAD_SHA256: &str =
    "e21b7b703115b4ed4020d25108666f35c52ceca8c06d278d90ed1d64e4a5e7b0";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/ppi_mean/expected.json");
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
fn ppi_mean_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 5);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let f_lab = parse_f64_vec(&case["labeled_predictions"]);
        let y_lab = parse_f64_vec(&case["labeled_outcomes"]);
        let f_unlab = parse_f64_vec(&case["unlabeled_predictions"]);
        let conf = case["confidence_level"].as_f64().unwrap();

        let got = ppi_mean(&PpiMeanInput {
            labeled_predictions: &f_lab,
            labeled_outcomes: &y_lab,
            unlabeled_predictions: &f_unlab,
            confidence_level: conf,
        })
        .unwrap();
        let exp = &case["expected"];

        assert_eq!(got.labeled_n, exp["labeled_n"].as_u64().unwrap() as usize);
        assert_eq!(
            got.unlabeled_n,
            exp["unlabeled_n"].as_u64().unwrap() as usize
        );
        assert_close(
            &format!("{name}.imputed_mean"),
            got.imputed_mean,
            exp["imputed_mean"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.rectifier"),
            got.rectifier,
            exp["rectifier"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.audit_correction"),
            got.audit_correction,
            exp["audit_correction"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.estimate"),
            got.estimate,
            exp["estimate"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.classical_mean"),
            got.classical_mean,
            exp["classical_mean"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.imputed_variance"),
            got.imputed_variance,
            exp["imputed_variance"].as_f64().unwrap(),
            1e-10,
            1e-10,
        );
        assert_close(
            &format!("{name}.rectifier_variance"),
            got.rectifier_variance,
            exp["rectifier_variance"].as_f64().unwrap(),
            1e-10,
            1e-10,
        );
        // The key works out the formula also for errors that lie within a billionth of the largest number beside them. The
        // function counts such errors as one, and gives no error.
        let errors = f_lab.iter().zip(&y_lab).map(|(f, y)| f - y);
        let (low, high) = errors.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), e| {
            (low.min(e), high.max(e))
        });
        let largest = (f_lab.iter().chain(&y_lab)).fold(0.0_f64, |max, v| max.max(v.abs()));
        if high > low && high - low <= 1e-9 * largest {
            assert_eq!(name, "large_offset_shift_stability");
            assert_eq!((got.standard_error, got.half_width), (None, None));
            assert_eq!((got.ci_lower, got.ci_upper), (None, None));
            continue;
        }
        // The key works out the formula. Where every checked row has one error, the function gives no error.
        if exp["rectifier_variance"].as_f64() == Some(0.0) {
            assert_eq!((got.standard_error, got.half_width), (None, None));
            assert_eq!((got.ci_lower, got.ci_upper), (None, None));
            continue;
        }
        assert_close(
            &format!("{name}.standard_error"),
            got.standard_error.unwrap(),
            exp["standard_error"].as_f64().unwrap(),
            1e-11,
            1e-11,
        );
        assert_close(
            &format!("{name}.ci_lower"),
            got.ci_lower.unwrap(),
            exp["ci_lower"].as_f64().unwrap(),
            1e-10,
            1e-11,
        );
        assert_close(
            &format!("{name}.ci_upper"),
            got.ci_upper.unwrap(),
            exp["ci_upper"].as_f64().unwrap(),
            1e-10,
            1e-11,
        );
    }
}

#[test]
fn ppi_mean_refuses_invalid_inputs() {
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0],
            labeled_outcomes: &[1.0],
            unlabeled_predictions: &[1.0, 2.0],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0, 2.0],
            labeled_outcomes: &[1.0, 2.0],
            unlabeled_predictions: &[1.0],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0, 2.0],
            labeled_outcomes: &[1.0],
            unlabeled_predictions: &[1.0, 2.0],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0, f64::NAN],
            labeled_outcomes: &[1.0, 2.0],
            unlabeled_predictions: &[1.0, 2.0],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0, 2.0],
            labeled_outcomes: &[1.0, 2.0],
            unlabeled_predictions: &[1.0, 2.0],
            confidence_level: 1.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0, 2.0],
            labeled_outcomes: &[1.0, 2.0],
            unlabeled_predictions: &[1.0, 2.0],
            confidence_level: 0.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn ppi_mean_invariant_under_constant_predictor_shift_and_outcome_translation(
        f_lab in prop::collection::vec(-1e3f64..1e3f64, 3..12),
        y_lab in prop::collection::vec(-1e3f64..1e3f64, 3..12),
        f_unlab in prop::collection::vec(-1e3f64..1e3f64, 3..16),
        bias in -500.0f64..500.0f64,
        shift in -500.0f64..500.0f64,
        conf in 0.5f64..0.99f64,
    ) {
        let n = f_lab.len().min(y_lab.len());
        let f_lab = &f_lab[..n];
        let y_lab = &y_lab[..n];

        let base = ppi_mean(&PpiMeanInput {
            labeled_predictions: f_lab,
            labeled_outcomes: y_lab,
            unlabeled_predictions: &f_unlab,
            confidence_level: conf,
        })
        .unwrap();

        // Adding a uniform bias to all predictions cancels inside (f_unlab_bar - (f_lab - y_lab)_bar)
        // and leaves estimate, SE, and CI unchanged up to rounding.
        let fl_biased: Vec<f64> = f_lab.iter().map(|v| v + bias).collect();
        let fu_biased: Vec<f64> = f_unlab.iter().map(|v| v + bias).collect();
        let biased = ppi_mean(&PpiMeanInput {
            labeled_predictions: &fl_biased,
            labeled_outcomes: y_lab,
            unlabeled_predictions: &fu_biased,
            confidence_level: conf,
        })
        .unwrap();
        assert_close("bias.est", biased.estimate, base.estimate, 1e-8, 1e-9);
        assert_close("bias.se", biased.standard_error.unwrap(), base.standard_error.unwrap(), 1e-8, 1e-9);

        // Translating both predictions and outcomes by `shift` translates estimate and CI by `shift`.
        let fl_sh: Vec<f64> = f_lab.iter().map(|v| v + shift).collect();
        let yl_sh: Vec<f64> = y_lab.iter().map(|v| v + shift).collect();
        let fu_sh: Vec<f64> = f_unlab.iter().map(|v| v + shift).collect();
        let translated = ppi_mean(&PpiMeanInput {
            labeled_predictions: &fl_sh,
            labeled_outcomes: &yl_sh,
            unlabeled_predictions: &fu_sh,
            confidence_level: conf,
        })
        .unwrap();
        assert_close("trans.est", translated.estimate, base.estimate + shift, 1e-8, 1e-9);
        assert_close("trans.se", translated.standard_error.unwrap(), base.standard_error.unwrap(), 1e-8, 1e-9);

        // Symmetric CI bounds around estimate.
        assert_close(
            "ci_symmetry",
            0.5 * (base.ci_lower.unwrap() + base.ci_upper.unwrap()),
            base.estimate,
            1e-11,
            1e-11,
        );
    }
}
