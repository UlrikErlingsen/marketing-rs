// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::sensitivity`].

use marketing::ErrorKind;
use marketing::sensitivity::{EValueCiInput, e_value_risk_ratio, e_value_risk_ratio_ci};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "f34cb6f76686ba256e34625bebdb0c237b29a165453d427d215853c99ecfb9e8";
const EXPECTED_PAYLOAD_SHA256: &str =
    "32c2fecdf842df97e58438b5427a5652c50dc72255c19cf8e742ada47bce4a48";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/e_value/expected.json");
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
fn e_value_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 10);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let rr = case["risk_ratio"].as_f64().unwrap();
        let exp = &case["expected"];

        let pt = e_value_risk_ratio(rr).unwrap();
        assert_eq!(pt.is_protective, exp["is_protective"].as_bool().unwrap());
        assert_close(
            &format!("{name}.point_e"),
            pt.e_value,
            exp["point_e_value"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.eff_rr"),
            pt.effective_risk_ratio,
            exp["effective_risk_ratio"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );

        if let (Some(lo), Some(hi)) = (case["ci_lower"].as_f64(), case["ci_upper"].as_f64()) {
            let full = e_value_risk_ratio_ci(&EValueCiInput {
                risk_ratio: rr,
                ci_lower: lo,
                ci_upper: hi,
            })
            .unwrap();
            assert_eq!(
                full.ci_includes_null,
                exp["ci_includes_null"].as_bool().unwrap()
            );
            assert_close(
                &format!("{name}.ci_point_e"),
                full.point_e_value,
                exp["point_e_value"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
            assert_close(
                &format!("{name}.ci_e"),
                full.ci_e_value,
                exp["ci_e_value"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
            assert_close(
                &format!("{name}.eff_ci"),
                full.effective_ci_limit,
                exp["effective_ci_limit"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
        }
    }
}

#[test]
fn e_value_refuses_invalid_and_overflow_inputs() {
    assert_eq!(
        e_value_risk_ratio(0.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        e_value_risk_ratio(-1.5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        e_value_risk_ratio(f64::NAN).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        e_value_risk_ratio(f64::INFINITY).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    // Tiny positive risk ratios whose inverse overflows binary64 must refuse cleanly.
    assert_eq!(
        e_value_risk_ratio(f64::from_bits(1)).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    // Huge risk ratios where 2 * RR overflows binary64 must refuse cleanly.
    assert_eq!(
        e_value_risk_ratio(f64::MAX).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // CI validations
    assert_eq!(
        e_value_risk_ratio_ci(&EValueCiInput {
            risk_ratio: 2.0,
            ci_lower: 2.5,
            ci_upper: 3.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        e_value_risk_ratio_ci(&EValueCiInput {
            risk_ratio: 2.0,
            ci_lower: 1.2,
            ci_upper: 1.8,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        e_value_risk_ratio_ci(&EValueCiInput {
            risk_ratio: 2.0,
            ci_lower: 0.0,
            ci_upper: 3.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn e_value_satisfies_inverse_symmetry_bounding_factor_and_ci_monotonicity(
        rr in 1.0f64..1e4f64,
        lo_frac in 0.2f64..1.0f64,
        hi_mult in 1.0f64..5.0f64,
    ) {
        let lo = rr * lo_frac;
        let hi = rr * hi_mult;
        let p_harm = e_value_risk_ratio(rr).unwrap();
        let p_prot = e_value_risk_ratio(1.0 / rr).unwrap();

        assert_close("reciprocal_symmetry", p_prot.e_value, p_harm.e_value, 1e-11, 1e-11);
        assert!(p_harm.e_value >= rr);

        // Bounding factor identity: E^2 / (2*E - 1) == R*.
        let e = p_harm.e_value;
        let recovered_rr = (e * e) / (2.0 * e - 1.0);
        assert_close("bounding_factor_identity", recovered_rr, rr, 1e-10, 1e-10);

        let ci = e_value_risk_ratio_ci(&EValueCiInput {
            risk_ratio: rr,
            ci_lower: lo,
            ci_upper: hi,
        })
        .unwrap();
        assert!(ci.ci_e_value >= 1.0);
        assert!(ci.ci_e_value <= ci.point_e_value + 1e-12);
    }
}
