// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, tie/boundary tests, and equivariance/monotonicity
//! property tests for [`marketing::conformal::split_conformal_interval`] and
//! [`marketing::conformal::cqr_interval`].

use marketing::ErrorKind;
use marketing::conformal::{CqrInput, SplitConformalInput, cqr_interval, split_conformal_interval};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "307b700b245c6b80f28fb51d33e46ce674b958f6888584353ff309c8d1e5bac4";
const EXPECTED_PAYLOAD_SHA256: &str =
    "ab8b05954b9bbd756e8fa7c738d6f7e22a0029fc394ecd75151e8ac3613fc01e";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/split_conformal_cqr/expected.json");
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
fn split_conformal_and_cqr_sealed_independent_keys() {
    let data = load_sealed_fixture();

    for case in data["split_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let residuals = parse_f64_vec(&case["calibration_residuals"]);
        let pred = case["prediction"].as_f64().unwrap();
        let alpha = case["alpha"].as_f64().unwrap();
        let exp = &case["expected"];

        let res = split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &residuals,
            prediction: pred,
            alpha,
        });
        if exp["status"].as_str().unwrap() == "not_identified" {
            let err = res.expect_err(&format!("{name}: expected NotIdentified"));
            assert_eq!(err.kind(), ErrorKind::NotIdentified, "{name}: {err}");
            continue;
        }
        let got = res.unwrap();
        assert_eq!(
            got.calibration_n,
            exp["calibration_n"].as_u64().unwrap() as usize
        );
        assert_eq!(
            got.order_index,
            exp["order_index"].as_u64().unwrap() as usize
        );
        assert_close(
            &format!("{name}.radius"),
            got.radius,
            exp["radius"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.lower"),
            got.lower,
            exp["lower"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.upper"),
            got.upper,
            exp["upper"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
    }

    for case in data["cqr_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let cal_lo = parse_f64_vec(&case["cal_lower"]);
        let cal_hi = parse_f64_vec(&case["cal_upper"]);
        let cal_y = parse_f64_vec(&case["cal_y"]);
        let pred_lo = case["pred_lower"].as_f64().unwrap();
        let pred_hi = case["pred_upper"].as_f64().unwrap();
        let alpha = case["alpha"].as_f64().unwrap();
        let exp = &case["expected"];

        let res = cqr_interval(&CqrInput {
            cal_lower: &cal_lo,
            cal_upper: &cal_hi,
            cal_y: &cal_y,
            pred_lower: pred_lo,
            pred_upper: pred_hi,
            alpha,
        });
        if exp["status"].as_str().unwrap() == "not_identified" {
            let err = res.expect_err(&format!("{name}: expected NotIdentified"));
            assert_eq!(err.kind(), ErrorKind::NotIdentified, "{name}: {err}");
            continue;
        }
        let got = res.unwrap();
        assert_eq!(
            got.calibration_n,
            exp["calibration_n"].as_u64().unwrap() as usize
        );
        assert_eq!(
            got.order_index,
            exp["order_index"].as_u64().unwrap() as usize
        );
        assert_close(
            &format!("{name}.adjustment"),
            got.adjustment,
            exp["adjustment"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.lower"),
            got.lower,
            exp["lower"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.upper"),
            got.upper,
            exp["upper"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
    }
}

#[test]
fn split_and_cqr_refuse_invalid_and_exact_boundary_cases() {
    assert_eq!(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[],
            prediction: 10.0,
            alpha: 0.2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[-0.5, 1.0],
            prediction: 10.0,
            alpha: 0.4,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[1.0, 2.0],
            prediction: f64::NAN,
            alpha: 0.4,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[1.0, 2.0],
            prediction: 10.0,
            alpha: 0.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[1.0, 2.0],
            prediction: 10.0,
            alpha: 1.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Exact IEEE binary64 rank boundary checks:
    // n = 9, alpha = 0.1_f64 (> 1/10): floor(10 * 0.1) = 1 => k = 9 <= 9 (accepted).
    let r9 = split_conformal_interval(&SplitConformalInput {
        calibration_residuals: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        prediction: 0.0,
        alpha: 0.1,
    })
    .unwrap();
    assert_eq!(r9.order_index, 9);
    assert_eq!(r9.radius, 9.0);
    // n = 8, alpha = 0.1_f64: floor(9 * 0.1) = 0 => k = 9 > 8 (refuses NotIdentified).
    assert_eq!(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            prediction: 0.0,
            alpha: 0.1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );

    // CQR validations
    assert_eq!(
        cqr_interval(&CqrInput {
            cal_lower: &[1.0, 2.0],
            cal_upper: &[3.0],
            cal_y: &[2.0, 3.0],
            pred_lower: 1.0,
            pred_upper: 3.0,
            alpha: 0.4,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        cqr_interval(&CqrInput {
            cal_lower: &[5.0, 2.0],
            cal_upper: &[3.0, 4.0],
            cal_y: &[2.0, 3.0],
            pred_lower: 1.0,
            pred_upper: 3.0,
            alpha: 0.4,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        cqr_interval(&CqrInput {
            cal_lower: &[1.0, 2.0],
            cal_upper: &[3.0, 4.0],
            cal_y: &[2.0, 3.0],
            pred_lower: 5.0,
            pred_upper: 3.0,
            alpha: 0.4,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn split_and_cqr_exact_decimal_boundary_ranks() {
    // Binary64 decimal literals like 0.15, 0.3, 0.35, 0.7 round slightly
    // below their exact rational values in IEEE 754, so flooring the exact
    // value of (n + 1) * alpha alone would give an order_index one too high.
    let cases: &[(usize, f64, usize)] = &[
        (9, 0.3, 7),
        (9, 0.7, 3),
        (19, 0.15, 17),
        (19, 0.3, 14),
        (19, 0.35, 13),
        (19, 0.7, 6),
        (99, 0.15, 85),
        (99, 0.3, 70),
        (99, 0.35, 65),
        (99, 0.7, 30),
        (9, 0.1, 9),
        (19, 0.05, 19),
        (2, 1.0 / 3.0, 2),
        (2, 2.0 / 3.0, 1),
    ];
    for &(n, alpha, expected_k) in cases {
        let residuals: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let split = split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &residuals,
            prediction: 0.0,
            alpha,
        })
        .unwrap();
        assert_eq!(
            split.order_index, expected_k,
            "split n={n}, alpha={alpha}: expected k={expected_k}, got {}",
            split.order_index
        );
        assert_eq!(split.radius, expected_k as f64);

        let cal_lo = vec![0.0; n];
        let cal_hi = vec![0.0; n];
        let cqr = cqr_interval(&CqrInput {
            cal_lower: &cal_lo,
            cal_upper: &cal_hi,
            cal_y: &residuals,
            pred_lower: 0.0,
            pred_upper: 0.0,
            alpha,
        })
        .unwrap();
        assert_eq!(
            cqr.order_index, expected_k,
            "cqr n={n}, alpha={alpha}: expected k={expected_k}, got {}",
            cqr.order_index
        );
    }

    // Strictly below 0.3_f64 by 1 ULP must NOT trigger the 3/10 boundary and must stay at k=8.
    let alpha_below = f64::from_bits(0.3_f64.to_bits() - 1);
    let residuals: Vec<f64> = (1..=9).map(|i| i as f64).collect();
    let below = split_conformal_interval(&SplitConformalInput {
        calibration_residuals: &residuals,
        prediction: 0.0,
        alpha: alpha_below,
    })
    .unwrap();
    assert_eq!(below.order_index, 8);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn split_conformal_and_cqr_satisfy_nesting_and_translation_properties(
        residuals in prop::collection::vec(0.0f64..100.0f64, 10..30),
        cal_lo in prop::collection::vec(-50.0f64..50.0f64, 10..25),
        cal_width in prop::collection::vec(0.0f64..30.0f64, 25),
        cal_y in prop::collection::vec(-80.0f64..80.0f64, 25),
        pred in -100.0f64..100.0f64,
        shift in -200.0f64..200.0f64,
        alpha_wide in 0.10f64..0.30f64,
        delta_alpha in 0.05f64..0.40f64,
    ) {
        let alpha_narrow = alpha_wide + delta_alpha;
        let wide = split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &residuals,
            prediction: pred,
            alpha: alpha_wide,
        })
        .unwrap();
        let narrow = split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &residuals,
            prediction: pred,
            alpha: alpha_narrow,
        })
        .unwrap();

        // Smaller miscoverage alpha implies larger rank k and nested wider intervals.
        prop_assert!(wide.order_index >= narrow.order_index);
        prop_assert!(wide.radius >= narrow.radius);
        prop_assert!(wide.lower <= narrow.lower && narrow.upper <= wide.upper);

        // At least order_index of the calibration residuals lie within the radius.
        let count_covered = residuals.iter().filter(|&&r| r <= wide.radius).count();
        prop_assert!(count_covered >= wide.order_index);

        // CQR translation equivariance & monotonicity in alpha.
        let m = cal_lo.len();
        let cal_hi: Vec<f64> = cal_lo.iter().zip(&cal_width[..m]).map(|(l, w)| l + w).collect();
        let y_slice = &cal_y[..m];
        let cqr_w = cqr_interval(&CqrInput {
            cal_lower: &cal_lo,
            cal_upper: &cal_hi,
            cal_y: y_slice,
            pred_lower: pred,
            pred_upper: pred + 5.0,
            alpha: alpha_wide,
        })
        .unwrap();
        let cqr_n = cqr_interval(&CqrInput {
            cal_lower: &cal_lo,
            cal_upper: &cal_hi,
            cal_y: y_slice,
            pred_lower: pred,
            pred_upper: pred + 5.0,
            alpha: alpha_narrow,
        })
        .unwrap();
        prop_assert!(cqr_w.adjustment >= cqr_n.adjustment);

        let lo_sh: Vec<f64> = cal_lo.iter().map(|v| v + shift).collect();
        let hi_sh: Vec<f64> = cal_hi.iter().map(|v| v + shift).collect();
        let y_sh: Vec<f64> = y_slice.iter().map(|v| v + shift).collect();
        let cqr_sh = cqr_interval(&CqrInput {
            cal_lower: &lo_sh,
            cal_upper: &hi_sh,
            cal_y: &y_sh,
            pred_lower: pred + shift,
            pred_upper: pred + 5.0 + shift,
            alpha: alpha_wide,
        })
        .unwrap();
        assert_close("cqr_trans.adj", cqr_sh.adjustment, cqr_w.adjustment, 1e-10, 1e-10);
        assert_close("cqr_trans.lo", cqr_sh.lower, cqr_w.lower + shift, 1e-10, 1e-10);
        assert_close("cqr_trans.hi", cqr_sh.upper, cqr_w.upper + shift, 1e-10, 1e-10);
    }
}
