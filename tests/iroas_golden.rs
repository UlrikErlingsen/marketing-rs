// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::experiment::incremental_roas`].

use marketing::ErrorKind;
use marketing::experiment::{IncrementalRoasInput, OutcomeMargin, incremental_roas};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "fdda4d293f7d5739813fc885c5c5192871be0a22fbb7df1e14c3a92c7b20a7fb";
const EXPECTED_PAYLOAD_SHA256: &str =
    "6f410ba69643944cdd25c32c0896c3d20756897c6cec4fd4feba991936e45089";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/incremental_roas/expected.json");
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
fn iroas_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 8);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let ty = parse_f64_vec(&case["treatment_outcomes"]);
        let ts = parse_f64_vec(&case["treatment_spend"]);
        let cy = parse_f64_vec(&case["control_outcomes"]);
        let cs = parse_f64_vec(&case["control_spend"]);
        let margin = case["margin"].as_f64().map(|m| {
            if m <= 1.0 {
                OutcomeMargin::GrossMarginFraction(m)
            } else {
                OutcomeMargin::UnitContribution(m)
            }
        });

        let res = incremental_roas(&IncrementalRoasInput {
            control_outcomes: &cy,
            control_spend: &cs,
            treatment_outcomes: &ty,
            treatment_spend: &ts,
            contribution_margin: margin,
        });
        let exp = &case["expected"];
        if exp["status"].as_str().unwrap() == "not_identified" {
            let err = res.expect_err(&format!("{name}: expected NotIdentified"));
            assert_eq!(err.kind(), ErrorKind::NotIdentified, "{name}: {err}");
            continue;
        }

        let got = res.unwrap_or_else(|e| panic!("{name}: unexpected error {e}"));
        assert_eq!(
            got.treatment_n,
            exp["treatment_n"].as_u64().unwrap() as usize
        );
        assert_eq!(got.control_n, exp["control_n"].as_u64().unwrap() as usize);
        assert_close(
            &format!("{name}.iroas"),
            got.iroas,
            exp["iroas"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.incremental_outcome"),
            got.incremental_outcome,
            exp["incremental_outcome"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.incremental_spend"),
            got.incremental_spend,
            exp["incremental_spend"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        match (got.contribution_iroas, exp["contribution_iroas"].as_f64()) {
            (Some(gv), Some(ev)) => {
                assert_close(&format!("{name}.contribution_iroas"), gv, ev, 1e-12, 1e-12);
                assert_close(
                    &format!("{name}.incremental_contribution"),
                    got.incremental_contribution.unwrap(),
                    exp["incremental_contribution"].as_f64().unwrap(),
                    1e-12,
                    1e-12,
                );
            }
            (None, None) => {}
            other => panic!("{name}: contribution mismatch {other:?}"),
        }
    }
}

#[test]
fn iroas_refuses_invalid_and_extreme_inputs() {
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[1.0],
            control_spend: &[1.0],
            treatment_outcomes: &[],
            treatment_spend: &[],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[],
            control_spend: &[],
            treatment_outcomes: &[1.0],
            treatment_spend: &[1.0],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[1.0],
            control_spend: &[1.0],
            treatment_outcomes: &[1.0, 2.0],
            treatment_spend: &[1.0],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[1.0],
            control_spend: &[1.0],
            treatment_outcomes: &[1.0],
            treatment_spend: &[-0.1],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[1.0],
            control_spend: &[1.0],
            treatment_outcomes: &[f64::NAN],
            treatment_spend: &[2.0],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[1.0],
            control_spend: &[1.0],
            treatment_outcomes: &[2.0],
            treatment_spend: &[2.0],
            contribution_margin: Some(OutcomeMargin::GrossMarginFraction(0.0)),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[1.0],
            control_spend: &[1.0],
            treatment_outcomes: &[2.0],
            treatment_spend: &[2.0],
            contribution_margin: Some(OutcomeMargin::GrossMarginFraction(-0.2)),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[1.0],
            control_spend: &[1.0],
            treatment_outcomes: &[2.0],
            treatment_spend: &[2.0],
            contribution_margin: Some(OutcomeMargin::UnitContribution(f64::INFINITY)),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Rounding-noise cancellation in equal spends must refuse with NotIdentified.
    let err = incremental_roas(&IncrementalRoasInput {
        control_outcomes: &[80.0],
        control_spend: &[0.15],
        treatment_outcomes: &[100.0, 110.0],
        treatment_spend: &[0.1, 0.2],
        contribution_margin: None,
    })
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotIdentified);

    // Subnormal spend difference or subnormal output quotient refuses cleanly.
    let tiny = f64::from_bits(1);
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[0.0],
            control_spend: &[0.0],
            treatment_outcomes: &[1.0],
            treatment_spend: &[tiny],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[0.0],
            control_spend: &[0.0],
            treatment_outcomes: &[tiny],
            treatment_spend: &[2.0],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[0.0],
            control_spend: &[0.5],
            treatment_outcomes: &[f64::MAX],
            treatment_spend: &[1.0],
            contribution_margin: Some(OutcomeMargin::UnitContribution(4.0)),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn iroas_invariant_under_arm_swap_and_common_outcome_shift(
        ty in prop::collection::vec(-1e4f64..1e4f64, 2..12),
        ts in prop::collection::vec(10.0f64..1e4f64, 2..12),
        cy in prop::collection::vec(-1e4f64..1e4f64, 2..12),
        cs in prop::collection::vec(10.0f64..1e4f64, 2..12),
        shift in -1e4f64..1e4f64,
        scale in 0.1f64..10.0f64,
        margin in 0.05f64..5.0f64,
    ) {
        let len_t = ty.len().min(ts.len());
        let len_c = cy.len().min(cs.len());
        let ty = &ty[..len_t];
        let ts = &ts[..len_t];
        let cy = &cy[..len_c];
        let cs = &cs[..len_c];

        let mt_s = ts.iter().sum::<f64>() / (ts.len() as f64);
        let mc_s = cs.iter().sum::<f64>() / (cs.len() as f64);
        prop_assume!((mt_s - mc_s).abs() > 1e-3 * mt_s.max(mc_s));

        let m_spec = Some(OutcomeMargin::UnitContribution(margin));
        let base = incremental_roas(&IncrementalRoasInput {
            control_outcomes: cy,
            control_spend: cs,
            treatment_outcomes: ty,
            treatment_spend: ts,
            contribution_margin: m_spec,
        })
        .unwrap();
        // Swapping treatment and control negates both numerator and denominator, keeping iROAS identical.
        let swapped = incremental_roas(&IncrementalRoasInput {
            control_outcomes: ty,
            control_spend: ts,
            treatment_outcomes: cy,
            treatment_spend: cs,
            contribution_margin: m_spec,
        })
        .unwrap();
        assert_close("swap.iroas", swapped.iroas, base.iroas, 1e-10, 1e-10);
        assert_close(
            "swap.contrib",
            swapped.contribution_iroas.unwrap(),
            base.contribution_iroas.unwrap(),
            1e-10,
            1e-10,
        );

        // Shifting all outcomes by a common constant leaves incremental outcome and iROAS invariant.
        let ty_shift: Vec<f64> = ty.iter().map(|v| v + shift).collect();
        let cy_shift: Vec<f64> = cy.iter().map(|v| v + shift).collect();
        let shifted = incremental_roas(&IncrementalRoasInput {
            control_outcomes: &cy_shift,
            control_spend: cs,
            treatment_outcomes: &ty_shift,
            treatment_spend: ts,
            contribution_margin: m_spec,
        })
        .unwrap();
        assert_close("shift.iroas", shifted.iroas, base.iroas, 1e-8, 1e-8);

        // Scaling both outcomes and spend by the same factor preserves iROAS.
        let ty_sc: Vec<f64> = ty.iter().map(|v| v * scale).collect();
        let ts_sc: Vec<f64> = ts.iter().map(|v| v * scale).collect();
        let cy_sc: Vec<f64> = cy.iter().map(|v| v * scale).collect();
        let cs_sc: Vec<f64> = cs.iter().map(|v| v * scale).collect();
        let both_scaled = incremental_roas(&IncrementalRoasInput {
            control_outcomes: &cy_sc,
            control_spend: &cs_sc,
            treatment_outcomes: &ty_sc,
            treatment_spend: &ts_sc,
            contribution_margin: m_spec,
        })
        .unwrap();
        assert_close("currency_scale.iroas", both_scaled.iroas, base.iroas, 1e-9, 1e-9);
        assert_close(
            "contrib_identity",
            base.contribution_iroas.unwrap(),
            base.iroas * margin,
            1e-11,
            1e-11,
        );
    }
}
