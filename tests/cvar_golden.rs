// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::risk::cvar`] and [`marketing::risk::weighted_cvar`].

use marketing::ErrorKind;
use marketing::risk::{CvarInput, WeightedCvarInput, cvar, weighted_cvar};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "6130208f3ee8edebc525a159a8d75886cb9d6bc3a0ba214b7f70ad159c6e803e";
const EXPECTED_PAYLOAD_SHA256: &str =
    "07ed88d72e4f7eaee94165e19a69e3be87c6682d2f7054b80b4e72d1e57818e4";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/cvar/expected.json");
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
fn cvar_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 8);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let losses: Vec<f64> = case["losses"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let confidence = case["confidence"].as_f64().unwrap();
        let got = match case["weights"].as_array() {
            None => cvar(&CvarInput {
                losses: &losses,
                confidence_level: confidence,
            })
            .unwrap(),
            Some(arr) => {
                let weights: Vec<f64> = arr.iter().map(|v| v.as_f64().unwrap()).collect();
                weighted_cvar(&WeightedCvarInput {
                    losses: &losses,
                    weights: &weights,
                    confidence_level: confidence,
                })
                .unwrap()
            }
        };
        let exp = &case["expected"];

        assert_eq!(
            got.scenario_count,
            exp["scenario_count"].as_u64().unwrap() as usize,
            "{name}.scenario_count"
        );
        assert_close(
            &format!("{name}.confidence"),
            got.confidence,
            exp["confidence"].as_f64().unwrap(),
            1e-15,
            1e-15,
        );
        assert_close(
            &format!("{name}.tail_probability"),
            got.tail_probability,
            exp["tail_probability"].as_f64().unwrap(),
            1e-15,
            1e-15,
        );
        assert_close(
            &format!("{name}.var"),
            got.var,
            exp["var"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.var_upper"),
            got.var_upper,
            exp["var_upper"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.cvar"),
            got.cvar,
            exp["cvar"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.total_weight"),
            got.total_weight,
            exp["total_weight"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
    }
}

#[test]
fn cvar_refusals_and_boundary_cases() {
    assert_eq!(
        cvar(&CvarInput {
            losses: &[],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        weighted_cvar(&WeightedCvarInput {
            losses: &[],
            weights: &[],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        weighted_cvar(&WeightedCvarInput {
            losses: &[1.0, 2.0],
            weights: &[1.0],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    for bad_beta in [0.0, 1.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            cvar(&CvarInput {
                losses: &[1.0, 2.0],
                confidence_level: bad_beta,
            })
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            weighted_cvar(&WeightedCvarInput {
                losses: &[1.0, 2.0],
                weights: &[1.0, 1.0],
                confidence_level: bad_beta,
            })
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
    }

    assert_eq!(
        cvar(&CvarInput {
            losses: &[1.0, f64::NAN],
            confidence_level: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        weighted_cvar(&WeightedCvarInput {
            losses: &[1.0, 2.0],
            weights: &[1.0, -0.5],
            confidence_level: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        weighted_cvar(&WeightedCvarInput {
            losses: &[1.0, 2.0],
            weights: &[0.0, 0.0],
            confidence_level: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Overflow in excess losses -> OutOfRange
    assert_eq!(
        cvar(&CvarInput {
            losses: &[-f64::MAX, f64::MAX],
            confidence_level: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        weighted_cvar(&WeightedCvarInput {
            losses: &[1.0, 2.0],
            weights: &[f64::MAX, f64::MAX],
            confidence_level: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );

    // Nonzero subnormal CVaR -> BelowNormal
    let sub = f64::MIN_POSITIVE / 4.0;
    assert_eq!(
        cvar(&CvarInput {
            losses: &[sub, sub],
            confidence_level: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );
    assert_eq!(
        weighted_cvar(&WeightedCvarInput {
            losses: &[sub, sub],
            weights: &[1.0, 2.0],
            confidence_level: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );

    // Exact zero loss is valid (not BelowNormal)
    let z = cvar(&CvarInput {
        losses: &[0.0, 0.0, 0.0],
        confidence_level: 0.9,
    })
    .unwrap();
    assert_eq!(z.var, 0.0);
    assert_eq!(z.cvar, 0.0);
}

proptest! {
    #[test]
    fn cvar_coherent_risk_measure_properties(
        losses in prop::collection::vec(-1_000.0_f64..1_000.0_f64, 1..=25),
        shift in -500.0_f64..500.0_f64,
        scale in 0.1_f64..50.0_f64,
        beta_lo in 0.05_f64..0.5_f64,
        beta_hi in 0.55_f64..0.95_f64,
    ) {
        let r_lo = cvar(&CvarInput {
            losses: &losses,
            confidence_level: beta_lo,
        })
        .unwrap();
        let r_hi = cvar(&CvarInput {
            losses: &losses,
            confidence_level: beta_hi,
        })
        .unwrap();
        let rev: Vec<f64> = losses.iter().copied().rev().collect();
        let r_rev = cvar(&CvarInput {
            losses: &rev,
            confidence_level: beta_hi,
        })
        .unwrap();
        let shifted: Vec<f64> = losses.iter().map(|&l| l + shift).collect();
        let r_shift = cvar(&CvarInput {
            losses: &shifted,
            confidence_level: beta_hi,
        })
        .unwrap();
        let scaled: Vec<f64> = losses.iter().map(|&l| l * scale).collect();
        let r_scale = cvar(&CvarInput {
            losses: &scaled,
            confidence_level: beta_hi,
        })
        .unwrap();
        let equal_w = vec![3.5_f64; losses.len()];
        let r_w = weighted_cvar(&WeightedCvarInput {
            losses: &losses,
            weights: &equal_w,
            confidence_level: beta_hi,
        })
        .unwrap();

        // Ordering: mean <= CVaR_lo <= CVaR_hi <= max, and VaR <= CVaR
        let max_l = losses.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean_l: f64 = losses.iter().sum::<f64>() / (losses.len() as f64);
        prop_assert!(r_lo.var <= r_lo.cvar + 1e-10);
        prop_assert!(r_hi.var <= r_hi.cvar + 1e-10);
        prop_assert!(mean_l <= r_lo.cvar + 1e-10);
        prop_assert!(r_lo.cvar <= r_hi.cvar + 1e-10);
        prop_assert!(r_hi.cvar <= max_l + 1e-10);

        // Permutation invariance
        prop_assert!((r_hi.cvar - r_rev.cvar).abs() <= 1e-11 * r_hi.cvar.abs().max(1.0));
        // Translation equivariance: CVaR(L + c) = CVaR(L) + c
        prop_assert!((r_shift.cvar - (r_hi.cvar + shift)).abs() <= 1e-10 * r_shift.cvar.abs().max(1.0));
        // Positive homogeneity: CVaR(s * L) = s * CVaR(L)
        prop_assert!((r_scale.cvar - r_hi.cvar * scale).abs() <= 1e-10 * r_scale.cvar.abs().max(1.0));
        // Equal-weight weighted_cvar agrees with cvar
        prop_assert!((r_w.cvar - r_hi.cvar).abs() <= 1e-11 * r_hi.cvar.abs().max(1.0));
        prop_assert!((r_w.var - r_hi.var).abs() <= 1e-12);
    }
}

fn both_ways(losses: &[f64], confidence_level: f64) -> [Result<[f64; 3], ErrorKind>; 2] {
    let plain = cvar(&CvarInput {
        losses,
        confidence_level,
    });
    let weighted = weighted_cvar(&WeightedCvarInput {
        losses,
        weights: &vec![1.0; losses.len()],
        confidence_level,
    });
    [plain, weighted].map(|r| {
        r.map(|r| [r.var, r.cvar, r.tail_excess])
            .map_err(|e| e.kind())
    })
}

/// Half of the cases are the worst one, so their mean is that loss itself.
#[test]
fn a_single_worst_case_is_the_whole_tail() {
    for (gain, loss) in [(-1e16, 1.0), (-1.0, 1e-17), (-1e300, 1e-200), (-3.0, 0.0)] {
        for r in both_ways(&[gain, loss], 0.5) {
            assert_eq!(r, Ok([gain, loss, loss - gain]));
        }
    }
    // A mean with too few digits is refused, not rounded to zero.
    for r in both_ways(&[-1.0, 5e-324], 0.5) {
        assert_eq!(r, Err(ErrorKind::BelowNormal));
    }
}

/// Only gains and a zero: no level can report a loss.
#[test]
fn gains_have_no_mean_loss() {
    for (gain, count, level) in [
        (1e6, 9, 0.9),
        (1e4, 9, 0.9),
        (1e4, 19, 0.95),
        (0.1, 99, 0.99),
    ] {
        let mut outcomes = vec![-gain; count];
        outcomes.push(0.0);
        for r in both_ways(&outcomes, level) {
            assert_eq!(r, Ok([-gain, 0.0, gain]));
        }
    }
}
