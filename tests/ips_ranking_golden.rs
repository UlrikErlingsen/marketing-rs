// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::recommend::ips_ranking_evaluation`].

use marketing::ErrorKind;
use marketing::recommend::{IpsRankingInput, LoggedRankingObservation, ips_ranking_evaluation};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "08454bf7deb9f2ff33cb39ed2e3e6ecba0f5aa420d9471cb0e76151410f21276";
const EXPECTED_PAYLOAD_SHA256: &str =
    "28081627339667af6444ad0e9629a68cfd2808948968360c6cab0958e7957fae";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/ips_ranking/expected.json");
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
fn ips_ranking_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 7);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let clip_tau = case["clip_tau"].as_f64();
        let observations: Vec<LoggedRankingObservation> = case["observations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| LoggedRankingObservation {
                query_id: row["query_id"].as_u64().unwrap(),
                clicked: row["clicked"].as_bool().unwrap(),
                loss: row["loss"].as_f64().unwrap(),
                propensity: row["propensity"].as_f64().unwrap(),
            })
            .collect();

        let res = ips_ranking_evaluation(&IpsRankingInput {
            observations: &observations,
            propensity_clip_floor: clip_tau,
        });
        let exp = &case["expected"];
        if exp["status"].as_str().unwrap() == "not_identified" {
            let err = res.expect_err(&format!("{name}: expected NotIdentified"));
            assert_eq!(err.kind(), ErrorKind::NotIdentified, "{name}: {err}");
            continue;
        }

        let got = res.unwrap();
        assert_eq!(
            got.query_count,
            exp["query_count"].as_u64().unwrap() as usize,
            "{name}.query_count"
        );
        assert_eq!(
            got.observation_count,
            exp["observation_count"].as_u64().unwrap() as usize,
            "{name}.observation_count"
        );
        assert_eq!(
            got.clicked_count,
            exp["clicked_count"].as_u64().unwrap() as usize,
            "{name}.clicked_count"
        );
        assert_eq!(
            got.clip_threshold,
            exp["clip_threshold"].as_f64(),
            "{name}.clip_threshold"
        );
        match (got.max_weight, exp["max_weight"].as_f64()) {
            (None, None) => {}
            (Some(g), Some(e)) => assert_close(&format!("{name}.max_weight"), g, e, 1e-14, 1e-14),
            other => panic!("{name}.max_weight mismatch: {other:?}"),
        }

        let exp_contribs = exp["weighted_contributions"].as_array().unwrap();
        assert_eq!(got.weighted_contributions.len(), exp_contribs.len());
        for (i, (&g, e)) in got
            .weighted_contributions
            .iter()
            .zip(exp_contribs.iter())
            .enumerate()
        {
            assert_close(
                &format!("{name}.weighted_contributions[{i}]"),
                g,
                e.as_f64().unwrap(),
                1e-14,
                1e-14,
            );
        }
        assert_close(
            &format!("{name}.total_weighted_loss"),
            got.total_weighted_loss,
            exp["total_weighted_loss"].as_f64().unwrap(),
            1e-14,
            1e-14,
        );
        assert_close(
            &format!("{name}.ips_loss"),
            got.ips_loss,
            exp["ips_loss"].as_f64().unwrap(),
            1e-14,
            1e-14,
        );
    }
}

#[test]
fn ips_ranking_refuses_invalid_overflow_and_underflow() {
    assert_eq!(
        ips_ranking_evaluation(&IpsRankingInput {
            observations: &[],
            propensity_clip_floor: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    let bad_tau_vals = [0.0, -0.1, 1.01, f64::NAN, f64::INFINITY];
    let valid_row = [LoggedRankingObservation {
        query_id: 1,
        clicked: true,
        loss: 1.0,
        propensity: 0.5,
    }];
    for tau in bad_tau_vals {
        assert_eq!(
            ips_ranking_evaluation(&IpsRankingInput {
                observations: &valid_row,
                propensity_clip_floor: Some(tau),
            })
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
    }

    // Invalid row domain takes precedence over zero propensity in another row.
    let mixed_invalid_and_zero_p = [
        LoggedRankingObservation {
            query_id: 1,
            clicked: false,
            loss: 1.0,
            propensity: 0.0,
        },
        LoggedRankingObservation {
            query_id: 2,
            clicked: true,
            loss: f64::NAN,
            propensity: 0.5,
        },
    ];
    assert_eq!(
        ips_ranking_evaluation(&IpsRankingInput {
            observations: &mixed_invalid_and_zero_p,
            propensity_clip_floor: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    for bad_p in [-0.01, 1.01, f64::NAN, f64::NEG_INFINITY] {
        let obs = [LoggedRankingObservation {
            query_id: 1,
            clicked: true,
            loss: 1.0,
            propensity: bad_p,
        }];
        assert_eq!(
            ips_ranking_evaluation(&IpsRankingInput {
                observations: &obs,
                propensity_clip_floor: None,
            })
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidInput
        );
    }

    // Weight overflow when dividing extreme finite loss by tiny propensity.
    let overflow_obs = [LoggedRankingObservation {
        query_id: 1,
        clicked: true,
        loss: f64::MAX,
        propensity: 0.5,
    }];
    assert_eq!(
        ips_ranking_evaluation(&IpsRankingInput {
            observations: &overflow_obs,
            propensity_clip_floor: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );

    // Subnormal query-averaged IPS loss when normal total divides into subnormal range.
    let underflow_obs = [
        LoggedRankingObservation {
            query_id: 1,
            clicked: true,
            loss: f64::MIN_POSITIVE,
            propensity: 1.0,
        },
        LoggedRankingObservation {
            query_id: 2,
            clicked: false,
            loss: 1.0,
            propensity: 1.0,
        },
    ];
    assert_eq!(
        ips_ranking_evaluation(&IpsRankingInput {
            observations: &underflow_obs,
            propensity_clip_floor: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );
}

proptest! {
    #[test]
    fn ips_ranking_permutation_scale_and_clip_properties(
        rows in prop::collection::vec((1_u64..=8_u64, any::<bool>(), 0.0_f64..100.0_f64, 0.02_f64..=1.0_f64), 1..=20),
        scale in 0.5_f64..=20.0_f64,
        tau in 0.05_f64..=1.0_f64,
    ) {
        let obs: Vec<LoggedRankingObservation> = rows
            .iter()
            .map(|&(query_id, clicked, loss, propensity)| LoggedRankingObservation {
                query_id,
                clicked,
                loss,
                propensity,
            })
            .collect();
        let rev: Vec<LoggedRankingObservation> = obs.iter().copied().rev().collect();
        let scaled: Vec<LoggedRankingObservation> = obs
            .iter()
            .map(|&o| LoggedRankingObservation { loss: o.loss * scale, ..o })
            .collect();

        let base = ips_ranking_evaluation(&IpsRankingInput {
            observations: &obs,
            propensity_clip_floor: None,
        })
        .unwrap();
        let base_rev = ips_ranking_evaluation(&IpsRankingInput {
            observations: &rev,
            propensity_clip_floor: None,
        })
        .unwrap();
        let base_scaled = ips_ranking_evaluation(&IpsRankingInput {
            observations: &scaled,
            propensity_clip_floor: None,
        })
        .unwrap();
        let clipped = ips_ranking_evaluation(&IpsRankingInput {
            observations: &obs,
            propensity_clip_floor: Some(tau),
        })
        .unwrap();

        prop_assert_eq!(base.query_count, base_rev.query_count);
        prop_assert_eq!(base.clicked_count, base_rev.clicked_count);
        prop_assert!((base.ips_loss - base_rev.ips_loss).abs() <= 1e-11 * base.ips_loss.abs().max(1.0));
        prop_assert!((base_scaled.ips_loss - base.ips_loss * scale).abs() <= 1e-11 * base_scaled.ips_loss.abs().max(1.0));

        // For nonnegative losses, larger effective propensity (clipping) produces <= unclipped IPS loss
        // and respects total_weighted_loss <= sum(loss) / tau.
        prop_assert!(clipped.ips_loss <= base.ips_loss + 1e-12);
        let raw_clicked_sum: f64 = obs.iter().filter(|o| o.clicked).map(|o| o.loss).sum();
        prop_assert!(clipped.total_weighted_loss <= raw_clicked_sum / tau + 1e-10);
    }
}
