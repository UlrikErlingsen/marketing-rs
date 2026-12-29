// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::funnel::competing_risks_cif`].

use marketing::ErrorKind;
use marketing::funnel::{
    CompetingRiskObs, CompetingRisksInput, MAX_COMPETING_CAUSES, SurvivalObs, competing_risks_cif,
    kaplan_meier,
};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "4baf225db7355e7272dfd589c38874a640b16adab1622afa30a1a63eb6843832";
const EXPECTED_PAYLOAD_SHA256: &str =
    "cd8b1b3261eeb7ce54017597ecc22e9bd334442866fc0977746a6166bdf93a58";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/competing_risks/expected.json");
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
fn competing_risks_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 6);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let num_causes = case["num_causes"].as_u64().unwrap() as usize;
        let obs: Vec<CompetingRiskObs> = case["observations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| CompetingRiskObs {
                time: r["time"].as_f64().unwrap(),
                cause: r["cause"].as_u64().map(|v| v as usize),
            })
            .collect();

        let got = competing_risks_cif(&CompetingRisksInput {
            observations: &obs,
            n_causes: num_causes,
        })
        .unwrap();
        let exp = &case["expected"];

        assert_eq!(got.n_observations, exp["n_observations"].as_u64().unwrap());
        assert_eq!(got.n_causes, num_causes);
        assert_eq!(got.total_censored, exp["total_censored"].as_u64().unwrap());
        assert_close(
            &format!("{name}.max_time"),
            got.max_time,
            exp["max_time"].as_f64().unwrap(),
            1e-15,
            1e-15,
        );

        let exp_tot: Vec<u64> = exp["total_events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(got.total_events, exp_tot, "{name}.total_events");

        let exp_steps = exp["steps"].as_array().unwrap();
        assert_eq!(got.steps.len(), exp_steps.len(), "{name}.steps.len");
        for (idx, (gs, es)) in got.steps.iter().zip(exp_steps.iter()).enumerate() {
            assert_close(
                &format!("{name}.step[{idx}].time"),
                gs.time,
                es["time"].as_f64().unwrap(),
                1e-15,
                1e-15,
            );
            assert_eq!(gs.at_risk, es["at_risk"].as_u64().unwrap());
            assert_eq!(gs.censored, es["censored"].as_u64().unwrap());
            assert_eq!(gs.total_events, es["total_events"].as_u64().unwrap());
            let ce: Vec<u64> = es["cause_events"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            assert_eq!(gs.cause_events, ce);
            assert_close(
                &format!("{name}.step[{idx}].overall_survival"),
                gs.overall_survival,
                es["overall_survival"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
            for k in 0..num_causes {
                assert_close(
                    &format!("{name}.step[{idx}].cause_hazards[{k}]"),
                    gs.cause_hazards[k],
                    es["cause_hazards"][k].as_f64().unwrap(),
                    1e-13,
                    1e-13,
                );
                assert_close(
                    &format!("{name}.step[{idx}].cif_increments[{k}]"),
                    gs.cif_increments[k],
                    es["cif_increments"][k].as_f64().unwrap(),
                    1e-13,
                    1e-13,
                );
                assert_close(
                    &format!("{name}.step[{idx}].cumulative_incidence[{k}]"),
                    gs.cumulative_incidence[k],
                    es["cumulative_incidence"][k].as_f64().unwrap(),
                    1e-13,
                    1e-13,
                );
                assert_close(
                    &format!("{name}.step[{idx}].cumulative_hazards[{k}]"),
                    gs.cumulative_hazards[k],
                    es["cumulative_hazards"][k].as_f64().unwrap(),
                    1e-13,
                    1e-13,
                );
                assert_close(
                    &format!("{name}.cif_at({k}, {})", gs.time),
                    got.cif_at(k, gs.time).unwrap(),
                    gs.cumulative_incidence[k],
                    1e-15,
                    1e-15,
                );
            }
            assert_close(
                &format!("{name}.overall_survival_at({})", gs.time),
                got.overall_survival_at(gs.time).unwrap(),
                gs.overall_survival,
                1e-15,
                1e-15,
            );
        }

        // Single-cause CIF equals 1 - Kaplan-Meier survival
        if num_causes == 1 {
            let km_obs: Vec<SurvivalObs> = obs
                .iter()
                .map(|o| SurvivalObs {
                    time: o.time,
                    event: o.cause.is_some(),
                })
                .collect();
            let km = kaplan_meier(&km_obs, 0.95).unwrap();
            assert_eq!(got.steps.len(), km.steps.len());
            for (aj, k) in got.steps.iter().zip(km.steps.iter()) {
                assert_close(
                    &format!("{name}.single_cause_vs_km"),
                    aj.cumulative_incidence[0],
                    1.0 - k.survival,
                    1e-13,
                    1e-13,
                );
            }
        }
    }
}

#[test]
fn competing_risks_refusals_and_step_queries() {
    assert_eq!(
        competing_risks_cif(&CompetingRisksInput {
            observations: &[],
            n_causes: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        competing_risks_cif(&CompetingRisksInput {
            observations: &[CompetingRiskObs {
                time: 1.0,
                cause: None,
            }],
            n_causes: 0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        competing_risks_cif(&CompetingRisksInput {
            observations: &[CompetingRiskObs {
                time: 1.0,
                cause: None,
            }],
            n_causes: MAX_COMPETING_CAUSES + 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    assert_eq!(
        competing_risks_cif(&CompetingRisksInput {
            observations: &[CompetingRiskObs {
                time: -1.0,
                cause: Some(0),
            }],
            n_causes: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        competing_risks_cif(&CompetingRisksInput {
            observations: &[CompetingRiskObs {
                time: f64::NAN,
                cause: Some(0),
            }],
            n_causes: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        competing_risks_cif(&CompetingRisksInput {
            observations: &[CompetingRiskObs {
                time: 1.0,
                cause: Some(2),
            }],
            n_causes: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    let obs = [
        CompetingRiskObs {
            time: 2.0,
            cause: Some(0),
        },
        CompetingRiskObs {
            time: 4.0,
            cause: Some(1),
        },
    ];
    let res = competing_risks_cif(&CompetingRisksInput {
        observations: &obs,
        n_causes: 2,
    })
    .unwrap();
    assert_eq!(res.cif_at(0, 0.0).unwrap(), 0.0);
    assert_eq!(res.overall_survival_at(0.0).unwrap(), 1.0);
    assert_eq!(res.cif_at(0, 1.99).unwrap(), 0.0);
    assert_eq!(res.overall_survival_at(1.99).unwrap(), 1.0);
    assert_eq!(res.cif_at(0, 10.0).unwrap(), 0.5);
    assert_eq!(res.cif_at(1, 10.0).unwrap(), 0.5);
    assert_eq!(res.overall_survival_at(10.0).unwrap(), 0.0);
    assert_eq!(
        res.cif_at(2, 2.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        res.cif_at(0, -0.5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        res.overall_survival_at(f64::INFINITY).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #[test]
    fn competing_risks_probability_conservation_and_monotonicity(
        rows in prop::collection::vec((0.0_f64..100.0_f64, 0_usize..4_usize), 1..=35),
    ) {
        let obs: Vec<CompetingRiskObs> = rows
            .iter()
            .map(|&(t, code)| CompetingRiskObs {
                time: (t * 2.0).round() / 2.0,
                cause: if code == 3 { None } else { Some(code) },
            })
            .collect();
        let rev: Vec<CompetingRiskObs> = obs.iter().copied().rev().collect();
        let res = competing_risks_cif(&CompetingRisksInput {
            observations: &obs,
            n_causes: 3,
        })
        .unwrap();
        let res_rev = competing_risks_cif(&CompetingRisksInput {
            observations: &rev,
            n_causes: 3,
        })
        .unwrap();

        prop_assert_eq!(res.steps.len(), res_rev.steps.len());
        let mut prev_cif = [0.0_f64; 3];
        let mut prev_s = 1.0_f64;
        for (step, step_rev) in res.steps.iter().zip(res_rev.steps.iter()) {
            let sum_cif: f64 = step.cumulative_incidence.iter().sum();
            prop_assert!((sum_cif + step.overall_survival - 1.0).abs() <= 1e-11);
            prop_assert!(step.overall_survival <= prev_s + 1e-13);
            prop_assert!((step.overall_survival - step_rev.overall_survival).abs() <= 1e-12);
            for (k, prev) in prev_cif.iter_mut().enumerate() {
                prop_assert!(step.cumulative_incidence[k] >= *prev - 1e-13);
                prop_assert!(
                    (step.cumulative_incidence[k] - step_rev.cumulative_incidence[k]).abs() <= 1e-12
                );
                *prev = step.cumulative_incidence[k];
            }
            prev_s = step.overall_survival;
        }
    }
}
