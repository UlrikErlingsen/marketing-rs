// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::experiment::callaway_santanna_att`] and
//! [`marketing::experiment::sun_abraham_event_study`].

use marketing::ErrorKind;
use marketing::experiment::{
    StaggeredControlGroup, StaggeredObservation, SunAbrahamControl, callaway_santanna_att,
    sun_abraham_event_study,
};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "e6b5e6b01dbea50a44bed7083d9ae94fcbd0af26258d508b96f4ad81c9b4d174";
const EXPECTED_PAYLOAD_SHA256: &str =
    "5c7b901bf8328a0171ddd323333f5129e7be59513e6957997557140517d19933";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/staggered_did/expected.json");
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

fn parse_observations(arr: &[Value]) -> Vec<StaggeredObservation> {
    arr.iter()
        .map(|row| StaggeredObservation {
            unit_id: row["unit_id"].as_u64().unwrap(),
            period: row["period"].as_i64().unwrap(),
            outcome: row["outcome"].as_f64().unwrap(),
            cohort: row["cohort"].as_i64(),
        })
        .collect()
}

#[test]
fn callaway_santanna_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["callaway_santanna_cases"].as_array().unwrap();
    assert!(cases.len() >= 4);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let control = match case["control_group"].as_str().unwrap() {
            "never_treated" => StaggeredControlGroup::NeverTreated,
            "not_yet_treated" => StaggeredControlGroup::NotYetTreated,
            other => panic!("unexpected control_group {other}"),
        };
        let obs = parse_observations(case["observations"].as_array().unwrap());
        let got = callaway_santanna_att(&obs, control).unwrap();
        let exp = &case["expected"];

        assert_eq!(got.control_group, control, "{name}.control_group");
        assert_eq!(
            got.unit_count,
            exp["unit_count"].as_u64().unwrap() as usize,
            "{name}.unit_count"
        );
        assert_eq!(
            got.period_count,
            exp["period_count"].as_u64().unwrap() as usize,
            "{name}.period_count"
        );
        assert_eq!(
            got.never_treated_count,
            exp["never_treated_count"].as_u64().unwrap() as usize,
            "{name}.never_treated_count"
        );

        let exp_gt = exp["group_time_effects"].as_array().unwrap();
        assert_eq!(got.group_time_effects.len(), exp_gt.len(), "{name}.gt.len");
        for (g, e) in got.group_time_effects.iter().zip(exp_gt.iter()) {
            assert_eq!(g.cohort, e["cohort"].as_i64().unwrap());
            assert_eq!(g.period, e["period"].as_i64().unwrap());
            assert_eq!(g.event_time, e["event_time"].as_i64().unwrap());
            assert_eq!(g.base_period, e["base_period"].as_i64().unwrap());
            assert_eq!(g.treated_n, e["treated_n"].as_u64().unwrap() as usize);
            assert_eq!(g.control_n, e["control_n"].as_u64().unwrap() as usize);
            assert_close(
                &format!("{name}.treated_change"),
                g.treated_change,
                e["treated_change"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
            assert_close(
                &format!("{name}.control_change"),
                g.control_change,
                e["control_change"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
            assert_close(
                &format!("{name}.att({},{})", g.cohort, g.period),
                g.att,
                e["att"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
            match (g.standard_error, e["standard_error"].as_f64()) {
                (None, None) => {}
                // The key works out the formula. Where that is zero, the function gives no error.
                (None, Some(0.0)) => {}
                (Some(se), Some(ese)) => assert_close(
                    &format!("{name}.se({},{})", g.cohort, g.period),
                    se,
                    ese,
                    1e-13,
                    1e-13,
                ),
                other => panic!("{name}.se mismatch: {other:?}"),
            }
        }

        let exp_ge = exp["group_effects"].as_array().unwrap();
        assert_eq!(got.group_effects.len(), exp_ge.len());
        for (g, e) in got.group_effects.iter().zip(exp_ge.iter()) {
            assert_eq!(g.cohort, e["cohort"].as_i64().unwrap());
            assert_eq!(g.cohort_n, e["cohort_n"].as_u64().unwrap() as usize);
            assert_eq!(g.period_count, e["period_count"].as_u64().unwrap() as usize);
            assert_close(
                &format!("{name}.group_effect({})", g.cohort),
                g.att,
                e["att"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
        }

        let exp_es = exp["event_study"].as_array().unwrap();
        assert_eq!(got.event_study.len(), exp_es.len());
        for (g, e) in got.event_study.iter().zip(exp_es.iter()) {
            assert_eq!(g.event_time, e["event_time"].as_i64().unwrap());
            assert_eq!(g.cohort_count, e["cohort_count"].as_u64().unwrap() as usize);
            assert_eq!(g.unit_count, e["unit_count"].as_u64().unwrap() as usize);
            assert_close(
                &format!("{name}.es({})", g.event_time),
                g.att,
                e["att"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
        }

        let exp_cal = exp["calendar_effects"].as_array().unwrap();
        assert_eq!(got.calendar_effects.len(), exp_cal.len());
        for (g, e) in got.calendar_effects.iter().zip(exp_cal.iter()) {
            assert_eq!(g.period, e["period"].as_i64().unwrap());
            assert_eq!(g.cohort_count, e["cohort_count"].as_u64().unwrap() as usize);
            assert_eq!(g.unit_count, e["unit_count"].as_u64().unwrap() as usize);
            assert_close(
                &format!("{name}.cal({})", g.period),
                g.att,
                e["att"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
            assert_close(
                &format!("{name}.cal_cumu({})", g.period),
                g.cumulative_att,
                e["cumulative_att"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
        }

        assert_close(
            &format!("{name}.simple_overall_att"),
            got.simple_overall_att,
            exp["simple_overall_att"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
        assert_close(
            &format!("{name}.group_overall_att"),
            got.group_overall_att,
            exp["group_overall_att"].as_f64().unwrap(),
            1e-13,
            1e-13,
        );
    }
}

#[test]
fn sun_abraham_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["sun_abraham_cases"].as_array().unwrap();
    assert!(cases.len() >= 3);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let obs = parse_observations(case["observations"].as_array().unwrap());
        let got = sun_abraham_event_study(&obs).unwrap();
        let exp = &case["expected"];

        let exp_control = match exp["control_kind"].as_str().unwrap() {
            "never_treated" => SunAbrahamControl::NeverTreated,
            "latest_treated" => {
                SunAbrahamControl::LatestTreated(exp["control_cohort"].as_i64().unwrap())
            }
            other => panic!("unexpected control_kind {other}"),
        };
        assert_eq!(got.control, exp_control, "{name}.control");
        assert_eq!(
            got.control_unit_count,
            exp["control_unit_count"].as_u64().unwrap() as usize
        );
        assert_eq!(got.unit_count, exp["unit_count"].as_u64().unwrap() as usize);
        assert_eq!(
            got.retained_period_count,
            exp["retained_period_count"].as_u64().unwrap() as usize
        );

        let exp_ce = exp["cohort_effects"].as_array().unwrap();
        assert_eq!(got.cohort_effects.len(), exp_ce.len());
        for (g, e) in got.cohort_effects.iter().zip(exp_ce.iter()) {
            assert_eq!(g.cohort, e["cohort"].as_i64().unwrap());
            assert_eq!(g.event_time, e["relative_period"].as_i64().unwrap());
            assert_eq!(g.period, e["period"].as_i64().unwrap());
            assert_eq!(g.cohort_n, e["cohort_n"].as_u64().unwrap() as usize);
            assert_close(
                &format!("{name}.weight({},{})", g.cohort, g.event_time),
                g.cohort_weight,
                e["cohort_weight"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
            assert_close(
                &format!("{name}.catt({},{})", g.cohort, g.event_time),
                g.catt,
                e["catt"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
        }

        let exp_es = exp["event_study"].as_array().unwrap();
        assert_eq!(got.event_study.len(), exp_es.len());
        for (g, e) in got.event_study.iter().zip(exp_es.iter()) {
            assert_eq!(g.event_time, e["relative_period"].as_i64().unwrap());
            assert_eq!(g.cohort_count, e["cohort_count"].as_u64().unwrap() as usize);
            assert_eq!(g.unit_count, e["unit_count"].as_u64().unwrap() as usize);
            assert_close(
                &format!("{name}.nu({})", g.event_time),
                g.estimate,
                e["estimate"].as_f64().unwrap(),
                1e-13,
                1e-13,
            );
        }
    }
}

#[test]
fn staggered_did_refusals_and_edge_cases() {
    // Empty input
    assert_eq!(
        callaway_santanna_att(&[], StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sun_abraham_event_study(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Non-finite outcome
    let nan_obs = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: f64::NAN,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 2.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 1.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 2.0,
            cohort: None,
        },
    ];
    assert_eq!(
        callaway_santanna_att(&nan_obs, StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Duplicate (unit_id, period)
    let dup_obs = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 1.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 2.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 3.0,
            cohort: Some(2),
        },
    ];
    assert_eq!(
        callaway_santanna_att(&dup_obs, StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Inconsistent cohort for same unit
    let bad_coh = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 1.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 2.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 1.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 2.0,
            cohort: None,
        },
    ];
    assert_eq!(
        sun_abraham_event_study(&bad_coh).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Non-consecutive period gap
    let gap_obs = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 1.0,
            cohort: Some(3),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 3,
            outcome: 5.0,
            cohort: Some(3),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 1.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 2,
            period: 3,
            outcome: 2.0,
            cohort: None,
        },
    ];
    assert_eq!(
        callaway_santanna_att(&gap_obs, StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Unbalanced panel (missing unit 2 in period 2)
    let unbalanced = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 1.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 4.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 1.0,
            cohort: None,
        },
    ];
    assert_eq!(
        callaway_santanna_att(&unbalanced, StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Cohort > t_max -> InvalidInput
    let future_coh = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 1.0,
            cohort: Some(5),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 2.0,
            cohort: Some(5),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 1.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 2.0,
            cohort: None,
        },
    ];
    assert_eq!(
        callaway_santanna_att(&future_coh, StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Always-treated cohort (g <= t_min) -> NotIdentified
    let always_treated = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 1.0,
            cohort: Some(1),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 4.0,
            cohort: Some(1),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 1.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 2.0,
            cohort: None,
        },
    ];
    assert_eq!(
        callaway_santanna_att(&always_treated, StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        sun_abraham_event_study(&always_treated).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // No never-treated units under NeverTreated -> NotIdentified
    let only_one_cohort = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 1.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 4.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 2.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 5.0,
            cohort: Some(2),
        },
    ];
    assert_eq!(
        callaway_santanna_att(&only_one_cohort, StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        callaway_santanna_att(&only_one_cohort, StaggeredControlGroup::NotYetTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        sun_abraham_event_study(&only_one_cohort)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // No treated units at all -> NotIdentified
    let no_treated = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 1.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 2.0,
            cohort: None,
        },
    ];
    assert_eq!(
        callaway_santanna_att(&no_treated, StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        sun_abraham_event_study(&no_treated).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // Overflow in outcome difference -> OutOfRange
    let overflow_obs = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: -f64::MAX,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: f64::MAX,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 0.0,
            cohort: None,
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 0.0,
            cohort: None,
        },
    ];
    assert_eq!(
        callaway_santanna_att(&overflow_obs, StaggeredControlGroup::NeverTreated)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );
}

proptest! {
    #[test]
    fn staggered_did_invariance_and_constant_effect_recovery(
        unit_fe in prop::collection::vec(-50.0_f64..50.0_f64, 6),
        time_fe in prop::collection::vec(-50.0_f64..50.0_f64, 4),
        tau in -20.0_f64..20.0_f64,
    ) {
        // 6 units: 2 in cohort 2, 2 in cohort 3, 2 never-treated across periods 1..=4
        let cohorts = [Some(2), Some(2), Some(3), Some(3), None, None];
        let mut obs = Vec::with_capacity(24);
        for (u, &coh) in cohorts.iter().enumerate() {
            for (t_idx, &tf) in time_fe.iter().enumerate() {
                let period = (t_idx as i64) + 1;
                let treated = matches!(coh, Some(g) if period >= g);
                let y = unit_fe[u] + tf + if treated { tau } else { 0.0 };
                obs.push(StaggeredObservation {
                    unit_id: (u as u64) + 1,
                    period,
                    outcome: y,
                    cohort: coh,
                });
            }
        }
        let rev: Vec<StaggeredObservation> = obs.iter().copied().rev().collect();

        let cs = callaway_santanna_att(&obs, StaggeredControlGroup::NeverTreated).unwrap();
        let cs_rev = callaway_santanna_att(&rev, StaggeredControlGroup::NeverTreated).unwrap();
        let cs_nyt = callaway_santanna_att(&obs, StaggeredControlGroup::NotYetTreated).unwrap();
        let sa = sun_abraham_event_study(&obs).unwrap();

        prop_assert!((cs.simple_overall_att - tau).abs() <= 1e-10);
        prop_assert!((cs.group_overall_att - tau).abs() <= 1e-10);
        prop_assert!((cs_rev.simple_overall_att - cs.simple_overall_att).abs() <= 1e-11);
        prop_assert!((cs_nyt.simple_overall_att - tau).abs() <= 1e-10);

        for es in &sa.event_study {
            let expected = if es.event_time >= 0 { tau } else { 0.0 };
            prop_assert!((es.estimate - expected).abs() <= 1e-10);
        }
    }
}
