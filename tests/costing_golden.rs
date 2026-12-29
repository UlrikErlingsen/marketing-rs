// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::costing`].

use marketing::ErrorKind;
use marketing::costing::{TdabcCase, TdabcPoolInput, tdabc_pool};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "e31516d8026a621176893cc38ea03f33921d0a5def76ec3964d874f54552c258";
const EXPECTED_PAYLOAD_SHA256: &str =
    "c0d70a6ae66b8409499e36261482fcc2c1d28e913fb455807ee8e3c573ac4346";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/tdabc/expected.json");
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
fn tdabc_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 7);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let k = case["supplied_cost"].as_f64().unwrap();
        let h = case["practical_capacity"].as_f64().unwrap();
        let drivers: Vec<f64> = case["driver_unit_times"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let raw_counts: Vec<Vec<f64>> = case["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                c["driver_counts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap())
                    .collect()
            })
            .collect();
        let tdabc_cases: Vec<TdabcCase<'_>> = case["cases"]
            .as_array()
            .unwrap()
            .iter()
            .zip(raw_counts.iter())
            .map(|(c, counts)| TdabcCase {
                base_time: c["base_time"].as_f64().unwrap(),
                driver_counts: counts,
            })
            .collect();

        let got = tdabc_pool(&TdabcPoolInput {
            supplied_cost: k,
            practical_capacity: h,
            driver_unit_times: &drivers,
            cases: &tdabc_cases,
        })
        .unwrap();
        let exp = &case["expected"];

        assert_close(
            &format!("{name}.rate"),
            got.capacity_cost_rate,
            exp["capacity_cost_rate"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_close(
            &format!("{name}.used"),
            got.used_capacity,
            exp["used_capacity"].as_f64().unwrap(),
            1e-11,
            1e-12,
        );
        assert_close(
            &format!("{name}.assigned_total"),
            got.assigned_cost_total,
            exp["assigned_cost_total"].as_f64().unwrap(),
            1e-10,
            1e-12,
        );
        assert_close(
            &format!("{name}.unused_cap"),
            got.unused_capacity,
            exp["unused_capacity"].as_f64().unwrap(),
            1e-10,
            1e-12,
        );
        assert_close(
            &format!("{name}.unused_cost"),
            got.unused_capacity_cost,
            exp["unused_capacity_cost"].as_f64().unwrap(),
            1e-10,
            1e-12,
        );
        assert_close(
            &format!("{name}.utilization"),
            got.utilization_ratio,
            exp["utilization_ratio"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
        assert_eq!(got.over_capacity, exp["over_capacity"].as_bool().unwrap());

        let exp_cases = exp["cases"].as_array().unwrap();
        assert_eq!(got.cases.len(), exp_cases.len());
        for (i, (gc, ec)) in got.cases.iter().zip(exp_cases.iter()).enumerate() {
            assert_close(
                &format!("{name}.case[{i}].time"),
                gc.assigned_time,
                ec["assigned_time"].as_f64().unwrap(),
                1e-11,
                1e-12,
            );
            assert_close(
                &format!("{name}.case[{i}].cost"),
                gc.assigned_cost,
                ec["assigned_cost"].as_f64().unwrap(),
                1e-10,
                1e-12,
            );
        }
    }
}

#[test]
fn tdabc_refuses_invalid_and_extreme_inputs() {
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: -1.0,
            practical_capacity: 100.0,
            driver_unit_times: &[1.0],
            cases: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 100.0,
            practical_capacity: 0.0,
            driver_unit_times: &[1.0],
            cases: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 100.0,
            practical_capacity: -10.0,
            driver_unit_times: &[1.0],
            cases: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 100.0,
            practical_capacity: 100.0,
            driver_unit_times: &[-0.5],
            cases: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 100.0,
            practical_capacity: 100.0,
            driver_unit_times: &[2.0, 3.0],
            cases: &[TdabcCase {
                base_time: 1.0,
                driver_counts: &[1.0],
            }],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 100.0,
            practical_capacity: 100.0,
            driver_unit_times: &[2.0],
            cases: &[TdabcCase {
                base_time: -1.0,
                driver_counts: &[1.0],
            }],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 100.0,
            practical_capacity: 100.0,
            driver_unit_times: &[2.0],
            cases: &[TdabcCase {
                base_time: 1.0,
                driver_counts: &[f64::NAN],
            }],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Subnormal rate / overflow guards
    let tiny = f64::from_bits(1);
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: tiny,
            practical_capacity: 2.0,
            driver_unit_times: &[1.0],
            cases: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: f64::MAX,
            practical_capacity: 0.5,
            driver_unit_times: &[1.0],
            cases: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn tdabc_conserves_supplied_cost_and_scales_linearly(
        k in 0.0f64..1e6f64,
        h in 10.0f64..1e5f64,
        unit in prop::collection::vec(0.1f64..50.0f64, 1..4),
        base_times in prop::collection::vec(0.0f64..20.0f64, 1..6),
        count_vals in prop::collection::vec(0.0f64..20.0f64, 24),
        currency_scale in 0.25f64..4.0f64,
    ) {
        let m = unit.len();
        let cases: Vec<TdabcCase<'_>> = base_times
            .iter()
            .enumerate()
            .map(|(i, &bt)| TdabcCase {
                base_time: bt,
                driver_counts: &count_vals[i * m..(i + 1) * m],
            })
            .collect();

        let res = tdabc_pool(&TdabcPoolInput {
            supplied_cost: k,
            practical_capacity: h,
            driver_unit_times: &unit,
            cases: &cases,
        })
        .unwrap();
        // Cost conservation: assigned + unused == supplied.
        assert_close(
            "cost_conservation",
            res.assigned_cost_total + res.unused_capacity_cost,
            res.supplied_cost,
            1e-9,
            1e-11,
        );
        // Capacity conservation: used + unused == practical_capacity.
        assert_close(
            "capacity_conservation",
            res.used_capacity + res.unused_capacity,
            res.practical_capacity,
            1e-9,
            1e-11,
        );
        // Scaling supplied cost by alpha scales all costs while leaving used capacity invariant.
        let scaled = tdabc_pool(&TdabcPoolInput {
            supplied_cost: k * currency_scale,
            practical_capacity: h,
            driver_unit_times: &unit,
            cases: &cases,
        })
        .unwrap();
        assert_close("scaled.used", scaled.used_capacity, res.used_capacity, 1e-11, 1e-11);
        assert_close(
            "scaled.assigned",
            scaled.assigned_cost_total,
            res.assigned_cost_total * currency_scale,
            1e-8,
            1e-10,
        );
    }
}
