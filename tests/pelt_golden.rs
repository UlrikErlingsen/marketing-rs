// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and a property test against unpruned Optimal Partitioning
//! for `changepoint`.

use marketing::ErrorKind;
use marketing::changepoint::{
    MAX_CHANGEPOINT_LEN, PeltCost, PeltInput, SicPenaltyInput, pelt_segment, sic_penalty,
};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "8cfa445f40b81b56f7fea897983428c48fd3ee5068ee13cda968123cf8f52454";
const EXPECTED_PAYLOAD_SHA256: &str =
    "de81969b04cfd223255ee7b21172da0732b4dfdae638b8ba0ff03ec542aede2d";

#[derive(Debug, Deserialize)]
struct Seal {
    raw_sha256: String,
    payload_sha256: String,
}

#[derive(Debug, Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Case {
    name: String,
    series: Vec<f64>,
    cost: String,
    penalty: f64,
    min_segment_len: usize,
    expected: Expected,
}

#[derive(Debug, Deserialize)]
struct Expected {
    changepoints: Vec<usize>,
    segments: Vec<ExpectedSeg>,
    total_cost: f64,
    penalized_cost: f64,
}

#[derive(Debug, Deserialize)]
struct ExpectedSeg {
    start: usize,
    end: usize,
    mean: f64,
    variance: f64,
    cost: f64,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = 1.0_f64.max(expected.abs());
    let err = (actual - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: actual={actual:?}, expected={expected:?}, err={err:e} > tol={:e}",
        tol * scale
    );
}

/// Independent unpruned Optimal Partitioning for the property test of PELT pruning.
fn brute_op_quadratic(series: &[f64], penalty: f64, d: usize) -> f64 {
    let n = series.len();
    let mut f = vec![f64::INFINITY; n + 1];
    f[0] = -penalty;
    for t in d..=n {
        let mut best = f64::INFINITY;
        for tau in 0..=(t - d) {
            if !f[tau].is_finite() {
                continue;
            }
            let slice = &series[tau..t];
            let mean = slice.iter().sum::<f64>() / (slice.len() as f64);
            let sse: f64 = slice.iter().map(|&v| (v - mean) * (v - mean)).sum();
            best = best.min(f[tau] + sse + penalty);
        }
        f[t] = best;
    }
    f[n]
}

#[test]
fn pelt_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/pelt/expected.json").expect("read pelt expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/pelt/expected.seal.json").expect("read pelt seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse pelt fixture");
    assert_eq!(fixture.cases.len(), 7);

    for case in &fixture.cases {
        let cost = match case.cost.as_str() {
            "quadratic_mean" => PeltCost::QuadraticMean,
            "gaussian_mean_var" => PeltCost::GaussianMeanVar,
            other => panic!("unknown cost {other}"),
        };
        let res = pelt_segment(&PeltInput {
            series: &case.series,
            cost,
            penalty: case.penalty,
            min_segment_len: case.min_segment_len,
        })
        .unwrap_or_else(|e| panic!("case {} failed: {e}", case.name));

        assert_eq!(
            res.changepoints, case.expected.changepoints,
            "{}",
            case.name
        );
        assert_eq!(
            res.segments.len(),
            case.expected.segments.len(),
            "{}",
            case.name
        );
        assert_close(
            res.total_cost,
            case.expected.total_cost,
            1e-11,
            &format!("{}.total_cost", case.name),
        );
        assert_close(
            res.penalized_cost,
            case.expected.penalized_cost,
            1e-11,
            &format!("{}.penalized_cost", case.name),
        );

        for (idx, (a, e)) in res
            .segments
            .iter()
            .zip(case.expected.segments.iter())
            .enumerate()
        {
            assert_eq!(a.start, e.start, "{}.seg[{idx}].start", case.name);
            assert_eq!(a.end, e.end, "{}.seg[{idx}].end", case.name);
            assert_close(
                a.mean,
                e.mean,
                1e-11,
                &format!("{}.seg[{idx}].mean", case.name),
            );
            assert_close(
                a.variance,
                e.variance,
                1e-11,
                &format!("{}.seg[{idx}].var", case.name),
            );
            assert_close(
                a.cost,
                e.cost,
                1e-11,
                &format!("{}.seg[{idx}].cost", case.name),
            );
        }
    }
}

#[test]
fn pelt_pruning_actually_prunes_and_refusals() {
    // Ten levels with small steps around them: PELT must prune some candidates.
    let mut series = Vec::with_capacity(200);
    for block in 0..10 {
        let level = (block as f64) * 10.0;
        for step in 0..20 {
            series.push(level + ((step % 3) as f64 - 1.0) * 0.1);
        }
    }
    let pen = sic_penalty(&SicPenaltyInput {
        series_len: series.len(),
        params_per_changepoint: 2,
    })
    .unwrap();
    let res = pelt_segment(&PeltInput {
        series: &series,
        cost: PeltCost::QuadraticMean,
        penalty: pen,
        min_segment_len: 2,
    })
    .unwrap();
    assert_eq!(
        res.changepoints,
        vec![20, 40, 60, 80, 100, 120, 140, 160, 180]
    );
    assert!(
        res.pruned_candidates > 0,
        "expected PELT to prune dominated candidates on 200-point series"
    );

    // Refusals
    assert_eq!(
        pelt_segment(&PeltInput {
            series: &[],
            cost: PeltCost::QuadraticMean,
            penalty: 1.0,
            min_segment_len: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        pelt_segment(&PeltInput {
            series: &[1.0, 2.0],
            cost: PeltCost::QuadraticMean,
            penalty: -0.5,
            min_segment_len: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        pelt_segment(&PeltInput {
            series: &[1.0, 2.0],
            cost: PeltCost::QuadraticMean,
            penalty: 1.0,
            min_segment_len: 0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        pelt_segment(&PeltInput {
            series: &[1.0, 2.0, 3.0],
            cost: PeltCost::GaussianMeanVar,
            penalty: 1.0,
            min_segment_len: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        pelt_segment(&PeltInput {
            series: &[1.0, 2.0],
            cost: PeltCost::QuadraticMean,
            penalty: 1.0,
            min_segment_len: 3,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        pelt_segment(&PeltInput {
            series: &[1.0, f64::NAN, 3.0],
            cost: PeltCost::QuadraticMean,
            penalty: 1.0,
            min_segment_len: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Zero-variance segment under GaussianMeanVar -> NotIdentified
    assert_eq!(
        pelt_segment(&PeltInput {
            series: &[1.0, 1.0, 2.0, 3.0],
            cost: PeltCost::GaussianMeanVar,
            penalty: 1.0,
            min_segment_len: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // WorkLimit
    let too_long = vec![0.0; MAX_CHANGEPOINT_LEN + 1];
    assert_eq!(
        pelt_segment(&PeltInput {
            series: &too_long,
            cost: PeltCost::QuadraticMean,
            penalty: 1.0,
            min_segment_len: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    // sic_penalty refusals
    assert_eq!(
        sic_penalty(&SicPenaltyInput {
            series_len: 1,
            params_per_changepoint: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sic_penalty(&SicPenaltyInput {
            series_len: 10,
            params_per_changepoint: 0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn pelt_matches_unpruned_optimal_partitioning_for_all_min_lens(
        series in proptest::collection::vec(-20.0f64..=20.0, 6..=22),
        penalty in 0.0f64..=25.0,
        d in 1usize..=4,
    ) {
        prop_assume!(series.len() >= d);
        let pelt = pelt_segment(&PeltInput {
            series: &series,
            cost: PeltCost::QuadraticMean,
            penalty,
            min_segment_len: d,
        }).unwrap();
        let exact_op = brute_op_quadratic(&series, penalty, d);
        prop_assert!(
            (pelt.penalized_cost - exact_op).abs() <= 1e-9 * (1.0 + exact_op.abs()),
            "PELT penalized_cost {} != unpruned OP {} (d={d}, pen={penalty})",
            pelt.penalized_cost,
            exact_op
        );
        // Check partition covers [0, n) with min_segment_len respected
        let mut cursor = 0usize;
        for seg in &pelt.segments {
            prop_assert_eq!(seg.start, cursor);
            prop_assert!(seg.end - seg.start >= d);
            cursor = seg.end;
        }
        prop_assert_eq!(cursor, series.len());
    }
}

/// Killick, Fearnhead and Eckley (2012), Sec. 2: the penalty counts every parameter that a changepoint adds, its
/// position included. The keys come from the full recursion over 100 noise series that hold no change.
#[test]
fn noise_gets_false_changes_when_the_position_is_not_counted() {
    let keys: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/pelt_noise_keys.json")).unwrap();
    let series: Vec<Vec<f64>> = serde_json::from_value(keys["series"].clone()).unwrap();
    let mut with_a_change = Vec::new();
    for case in keys["cases"].as_array().unwrap() {
        let cost = match case["cost"].as_str().unwrap() {
            "mean" => PeltCost::QuadraticMean,
            _ => PeltCost::GaussianMeanVar,
        };
        let min_segment_len = case["min_segment_len"].as_u64().unwrap() as usize;
        let expected: Vec<Vec<usize>> =
            serde_json::from_value(case["changepoints"].clone()).unwrap();
        for (values, expected) in series.iter().zip(&expected) {
            let penalty = sic_penalty(&SicPenaltyInput {
                series_len: values.len(),
                params_per_changepoint: case["params"].as_u64().unwrap() as usize,
            })
            .unwrap();
            let changes = |values: &[f64], penalty| {
                pelt_segment(&PeltInput {
                    series: values,
                    cost,
                    penalty,
                    min_segment_len,
                })
                .unwrap()
                .changepoints
            };
            assert_eq!(&changes(values, penalty), expected);
            // Other order: the same changes, seen from the other end.
            let backwards: Vec<f64> = values.iter().rev().copied().collect();
            let mut mirrored: Vec<usize> = expected.iter().map(|c| values.len() - c).collect();
            mirrored.reverse();
            assert_eq!(changes(&backwards, penalty), mirrored);
            // Other unit: the penalty of the mean cost is in squared units.
            let scaled: Vec<f64> = values.iter().map(|v| v * 4.0).collect();
            let unit = if cost == PeltCost::QuadraticMean {
                16.0
            } else {
                1.0
            };
            assert_eq!(&changes(&scaled, penalty * unit), expected);
        }
        let count = expected.iter().filter(|c| !c.is_empty()).count();
        assert_eq!(count as u64, case["with_a_change"].as_u64().unwrap());
        with_a_change.push(count);
    }
    assert_eq!(with_a_change, [78, 8, 35, 7, 11]);
}
