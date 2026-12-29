// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests against a search of every subset
//! for `assortment`.

use marketing::ErrorKind;
use marketing::assortment::{
    AssortmentOptimizeInput, AssortmentProfitInput, MAX_ASSORTMENT_PRODUCTS, mnl_assortment_profit,
    optimize_mnl_assortment,
};
use proptest::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "f8d9a8b881cc5b99d086accd6073debde29bfb8d86be312760a23b9ee6877d8d";
const EXPECTED_PAYLOAD_SHA256: &str =
    "3d1075d786d0fbabbb94c47b52bbd2d40c0e409ee2c0e0d5e08458543c20bbae";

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
    preference_weights: Vec<f64>,
    unit_margins: Vec<f64>,
    outside_weight: f64,
    capacity: usize,
    expected: Expected,
}

#[derive(Debug, Deserialize)]
struct Expected {
    selected_indices: Vec<usize>,
    expected_profit: f64,
    purchase_shares: Vec<f64>,
    outside_share: f64,
    has_tie_within_tolerance: bool,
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

#[test]
fn assortment_sealed_independent_keys() {
    let raw = std::fs::read("tests/fixtures/assortment/expected.json")
        .expect("read assortment expected.json");
    let seal: Seal = serde_json::from_str(
        &std::fs::read_to_string("tests/fixtures/assortment/expected.seal.json")
            .expect("read seal"),
    )
    .expect("parse seal");

    assert_eq!(sha256_hex(&raw), EXPECTED_RAW_SHA256);
    assert_eq!(seal.raw_sha256, EXPECTED_RAW_SHA256);
    assert_eq!(seal.payload_sha256, EXPECTED_PAYLOAD_SHA256);

    let fixture: Fixture = serde_json::from_slice(&raw).expect("parse fixture");
    assert_eq!(fixture.cases.len(), 7);

    for case in &fixture.cases {
        let res = optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &case.preference_weights,
            unit_margins: &case.unit_margins,
            outside_weight: case.outside_weight,
            capacity: case.capacity,
        })
        .unwrap_or_else(|e| panic!("case {} failed: {e}", case.name));

        assert_eq!(
            res.selected_indices, case.expected.selected_indices,
            "{}",
            case.name
        );
        assert_eq!(
            res.has_tie_within_tolerance, case.expected.has_tie_within_tolerance,
            "{}",
            case.name
        );
        assert_close(
            res.expected_profit,
            case.expected.expected_profit,
            1e-12,
            &format!("{}.profit", case.name),
        );
        assert_close(
            res.outside_share,
            case.expected.outside_share,
            1e-12,
            &format!("{}.outside_share", case.name),
        );
        for (i, (&a, &e)) in res
            .purchase_shares
            .iter()
            .zip(&case.expected.purchase_shares)
            .enumerate()
        {
            assert_close(a, e, 1e-12, &format!("{}.share[{i}]", case.name));
        }

        let direct = mnl_assortment_profit(&AssortmentProfitInput {
            preference_weights: &case.preference_weights,
            unit_margins: &case.unit_margins,
            outside_weight: case.outside_weight,
            selected_indices: &res.selected_indices,
        })
        .unwrap();
        assert_close(
            direct,
            res.expected_profit,
            1e-13,
            &format!("{}.direct", case.name),
        );
    }
}

#[test]
fn assortment_refusals() {
    assert_eq!(
        optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &[],
            unit_margins: &[],
            outside_weight: 1.0,
            capacity: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &[1.0, 2.0],
            unit_margins: &[3.0],
            outside_weight: 1.0,
            capacity: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &[0.0, 2.0],
            unit_margins: &[3.0, 4.0],
            outside_weight: 1.0,
            capacity: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &[1.0, 2.0],
            unit_margins: &[3.0, 4.0],
            outside_weight: 0.0,
            capacity: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    let big = vec![1.0; MAX_ASSORTMENT_PRODUCTS + 1];
    assert_eq!(
        optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &big,
            unit_margins: &big,
            outside_weight: 1.0,
            capacity: 5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
    // Duplicate index in mnl_assortment_profit
    assert_eq!(
        mnl_assortment_profit(&AssortmentProfitInput {
            preference_weights: &[1.0, 2.0],
            unit_margins: &[3.0, 4.0],
            outside_weight: 1.0,
            selected_indices: &[0, 0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn static_mnl_matches_exhaustive_subset_enumeration(
        v in proptest::collection::vec(0.1f64..=10.0, 3..=8),
        w in proptest::collection::vec(-2.0f64..=20.0, 8),
        v0 in 0.2f64..=5.0,
        cap in 0usize..=8,
    ) {
        let n = v.len();
        let margins = &w[..n];
        let res = optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &v,
            unit_margins: margins,
            outside_weight: v0,
            capacity: cap,
        }).unwrap();
        prop_assert!(res.selected_indices.len() <= cap);

        // Exhaustive 2^n global optimum check
        let mut best = 0.0_f64;
        for mask in 1usize..(1usize << n) {
            if (mask.count_ones() as usize) > cap {
                continue;
            }
            let mut num = 0.0;
            let mut den = v0;
            for i in 0..n {
                if (mask >> i) & 1 == 1 {
                    num += v[i] * margins[i];
                    den += v[i];
                }
            }
            let val = num / den;
            if val > best {
                best = val;
            }
        }
        prop_assert!(
            (res.expected_profit - best).abs() <= 1e-10 * (1.0 + best.abs()),
            "StaticMNL profit {} != exhaustive {}",
            res.expected_profit,
            best
        );
        // Shares sum to 1
        let share_sum: f64 = res.purchase_shares.iter().sum::<f64>() + res.outside_share;
        prop_assert!((share_sum - 1.0).abs() <= 1e-12);
    }
}

#[test]
fn equal_unit_margins_can_give_different_shelf_profits() {
    // With one slot the first product earns half its margin and the second earns three quarters.
    for (second, profit, winner, tied) in
        [(5., 3.75, 1, false), (6., 4.5, 1, false), (4., 3., 0, true)]
    {
        let r = optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &[1., 3.],
            unit_margins: &[6., second],
            outside_weight: 1.,
            capacity: 1,
        })
        .unwrap();
        assert_eq!(r.selected_indices, [winner]);
        assert_eq!(r.expected_profit, profit);
        assert_eq!(r.has_tie_within_tolerance, tied);
    }
}
