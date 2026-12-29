// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::recommend::mine_itemset_rules`].

use marketing::ErrorKind;
use marketing::recommend::{AprioriConfig, MAX_APRIORI_ITEMSET_LEN, mine_itemset_rules};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "e8d97c232eb8c81ea5b636f1f0085956fcc3333981cb22c2f15b69555bdc9ac4";
const EXPECTED_PAYLOAD_SHA256: &str =
    "be33118e4414c70625394723a258b6f1802863c75b827c33cb36435924bff5e2";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/apriori/expected.json");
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
fn apriori_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 4);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let baskets: Vec<Vec<usize>> = case["baskets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect()
            })
            .collect();
        let cfg = AprioriConfig {
            min_support: case["min_support"].as_f64().unwrap(),
            min_confidence: case["min_confidence"].as_f64().unwrap(),
            min_count: case["min_count"].as_u64().unwrap() as usize,
            max_itemset_len: case["max_itemset_len"].as_u64().unwrap() as usize,
            max_consequent_len: case["max_consequent_len"].as_u64().unwrap() as usize,
            ..AprioriConfig::default()
        };

        let got = mine_itemset_rules(&baskets, &cfg).unwrap();
        let exp = &case["expected"];

        assert_eq!(got.n_baskets, exp["n_baskets"].as_u64().unwrap() as usize);

        let exp_fs = exp["frequent_itemsets"].as_array().unwrap();
        assert_eq!(got.frequent_itemsets.len(), exp_fs.len(), "{name}.fs.len");
        for (g, e) in got.frequent_itemsets.iter().zip(exp_fs.iter()) {
            let e_items: Vec<usize> = e["items"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(g.items, e_items);
            assert_eq!(g.count, e["count"].as_u64().unwrap() as usize);
            assert_close(
                &format!("{name}.fs.support"),
                g.support,
                e["support"].as_f64().unwrap(),
                1e-14,
                1e-14,
            );
        }

        let exp_rules = exp["rules"].as_array().unwrap();
        assert_eq!(got.rules.len(), exp_rules.len(), "{name}.rules.len");
        for (idx, (g, e)) in got.rules.iter().zip(exp_rules.iter()).enumerate() {
            let e_ant: Vec<usize> = e["antecedent"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let e_cons: Vec<usize> = e["consequent"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            assert_eq!(g.antecedent, e_ant, "{name}.rule[{idx}].antecedent");
            assert_eq!(g.consequent, e_cons, "{name}.rule[{idx}].consequent");
            assert_eq!(
                g.antecedent_count,
                e["antecedent_count"].as_u64().unwrap() as usize
            );
            assert_eq!(
                g.consequent_count,
                e["consequent_count"].as_u64().unwrap() as usize
            );
            assert_eq!(g.joint_count, e["joint_count"].as_u64().unwrap() as usize);
            assert_close(
                &format!("{name}.rule[{idx}].support"),
                g.support,
                e["support"].as_f64().unwrap(),
                1e-14,
                1e-14,
            );
            assert_close(
                &format!("{name}.rule[{idx}].confidence"),
                g.confidence,
                e["confidence"].as_f64().unwrap(),
                1e-14,
                1e-14,
            );
            assert_close(
                &format!("{name}.rule[{idx}].lift"),
                g.lift,
                e["lift"].as_f64().unwrap(),
                1e-14,
                1e-14,
            );
        }
    }
}

#[test]
fn apriori_refusals_and_work_limit() {
    let empty: [&[usize]; 0] = [];
    let cfg = AprioriConfig::default();
    assert_eq!(
        mine_itemset_rules(&empty, &cfg).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let baskets: [&[usize]; 2] = [&[0, 1, 2], &[0, 1, 2]];
    for bad_sup in [0.0, -0.1, 1.01, f64::NAN, f64::INFINITY] {
        let c = AprioriConfig {
            min_support: bad_sup,
            ..cfg
        };
        assert_eq!(
            mine_itemset_rules(&baskets, &c).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    for bad_conf in [-0.1, 1.01, f64::NAN, f64::INFINITY] {
        let c = AprioriConfig {
            min_confidence: bad_conf,
            ..cfg
        };
        assert_eq!(
            mine_itemset_rules(&baskets, &c).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        mine_itemset_rules(
            &baskets,
            &AprioriConfig {
                min_count: 0,
                ..cfg
            }
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        mine_itemset_rules(
            &baskets,
            &AprioriConfig {
                max_itemset_len: 1,
                ..cfg
            }
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        mine_itemset_rules(
            &baskets,
            &AprioriConfig {
                max_itemset_len: MAX_APRIORI_ITEMSET_LEN + 1,
                ..cfg
            }
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        mine_itemset_rules(
            &baskets,
            &AprioriConfig {
                max_consequent_len: 0,
                ..cfg
            }
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        mine_itemset_rules(
            &baskets,
            &AprioriConfig {
                max_frequent_itemsets: 0,
                ..cfg
            }
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // WorkLimit when discovered frequent itemsets exceed max_frequent_itemsets
    let tight_limit = AprioriConfig {
        min_support: 0.5,
        min_confidence: 0.0,
        min_count: 1,
        max_itemset_len: 3,
        max_consequent_len: 1,
        max_frequent_itemsets: 4, // {0}, {1}, {2}, {0,1}, {0,2}, {1,2}, {0,1,2} => 7 > 4
    };
    assert_eq!(
        mine_itemset_rules(&baskets, &tight_limit)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
}

proptest! {
    #[test]
    fn apriori_downward_closure_and_order_invariance(
        baskets in prop::collection::vec(prop::collection::vec(0_usize..6_usize, 0..=6), 2..=15),
    ) {
        let cfg = AprioriConfig {
            min_support: 0.2,
            min_confidence: 0.2,
            min_count: 1,
            max_itemset_len: 4,
            max_consequent_len: 2,
            ..AprioriConfig::default()
        };
        let rev: Vec<Vec<usize>> = baskets.iter().rev().cloned().collect();
        let r1 = mine_itemset_rules(&baskets, &cfg).unwrap();
        let r2 = mine_itemset_rules(&rev, &cfg).unwrap();
        prop_assert_eq!(&r1.frequent_itemsets, &r2.frequent_itemsets);
        prop_assert_eq!(&r1.rules, &r2.rules);

        let map: std::collections::BTreeMap<&[usize], usize> = r1
            .frequent_itemsets
            .iter()
            .map(|f| (f.items.as_slice(), f.count))
            .collect();
        for fs in &r1.frequent_itemsets {
            // Downward closure: every (k-1)-subset exists and has count >= superset count
            if fs.items.len() >= 2 {
                for drop in 0..fs.items.len() {
                    let mut sub = fs.items.clone();
                    sub.remove(drop);
                    let sub_cnt = map[sub.as_slice()];
                    prop_assert!(sub_cnt >= fs.count);
                }
            }
        }
        for rule in &r1.rules {
            prop_assert!(rule.confidence >= cfg.min_confidence - 1e-15);
            prop_assert!(rule.confidence <= 1.0 + 1e-15);
            prop_assert!(rule.support >= cfg.min_support - 1e-15);
            prop_assert!(rule.lift > 0.0);
        }
    }
}
