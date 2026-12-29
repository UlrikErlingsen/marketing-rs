// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and index-number axiomatic property tests for
//! [`marketing::price_index`].

use marketing::ErrorKind;
use marketing::price_index::{MatchedProduct, PeriodObservation, bilateral_indexes};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "b57d000b26085380290342c0eba993ec7f4e30cd209bfa7ff8392c1aa193d94f";
const EXPECTED_PAYLOAD_SHA256: &str =
    "e9ac88aec1b62b8740950b9faacfbb42d595a11e81c24a05169a17ff1c1a0b6a";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/price_index/expected.json");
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

fn parse_obs(v: &Value) -> Option<PeriodObservation> {
    if v.is_null() {
        None
    } else {
        Some(PeriodObservation {
            price: v["price"].as_f64().unwrap(),
            quantity: v["quantity"].as_f64().unwrap(),
        })
    }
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
fn price_index_sealed_independent_keys() {
    let data = load_sealed_fixture();
    let cases = data["cases"].as_array().unwrap();
    assert!(cases.len() >= 5);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let products: Vec<MatchedProduct> = case["products"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| MatchedProduct {
                base: parse_obs(&r["base"]),
                current: parse_obs(&r["current"]),
            })
            .collect();

        let res = bilateral_indexes(&products);
        let exp = &case["expected"];
        if exp["status"].as_str().unwrap() == "not_identified" {
            let err = res.expect_err(&format!("{name}: expected NotIdentified"));
            assert_eq!(err.kind(), ErrorKind::NotIdentified, "{name}: {err}");
            continue;
        }

        let got = res.unwrap_or_else(|e| panic!("{name}: unexpected error {e}"));
        assert_eq!(
            got.matched_count,
            exp["matched_count"].as_u64().unwrap() as usize
        );
        assert_eq!(
            got.entrant_count,
            exp["entrant_count"].as_u64().unwrap() as usize
        );
        assert_eq!(got.exit_count, exp["exit_count"].as_u64().unwrap() as usize);

        for (field, val) in [
            ("v00", got.v00),
            ("v10", got.v10),
            ("v01", got.v01),
            ("v11", got.v11),
            ("entrant_value", got.entrant_value),
            ("exit_value", got.exit_value),
            ("total_base_value", got.total_base_value),
            ("total_current_value", got.total_current_value),
            ("matched_value_ratio", got.matched_value_ratio),
            ("gross_value_ratio", got.gross_value_ratio),
            ("laspeyres_price", got.laspeyres_price),
            ("paasche_price", got.paasche_price),
            ("fisher_price", got.fisher_price),
            ("laspeyres_volume", got.laspeyres_volume),
            ("paasche_volume", got.paasche_volume),
            ("fisher_volume", got.fisher_volume),
        ] {
            assert_close(
                &format!("{name}.{field}"),
                val,
                exp[field].as_f64().unwrap(),
                1e-12,
                1e-12,
            );
        }
    }
}

#[test]
fn price_index_refuses_invalid_and_extreme_inputs() {
    assert_eq!(
        bilateral_indexes(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: None,
            current: None,
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: Some(PeriodObservation {
                price: 0.0,
                quantity: 1.0,
            }),
            current: Some(PeriodObservation {
                price: 1.0,
                quantity: 1.0,
            }),
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: Some(PeriodObservation {
                price: 1.0,
                quantity: -1.0,
            }),
            current: Some(PeriodObservation {
                price: 1.0,
                quantity: 1.0,
            }),
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: Some(PeriodObservation {
                price: 2.0,
                quantity: 0.0,
            }),
            current: Some(PeriodObservation {
                price: 2.0,
                quantity: 1.0,
            }),
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    let tiny = f64::from_bits(1);
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: Some(PeriodObservation {
                price: tiny,
                quantity: 1.0,
            }),
            current: Some(PeriodObservation {
                price: 1.0,
                quantity: 1.0,
            }),
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn price_index_axiomatic_identities_hold(
        items in prop::collection::vec((1.0f64..100.0f64, 1.0f64..100.0f64, 1.0f64..100.0f64, 1.0f64..100.0f64), 1..8),
        alpha in 0.25f64..4.0f64,
    ) {
        let products: Vec<MatchedProduct> = items
            .iter()
            .map(|&(p0, q0, p1, q1)| MatchedProduct {
                base: Some(PeriodObservation { price: p0, quantity: q0 }),
                current: Some(PeriodObservation { price: p1, quantity: q1 }),
            })
            .collect();

        let idx = bilateral_indexes(&products).unwrap();

        // 1. Fisher is the geometric mean of Laspeyres and Paasche, up to rounding.
        assert_close(
            "fisher_p_geom",
            idx.fisher_price,
            (idx.laspeyres_price * idx.paasche_price).sqrt(),
            1e-12,
            1e-12,
        );
        assert_close(
            "fisher_q_geom",
            idx.fisher_volume,
            (idx.laspeyres_volume * idx.paasche_volume).sqrt(),
            1e-12,
            1e-12,
        );

        // 2. Fisher factor-reversal test: F_P * F_Q == V11 / V00.
        assert_close(
            "factor_reversal",
            idx.fisher_price * idx.fisher_volume,
            idx.matched_value_ratio,
            1e-11,
            1e-11,
        );

        // 3. Self-index identity: comparing a basket against itself yields 1 everywhere.
        let self_products: Vec<MatchedProduct> = products
            .iter()
            .map(|p| MatchedProduct {
                base: p.base,
                current: p.base,
            })
            .collect();
        let self_idx = bilateral_indexes(&self_products).unwrap();
        assert_close("self.lp", self_idx.laspeyres_price, 1.0, 1e-12, 1e-12);
        assert_close("self.pp", self_idx.paasche_price, 1.0, 1e-12, 1e-12);
        assert_close("self.fp", self_idx.fisher_price, 1.0, 1e-12, 1e-12);
        assert_close("self.fq", self_idx.fisher_volume, 1.0, 1e-12, 1e-12);

        // 4. Time reversal for Fisher: F(0->t) * F(t->0) == 1.
        let reversed: Vec<MatchedProduct> = products
            .iter()
            .map(|p| MatchedProduct {
                base: p.current,
                current: p.base,
            })
            .collect();
        let rev_idx = bilateral_indexes(&reversed).unwrap();
        assert_close("time_rev.fp", idx.fisher_price * rev_idx.fisher_price, 1.0, 1e-11, 1e-11);
        assert_close("time_rev.fq", idx.fisher_volume * rev_idx.fisher_volume, 1.0, 1e-11, 1e-11);

        // 5. Uniform inflation proportionality: multiplying current prices by `alpha` scales P indexes by `alpha`.
        let scaled: Vec<MatchedProduct> = products
            .iter()
            .map(|p| MatchedProduct {
                base: p.base,
                current: p.current.map(|c| PeriodObservation {
                    price: c.price * alpha,
                    quantity: c.quantity,
                }),
            })
            .collect();
        let scaled_idx = bilateral_indexes(&scaled).unwrap();
        assert_close("prop.fp", scaled_idx.fisher_price, idx.fisher_price * alpha, 1e-10, 1e-10);
        assert_close("prop.fq_inv", scaled_idx.fisher_volume, idx.fisher_volume, 1e-10, 1e-10);
    }
}
