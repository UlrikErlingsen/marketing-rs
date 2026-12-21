// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of BG/BB limit-model forecasts (`limit_forecast::predict` and
//! `limit_forecast::discounted_expected_purchases`) against the two-route high-precision answer key
//! in `tests/fixtures/bgbb_limit_forecasts`.

use super::*;
use serde_json::Value;

const SEAL: &str = "efa166481795e186b4431c4e2702abb95c91a0b7208ace879772d620ba5f56a2";

fn read(name: &str) -> Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgbb_limit_forecasts");
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}

/// The key's files match the hashes recorded in its manifest, and the manifest matches the digest pinned here.
#[test]
fn limit_forecast_key_manifest_is_unchanged() {
    use sha2::{Digest, Sha256};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgbb_limit_forecasts");
    let seal = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&seal)), SEAL);
    let manifest: Value = serde_json::from_slice(&seal).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 7);
    for (name, entry) in files {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}

fn parse_f64(v: &Value) -> f64 {
    match v {
        Value::String(s) => s.parse().unwrap(),
        _ => v.as_f64().unwrap(),
    }
}

fn parse_model(v: &Value) -> LimitModel {
    let p = &v["purchase"];
    let purchase = match p["kind"].as_str().unwrap() {
        "beta" => Purchase::Beta {
            alpha: parse_f64(&p["alpha"]),
            beta: parse_f64(&p["beta"]),
        },
        "common" => Purchase::Common {
            p: parse_f64(&p["p"]),
        },
        "polarized" => Purchase::Polarized {
            share: parse_f64(&p["share"]),
        },
        "certain" => Purchase::Certain,
        other => panic!("unknown purchase kind {other}"),
    };
    let d = &v["dropout"];
    let dropout = match d["kind"].as_str().unwrap() {
        "beta" => Dropout::Beta {
            gamma: parse_f64(&d["gamma"]),
            delta: parse_f64(&d["delta"]),
        },
        "common" => Dropout::Common {
            q: parse_f64(&d["q"]),
        },
        "polarized" => Dropout::Polarized {
            share: parse_f64(&d["share"]),
        },
        "never" => Dropout::Never,
        other => panic!("unknown dropout kind {other}"),
    };
    LimitModel { purchase, dropout }
}

fn parse_history(v: &Value) -> History {
    let a = v.as_array().unwrap();
    History {
        repeat_purchases: a[0].as_u64().unwrap() as u32,
        last_repeat_opportunity: a[1].as_u64().unwrap() as u32,
        opportunities: a[2].as_u64().unwrap() as u32,
        weight: 1.,
    }
}

fn assert_close(id: &str, field: &str, got: f64, want: f64, rel_tol: f64) {
    assert!(got.is_finite(), "{id} {field}: non-finite {got}");
    if want == 0. {
        assert_eq!(got, 0., "{id} {field}: expected exact 0, got {got:e}");
    } else if want.abs() < f64::MIN_POSITIVE {
        let abs_tol = 1e-12 * f64::MIN_POSITIVE;
        assert!(
            (got - want).abs() <= abs_tol,
            "{id} {field}: subnormal got {got:e}, want {want:e}, diff {:e} > {abs_tol:e}",
            (got - want).abs()
        );
    } else {
        let rel = (got - want).abs() / want.abs();
        assert!(
            rel <= rel_tol,
            "{id} {field}: got {got:e}, want {want:e}, rel {rel:e} > {rel_tol:e}"
        );
    }
}

/// Every keyed `predict` case across all 15 limit models (including subnormal scaling and refusals).
#[test]
fn limit_predict_matches_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let cases = inputs["predict"].as_array().unwrap();
    let keys = expected["predict"].as_array().unwrap();
    assert_eq!(cases.len(), keys.len());
    assert!(cases.len() >= 1100);

    let (mut answered, mut refused) = (0usize, 0usize);
    for (case, key) in cases.iter().zip(keys) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(id, key["id"].as_str().unwrap());
        let model = parse_model(&case["model"]);
        let h = parse_history(&case["history"]);
        let m = case["future_periods"].as_u64().unwrap() as u32;
        let out = limit_forecast::predict(&model, h, m);
        match key["refusal"].as_str() {
            Some("zero_probability") => {
                let err = out.expect_err(id).to_string();
                assert_eq!(err, limit_forecast::ZERO_PROBABILITY, "{id}");
                refused += 1;
            }
            Some(other) => panic!("{id}: unexpected refusal kind {other}"),
            None => {
                let pred = out.unwrap_or_else(|e| panic!("{id}: unexpected refusal {e}"));
                let want_alive = parse_f64(&key["probability_alive"]);
                let want_exp = parse_f64(&key["expected_future_purchases"]);
                assert_close(
                    id,
                    "probability_active_next_opportunity",
                    pred.probability_active_next_opportunity,
                    want_alive,
                    1e-12,
                );
                assert_close(
                    id,
                    "expected_purchases",
                    pred.expected_purchases,
                    want_exp,
                    1e-12,
                );
                answered += 1;
            }
        }
    }
    assert_eq!(answered, 931);
    assert_eq!(refused, 256);
}

/// Every keyed `discounted_expected_remaining` case across all 15 limit models (including subnormal
/// scaling, zero-probability refusals, and the `Dropout::Beta` series-cap refusal).
#[test]
fn limit_discounted_expected_remaining_matches_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let cases = inputs["discounted_expected_remaining"].as_array().unwrap();
    let keys = expected["discounted_expected_remaining"]
        .as_array()
        .unwrap();
    assert_eq!(cases.len(), keys.len());
    assert!(cases.len() >= 850);

    let (mut answered, mut zero_refused, mut cap_refused) = (0usize, 0usize, 0usize);
    for (case, key) in cases.iter().zip(keys) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(id, key["id"].as_str().unwrap());
        let model = parse_model(&case["model"]);
        let h = parse_history(&case["history"]);
        let disc = parse_f64(&case["discount"]);
        let out = limit_forecast::discounted_expected_purchases(&model, h, disc);
        match key["refusal"].as_str() {
            Some("zero_probability") => {
                let err = out.expect_err(id).to_string();
                assert_eq!(err, limit_forecast::ZERO_PROBABILITY, "{id}");
                zero_refused += 1;
            }
            Some("series_cap") => {
                // In 0.4.0, small discounts previously refused by the 0.3.0 1,000,000-term series
                // cap are answered via the Euler Beta-integral evaluator (with series_terms == 0).
                let got = out.unwrap_or_else(|e| panic!("{id}: unexpected refusal {e}"));
                assert!(got.value.is_finite() && got.value > 0., "{id}: {got:?}");
                assert_eq!(got.series_terms, 0, "{id}");
                assert!(
                    got.remaining_upper_bound <= 2e-14 * got.value,
                    "{id}: {got:?}"
                );
                cap_refused += 1;
            }
            Some(other) => panic!("{id}: unexpected refusal kind {other}"),
            None => {
                let got = out.unwrap_or_else(|e| panic!("{id}: unexpected refusal {e}"));
                let want = parse_f64(&key["value"]);
                let tol = if matches!(model.dropout, Dropout::Beta { .. }) {
                    1e-11
                } else {
                    1e-12
                };
                assert_close(id, "value", got.value, want, tol);
                if matches!(model.dropout, Dropout::Beta { .. }) && want > 0. {
                    assert!(
                        got.series_terms >= 2,
                        "{id}: beta series should count terms"
                    );
                } else {
                    assert_eq!(got.series_terms, 0, "{id}: closed form has 0 series terms");
                    assert_eq!(got.remaining_upper_bound, 0., "{id}");
                }
                answered += 1;
            }
        }
    }
    assert_eq!(answered, 699);
    assert_eq!(zero_refused, 192);
    assert_eq!(cap_refused, 1);
}

/// Subnormal and underflowed `probability_alive` must keep relative precision via log-space scaling
/// in both `limit_forecast::predict` (`scale_by_alive`) and `discounted_expected_remaining`.
#[test]
fn subnormal_and_underflowed_alive_keep_log_space_precision() {
    let model = LimitModel {
        purchase: Purchase::Common { p: 0.8 },
        dropout: Dropout::Polarized { share: 0.5 },
    };

    // n = 450: alive = 0.2^450 / (1 + 0.2^450) ~ 2.907e-315 (subnormal, loses ~1e-9 in naive product),
    // while DERT at d = 1e-10 is normal: 2.325883917745942e-305.
    let h450 = History::new(450, 0, 0);
    let d450 = limit_forecast::discounted_expected_purchases(&model, h450, 1e-10).unwrap();
    let want_d450 = 2.325_883_917_745_942e-305;
    let rel_d450 = (d450.value - want_d450).abs() / want_d450;
    assert!(
        rel_d450 < 1e-12,
        "n=450 DERT got {:e}, want {:e}, rel {rel_d450:e}",
        d450.value,
        want_d450
    );

    // n = 470: alive ~ 3.049e-329 underflows f64 to exact 0.0, while DERT at d = 1e-10 is positive
    // subnormal 2.438866054934369e-319 (naive alive * p / d would return 0.0).
    let h470 = History::new(470, 0, 0);
    let d470 = limit_forecast::discounted_expected_purchases(&model, h470, 1e-10).unwrap();
    let want_d470 = 2.438_86e-319;
    assert!(d470.value > 0., "n=470 DERT underflowed to 0");
    let rel_d470 = (d470.value - want_d470).abs() / want_d470;
    assert!(
        rel_d470 < 1e-5,
        "n=470 DERT got {:e}, want {:e}, rel {rel_d470:e}",
        d470.value,
        want_d470
    );

    // Predict `scale_by_alive`: at n = 455, alive = 0.2^455 ~ 9.304e-319 (subnormal with only ~17 bits
    // of mantissa, ~1e-5 naive error), while expected purchases over 500,000 periods is
    // 0.2^455 * 0.8 * 500_000 = 3.7214142683935073e-313 (~36 bits of mantissa, < 1e-10 rel err).
    let h455 = History::new(455, 0, 0);
    let p455 = limit_forecast::predict(&model, h455, 500_000).unwrap();
    let want_p455 = 3.721_414_268_4e-313;
    let rel_p455 = (p455.expected_purchases - want_p455).abs() / want_p455;
    assert!(
        rel_p455 < 1e-9,
        "n=455 predict got {:e}, want {:e}, rel {rel_p455:e}",
        p455.expected_purchases,
        want_p455
    );
}

#[test]
fn limit_beta_dropout_small_discounts_match_80_digit_keys() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgbb_betabinom_04_keys.json");
    let keys: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let cases = keys["bgbb_limit_discounted_small"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        let id = case["id"].as_str().unwrap();
        let model = LimitModel {
            purchase: Purchase::Common {
                p: case["purchase_common_p"].as_f64().unwrap(),
            },
            dropout: Dropout::Beta {
                gamma: case["dropout_beta"]["gamma"].as_f64().unwrap(),
                delta: case["dropout_beta"]["delta"].as_f64().unwrap(),
            },
        };
        let h = History::new(
            case["history"]["opportunities"].as_u64().unwrap() as u32,
            case["history"]["last_repeat_opportunity"].as_u64().unwrap() as u32,
            case["history"]["repeat_purchases"].as_u64().unwrap() as u32,
        );
        let rate = case["rate_per_period"].as_f64().unwrap();
        let want = parse_f64(&case["value"]);
        let got = limit_forecast::discounted_expected_purchases(&model, h, rate)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
        assert_close(id, "value", got.value, want, 1e-11);
        assert_eq!(got.series_terms, 0, "{id}");
        assert!(got.remaining_upper_bound <= 2e-14 * got.value, "{id}");
    }
}
