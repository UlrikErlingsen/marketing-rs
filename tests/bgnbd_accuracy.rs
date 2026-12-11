// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Zero-repeat BG/NBD forecasts at short and long horizons, against the keys of tests/fixtures/bgnbd_accuracy
//! (posterior integral and equation 10 of Fader, Hardie and Lee 2005 at 110 and 140 digits).
use marketing::bgnbd::{self, History, Parameters};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn read(folder: &str, name: &str) -> Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(folder);
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}
fn case(i: &Value) -> (Parameters, History) {
    let (p, h) = (&i["parameters"], &i["history"]);
    let f = |v: &Value, k: &str| v[k].as_f64().unwrap();
    (
        Parameters {
            r: f(p, "r"),
            alpha: f(p, "alpha"),
            a: f(p, "a"),
            b: f(p, "b"),
        },
        History {
            repeat_purchases: h["x"].as_u64().unwrap() as u32,
            last_repeat_age: f(h, "tx"),
            observed_age: f(h, "t"),
            weight: f(h, "weight"),
        },
    )
}
fn keys() -> (Value, Value) {
    (
        read("bgnbd_accuracy", "inputs.json"),
        read("bgnbd_accuracy", "expected.json"),
    )
}
#[test]
fn short_horizon_subtraction_errors_are_corrected() {
    let (inputs, expected) = keys();
    let mut count = 0;
    for (i, e) in inputs
        .as_array()
        .unwrap()
        .iter()
        .zip(expected.as_array().unwrap())
    {
        if !i["id"].as_str().unwrap().starts_with("subtraction_") {
            continue;
        }
        let (p, h) = case(i);
        let value = bgnbd::predict(p, h, i["horizon"].as_f64().unwrap()).unwrap();
        let want = e["expected_if_active"].as_f64().unwrap();
        assert!(
            (value.expected_if_active - want).abs() <= 1e-11 * want,
            "{}",
            i["id"]
        );
        count += 1;
    }
    assert_eq!(count, 3);
}
#[test]
fn every_short_and_long_horizon_key_is_met_within_1e_9() {
    let (inputs, expected) = keys();
    assert_eq!(inputs.as_array().unwrap().len(), 103);
    for (i, e) in inputs
        .as_array()
        .unwrap()
        .iter()
        .zip(expected.as_array().unwrap())
    {
        assert_eq!(i["id"], e["id"]);
        let (p, h) = case(i);
        let value = bgnbd::predict(p, h, i["horizon"].as_f64().unwrap()).unwrap();
        for (f, v) in [
            ("probability_active", value.probability_active),
            ("expected_if_active", value.expected_if_active),
            ("expected_purchases", value.expected_purchases),
        ] {
            let want = e[f].as_f64().unwrap();
            assert!((v - want).abs() <= 1e-9 * want.abs(), "{} {f}", i["id"]);
        }
    }
}
// The candidate values of this repeat history lose almost every digit in the final subtraction. An enclosure proves
// them wrong, and the forecast returns the midpoint of that enclosure, within 1e-9 of the keys in
// tests/fixtures/bgnbd_ordinary_repair.
#[test]
fn repeated_history_cancellation_is_corrected_by_the_midpoint_rule() {
    let p = Parameters {
        r: 0.8,
        alpha: 5.,
        a: 2.,
        b: 3.,
    };
    let h = History {
        repeat_purchases: 1,
        last_repeat_age: 10.,
        observed_age: 20.,
        weight: 1.,
    };
    let keys = read("bgnbd_ordinary_repair", "expected.json");
    for (horizon, id) in [(1e-16, "repeat_short_1e-16"), (1e-12, "repeat_short_1e-12")] {
        let key = keys
            .as_array()
            .unwrap()
            .iter()
            .find(|k| k["id"] == id)
            .unwrap();
        let got = bgnbd::predict(p, h, horizon).unwrap();
        for (field, value) in [
            ("probability_active", got.probability_active),
            ("expected_if_active", got.expected_if_active),
            ("expected_purchases", got.expected_purchases),
        ] {
            let want: f64 = key[field].as_str().unwrap().parse().unwrap();
            assert!(
                (value - want).abs() <= 1e-9 * want,
                "{id} {field} {value} {want}"
            );
        }
    }
    assert_eq!(
        bgnbd::predict(p, h, 0.)
            .unwrap()
            .expected_purchases
            .to_bits(),
        0f64.to_bits()
    );
}
#[test]
fn accuracy_manifest_is_unchanged() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_accuracy");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), SEAL);
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    let files = v["files"].as_object().unwrap();
    assert_eq!(files.len(), 7);
    for (name, k) in files {
        let b = std::fs::read(root.join(name)).unwrap();
        assert_eq!(b.len() as u64, k["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(b)),
            k["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}
const SEAL: &str = "4895f4d4cbaccaf9b310c4fd8304a733b0941c452296cd35d91c76d6c4a84fd8";
