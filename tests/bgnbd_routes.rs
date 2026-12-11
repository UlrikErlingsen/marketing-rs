// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Forecasts at which one step of the ordinary BG/NBD forecast decides the result (tests/fixtures/bgnbd_routes):
//! the recorded bits or refusal text, and every value within 1e-9 of the independent key. The bits were recorded on
//! macOS arm64 and Linux x86_64; on another platform the test requires the accuracy of 1e-9 against the key instead.
use marketing::bgnbd::{self, History, Parameters};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[path = "support/platform_bits.rs"]
mod platform_bits;

fn read(name: &str) -> Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_routes");
    serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
}
#[test]
fn each_step_keeps_its_recorded_result_and_its_accuracy() {
    let (inputs, recorded, keys) = (
        read("inputs.json"),
        read("recorded_bits.json"),
        read("expected.json"),
    );
    let mut counts = [0; 3];
    for ((i, r), e) in inputs
        .as_array()
        .unwrap()
        .iter()
        .zip(recorded["cases"].as_array().unwrap())
        .zip(keys.as_array().unwrap())
    {
        assert_eq!(i["id"], r["id"]);
        assert_eq!(i["id"], e["id"]);
        let (p, h) = (&i["parameters"], &i["history"]);
        let f = |v: &Value, k: &str| v[k].as_f64().unwrap();
        let p = Parameters {
            r: f(p, "r"),
            alpha: f(p, "alpha"),
            a: f(p, "a"),
            b: f(p, "b"),
        };
        let h = History {
            repeat_purchases: h["x"].as_u64().unwrap() as u32,
            last_repeat_age: f(h, "tx"),
            observed_age: f(h, "t"),
            weight: 1.,
        };
        let id = i["id"].as_str().unwrap();
        match bgnbd::predict(p, h, f(i, "horizon")) {
            Ok(v) => {
                for (field, value) in [
                    ("probability_active", v.probability_active),
                    ("expected_if_active", v.expected_if_active),
                    ("expected_purchases", v.expected_purchases),
                ] {
                    let want = e[field].as_f64().unwrap();
                    let allowance = 1e-9 * want.abs().max(f64::MIN_POSITIVE) + f64::from_bits(1);
                    platform_bits::check(
                        &format!("{id} {field}"),
                        value,
                        r["bits"][field].as_u64().unwrap(),
                        platform_bits::Bound::absolute(value, want, allowance),
                    );
                    assert!(
                        (value - want).abs() <= allowance,
                        "{id} {field}: {value:e} {want:e}"
                    );
                }
                counts[usize::from(id.starts_with("disproved"))] += 1;
            }
            Err(error) => {
                assert_eq!(error.to_string(), r["error"].as_str().unwrap(), "{id}");
                counts[2] += 1;
            }
        }
    }
    assert_eq!(counts, [1, 6, 1]);
}
#[test]
fn routes_manifest_is_unchanged() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_routes");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), SEAL);
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let b = std::fs::read(root.join(name)).unwrap();
        assert_eq!(b.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(b)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}
const SEAL: &str = "c81116f1ea36852a6cf0a0272f910d316e746bebec85c441c2d3921606c60e98";
