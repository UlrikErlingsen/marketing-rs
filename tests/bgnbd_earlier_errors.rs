// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Forecasts at which the earlier rounding guard accepted a value more than 1e-9 from the true one. Each now
//! answers within 1e-9 of its key in tests/fixtures/bgnbd_earlier_errors or refuses.
use marketing::bgnbd;
use serde_json::Value;
use sha2::{Digest, Sha256};

fn data() -> (Value, Value) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_earlier_errors");
    let i = serde_json::from_slice(&std::fs::read(dir.join("inputs.json")).unwrap()).unwrap();
    let e = serde_json::from_slice(&std::fs::read(dir.join("expected.json")).unwrap()).unwrap();
    (i, e)
}
/// Whether the forecast answers; an answer must lie within 1e-9 of the key.
fn check(i: &Value, e: &Value) -> bool {
    let (p, h) = (&i["parameters"], &i["history"]);
    let f = |v: &Value, k: &str| v[k].as_f64().unwrap();
    let p = bgnbd::Parameters {
        r: f(p, "r"),
        alpha: f(p, "alpha"),
        a: f(p, "a"),
        b: f(p, "b"),
    };
    let h = bgnbd::History {
        repeat_purchases: h["x"].as_u64().unwrap() as u32,
        last_repeat_age: f(h, "tx"),
        observed_age: f(h, "t"),
        weight: f(h, "weight"),
    };
    match bgnbd::predict(p, h, i["horizon"].as_f64().unwrap()) {
        Ok(v) => {
            let want = e["expected_if_active"].as_f64().unwrap();
            assert!(
                (v.expected_if_active - want).abs() <= 1e-9 * want.abs(),
                "{} {} vs {}",
                i["id"],
                v.expected_if_active,
                want
            );
            true
        }
        Err(_) => false,
    }
}
#[test]
fn all_23_sweep_inputs_are_corrected_or_refused() {
    let (i, e) = data();
    let (mut checked, mut answered, mut refused) = (0, 0, 0);
    for (i, e) in i.as_array().unwrap().iter().zip(e.as_array().unwrap()) {
        assert_eq!(i["id"], e["id"]);
        if i["id"].as_str().unwrap().starts_with("sweep_") {
            if check(i, e) {
                answered += 1
            } else {
                refused += 1
            }
            checked += 1;
        }
    }
    assert_eq!(checked, 23);
    // Every answer is within 1e-9 of its key (checked above). The ten refusals are candidates that the enclosures
    // could not qualify; their keys stay recorded.
    assert_eq!(
        (answered, refused),
        (13, 10),
        "answered {answered} refused {refused}"
    );
}
#[test]
fn the_power_subtraction_input_is_corrected() {
    let (i, e) = data();
    assert_eq!(i[23]["id"], "power_subtraction");
    assert!(check(&i[23], &e[23]));
}
#[test]
fn the_formed_shape_input_is_corrected() {
    let (i, e) = data();
    assert_eq!(i[24]["id"], "formed_shape");
    assert!(check(&i[24], &e[24]));
}
#[test]
fn earlier_errors_manifest_is_unchanged() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_earlier_errors");
    let b = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&b)),
        "81b36a737d4753c753d4055eee436773e01338daa623eaa52f0a5965dd56d549"
    );
    let manifest: Value = serde_json::from_slice(&b).unwrap();
    for (n, v) in manifest["files"].as_object().unwrap() {
        let b = std::fs::read(root.join(n)).unwrap();
        assert_eq!(b.len() as u64, v["bytes"].as_u64().unwrap(), "{n}");
        assert_eq!(
            format!("{:x}", Sha256::digest(b)),
            v["sha256"].as_str().unwrap(),
            "{n}"
        );
    }
}
