// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! At tx = T the time ratio of the BG/NBD active posterior is exactly zero. Keys: exact rationals in
//! tests/fixtures/bgnbd_equal_recency.
use marketing::bgnbd::{self, History, Parameters};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[test]
fn exact_equal_recency_keeps_a_zero_time_ratio_and_valid_active_probability() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_equal_recency");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "7bd3424b0cd68cf115ef8ed5df6a999028e7cdfff30e3dbe1020b9303cea47f9"
    );
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    for (name, entry) in manifest["files"].as_object().unwrap() {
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
    let rows: Value =
        serde_json::from_slice(&std::fs::read(root.join("expected.json")).unwrap()).unwrap();
    assert_eq!(rows.as_array().unwrap().len(), 8);
    for row in rows.as_array().unwrap() {
        let p = &row["parameters_bits"];
        let h = &row["history_bits"];
        let get = |v: &Value, k: &str| f64::from_bits(v[k].as_u64().unwrap());
        let p = Parameters {
            r: get(p, "r"),
            alpha: get(p, "alpha"),
            a: get(p, "a"),
            b: get(p, "b"),
        };
        let h = History {
            repeat_purchases: h["x"].as_u64().unwrap() as u32,
            last_repeat_age: get(h, "tx"),
            observed_age: get(h, "t"),
            weight: get(h, "weight"),
        };
        let horizon = f64::from_bits(row["horizon_bits"].as_u64().unwrap());
        let got =
            bgnbd::predict(p, h, horizon).expect("equal recency has an exact zero time ratio");
        let want = row["active"].as_str().unwrap().parse::<f64>().unwrap();
        assert!(
            (got.probability_active - want).abs() <= 1e-9 * want.abs(),
            "{}",
            row["id"]
        );
    }
}
