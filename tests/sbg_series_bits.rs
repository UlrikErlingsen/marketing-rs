// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// The discounted series must return exactly what its earlier implementation
// returned: value bits, term count, tail-bound bits and refusal text. The key
// was recorded by tools/reference/sbg_series_bits/record.py at tolerances where
// a success sits as close to its certificate threshold as the arithmetic
// allows. These are recorded outputs, not independent keys.
use marketing::sbg::{Parameters, discounted_series};
use serde_json::Value;

const KEYS_SHA256: &str = "b42735917b1ebb635f6ab7d21b57730874e276a2cb7610fcb1c5dbeeab7afc40";

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_series_bits")
}
fn bits(v: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(v.as_str().unwrap(), 16).unwrap())
}

#[test]
fn discounted_series_returns_the_recorded_bits() {
    let keys: Value =
        serde_json::from_slice(&std::fs::read(root().join("keys.json")).unwrap()).unwrap();
    let cases = keys["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 203);
    let mut failures = Vec::new();
    let mut refusals = 0;
    for c in cases {
        let p = Parameters {
            alpha: bits(&c["alpha_bits"]),
            beta: bits(&c["beta_bits"]),
        };
        let renewal = c["renewal"].as_u64().map(|n| n as u32);
        let result = discounted_series(
            p,
            bits(&c["discount_bits"]),
            renewal,
            bits(&c["relative_tolerance_bits"]),
            c["max_terms"].as_u64().unwrap() as u32,
        );
        let o = &c["outcome"];
        let same = match (&result, o.get("refusal")) {
            (Err(e), Some(text)) => {
                refusals += 1;
                e.to_string() == text.as_str().unwrap()
            }
            (Ok(r), None) => {
                r.value.to_bits() == bits(&o["value_bits"]).to_bits()
                    && u64::from(r.series_terms) == o["series_terms"].as_u64().unwrap()
                    && r.remaining_upper_bound.to_bits()
                        == bits(&o["remaining_upper_bound_bits"]).to_bits()
            }
            _ => false,
        };
        if !same {
            failures.push(format!("{}: {result:?} vs {o}", c["id"]));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} differ from the recorded outputs:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    assert_eq!(refusals, 3);
}

#[test]
fn series_bits_fixture_is_sealed() {
    use sha2::{Digest, Sha256};
    let keys = std::fs::read(root().join("keys.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&keys)), KEYS_SHA256);
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(root().join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["cases"], 203);
    let files = manifest["files"].as_object().unwrap();
    assert!(files.contains_key("keys.json"));
    for (file, entry) in files {
        let bytes = std::fs::read(root().join(file)).unwrap();
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{file}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            entry["sha256"].as_str().unwrap(),
            "{file}"
        );
    }
}
