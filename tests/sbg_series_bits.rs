// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

// The sealed `sbg_series_bits` fixture holds 203 inputs recorded from the earlier
// directed-interval implementation by `tools/reference/sbg_series_bits/record.py`
// at tolerances sitting right on its stopping threshold. Because `discounted_series`
// now certifies the same tolerance contract via running error bounds, term
// counts and tail bounds can differ from that recording, so this test verifies
// all 203 cases directly against the independent 200-digit `mpmath.hyp2f1`
// truth in `tests/fixtures/sbg_series_truth/keys.json` (evaluated from exact
// binary64 Rationals): every refusal must match its recorded text, every
// success must certify `remaining_upper_bound <= tol * value`, and the
// returned value must lie within `1 * tol` of truth (as well as within `2 * tol`
// of the earlier certified recording).
use marketing::sbg::{Parameters, discounted_series};
use serde_json::Value;

const BITS_KEYS_SHA256: &str = "b42735917b1ebb635f6ab7d21b57730874e276a2cb7610fcb1c5dbeeab7afc40";
const TRUTH_KEYS_SHA256: &str = "53cd209dd5267d30e8d25898694744b7e669cf5fac20d79a370315c0de4cdb23";

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_series_bits")
}
fn truth_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sbg_series_truth")
}
fn bits(v: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(v.as_str().unwrap(), 16).unwrap())
}

#[test]
fn discounted_series_keeps_tolerance_contract_and_refusals() {
    let keys: Value =
        serde_json::from_slice(&std::fs::read(root().join("keys.json")).unwrap()).unwrap();
    let truth_keys: Value =
        serde_json::from_slice(&std::fs::read(truth_root().join("keys.json")).unwrap()).unwrap();
    assert_eq!(truth_keys["source_sha256"].as_str(), Some(BITS_KEYS_SHA256));
    let cases = keys["cases"].as_array().unwrap();
    let truth_cases = truth_keys["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 203);
    assert_eq!(truth_cases.len(), 203);
    let mut failures = Vec::new();
    let mut refusals = 0;
    for (c, t) in cases.iter().zip(truth_cases.iter()) {
        for field in [
            "id",
            "alpha_bits",
            "beta_bits",
            "discount_bits",
            "renewal",
            "relative_tolerance_bits",
            "max_terms",
        ] {
            assert_eq!(c[field], t[field], "fixture mismatch on field {field}");
        }
        let p = Parameters {
            alpha: bits(&t["alpha_bits"]),
            beta: bits(&t["beta_bits"]),
        };
        let renewal = t["renewal"].as_u64().map(|n| n as u32);
        let tol = bits(&t["relative_tolerance_bits"]);
        let result = discounted_series(
            p,
            bits(&t["discount_bits"]),
            renewal,
            tol,
            t["max_terms"].as_u64().unwrap() as u32,
        );
        let o = &c["outcome"];
        let to = &t["outcome"];
        let same = match (&result, o.get("refusal"), to.get("refusal")) {
            (Err(e), Some(text), Some(truth_text)) => {
                refusals += 1;
                text == truth_text && e.to_string() == text.as_str().unwrap()
            }
            (Ok(r), None, None) => {
                let recorded = bits(&o["value_bits"]);
                let truth = bits(&to["truth_bits"]);
                r.value.is_finite()
                    && r.value > 0.0
                    && r.remaining_upper_bound > 0.0
                    && r.remaining_upper_bound <= tol * r.value
                    && (r.value - truth).abs() <= tol * truth
                    && (r.value - recorded).abs() <= 2.0 * tol * recorded
            }
            _ => false,
        };
        if !same {
            failures.push(format!("{}: {result:?} vs {to} (recorded {o})", c["id"]));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} violate the truth/tolerance contract:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
    assert_eq!(refusals, 3);
}

#[test]
fn series_bits_fixture_is_sealed() {
    use sha2::{Digest, Sha256};
    for (dir, expected_sha) in [
        (root(), BITS_KEYS_SHA256),
        (truth_root(), TRUTH_KEYS_SHA256),
    ] {
        let keys = std::fs::read(dir.join("keys.json")).unwrap();
        assert_eq!(format!("{:x}", Sha256::digest(&keys)), expected_sha);
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["cases"], 203);
        let files = manifest["files"].as_object().unwrap();
        assert!(files.contains_key("keys.json"));
        for (file, entry) in files {
            let bytes = std::fs::read(dir.join(file)).unwrap();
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
        if let Some(gen_entry) = manifest.get("generator") {
            let gen_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(gen_entry["path"].as_str().unwrap());
            let gen_bytes = std::fs::read(&gen_path).unwrap();
            assert_eq!(
                format!("{:x}", Sha256::digest(&gen_bytes)),
                gen_entry["sha256"].as_str().unwrap(),
                "generator hash mismatch"
            );
        }
    }
}
