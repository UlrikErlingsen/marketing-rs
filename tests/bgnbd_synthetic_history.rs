// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! BG/NBD forecasts of the seeded repeat history in `tests/fixtures/bgnbd_synthetic_history`: integer parameters
//! r = 1, a = 2, b = 3 and times in eighths of a week. `tools/reference/bgnbd_synthetic_history/generate.py` integrates
//! the active posterior in closed form with Decimal at 75 and 110 digits; `validate.py` beside it checks every value
//! against equation 10 of Fader, Hardie and Lee (2005), "Counting Your Customers" the Easy Way: An Alternative to
//! the Pareto/NBD Model, Marketing Science 24(2), 275-284, with mpmath's hyp2f1 at 80 digits.
use marketing::bgnbd::{self, History, Parameters};
use serde_json::Value;

#[test]
fn seeded_forecasts_match_the_independent_beta_integral() {
    let key: Value =
        serde_json::from_str(include_str!("fixtures/bgnbd_synthetic_history/key.json")).unwrap();
    let param = |k: &str| key["parameters"][k].as_f64().unwrap();
    let history = |k: &str| key["history"][k].as_f64().unwrap();
    let p = Parameters {
        r: param("r"),
        alpha: param("alpha"),
        a: param("a"),
        b: param("b"),
    };
    let h = History {
        repeat_purchases: key["history"]["x"].as_u64().unwrap().try_into().unwrap(),
        last_repeat_age: history("tx"),
        observed_age: history("t"),
        weight: history("weight"),
    };
    let mut count = 0;
    for row in key["predictions"].as_array().unwrap() {
        let result = bgnbd::predict(p, h, row["horizon"].as_f64().unwrap()).unwrap();
        for (metric, actual) in [
            ("probability_active", result.probability_active),
            ("expected_if_active", result.expected_if_active),
            ("expected_purchases", result.expected_purchases),
        ] {
            let expected: f64 = row[metric].as_str().unwrap().parse().unwrap();
            assert!(
                (actual - expected).abs() <= 1e-9 * expected.abs(),
                "{metric}: {actual} vs {expected}"
            );
            count += 1;
        }
    }
    assert_eq!(count, 15);
}

/// Every file of `tests/fixtures/bgnbd_synthetic_history` matches its manifest, and the manifest matches its pinned hash.
fn sealed_history() {
    use sha2::{Digest, Sha256};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_synthetic_history");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "bc80c66fadc47eac59263696a9a5ed02744f006ddc635a90fe67fd3961b4cc6f"
    );
    let manifest: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 4);
    for (file, entry) in files {
        let b = std::fs::read(root.join(file)).unwrap();
        assert_eq!(b.len() as u64, entry["bytes"].as_u64().unwrap(), "{file}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&b)),
            entry["sha256"].as_str().unwrap(),
            "{file}"
        );
    }
}
#[test]
fn bgnbd_synthetic_history_bundle_is_sealed() {
    sealed_history();
}
