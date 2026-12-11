// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Thirteen long-horizon forecasts whose candidate is correct but whose first qualifying interval is too wide for
//! the product with the probability of being active. The forecast must refine the interval and return the
//! candidate's bits, which `recorded_bits.json` records from the crate source, within 1e-9 of the keys of
//! tests/fixtures/bgnbd_monthly_horizons (equation 10 and a posterior integral at 120 and 180 digits). The bits were
//! recorded on macOS arm64 and Linux x86_64; on another platform the test requires the accuracy of 1e-9 against the
//! keys instead.
use marketing::bgnbd;
use serde_json::Value;
use sha2::{Digest, Sha256};

#[path = "support/platform_bits.rs"]
mod platform_bits;

#[test]
fn accurate_candidates_keep_all_three_bits_after_the_product_is_qualified() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_monthly_horizons");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "0a57a19244a62b4dc76e1c97018921ad567b5043d035accc0ae327945b7809ba"
    );
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let b = std::fs::read(root.join(name)).unwrap();
        assert_eq!(b.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&b)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    let load = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
    };
    let inputs = load("inputs.json");
    let answers = load("expected.json");
    let old = load("recorded_bits.json");
    assert_eq!(inputs.as_array().unwrap().len(), 13);
    for ((input, want), old) in inputs
        .as_array()
        .unwrap()
        .iter()
        .zip(answers.as_array().unwrap())
        .zip(old["cases"].as_array().unwrap())
    {
        assert_eq!(input["id"], want["id"]);
        assert_eq!(input["id"], old["id"]);
        let (p, h) = (&input["parameters"], &input["history"]);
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
        let prediction = bgnbd::predict(p, h, input["horizon"].as_f64().unwrap())
            .expect("a qualified product must keep this candidate");
        for (field, key, value) in [
            (
                "expected_if_active",
                "conditional",
                prediction.expected_if_active,
            ),
            (
                "probability_active",
                "active",
                prediction.probability_active,
            ),
            (
                "expected_purchases",
                "unconditional",
                prediction.expected_purchases,
            ),
        ] {
            let expected = want[key].as_str().unwrap().parse::<f64>().unwrap();
            platform_bits::check(
                &format!("{} {field}", input["id"]),
                value,
                old["bits"][field].as_u64().unwrap(),
                platform_bits::Bound::absolute(value, expected, 1e-9 * expected.abs()),
            );
            assert!(
                (value - expected).abs() <= 1e-9 * expected.abs(),
                "{} {field}",
                input["id"]
            );
        }
    }
}
