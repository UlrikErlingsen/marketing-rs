// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! BG/NBD forecasts at fits on the edges of the fit box, against the keys of tests/fixtures/bgnbd_boundary_fits:
//! equation 10 of Fader, Hardie and Lee (2005) and the posterior beta mixture, at 110 and 140 digits. The fits of
//! regular-buyer bases end with alpha near its upper bound and r in the millions, the loyal bases at the corner of
//! the fit box, and one repeat purchase with a small `b` completes the set.
use marketing::bgnbd::{self, History, LANES, Parameters, Prediction, Predictor};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_boundary_fits")
}
fn cases() -> Vec<(Value, Value)> {
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(root().join(name)).unwrap()).unwrap()
    };
    let (inputs, keys) = (read("inputs.json"), read("expected.json"));
    inputs
        .as_array()
        .unwrap()
        .iter()
        .cloned()
        .zip(keys.as_array().unwrap().iter().cloned())
        .collect()
}
fn case(i: &Value) -> (Parameters, History, f64) {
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
        i["horizon"].as_f64().unwrap(),
    )
}
/// The accuracy stated for a returned value v of a true value y: |v - y| <= 1e-9 max(y, 2^-1022). A parsed key is
/// within half a spacing of the true value.
fn meets(v: f64, text: &str) -> bool {
    let y: f64 = text.parse().unwrap();
    (v - y).abs() <= 1e-9 * y.max(f64::MIN_POSITIVE) + f64::from_bits(1)
}
#[test]
fn boundary_fits_manifest_is_unchanged() {
    let bytes = std::fs::read(root().join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), SEAL);
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 7);
    for (name, entry) in files {
        let b = std::fs::read(root().join(name)).unwrap();
        assert_eq!(b.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(b)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}
const SEAL: &str = "0b457c349e0cfe6ae91561d15e495a1d7ca960f1a20fbae27e55de66a18718b7";
// Every forecast answers within 1e-9 of its key in all three fields, at horizon zero too.
#[test]
fn every_boundary_forecast_answers_within_its_key() {
    let mut answered = 0;
    for (input, want) in cases() {
        assert_eq!(input["id"], want["id"]);
        let (p, h, horizon) = case(&input);
        let got = bgnbd::predict(p, h, horizon).unwrap_or_else(|e| panic!("{}: {e}", input["id"]));
        for (field, value) in [
            ("probability_active", got.probability_active),
            ("expected_if_active", got.expected_if_active),
            ("expected_purchases", got.expected_purchases),
        ] {
            assert!(
                meets(value, want[field].as_str().unwrap()),
                "{} {field} {value:e}",
                input["id"]
            );
        }
        // An observation on this key, not the stated accuracy: every probability of being active is within 1e-12
        // (the largest error is 1.4e-14).
        let y: f64 = want["probability_active"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert!(
            (got.probability_active - y).abs() <= 1e-12 * y,
            "{} probability_active {:e}",
            input["id"],
            got.probability_active
        );
        answered += 1;
    }
    assert_eq!(answered, CASES);
}
const CASES: usize = 297;
// The cached forecast returns the bits of the scalar forecast, and its probability of being active is the one of
// the zero horizon.
#[test]
fn the_cached_forecast_returns_the_scalar_bits() {
    let bits = |v: &Prediction| {
        [
            v.probability_active.to_bits(),
            v.expected_if_active.to_bits(),
            v.expected_purchases.to_bits(),
        ]
    };
    for (input, _) in cases() {
        let (p, h, horizon) = case(&input);
        let mut predictor = Predictor::new(p, h).unwrap();
        assert_eq!(
            predictor.probability_active().to_bits(),
            bgnbd::predict(p, h, 0.)
                .unwrap()
                .probability_active
                .to_bits(),
            "{}",
            input["id"]
        );
        let horizons = std::array::from_fn(|l| horizon * f64::from(l as u32 + 1));
        let mut out = [Err(untouched()); LANES];
        predictor.predict_lanes(&horizons, LANES, &mut out);
        for (l, &t) in horizons.iter().enumerate() {
            let scalar = bgnbd::predict(p, h, t).map(|v| bits(&v));
            assert_eq!(out[l].map(|v| bits(&v)), scalar, "{} lane {l}", input["id"]);
        }
    }
}

/// A refusal that no BG/NBD forecast returns, to mark the lanes a call must leave as they are.
fn untouched() -> marketing::Error {
    marketing::clv::infinite_multiple(2., 0.).unwrap_err()
}
