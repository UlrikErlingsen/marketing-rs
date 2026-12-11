// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Ordinary BG/NBD forecasts at hard inputs, against the keys of tests/fixtures/bgnbd_ordinary_repair: equation 10
//! of Fader, Hardie and Lee (2005) and the posterior beta mixture, at 110 and 140 digits.
use marketing::bgnbd::{self, History, LANES, Parameters, Predictor};
use serde_json::Value;
use sha2::{Digest, Sha256};

fn cases() -> Vec<(Value, Value)> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_ordinary_repair");
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(root.join(name)).unwrap()).unwrap()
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
/// The accuracy stated for a returned value v of a true value y: |v - y| <= 1e-9 max(y, 2^-1022). A key below the
/// binary64 range parses to zero; a parsed subnormal key is within half a spacing of the true value.
fn meets(v: f64, text: &str) -> bool {
    let y: f64 = text.parse().unwrap();
    (v - y).abs() <= 1e-9 * y.max(f64::MIN_POSITIVE) + f64::from_bits(1)
}
#[test]
fn ordinary_repair_manifest_is_unchanged() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgnbd_ordinary_repair");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), SEAL);
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    let files = manifest["files"].as_object().unwrap();
    assert_eq!(files.len(), 7);
    for (name, entry) in files {
        let b = std::fs::read(root.join(name)).unwrap();
        assert_eq!(b.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(b)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}
const SEAL: &str = "fe504d4dc48f0793a4b66a689d8cc3918af4e2897e9841015670f4dcc2a3d4dd";
// All 41 forecasts answer within the stated accuracy, lapsed customers below the binary64 range and the b = 1e-17
// customer with one repeat purchase included. An input marked "refuse" would have to refuse; none is marked so.
#[test]
fn hard_forecasts_answer_within_their_keys_or_refuse() {
    let (mut answered, mut refused) = (0, 0);
    for (input, want) in cases() {
        assert_eq!(input["id"], want["id"]);
        let (p, h) = case(&input);
        let got = bgnbd::predict(p, h, input["horizon"].as_f64().unwrap());
        match input["expect"].as_str().unwrap() {
            "refuse" => {
                assert!(got.is_err(), "{}", input["id"]);
                refused += 1;
            }
            _ => {
                let got = got.unwrap_or_else(|e| panic!("{}: {e}", input["id"]));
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
                answered += 1;
            }
        }
    }
    assert_eq!((answered, refused), (41, 0));
}
// Customers below the binary64 range receive exactly zero.
#[test]
fn lapsed_customers_keep_their_zero_probability_and_count() {
    for (input, _) in cases() {
        let id = input["id"].as_str().unwrap();
        if !(id.starts_with("lapsed_x200") || id.starts_with("lapsed_x1000")) {
            continue;
        }
        let (p, h) = case(&input);
        let got = bgnbd::predict(p, h, input["horizon"].as_f64().unwrap()).unwrap();
        assert_eq!(got.probability_active.to_bits(), 0f64.to_bits(), "{id}");
        assert_eq!(got.expected_purchases.to_bits(), 0f64.to_bits(), "{id}");
    }
}
/// A discounted monthly walk through the cached forecast: months of 365.25/12/7 weeks, 10 % effective annual
/// discount, until the discounted remainder is at most 1e-10 or 12,000 months. Returns the number of months when
/// every month answers and the cumulative forecast never falls.
fn walk(p: Parameters, h: History) -> Option<u32> {
    let month = 365.25 / 12. / 7.;
    let q = 1. / 1.1f64.powf(1. / 12.);
    let mut predictor = Predictor::new(p, h).ok()?;
    let mut previous = 0.;
    let mut out = [bgnbd::predict(
        bgnbd::Parameters {
            r: 1.,
            alpha: 1.,
            a: 1.,
            b: 1.,
        },
        bgnbd::History::new(0, 0., 1.),
        0.,
    ); LANES];
    for start in (1..=12_000u32).step_by(LANES) {
        let horizons = std::array::from_fn(|l| f64::from(start + l as u32) * month);
        predictor.predict_lanes(&horizons, LANES, &mut out);
        for (l, v) in out.iter().enumerate() {
            let k = start + l as u32;
            let now = v.ok()?.expected_purchases;
            let increment = now - previous;
            if increment < 0. {
                return None;
            }
            previous = now;
            let term = increment * 1.1f64.powf(-f64::from(k) / 12.);
            if term * q / (1. - q) <= 1e-10 {
                return Some(k);
            }
        }
    }
    Some(12_000)
}
// The two discounted monthly walks of the key answer every month.
#[test]
fn the_monthly_walks_of_the_key_answer() {
    let mut met = 0;
    for (input, _) in cases() {
        if !input["id"].as_str().unwrap().ends_with("_month_3100") {
            continue;
        }
        let (p, h) = case(&input);
        let months = walk(p, h).unwrap_or_else(|| panic!("{} refused", input["id"]));
        assert!(months > 1000, "{}: {months}", input["id"]);
        met += 1;
    }
    assert_eq!(met, 2);
}
