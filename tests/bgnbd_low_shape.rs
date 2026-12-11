use marketing::bgnbd::{self, History, Parameters};
#[test]
fn long_horizon_low_shape_refusal_has_an_independent_positive_answer() {
    // The input is one draw of a seeded pseudo-random sample of log-uniform parameters, rounded to four
    // significant digits. It is not a fit to any data.
    let p = Parameters {
        r: 0.1704,
        alpha: 5.92,
        a: 1.012,
        b: 7.727,
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 2.383,
        weight: 1.,
    };
    // Independent high-precision posterior integral and equation-10 evaluation.
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/bgnbd_low_shape/expected.json")).unwrap();
    let expected = reference
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["id"] == "reported_h200")
        .unwrap()["expected_if_active"]
        .as_f64()
        .unwrap();
    let a = bgnbd::predict(p, h, 200.).expect("qualified low-shape forecast must answer");
    assert!((a.expected_if_active - expected).abs() <= 1e-11 * expected);
    assert_eq!(a.probability_active, 1.);
    assert_eq!(
        a.expected_if_active.to_bits(),
        a.expected_purchases.to_bits()
    );
}
#[test]
fn six_known_cancellation_refusals_at_large_shape_stay_refused() {
    for a in [0.9921875, 1.0078125] {
        let p = Parameters {
            r: 200.,
            alpha: 200.,
            a,
            b: 2.5,
        };
        let h = History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            observed_age: 52.,
            weight: 1.,
        };
        for horizon in [13., 104., 260.] {
            assert!(bgnbd::predict(p, h, horizon).is_err());
        }
    }
}
#[test]
fn original_zero_and_invalid_horizon_contract_is_preserved() {
    let p = Parameters {
        r: 0.17,
        alpha: 2.75,
        a: 1.,
        b: 2.,
    };
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 5.125,
        weight: 1.,
    };
    let a = bgnbd::predict(p, h, 0.).unwrap();
    assert_eq!(a.expected_purchases.to_bits(), 0f64.to_bits());
    for horizon in [-1., f64::NAN, f64::INFINITY] {
        assert!(bgnbd::predict(p, h, horizon).is_err());
    }
}

#[test]
fn all_synthetic_low_shape_references_are_qualified() {
    let inputs: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/bgnbd_low_shape/inputs.json")).unwrap();
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/bgnbd_low_shape/expected.json")).unwrap();
    assert_eq!(inputs.as_array().unwrap().len(), 245);
    for (i, e) in inputs
        .as_array()
        .unwrap()
        .iter()
        .zip(expected.as_array().unwrap())
    {
        assert_eq!(i["id"], e["id"]);
        let p: Parameters = parameters(&i["parameters"]);
        let h: History = history(&i["history"]);
        let actual = bgnbd::predict(p, h, i["horizon"].as_f64().unwrap()).unwrap();
        for (key, value) in [
            ("probability_active", actual.probability_active),
            ("expected_if_active", actual.expected_if_active),
            ("expected_purchases", actual.expected_purchases),
        ] {
            let want = e[key].as_f64().unwrap();
            assert!(
                (value - want).abs() <= 1e-11 * want.abs(),
                "{} {key}",
                i["id"]
            );
        }
    }
}
#[test]
fn new_reference_seal_and_all_payloads_are_unchanged() {
    use sha2::{Digest, Sha256};
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/bgnbd_low_shape");
    let bytes = std::fs::read(root.join("manifest.json")).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "5da17e376e0041136b49af976ed274e5e49cbb8083c6d2b8ad076523987a567e"
    );
    let manifest: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    for (name, v) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(root.join(name)).unwrap();
        assert_eq!(bytes.len() as u64, v["bytes"].as_u64().unwrap());
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            v["sha256"].as_str().unwrap()
        );
    }
}

#[test]
fn every_original_near_one_unit_refusal_is_preserved() {
    let h = History {
        repeat_purchases: 0,
        last_repeat_age: 0.,
        observed_age: 3.,
        weight: 1.,
    };
    let p = Parameters {
        r: 1.1,
        alpha: 2.,
        a: 1.,
        b: 2.8,
    };
    for horizon in [1e9, f64::MAX, 1e-320] {
        assert!(bgnbd::predict(p, h, horizon).is_err());
    }
    assert!(bgnbd::predict(Parameters { r: 1e-20, ..p }, h, 26.).is_err());
    assert!(
        bgnbd::predict(
            Parameters {
                a: 1. - 1. / 64.,
                b: 1. / 64.,
                ..p
            },
            h,
            26.
        )
        .is_err()
    );
}

fn parameters(v: &serde_json::Value) -> marketing::bgnbd::Parameters {
    marketing::bgnbd::Parameters {
        r: v["r"].as_f64().unwrap(),
        alpha: v["alpha"].as_f64().unwrap(),
        a: v["a"].as_f64().unwrap(),
        b: v["b"].as_f64().unwrap(),
    }
}
fn history(v: &serde_json::Value) -> marketing::bgnbd::History {
    marketing::bgnbd::History {
        repeat_purchases: v["x"].as_u64().unwrap() as u32,
        last_repeat_age: v["tx"].as_f64().unwrap(),
        observed_age: v["t"].as_f64().unwrap(),
        weight: v["weight"].as_f64().unwrap(),
    }
}
