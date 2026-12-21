//! Pareto/NBD discounted expected transactions against the independent key in `tests/fixtures/pareto_nbd_det/`.
//! The key was computed with mpmath by two routes at 60 and 90 digits and checked by a third at 80 digits, without
//! calling this crate. The manifest pins every file by hash.
use marketing::pareto_nbd::{self, History, Parameters, discounted_expected_purchases, fit};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

const MANIFEST_SHA256: &str = "20db23a3b07db8a8a263e13461cb4fe3fa9f4de22547c63e404c6a868029fae5";
const FILES: usize = 7;

fn dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}
fn sealed() -> (Value, Value) {
    let raw = fs::read(dir("pareto_nbd_det").join("manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&raw)), MANIFEST_SHA256);
    let manifest: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(manifest["files"].as_object().unwrap().len(), FILES);
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let raw = fs::read(dir("pareto_nbd_det").join(name)).unwrap();
        assert_eq!(raw.len() as u64, entry["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(&raw)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    let read = |name: &str| {
        serde_json::from_slice(&fs::read(dir("pareto_nbd_det").join(name)).unwrap()).unwrap()
    };
    (read("inputs.json"), read("expected.json"))
}
/// A JSON number, or one of the strings "nan" and "inf".
fn number(v: &Value) -> f64 {
    match v.as_str() {
        Some("nan") => f64::NAN,
        Some("inf") => f64::INFINITY,
        Some(other) => panic!("unexpected number {other}"),
        None => v.as_f64().unwrap(),
    }
}
fn inputs(c: &Value) -> (Parameters, History, f64) {
    (
        Parameters {
            r: number(&c["r"]),
            alpha: number(&c["alpha"]),
            s: number(&c["s"]),
            beta: number(&c["beta"]),
        },
        History {
            repeat_purchases: c["x"].as_u64().unwrap() as u32,
            last_repeat_age: number(&c["tx"]),
            observed_age: number(&c["t"]),
            weight: 1.,
        },
        number(&c["delta"]),
    )
}

#[test]
fn every_fixed_value_is_within_the_stated_tolerance() {
    let (inputs_file, expected) = sealed();
    assert_eq!(expected["tolerance"], serde_json::json!({"relative": 1e-9}));
    let cases = inputs_file["fixed"].as_array().unwrap();
    let answers = expected["fixed"].as_array().unwrap();
    assert_eq!(cases.len(), 406);
    assert_eq!(answers.len(), cases.len());
    let (mut failures, mut worst) = (Vec::new(), (0f64, String::new()));
    for (case, answer) in cases.iter().zip(answers) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(id, answer["id"].as_str().unwrap());
        let want = number(&answer["det"]);
        let (p, h, delta) = inputs(case);
        match discounted_expected_purchases(p, h, delta) {
            Ok(got) if (got - want).abs() <= 1e-9 * want => {
                let error = (got - want).abs() / want;
                if error > worst.0 {
                    worst = (error, id.to_string());
                }
            }
            other => failures.push(format!("{id} {}: {other:?} vs {want:e}", case["kind"])),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    println!("largest relative error {:e} at {}", worst.0, worst.1);
}

#[test]
fn every_listed_refusal_returns_an_error() {
    let (inputs_file, _) = sealed();
    let refusals = inputs_file["refusals"].as_array().unwrap();
    assert_eq!(refusals.len(), 17);
    for case in refusals {
        let (p, h, delta) = inputs(case);
        assert!(
            discounted_expected_purchases(p, h, delta).is_err(),
            "{}",
            case["reason"]
        );
    }
}

/// Discounting less makes the present value larger: the value falls as delta grows, and for `s > 1` it approaches
/// the undiscounted expected future transactions as delta falls.
#[test]
fn the_value_falls_as_the_discount_rate_grows() {
    let p = Parameters {
        r: 0.8,
        alpha: 6.,
        s: 2.5,
        beta: 9.,
    };
    let h = History {
        repeat_purchases: 4,
        last_repeat_age: 20.,
        observed_age: 30.,
        weight: 1.,
    };
    let mut previous = f64::INFINITY;
    for delta in [1e-12, 1e-6, 1e-3, 0.05, 0.5, 5., 500.] {
        let value = discounted_expected_purchases(p, h, delta).unwrap();
        assert!(value < previous, "delta {delta}");
        previous = value;
    }
    // As delta falls to zero with s > 1, the value tends to P(alive) (r + x)/(alpha + T) (beta + T)/(s - 1), the
    // expected number of all future transactions; the forecast over a long horizon approaches the same number.
    let near_zero = discounted_expected_purchases(p, h, 1e-12).unwrap();
    let horizon = pareto_nbd::predict(p, h, 1e12).unwrap().expected_purchases;
    assert!(
        (near_zero / horizon - 1.).abs() < 1e-6,
        "{near_zero} {horizon}"
    );
}

fn fit_rows() -> Vec<History> {
    let rows: Value =
        serde_json::from_slice(&fs::read(dir("pareto_nbd").join("fit-input.json")).unwrap())
            .unwrap();
    rows.as_array()
        .unwrap()
        .iter()
        .map(|row| History {
            repeat_purchases: row["x"].as_u64().unwrap() as u32,
            last_repeat_age: row["tx"].as_f64().unwrap(),
            observed_age: row["T"].as_f64().unwrap(),
            weight: 1.,
        })
        .collect()
}

/// The method of a converged fit equals the free function at its parameters.
#[test]
fn the_fit_method_follows_the_free_function_on_a_converged_fit() {
    let rows = fit_rows();
    let fitted = fit(&rows).unwrap();
    assert!(fitted.is_qualified());
    for h in rows.iter().take(50) {
        let direct = discounted_expected_purchases(fitted.parameters(), *h, 0.05);
        let method = fitted
            .discounted_expected_purchases(*h, 0.05)
            .map(|f| f.value);
        assert_eq!(direct.map(f64::to_bits), method.map(f64::to_bits));
    }
}

/// Every invalid discount rate gets the discount-rate message, before any other check.
#[test]
fn an_invalid_discount_rate_is_named_in_the_refusal() {
    let p = Parameters {
        r: 1.,
        alpha: 2.,
        s: 1.,
        beta: 2.,
    };
    let h = History {
        repeat_purchases: 1,
        last_repeat_age: 1.,
        observed_age: 2.,
        weight: 1.,
    };
    for delta in [0., -0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = discounted_expected_purchases(p, h, delta).unwrap_err();
        assert_eq!(
            error.to_string(),
            "discount rate must be finite and positive",
            "delta {delta}"
        );
    }
    for delta in [2f64.powi(-1003), 2f64.powi(1000)] {
        let error = discounted_expected_purchases(p, h, delta).unwrap_err();
        assert_eq!(
            error.to_string(),
            "delta * (beta + T) must lie between 2^-1000 and 2^1000",
            "delta {delta:e}"
        );
    }
}

/// The guard on the bound: 9000 repeat purchases with a time ratio of 1e140 give a likelihood log ratio near
/// 2.9e6, whose error bound exceeds 1e-9 (the value is far below the normal range there as well).
#[test]
fn the_bound_guard_refuses_with_its_own_message() {
    let p = Parameters {
        r: 1.,
        alpha: 1e-140,
        s: 1.,
        beta: 1.,
    };
    let h = History {
        repeat_purchases: 9000,
        last_repeat_age: 1e-140,
        observed_age: 1.,
        weight: 1.,
    };
    let error = discounted_expected_purchases(p, h, 1.).unwrap_err();
    assert_eq!(
        error.to_string(),
        "discounted expected transactions cannot be bounded within their tolerance"
    );
}

/// The fit method refuses an unqualified attempt even where the free function answers at its parameters, as the
/// module's other checked forecast does. Customers with only one repeat purchase among them leave the purchase rate
/// nearly unidentified, so the attempt on them ends at a bound. With no repeat purchase at all the fit refuses
/// before the search (tests/stricter_refusals.rs).
#[test]
fn the_fit_method_refuses_where_the_free_function_answers() {
    let rows = fit_rows();
    let flat: Vec<History> = rows
        .iter()
        .take(40)
        .map(|h| History {
            repeat_purchases: 0,
            last_repeat_age: 0.,
            ..*h
        })
        .collect();
    assert!(fit(&flat).is_err());

    // Extreme-burst dataset drives alpha below exp(-16) with finite purchase and dropout
    // heterogeneity, ending BoxLimited (unqualified) even though the free function answers.
    let extreme = [
        History::new(6, 1e-10, 1.0).with_weight(10.),
        History::new(4, 1e-9, 1.0).with_weight(10.),
        History::new(1, 0.2, 1.0).with_weight(10.),
        History::new(2, 0.8, 1.0).with_weight(10.),
        History::new(0, 0.0, 1.0).with_weight(30.),
    ];
    let attempt = fit(&extreme).unwrap();
    assert!(!attempt.is_qualified(), "{:?}", attempt.status());
    assert!(attempt.predict(rows[0], 1.).is_err());
    let free = discounted_expected_purchases(attempt.parameters(), rows[0], 0.05);
    assert!(free.is_ok(), "{free:?}");
    assert!(
        attempt
            .discounted_expected_purchases(rows[0], 0.05)
            .is_err()
    );
}

/// `alpha + T` that overflows is refused, as `predict` refuses the same history, even where the value itself
/// would be representable.
#[test]
fn an_overflowing_alpha_plus_t_is_refused_as_predict_refuses_it() {
    let f = |bits: u64| f64::from_bits(bits);
    let p = Parameters {
        r: f(0x3fe199999999999a),
        alpha: f(0x7fe1ccf385ebc8a0),
        s: f(0x3fe3851eb851eb85),
        beta: f(0x6974e718d7d7625a),
    };
    let h = History {
        repeat_purchases: 2,
        last_repeat_age: f(0x7fd1ccf385ebc8a0),
        observed_age: f(0x7fe1ccf385ebc8a0),
        weight: 1.,
    };
    assert!((p.alpha + h.observed_age).is_infinite());
    let predicted = pareto_nbd::predict(p, h, 1.).unwrap_err();
    let error = discounted_expected_purchases(p, h, f(0x16687e92154ef7ac)).unwrap_err();
    assert_eq!(error.to_string(), predicted.to_string());
}
