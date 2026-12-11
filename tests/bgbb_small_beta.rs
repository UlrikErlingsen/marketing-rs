// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! BG/BB with a small beta and long histories. The likelihood adds the integers of each beta shape first, so that
//! beta is never lost to the rounding of beta + n. The answer key in tests/fixtures/bgbb_small_beta comes from
//! tools/reference/bgbb_small_beta/generate.py: the closed forms of Fader, Hardie and Shang (2010) at 80 digits,
//! checked against a numerical integration over the two beta mixing distributions at 80 working digits.
use marketing::bgbb::{self, History, Parameters};
use serde_json::Value;

fn read(name: &str) -> Vec<Value> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/bgbb_small_beta")
        .join(name);
    serde_json::from_slice::<Value>(&std::fs::read(path).unwrap())
        .unwrap()
        .as_array()
        .unwrap()
        .clone()
}
fn case(input: &Value) -> (Parameters, History) {
    let p = &input["parameters"];
    let h = &input["history"];
    let f = |v: &Value, k: &str| v[k].as_f64().unwrap();
    let u = |k: &str| h[k].as_u64().unwrap() as u32;
    (
        Parameters {
            alpha: f(p, "alpha"),
            beta: f(p, "beta"),
            gamma: f(p, "gamma"),
            delta: f(p, "delta"),
        },
        History {
            opportunities: u("n"),
            last_repeat_opportunity: u("tx"),
            repeat_purchases: u("x"),
            weight: f(h, "weight"),
        },
    )
}
fn by_id(id: &str) -> (Value, Value) {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let k = inputs.iter().position(|c| c["id"] == id).unwrap();
    (inputs[k].clone(), expected[k].clone())
}

/// The error that remains comes from the log-gamma function of large arguments: `statrs` forms
/// ln B(a, b) = ln G(a) + ln G(b) - ln G(a + b), and each term carries an absolute error of a few units in the last
/// place of its own size, which is near s ln s for the largest shape s. The scale below is
/// epsilon (16 + s ln s). Measured on this key on Linux x86_64 (`largest_errors_in_units_of_the_scale`), the
/// largest errors are 10.6 (log likelihood, relative to its size or 1), 19.5 (P(alive)), 26.3 (expected
/// purchases) and 23.4 (discounted expected residual transactions) times the scale: at most 3.4e-9 absolute in
/// the log likelihood and 4.6e-9 relative in P(alive), at n near 1e6. The test allows 128 times the scale, a margin
/// of at least 4.8.
fn scale(p: Parameters, h: History) -> f64 {
    let s = p.alpha.max(p.beta).max(p.gamma).max(p.delta) + f64::from(h.opportunities) + 2.;
    f64::EPSILON * (16. + s * s.ln())
}
fn tolerance(p: Parameters, h: History) -> f64 {
    128. * scale(p, h)
}
/// Relative to the truth, or to the smallest normal number when the truth is below it: binary64 holds no smaller
/// value to full relative precision, and six key values are subnormal or zero.
fn off(value: f64, truth: f64) -> f64 {
    (value - truth).abs() / truth.abs().max(f64::MIN_POSITIVE)
}

/// The errors of every case in units of `scale`: log likelihood (relative to its size or 1), P(alive), expected
/// purchases and discounted expected residual transactions.
fn errors() -> [f64; 4] {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    assert_eq!(inputs.len(), expected.len());
    assert_eq!(inputs.len(), 170);
    let mut worst = [0f64; 4];
    let mut refused = 0;
    for (input, want) in inputs.iter().zip(&expected) {
        assert_eq!(input["id"], want["id"]);
        let id = &input["id"];
        let (p, h) = case(input);
        // This crate refuses a history with no purchase whose last purchase opportunity is not zero, an admission
        // check of its own; the key, which has nine such cases, gives their model values.
        if h.repeat_purchases == 0 && h.last_repeat_opportunity != 0 {
            refused += 1;
            let message = "Require n >= 1, 0 <= x <= tx <= n, and tx = 0 when x = 0.";
            assert_eq!(
                bgbb::log_likelihood(p, h).unwrap_err().to_string(),
                message,
                "{id}"
            );
            assert_eq!(
                bgbb::predict(p, h, 1).unwrap_err().to_string(),
                message,
                "{id}"
            );
            assert_eq!(
                bgbb::discounted_expected_purchases(p, h, 0.1)
                    .unwrap_err()
                    .to_string(),
                message,
                "{id}"
            );
            continue;
        }
        let unit = scale(p, h);
        let ll = bgbb::log_likelihood(p, h).unwrap_or_else(|e| panic!("{id}: {e}"));
        let ll_want = want["log_likelihood"].as_f64().unwrap();
        worst[0] = worst[0].max((ll - ll_want).abs() / ll_want.abs().max(1.) / unit);
        let future = input["future_periods"].as_u64().unwrap() as u32;
        let got = bgbb::predict(p, h, future).unwrap_or_else(|e| panic!("{id}: {e}"));
        worst[1] = worst[1].max(
            off(
                got.probability_active_next_opportunity,
                want["probability_alive"].as_f64().unwrap(),
            ) / unit,
        );
        worst[2] = worst[2].max(
            off(
                got.expected_purchases,
                want["expected_future_purchases"].as_f64().unwrap(),
            ) / unit,
        );
        let discounts = input["discounts"].as_array().unwrap();
        let derts = want["discounted_expected_remaining"].as_array().unwrap();
        assert_eq!(discounts.len(), derts.len());
        for (d, w) in discounts.iter().zip(derts) {
            let (d, w) = (d.as_f64().unwrap(), w.as_f64().unwrap());
            let value = bgbb::discounted_expected_purchases(p, h, d)
                .unwrap_or_else(|e| panic!("{id} at {d}: {e}"))
                .value;
            worst[3] = worst[3].max(off(value, w) / unit);
        }
    }
    assert_eq!(refused, 9);
    worst
}

#[test]
fn every_small_beta_answer_matches_the_key() {
    let worst = errors();
    for (name, value) in [
        "log likelihood",
        "P(alive)",
        "expected purchases",
        "discounted remaining",
    ]
    .into_iter()
    .zip(worst)
    {
        assert!(value <= 128., "{name}: {value} units of the scale");
    }
}

#[test]
#[ignore = "prints the measured errors that the tolerance rests on"]
fn largest_errors_in_units_of_the_scale() {
    eprintln!("{:?}", errors());
}

#[test]
fn the_key_seal_and_every_payload_are_unchanged() {
    use sha2::{Digest, Sha256};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(root.join("tests/fixtures/bgbb_small_beta/manifest.json")).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), MANIFEST_SHA256);
    let manifest: Value = serde_json::from_slice(&bytes).unwrap();
    for (name, v) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(root.join("tests/fixtures/bgbb_small_beta").join(name)).unwrap();
        assert_eq!(bytes.len() as u64, v["bytes"].as_u64().unwrap(), "{name}");
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            v["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
    let generator =
        std::fs::read(root.join(manifest["generator"]["path"].as_str().unwrap())).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(generator)),
        manifest["generator"]["sha256"].as_str().unwrap()
    );
}
const MANIFEST_SHA256: &str = "6b9a7b1b7bfa571d7c54f5d89d79d4ca1de8703ffa81e8f86b551fdd99a46206";

// The two tests below fail when the first or second shape is summed from left to right again. All three shapes are
// also tested bit for bit, without any logarithm, in the test module of src/bgbb.rs. Summed from left to right, the
// third shape changes the outputs only within rounding: each later dropout path weighs at most
// beta / (alpha + beta + tx) of the first.

/// `beta + (n - x)`, the shape of the path that stays alive. As `beta + n - x`, beta = 1e-12 with n = x = 100
/// gives a log likelihood 5.3e-3 off.
#[test]
fn the_staying_shape_adds_the_integers_first() {
    for id in ["long_1e-12_n100", "long_1e-10_n1000"] {
        let (input, want) = by_id(id);
        let (p, h) = case(&input);
        let ll = bgbb::log_likelihood(p, h).unwrap();
        let w = want["log_likelihood"].as_f64().unwrap();
        // The tolerance is 1.4e-11 and 2.0e-10 here; summed from left to right the values are 5.3e-3 and 4.4e-4 off.
        assert!(
            (ll - w).abs() <= tolerance(p, h) * w.abs(),
            "{id}: {ll} against {w}"
        );
    }
}

/// `beta + (tx - x)`, the shape of the first dropout path. As `beta + tx - x`, beta = 1e-12 with n = 10,010 and
/// tx = x = 10,000 gives a log likelihood 0.60 off and P(alive) 0.82 off.
#[test]
fn the_first_dropout_shape_adds_the_integers_first() {
    let (input, want) = by_id("long_1e-12_n10010_tx10000");
    let (p, h) = case(&input);
    // The tolerance is 2.6e-9 here; summed from left to right the values are 0.60 and 0.82 off.
    let tol = tolerance(p, h);
    let ll = bgbb::log_likelihood(p, h).unwrap();
    let w = want["log_likelihood"].as_f64().unwrap();
    assert!((ll - w).abs() <= tol * w.abs(), "{ll} against {w}");
    let alive = bgbb::predict(p, h, 10)
        .unwrap()
        .probability_active_next_opportunity;
    let w = want["probability_alive"].as_f64().unwrap();
    assert!(off(alive, w) <= tol, "{alive} against {w}");
}

/// The guard in `ln_beta` turns a shape that is not positive into a refusal. No validated input reaches it: every
/// shape is a positive parameter, or the correctly rounded sum of positive parameters and a non-negative integer,
/// which is at least its largest positive term. The guard's NaN would make every one of these calls an error, so
/// an answer from each shows that the guard was not reached, down to the smallest subnormal parameter.
#[test]
fn no_validated_input_reaches_the_shape_guard() {
    let values = [5e-324, f64::MIN_POSITIVE, 1e-300, 1e-12, 0.5, 1., 3., 1e6];
    let histories = [
        (1, 1, 1),
        (1, 0, 0),
        (2, 1, 1),
        (4, 3, 3),
        (6, 6, 6),
        (1000, 1000, 1000),
        (1000, 990, 990),
    ];
    let mut calls = 0;
    for alpha in values {
        for beta in values {
            for gamma in values {
                for delta in values {
                    let p = Parameters {
                        alpha,
                        beta,
                        gamma,
                        delta,
                    };
                    for (n, tx, x) in histories {
                        let h = History {
                            opportunities: n,
                            last_repeat_opportunity: tx,
                            repeat_purchases: x,
                            weight: 1.,
                        };
                        let ll = bgbb::log_likelihood(p, h);
                        assert!(ll.is_ok(), "{p:?} {h:?}: {ll:?}");
                        let forecast = bgbb::predict(p, h, 3);
                        assert!(forecast.is_ok(), "{p:?} {h:?}: {forecast:?}");
                        let discounted = bgbb::discounted_expected_purchases(p, h, 0.5);
                        assert!(discounted.is_ok(), "{p:?} {h:?}: {discounted:?}");
                        calls += 1;
                    }
                }
            }
        }
    }
    assert_eq!(calls, 8 * 8 * 8 * 8 * 7);
}
