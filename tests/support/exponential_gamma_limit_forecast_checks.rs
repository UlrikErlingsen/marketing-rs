// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Internal checks of the checked forecasts of an exponential-gamma fit built at a model limit,
//! against the answer key `tests/fixtures/exponential_gamma_limit_forecasts` (closed forms at 50 digits,
//! checked against the full model's forecast along the path to each limit model).
use super::{Diagnostics, Fit, LimitModel, Parameters};
use crate::{Bound, FitStatus, ModelLimit};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

const U: f64 = f64::EPSILON / 2.;
const RANGE: &str = "The exponential-gamma calculation exceeds the finite numerical range.";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/exponential_gamma_limit_forecasts")
}

fn read(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(root().join(name)).unwrap()).unwrap()
}

/// A binary64 input: its JSON number or string, checked against its recorded bits.
fn input(case: &Value, name: &str) -> f64 {
    let v = &case[name];
    let x = match v.as_str() {
        Some("nan") => f64::NAN,
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        Some(other) => panic!("{other}"),
        None => v.as_f64().unwrap(),
    };
    let bits = u64::from_str_radix(case[format!("{name}_bits")].as_str().unwrap(), 16).unwrap();
    if !x.is_nan() {
        assert_eq!(x.to_bits(), bits, "{}: {name}", case["id"]);
    }
    f64::from_bits(bits)
}

/// A fit built by hand at the limit of `model`, with parameters that give other forecasts than the limit model.
fn at_limit(model: LimitModel) -> Fit {
    Fit {
        parameters: Parameters { r: 2., alpha: 3. },
        log_likelihood: -1.,
        mean_log_likelihood: -1.,
        status: FitStatus::AtModelLimit(model.limit()),
        limit_model: Some(model),
        search_log_likelihood: -1.,
        cancellation_at_zero: false,
        diagnostics: Diagnostics {
            bounds: [Bound::Interior; 2],
            evaluations: 0,
        },
    }
}

/// Every case of the key: the value within its bar, `None` or the unbounded-median error where the answer is
/// unbounded, the range error outside the normal binary64 range, and the free functions' errors for arguments they
/// refuse; every answer carries the warning of its limit.
#[test]
fn limit_forecasts_match_the_key() {
    let inputs = read("inputs.json");
    let expected = read("expected.json");
    let (inputs, expected) = (
        inputs["cases"].as_array().unwrap(),
        expected["cases"].as_array().unwrap(),
    );
    assert_eq!(inputs.len(), expected.len());
    let mut seen = BTreeMap::<String, usize>::new();
    let mut worst = BTreeMap::<&str, f64>::new();
    for (case, want) in inputs.iter().zip(expected) {
        let id = case["id"].as_str().unwrap();
        assert_eq!(want["id"].as_str().unwrap(), id);
        let rate = input(case, "rate");
        let model = match case["model"].as_str().unwrap() {
            "no_dropout" => LimitModel::NoDropout,
            "common_dropout" => LimitModel::CommonDropout { rate },
            other => panic!("{other}"),
        };
        let fit = at_limit(model);
        let t = input(case, "t");
        let forecast = case["forecast"].as_str().unwrap();
        // The forecast as an `Option<f64>` (the mean's `None` for unbounded), with its warning.
        let result = match forecast {
            "survival" => fit.survival(t).map(|f| (Some(f.value), f.warning)),
            "retention" => fit
                .retention(t, input(case, "horizon"))
                .map(|f| (Some(f.value), f.warning)),
            "expected_lifetime" => fit
                .expected_remaining_lifetime(t)
                .map(|f| (f.value, f.warning)),
            "median_lifetime" => fit
                .median_remaining_lifetime(t)
                .map(|f| (Some(f.value), f.warning)),
            "discounted_lifetime" => fit
                .discounted_remaining_lifetime(t, input(case, "delta"))
                .map(|f| (Some(f.value), f.warning)),
            other => panic!("{other}"),
        };
        if let Ok((_, warning)) = result {
            assert_eq!(warning, Some(model.limit()), "{id}");
        }
        let kind = want["kind"].as_str().unwrap();
        let label = want["label"].as_str().unwrap_or(kind);
        *seen.entry(format!("{forecast} {label}")).or_default() += 1;
        match kind {
            "error" | "unbounded_median" => assert_eq!(
                result.unwrap_err().to_string(),
                want["error"].as_str().unwrap(),
                "{id}"
            ),
            "unbounded_mean" => assert_eq!(result.unwrap().0, None, "{id}"),
            "value" => {
                let key: f64 = want["value"].as_str().unwrap().parse().unwrap();
                let lambda = match model {
                    LimitModel::CommonDropout { rate } => rate,
                    _ => 0.,
                };
                let bar = match forecast {
                    "survival" | "retention" => 2. * (-key.ln() + 2.) * U * key,
                    "expected_lifetime" => 2. * U * key,
                    "discounted_lifetime" if lambda == 0. => 2. * U * key,
                    _ => 4. * U * key,
                };
                match (label, result) {
                    ("out_of_range", r) => assert_eq!(r.unwrap_err().to_string(), RANGE, "{id}"),
                    ("near_threshold", Err(e)) => {
                        assert_eq!(e.to_string(), RANGE, "{id}");
                        *seen.entry("near_threshold refused".into()).or_default() += 1;
                    }
                    ("in_range" | "near_threshold", Ok((Some(v), _))) => {
                        if matches!(forecast, "survival" | "retention") && lambda == 0. {
                            assert_eq!(v.to_bits(), 1f64.to_bits(), "{id}");
                        }
                        let error = (v - key).abs();
                        assert!(error <= bar, "{id}: {v:e} against {key:e}, bar {bar:e}");
                        let share = worst.entry(forecast).or_default();
                        *share = share.max(error / bar);
                    }
                    (l, r) => panic!("{id}: {l} {r:?}"),
                }
            }
            other => panic!("{id}: {other}"),
        }
    }
    println!("cases by forecast and label: {seen:?}");
    println!("largest error as a share of the bar: {worst:?}");
    // The key's counts, so that no part of it can be skipped.
    let count = |s: &str| seen.get(s).copied().unwrap_or(0);
    for (forecast, in_range, out_of_range) in [
        ("survival", 294, 79),
        ("retention", 882, 237),
        ("expected_lifetime", 30, 21),
        ("median_lifetime", 39, 12),
        ("discounted_lifetime", 428, 120),
    ] {
        assert_eq!(count(&format!("{forecast} in_range")), in_range, "{seen:?}");
        assert_eq!(
            count(&format!("{forecast} out_of_range")),
            out_of_range,
            "{seen:?}"
        );
    }
    assert_eq!(count("expected_lifetime unbounded_mean"), 6, "{seen:?}");
    assert_eq!(count("median_lifetime unbounded_median"), 6, "{seen:?}");
    assert_eq!(
        seen.values().sum::<usize>() - count("near_threshold refused"),
        2296,
        "{seen:?}"
    );
}

/// A limit forecast does not read the fit's parameters: at a model limit, parameters that give other forecasts, or
/// none, leave the forecast unchanged.
#[test]
fn limit_forecasts_do_not_read_the_parameters() {
    let model = LimitModel::CommonDropout { rate: 0.125 };
    let mut fit = at_limit(model);
    let first = (
        fit.survival(4.).unwrap(),
        fit.median_remaining_lifetime(4.).unwrap(),
        fit.discounted_remaining_lifetime(4., 0.375).unwrap(),
    );
    fit.parameters = Parameters {
        r: f64::NAN,
        alpha: -1.,
    };
    let second = (
        fit.survival(4.).unwrap(),
        fit.median_remaining_lifetime(4.).unwrap(),
        fit.discounted_remaining_lifetime(4., 0.375).unwrap(),
    );
    assert_eq!(first, second);
    assert_eq!(first.0.value, (-0.5f64).exp());
    assert_eq!(first.2.value, 2.);
    assert_eq!(first.0.warning, Some(ModelLimit::CommonDropout));
}
