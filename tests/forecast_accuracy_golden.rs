// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sealed golden tests, refusal checks, and property tests for
//! [`marketing::forecast_accuracy`].

use marketing::ErrorKind;
use marketing::forecast_accuracy::{
    ForecastAccuracyInput, RollingComparisonInput, forecast_accuracy,
    rolling_seasonal_naive_comparison,
};
use proptest::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};

const EXPECTED_RAW_SHA256: &str =
    "e5e1783f7ed132cc81fec96654757d79089b67d8d3862df323ae33296d78ccf6";
const EXPECTED_PAYLOAD_SHA256: &str =
    "493ab4f78c20b5fb76113e5054263bf66f68d390c3eefa01e18a5ac5ea6fb64a";

fn load_sealed_fixture() -> Value {
    let raw = include_str!("fixtures/forecast_accuracy/expected.json");
    let actual_raw: String = Sha256::digest(raw.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(actual_raw, EXPECTED_RAW_SHA256, "raw SHA-256 mismatch");
    let data: Value = serde_json::from_str(raw).unwrap();
    assert_eq!(
        data["payload_sha256"].as_str().unwrap(),
        EXPECTED_PAYLOAD_SHA256,
        "payload_sha256 mismatch"
    );
    data
}

fn assert_close(label: &str, got: f64, exp: f64, abs_tol: f64, rel_tol: f64) {
    let diff = (got - exp).abs();
    let limit = abs_tol.max(rel_tol * exp.abs());
    assert!(
        diff <= limit,
        "{label}: got {got:.15e}, expected {exp:.15e}, diff {diff:.3e} > limit {limit:.3e}"
    );
}

fn assert_opt_close(label: &str, got: Option<f64>, exp: &Value) {
    match (got, exp.as_f64()) {
        (None, None) => {}
        (Some(g), Some(e)) => assert_close(label, g, e, 1e-12, 1e-12),
        (g, e) => panic!("{label}: option mismatch got {g:?}, expected {e:?}"),
    }
}

fn check_acc(prefix: &str, got: &marketing::forecast_accuracy::ForecastAccuracy, exp: &Value) {
    assert_eq!(got.n, exp["n"].as_u64().unwrap() as usize, "{prefix}.n");
    assert_close(
        &format!("{prefix}.me"),
        got.me,
        exp["me"].as_f64().unwrap(),
        1e-12,
        1e-12,
    );
    assert_close(
        &format!("{prefix}.mae"),
        got.mae,
        exp["mae"].as_f64().unwrap(),
        1e-12,
        1e-12,
    );
    assert_close(
        &format!("{prefix}.mse"),
        got.mse,
        exp["mse"].as_f64().unwrap(),
        1e-12,
        1e-12,
    );
    assert_close(
        &format!("{prefix}.rmse"),
        got.rmse,
        exp["rmse"].as_f64().unwrap(),
        1e-12,
        1e-12,
    );
    assert_close(
        &format!("{prefix}.mdae"),
        got.mdae,
        exp["mdae"].as_f64().unwrap(),
        1e-12,
        1e-12,
    );
    assert_opt_close(&format!("{prefix}.mape"), got.mape, &exp["mape"]);
    assert_opt_close(
        &format!("{prefix}.naive_in_sample_mae"),
        got.naive_in_sample_mae,
        &exp["naive_in_sample_mae"],
    );
    assert_opt_close(
        &format!("{prefix}.naive_in_sample_rmse"),
        got.naive_in_sample_rmse,
        &exp["naive_in_sample_rmse"],
    );
    assert_opt_close(&format!("{prefix}.mase"), got.mase, &exp["mase"]);
    assert_opt_close(&format!("{prefix}.rmsse"), got.rmsse, &exp["rmsse"]);
    assert_opt_close(&format!("{prefix}.mdase"), got.mdase, &exp["mdase"]);
}

#[test]
fn forecast_accuracy_sealed_independent_keys() {
    let data = load_sealed_fixture();

    for case in data["accuracy_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let actual: Vec<f64> = case["actual"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let forecast: Vec<f64> = case["forecast"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let hist: Option<Vec<f64>> = case["in_sample"]
            .as_array()
            .map(|arr| arr.iter().map(|v| v.as_f64().unwrap()).collect());
        let s = case["seasonal_period"].as_u64().unwrap() as usize;
        let got = forecast_accuracy(&ForecastAccuracyInput {
            actual: &actual,
            forecast: &forecast,
            in_sample: hist.as_deref(),
            seasonal_period: s,
        })
        .unwrap();
        check_acc(name, &got, &case["expected"]);
    }

    for case in data["rolling_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let series: Vec<f64> = case["series"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let model_fc: Vec<f64> = case["model_forecasts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let got = rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &series,
            model_forecasts: &model_fc,
            initial_window: case["initial_window"].as_u64().unwrap() as usize,
            horizon: case["horizon"].as_u64().unwrap() as usize,
            seasonal_period: case["seasonal_period"].as_u64().unwrap() as usize,
        })
        .unwrap();
        let exp = &case["expected"];
        check_acc(
            &format!("{name}.model"),
            &got.model_accuracy,
            &exp["model_accuracy"],
        );
        check_acc(
            &format!("{name}.naive"),
            &got.seasonal_naive_accuracy,
            &exp["seasonal_naive_accuracy"],
        );
        assert_opt_close(&format!("{name}.rel_mae"), got.rel_mae, &exp["rel_mae"]);
        assert_opt_close(&format!("{name}.rel_rmse"), got.rel_rmse, &exp["rel_rmse"]);
        assert_close(
            &format!("{name}.percent_better"),
            got.percent_better,
            exp["percent_better"].as_f64().unwrap(),
            1e-12,
            1e-12,
        );
    }
}

#[test]
fn forecast_accuracy_refusals() {
    assert_eq!(
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &[],
            forecast: &[],
            in_sample: None,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &[1.0, 2.0],
            forecast: &[1.0],
            in_sample: None,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &[1.0],
            forecast: &[1.0],
            in_sample: None,
            seasonal_period: 0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &[1.0],
            forecast: &[1.0],
            in_sample: Some(&[5.0, 5.0]),
            seasonal_period: 2,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &[1.0],
            forecast: &[2.0],
            in_sample: Some(&[5.0, 5.0, 5.0]),
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &[1.0, 2.0, 3.0],
            model_forecasts: &[3.0],
            initial_window: 2,
            horizon: 0,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &[1.0, 2.0, 3.0],
            model_forecasts: &[3.0],
            initial_window: 1,
            horizon: 1,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &[1.0, 2.0, 3.0, 4.0],
            model_forecasts: &[4.0, 5.0],
            initial_window: 3,
            horizon: 1,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn rolling_seasonal_naive_refuses_zero_origin_length_without_panic() {
    // With series.len() == initial_window + horizon - 1 there is no origin to evaluate. The input
    // must be refused as InvalidInput, without a panic.
    assert_eq!(
        rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &[1.0, 2.0],
            model_forecasts: &[],
            initial_window: 2,
            horizon: 1,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &[1.0, 2.0, 3.0],
            model_forecasts: &[],
            initial_window: 2,
            horizon: 2,
            seasonal_period: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Exact boundary series.len() == initial_window + horizon produces M = 1 origin cleanly.
    let ok = rolling_seasonal_naive_comparison(&RollingComparisonInput {
        series: &[1.0, 2.5, 4.0],
        model_forecasts: &[3.5],
        initial_window: 2,
        horizon: 1,
        seasonal_period: 1,
    })
    .unwrap();
    assert_eq!(ok.step_origins, vec![1]);
    assert_eq!(ok.seasonal_naive_forecasts, vec![2.5]);
}

#[test]
fn a_zero_actual_makes_the_percentage_undefined_in_every_order() {
    let run = |actual: &[f64]| {
        forecast_accuracy(&ForecastAccuracyInput {
            actual,
            forecast: &[1.0, 1.0],
            in_sample: None,
            seasonal_period: 1,
        })
        .unwrap()
    };
    // The percentage error at 1e-310 alone would overflow.
    assert_eq!(run(&[0.0, 1e-310]).mape, None);
    assert_eq!(run(&[1e-310, 0.0]).mape, None);
}

proptest! {
    #[test]
    fn mase_and_rmsse_are_strictly_scale_invariant(
        actual in prop::collection::vec(-50.0_f64..50.0, 2..15),
        noise in prop::collection::vec(-5.0_f64..5.0, 2..15),
        scale in 0.01_f64..1000.0,
    ) {
        let n = actual.len().min(noise.len());
        let a = &actual[..n];
        let f: Vec<f64> = a.iter().zip(&noise[..n]).map(|(y, e)| y + e).collect();
        let hist = [1.0, 3.0, 2.5, 5.0, 4.0];
        let base = forecast_accuracy(&ForecastAccuracyInput {
            actual: a,
            forecast: &f,
            in_sample: Some(&hist),
            seasonal_period: 1,
        }).unwrap();
        let a_s: Vec<f64> = a.iter().map(|v| v * scale).collect();
        let f_s: Vec<f64> = f.iter().map(|v| v * scale).collect();
        let h_s: Vec<f64> = hist.iter().map(|v| v * scale).collect();
        let scaled = forecast_accuracy(&ForecastAccuracyInput {
            actual: &a_s,
            forecast: &f_s,
            in_sample: Some(&h_s),
            seasonal_period: 1,
        }).unwrap();
        prop_assert!((scaled.mase.unwrap() - base.mase.unwrap()).abs() <= 1e-11 * base.mase.unwrap().max(1.0));
        prop_assert!((scaled.rmsse.unwrap() - base.rmsse.unwrap()).abs() <= 1e-11 * base.rmsse.unwrap().max(1.0));
        prop_assert!(scaled.mae <= scaled.rmse + 1e-12 * scaled.rmse.max(1.0));
    }
}
