// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use super::*;

#[test]
fn qualification_guards() {
    let rows = [History {
        repeat_purchases: 1,
        last_repeat_age: 0.3,
        observed_age: 1.,
        weight: 1.,
    }];
    let (_, derivs) = derivatives::eval_full_mean_jet(&rows, &[1.0], [0.; 4]).unwrap();
    assert_ne!(
        screen::newton([0.; 4], &derivs, &[0, 1, 2, 3]),
        Screen::Pass
    );
    for status in [
        FitStatus::BoxLimited,
        FitStatus::Stalled(StallReason::Nonstationary),
        FitStatus::Stalled(StallReason::SolverExhausted),
        FitStatus::Stalled(StallReason::UnstableScore),
        FitStatus::Stalled(StallReason::NonfiniteObjective),
    ] {
        let fit = Fit {
            parameters: Parameters::from_log([0.; 4]),
            log_likelihood: 0.,
            search_log_likelihood: 0.,
            status,
            limit_model: None,
            diagnostics: Diagnostics {
                bounds: [crate::Bound::Interior; 4],
                score_max: 1.,
                evaluations: 0,
            },
        };
        assert_eq!(
            fit.predict(rows[0], 1.).unwrap_err().kind(),
            crate::ErrorKind::FitNotQualified
        );
        assert_eq!(
            fit.discounted_expected_purchases(rows[0], 0.05)
                .unwrap_err()
                .kind(),
            crate::ErrorKind::FitNotQualified
        );
    }
}

fn load_fit_status_keys() -> serde_json::Value {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/pareto_nbd_fit_status_keys.json");
    serde_json::from_slice(&std::fs::read(path).expect("read pareto_nbd_fit_status_keys.json"))
        .expect("parse pareto_nbd_fit_status_keys.json")
}

fn assert_close(label: &str, actual: f64, expected: f64, atol: f64, rtol: f64) {
    let allowed = atol + rtol * expected.abs();
    assert!(
        actual.is_finite() && (actual - expected).abs() <= allowed,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={:.4e}, allowed={allowed:.4e}",
        (actual - expected).abs()
    );
}

#[test]
fn limit_models_match_independent_two_route_keys() {
    let fixture = load_fit_status_keys();
    let cases = fixture["limit_cases"].as_array().expect("limit_cases");
    assert_eq!(cases.len(), 12);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let kind = case["kind"].as_str().unwrap();
        let p = &case["params"];
        let model = match kind {
            "NoDropout" => LimitModel::NoDropout {
                r: p["r"].as_f64().unwrap(),
                alpha: p["alpha"].as_f64().unwrap(),
            },
            "CommonPurchaseRate" => LimitModel::CommonPurchaseRate {
                purchase_rate: p["purchase_rate"].as_f64().unwrap(),
                s: p["s"].as_f64().unwrap(),
                beta: p["beta"].as_f64().unwrap(),
            },
            "CommonDropout" => LimitModel::CommonDropout {
                r: p["r"].as_f64().unwrap(),
                alpha: p["alpha"].as_f64().unwrap(),
                dropout_rate: p["dropout_rate"].as_f64().unwrap(),
            },
            "CommonPurchaseAndNoDropout" => LimitModel::CommonPurchaseAndNoDropout {
                purchase_rate: p["purchase_rate"].as_f64().unwrap(),
            },
            "CommonPurchaseAndCommonDropout" => LimitModel::CommonPurchaseAndCommonDropout {
                purchase_rate: p["purchase_rate"].as_f64().unwrap(),
                dropout_rate: p["dropout_rate"].as_f64().unwrap(),
            },
            other => panic!("unexpected limit kind {other}"),
        };

        let h_val = &case["history"];
        let h = History {
            repeat_purchases: h_val["x"].as_u64().unwrap() as u32,
            last_repeat_age: h_val["tx"].as_f64().unwrap(),
            observed_age: h_val["T"].as_f64().unwrap(),
            weight: 1.0,
        };
        let horizon = case["horizon"].as_f64().unwrap();
        let delta = case["delta"].as_f64().unwrap();

        let ll = limits::caller_total_limit_ll(model, &[h]).expect("limit ll");
        assert_close(
            &format!("{name}:log_likelihood"),
            ll,
            case["log_likelihood"].as_f64().unwrap(),
            1e-11,
            1e-10,
        );

        let pred = limit_forecast::predict(model, h, horizon).expect("limit predict");
        assert_close(
            &format!("{name}:probability_active"),
            pred.probability_active,
            case["probability_active"].as_f64().unwrap(),
            1e-11,
            1e-10,
        );
        assert_close(
            &format!("{name}:expected_if_active"),
            pred.expected_if_active,
            case["expected_if_active"].as_f64().unwrap(),
            1e-11,
            1e-10,
        );
        assert_close(
            &format!("{name}:expected_purchases"),
            pred.expected_purchases,
            case["expected_purchases"].as_f64().unwrap(),
            1e-11,
            1e-10,
        );

        let det =
            limit_forecast::discounted_expected_purchases(model, h, delta).expect("limit det");
        assert_close(
            &format!("{name}:det"),
            det,
            case["det"].as_f64().unwrap(),
            1e-11,
            1e-10,
        );
    }
}

#[test]
fn analytic_derivatives_match_independent_richardson_keys() {
    let fixture = load_fit_status_keys();
    let cases = fixture["derivative_cases"]
        .as_array()
        .expect("derivative_cases");
    assert_eq!(cases.len(), 5);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let p_val = &case["parameters"];
        let p = Parameters {
            r: p_val["r"].as_f64().unwrap(),
            alpha: p_val["alpha"].as_f64().unwrap(),
            s: p_val["s"].as_f64().unwrap(),
            beta: p_val["beta"].as_f64().unwrap(),
        };
        let h_val = &case["history"];
        let h = History {
            repeat_purchases: h_val["x"].as_u64().unwrap() as u32,
            last_repeat_age: h_val["tx"].as_f64().unwrap(),
            observed_age: h_val["T"].as_f64().unwrap(),
            weight: 1.0,
        };

        let jet = derivatives::full_row_jet(p, h).expect("full_row_jet");
        assert_close(
            &format!("{name}:value"),
            jet.v,
            case["log_likelihood"].as_f64().unwrap(),
            1e-10,
            1e-10,
        );

        let expected_score = case["score"].as_array().unwrap();
        for (i, exp) in expected_score.iter().enumerate() {
            assert_close(
                &format!("{name}:score[{i}]"),
                jet.g[i],
                exp.as_f64().unwrap(),
                1e-7,
                1e-7,
            );
        }

        let expected_hess = case["hessian"].as_array().unwrap();
        for (i, row) in expected_hess.iter().enumerate() {
            let row = row.as_array().unwrap();
            for (j, exp) in row.iter().enumerate() {
                assert_close(
                    &format!("{name}:hessian[{i}][{j}]"),
                    jet.h[i][j],
                    exp.as_f64().unwrap(),
                    1e-5,
                    1e-5,
                );
            }
        }
    }
}
fn checked_fit_for_errors(model: Option<LimitModel>) -> Fit {
    Fit {
        parameters: Parameters::from_log([0.; 4]),
        log_likelihood: 0.,
        search_log_likelihood: 0.,
        status: match model {
            Some(m) => FitStatus::AtModelLimit(m.limit()),
            None => FitStatus::InteriorMaximum,
        },
        limit_model: model,
        diagnostics: Diagnostics {
            bounds: [crate::Bound::Interior; 4],
            score_max: 0.,
            evaluations: 1,
        },
    }
}

#[test]
fn a_limit_forecast_has_its_own_arithmetic_checks_and_no_shape_sum_cap() {
    use crate::ErrorKind::*;
    let fit = checked_fit_for_errors(Some(LimitModel::CommonPurchaseRate {
        purchase_rate: 2.,
        s: 1.,
        beta: 1.,
    }));
    let row = History::new(10_000, 1., 1.);
    assert!(fit.predict(row, 1.).unwrap().warning.is_some());
    assert!(
        fit.discounted_expected_purchases(row, 1.)
            .unwrap()
            .warning
            .is_some()
    );
    assert_eq!(fit.predict(row, -1.).unwrap_err().kind(), InvalidInput);
    assert_eq!(
        fit.discounted_expected_purchases(row, 0.)
            .unwrap_err()
            .kind(),
        InvalidInput
    );
    assert_eq!(
        fit.discounted_expected_purchases(row, f64::MAX)
            .unwrap_err()
            .kind(),
        InsufficientPrecision
    );
    assert_eq!(
        fit.discounted_expected_purchases(row, f64::from_bits(1))
            .unwrap_err()
            .kind(),
        OutOfRange
    );

    let large = checked_fit_for_errors(Some(LimitModel::CommonPurchaseAndNoDropout {
        purchase_rate: 2.,
    }));
    assert_eq!(
        large.predict(row, f64::MAX).unwrap_err().kind(),
        InsufficientPrecision
    );
}
