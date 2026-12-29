// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

use marketing::ErrorKind;
use marketing::driver::{
    IpaQuadrant, IpaThresholds, MAX_PREDICTORS, MAX_SHAPLEY_PREDICTORS, driver_regression,
    importance_performance, johnson_relative_weights, johnson_relative_weights_from_correlations,
    shapley_r_squared, shapley_r_squared_from_correlations,
};
use serde::Deserialize;

const TOL: f64 = 1e-11;

#[derive(Debug, Deserialize)]
struct FixtureFile {
    schema_version: u32,
    data_cases: Vec<DataCase>,
    correlation_cases: Vec<CorrelationCase>,
}

#[derive(Debug, Deserialize)]
struct DataCase {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    r_xx: Vec<Vec<f64>>,
    r_xy: Vec<f64>,
    regression: FixtureRegression,
    johnson: FixtureJohnson,
    shapley: FixtureShapley,
    ipa_mean: Option<FixtureIpaMean>,
    ipa_explicit: Option<FixtureIpaExplicit>,
}

#[derive(Debug, Deserialize)]
struct CorrelationCase {
    name: String,
    r_xx: Vec<Vec<f64>>,
    r_xy: Vec<f64>,
    johnson: FixtureJohnson,
    shapley: FixtureShapley,
}

#[derive(Debug, Deserialize)]
struct FixtureRegression {
    intercept: f64,
    intercept_std_error: f64,
    intercept_t_stat: f64,
    intercept_p_value: f64,
    coefficients: Vec<f64>,
    std_errors: Vec<f64>,
    t_stats: Vec<f64>,
    p_values: Vec<f64>,
    standardized_betas: Vec<f64>,
    r_squared: f64,
    adjusted_r_squared: f64,
    residual_std_error: f64,
    zero_order_correlations: Vec<f64>,
    partial_correlations: Vec<f64>,
    semipartial_correlations: Vec<f64>,
    vif: Vec<f64>,
    n_obs: usize,
    n_predictors: usize,
    df: usize,
}

#[derive(Debug, Deserialize)]
struct FixtureJohnson {
    raw_weights: Vec<f64>,
    normalized_weights: Vec<f64>,
    r_squared: f64,
    orthogonal_weights: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct FixtureShapley {
    raw_weights: Vec<f64>,
    normalized_weights: Vec<f64>,
    r_squared: f64,
}

#[derive(Debug, Deserialize)]
struct FixtureIpaMean {
    performances: Vec<f64>,
    result: FixtureIpaResult,
}

#[derive(Debug, Deserialize)]
struct FixtureIpaExplicit {
    performances: Vec<f64>,
    importance_threshold: f64,
    performance_threshold: f64,
    result: FixtureIpaResult,
}

#[derive(Debug, Deserialize)]
struct FixtureIpaResult {
    importance_threshold: f64,
    performance_threshold: f64,
    quadrants: Vec<String>,
}

fn load_fixture() -> FixtureFile {
    let raw = include_str!("fixtures/driver_keys.json");
    let parsed: FixtureFile = serde_json::from_str(raw).expect("valid driver_keys.json");
    assert_eq!(parsed.schema_version, 1);
    assert!(!parsed.data_cases.is_empty());
    assert!(!parsed.correlation_cases.is_empty());
    parsed
}

fn assert_close(got: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        got.is_finite() && expected.is_finite(),
        "{label}: non-finite value got={got} expected={expected}"
    );
    let scale = expected.abs().max(1.0);
    let err = (got - expected).abs();
    assert!(
        err <= tol * scale,
        "{label}: got={got:.16e}, expected={expected:.16e}, abs_err={err:.3e}, limit={:.3e}",
        tol * scale
    );
}

fn assert_slice_close(got: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_close(g, e, tol, &format!("{label}[{i}]"));
    }
}

fn parse_quadrant(name: &str) -> IpaQuadrant {
    match name {
        "ConcentrateHere" => IpaQuadrant::ConcentrateHere,
        "KeepUpGoodWork" => IpaQuadrant::KeepUpGoodWork,
        "LowPriority" => IpaQuadrant::LowPriority,
        "PossibleOverkill" => IpaQuadrant::PossibleOverkill,
        other => panic!("unexpected quadrant name: {other}"),
    }
}

#[test]
fn golden_data_cases_match_scipy_reference() {
    let fixture = load_fixture();
    for case in &fixture.data_cases {
        let reg = driver_regression(&case.x, &case.y)
            .unwrap_or_else(|e| panic!("{}: driver_regression failed: {e}", case.name));
        let exp = &case.regression;

        assert_eq!(reg.n_obs, exp.n_obs, "{}: n_obs", case.name);
        assert_eq!(
            reg.n_predictors, exp.n_predictors,
            "{}: n_predictors",
            case.name
        );
        assert_eq!(reg.df, exp.df, "{}: df", case.name);

        assert_close(
            reg.intercept,
            exp.intercept,
            TOL,
            &format!("{}.intercept", case.name),
        );
        assert_close(
            reg.intercept_std_error,
            exp.intercept_std_error,
            TOL,
            &format!("{}.intercept_std_error", case.name),
        );
        assert_close(
            reg.intercept_t_stat,
            exp.intercept_t_stat,
            TOL,
            &format!("{}.intercept_t_stat", case.name),
        );
        assert_close(
            reg.intercept_p_value,
            exp.intercept_p_value,
            TOL,
            &format!("{}.intercept_p_value", case.name),
        );
        assert_slice_close(
            &reg.coefficients,
            &exp.coefficients,
            TOL,
            &format!("{}.coefficients", case.name),
        );
        assert_slice_close(
            &reg.std_errors,
            &exp.std_errors,
            TOL,
            &format!("{}.std_errors", case.name),
        );
        assert_slice_close(
            &reg.t_stats,
            &exp.t_stats,
            TOL,
            &format!("{}.t_stats", case.name),
        );
        assert_slice_close(
            &reg.p_values,
            &exp.p_values,
            TOL,
            &format!("{}.p_values", case.name),
        );
        assert_slice_close(
            &reg.standardized_betas,
            &exp.standardized_betas,
            TOL,
            &format!("{}.standardized_betas", case.name),
        );
        assert_close(
            reg.r_squared,
            exp.r_squared,
            TOL,
            &format!("{}.r_squared", case.name),
        );
        assert_close(
            reg.adjusted_r_squared,
            exp.adjusted_r_squared,
            TOL,
            &format!("{}.adjusted_r_squared", case.name),
        );
        assert_close(
            reg.residual_std_error,
            exp.residual_std_error,
            TOL,
            &format!("{}.residual_std_error", case.name),
        );
        assert_slice_close(
            &reg.zero_order_correlations,
            &exp.zero_order_correlations,
            TOL,
            &format!("{}.zero_order_correlations", case.name),
        );
        assert_slice_close(
            &reg.partial_correlations,
            &exp.partial_correlations,
            TOL,
            &format!("{}.partial_correlations", case.name),
        );
        assert_slice_close(
            &reg.semipartial_correlations,
            &exp.semipartial_correlations,
            TOL,
            &format!("{}.semipartial_correlations", case.name),
        );
        assert_slice_close(&reg.vif, &exp.vif, TOL, &format!("{}.vif", case.name));

        // Johnson relative weights (raw data and correlation-matrix entry points).
        let rw_data = johnson_relative_weights(&case.x, &case.y)
            .unwrap_or_else(|e| panic!("{}: johnson_relative_weights failed: {e}", case.name));
        let rw_corr = johnson_relative_weights_from_correlations(&case.r_xx, &case.r_xy)
            .unwrap_or_else(|e| {
                panic!(
                    "{}: johnson_relative_weights_from_correlations failed: {e}",
                    case.name
                )
            });

        for (tag, rw) in [("data", &rw_data), ("corr", &rw_corr)] {
            assert_slice_close(
                &rw.raw_weights,
                &case.johnson.raw_weights,
                TOL,
                &format!("{}.johnson.{tag}.raw_weights", case.name),
            );
            assert_slice_close(
                &rw.normalized_weights,
                &case.johnson.normalized_weights,
                TOL,
                &format!("{}.johnson.{tag}.normalized_weights", case.name),
            );
            assert_close(
                rw.r_squared,
                case.johnson.r_squared,
                TOL,
                &format!("{}.johnson.{tag}.r_squared", case.name),
            );
            assert_slice_close(
                &rw.orthogonal_weights,
                &case.johnson.orthogonal_weights,
                TOL,
                &format!("{}.johnson.{tag}.orthogonal_weights", case.name),
            );

            // Exact sum invariants.
            let sum_raw: f64 = rw.raw_weights.iter().sum();
            let sum_norm: f64 = rw.normalized_weights.iter().sum();
            let norm_beta_sq: f64 = rw.orthogonal_weights.iter().map(|b| b * b).sum();
            assert_close(
                sum_raw,
                reg.r_squared,
                1e-12,
                &format!("{}.johnson.{tag}.sum_raw_eq_r2", case.name),
            );
            assert_close(
                norm_beta_sq,
                reg.r_squared,
                1e-12,
                &format!("{}.johnson.{tag}.beta_star_sq_eq_r2", case.name),
            );
            if rw.r_squared > 0.0 {
                assert_close(
                    sum_norm,
                    1.0,
                    1e-13,
                    &format!("{}.johnson.{tag}.sum_norm_eq_1", case.name),
                );
            }
        }

        // Exact LMG / Shapley R^2 (raw data and correlation-matrix entry points).
        let lmg_data = shapley_r_squared(&case.x, &case.y)
            .unwrap_or_else(|e| panic!("{}: shapley_r_squared failed: {e}", case.name));
        let lmg_corr =
            shapley_r_squared_from_correlations(&case.r_xx, &case.r_xy).unwrap_or_else(|e| {
                panic!(
                    "{}: shapley_r_squared_from_correlations failed: {e}",
                    case.name
                )
            });

        for (tag, lmg) in [("data", &lmg_data), ("corr", &lmg_corr)] {
            assert_slice_close(
                &lmg.raw_weights,
                &case.shapley.raw_weights,
                TOL,
                &format!("{}.shapley.{tag}.raw_weights", case.name),
            );
            assert_slice_close(
                &lmg.normalized_weights,
                &case.shapley.normalized_weights,
                TOL,
                &format!("{}.shapley.{tag}.normalized_weights", case.name),
            );
            assert_close(
                lmg.r_squared,
                case.shapley.r_squared,
                TOL,
                &format!("{}.shapley.{tag}.r_squared", case.name),
            );
            let sum_lmg: f64 = lmg.raw_weights.iter().sum();
            let sum_norm: f64 = lmg.normalized_weights.iter().sum();
            assert_close(
                sum_lmg,
                reg.r_squared,
                1e-12,
                &format!("{}.shapley.{tag}.sum_raw_eq_r2", case.name),
            );
            if lmg.r_squared > 0.0 {
                assert_close(
                    sum_norm,
                    1.0,
                    1e-13,
                    &format!("{}.shapley.{tag}.sum_norm_eq_1", case.name),
                );
            }
        }

        // Importance-Performance Analysis reference checks when present.
        if let Some(ipa_case) = &case.ipa_mean {
            let weights = if case.name == "orthogonal_p4" {
                &rw_data.normalized_weights
            } else {
                &lmg_data.normalized_weights
            };
            let ipa =
                importance_performance(weights, &ipa_case.performances, &IpaThresholds::means())
                    .unwrap_or_else(|e| panic!("{}: ipa_mean failed: {e}", case.name));
            assert_close(
                ipa.importance_threshold,
                ipa_case.result.importance_threshold,
                TOL,
                &format!("{}.ipa_mean.imp_thresh", case.name),
            );
            assert_close(
                ipa.performance_threshold,
                ipa_case.result.performance_threshold,
                TOL,
                &format!("{}.ipa_mean.perf_thresh", case.name),
            );
            let expected_q: Vec<IpaQuadrant> = ipa_case
                .result
                .quadrants
                .iter()
                .map(|s| parse_quadrant(s))
                .collect();
            let got_q: Vec<IpaQuadrant> = ipa.drivers.iter().map(|d| d.quadrant).collect();
            assert_eq!(got_q, expected_q, "{}: ipa_mean quadrants", case.name);
        }

        if let Some(ipa_case) = &case.ipa_explicit {
            let ipa = importance_performance(
                &rw_data.normalized_weights,
                &ipa_case.performances,
                &IpaThresholds::explicit(
                    ipa_case.importance_threshold,
                    ipa_case.performance_threshold,
                ),
            )
            .unwrap_or_else(|e| panic!("{}: ipa_explicit failed: {e}", case.name));
            assert_close(
                ipa.importance_threshold,
                ipa_case.result.importance_threshold,
                TOL,
                &format!("{}.ipa_explicit.imp_thresh", case.name),
            );
            assert_close(
                ipa.performance_threshold,
                ipa_case.result.performance_threshold,
                TOL,
                &format!("{}.ipa_explicit.perf_thresh", case.name),
            );
            let expected_q: Vec<IpaQuadrant> = ipa_case
                .result
                .quadrants
                .iter()
                .map(|s| parse_quadrant(s))
                .collect();
            let got_q: Vec<IpaQuadrant> = ipa.drivers.iter().map(|d| d.quadrant).collect();
            assert_eq!(got_q, expected_q, "{}: ipa_explicit quadrants", case.name);
        }
    }
}

#[test]
fn golden_correlation_cases_match_scipy_reference() {
    let fixture = load_fixture();
    for case in &fixture.correlation_cases {
        let rw = johnson_relative_weights_from_correlations(&case.r_xx, &case.r_xy)
            .unwrap_or_else(|e| panic!("{}: johnson failed: {e}", case.name));
        let lmg = shapley_r_squared_from_correlations(&case.r_xx, &case.r_xy)
            .unwrap_or_else(|e| panic!("{}: shapley failed: {e}", case.name));

        assert_slice_close(
            &rw.raw_weights,
            &case.johnson.raw_weights,
            TOL,
            &format!("{}.johnson.raw_weights", case.name),
        );
        assert_slice_close(
            &rw.normalized_weights,
            &case.johnson.normalized_weights,
            TOL,
            &format!("{}.johnson.normalized_weights", case.name),
        );
        assert_close(
            rw.r_squared,
            case.johnson.r_squared,
            TOL,
            &format!("{}.johnson.r_squared", case.name),
        );
        assert_slice_close(
            &rw.orthogonal_weights,
            &case.johnson.orthogonal_weights,
            TOL,
            &format!("{}.johnson.orthogonal_weights", case.name),
        );

        assert_slice_close(
            &lmg.raw_weights,
            &case.shapley.raw_weights,
            TOL,
            &format!("{}.shapley.raw_weights", case.name),
        );
        assert_slice_close(
            &lmg.normalized_weights,
            &case.shapley.normalized_weights,
            TOL,
            &format!("{}.shapley.normalized_weights", case.name),
        );
        assert_close(
            lmg.r_squared,
            case.shapley.r_squared,
            TOL,
            &format!("{}.shapley.r_squared", case.name),
        );

        if case.name == "zero_r2_p3" {
            assert_eq!(rw.r_squared, 0.0);
            assert_eq!(lmg.r_squared, 0.0);
            assert!(rw.normalized_weights.iter().all(|&v| v == 0.0));
            assert!(lmg.normalized_weights.iter().all(|&v| v == 0.0));
        }
    }
}

#[test]
fn orthogonal_predictors_give_exact_equality_of_johnson_lmg_and_r_squared() {
    let fixture = load_fixture();
    let ortho = fixture
        .data_cases
        .iter()
        .find(|c| c.name == "orthogonal_p4")
        .expect("orthogonal_p4 fixture");

    let reg = driver_regression(&ortho.x, &ortho.y).unwrap();
    let rw = johnson_relative_weights(&ortho.x, &ortho.y).unwrap();
    let lmg = shapley_r_squared(&ortho.x, &ortho.y).unwrap();

    for j in 0..reg.n_predictors {
        let r_sq_j = reg.zero_order_correlations[j] * reg.zero_order_correlations[j];
        assert_close(reg.vif[j], 1.0, 1e-13, &format!("ortho.vif[{j}]"));
        assert_close(
            reg.standardized_betas[j],
            reg.zero_order_correlations[j],
            1e-13,
            &format!("ortho.beta_std_eq_r[{j}]"),
        );
        assert_close(
            reg.semipartial_correlations[j],
            reg.zero_order_correlations[j],
            1e-13,
            &format!("ortho.sr_eq_r[{j}]"),
        );
        assert_close(
            rw.raw_weights[j],
            r_sq_j,
            1e-13,
            &format!("ortho.johnson_eq_r2[{j}]"),
        );
        assert_close(
            lmg.raw_weights[j],
            r_sq_j,
            1e-13,
            &format!("ortho.lmg_eq_r2[{j}]"),
        );
        assert_close(
            rw.raw_weights[j],
            lmg.raw_weights[j],
            1e-13,
            &format!("ortho.johnson_eq_lmg[{j}]"),
        );
    }
}

#[test]
fn shift_and_scale_invariance_holds_to_tight_tolerance() {
    let fixture = load_fixture();
    let base = fixture
        .data_cases
        .iter()
        .find(|c| c.name == "correlated_p4")
        .expect("correlated_p4 fixture");

    let reg0 = driver_regression(&base.x, &base.y).unwrap();
    let rw0 = johnson_relative_weights(&base.x, &base.y).unwrap();
    let lmg0 = shapley_r_squared(&base.x, &base.y).unwrap();

    // Apply shifts and wide positive/negative scales to X and positive shift/scale to y.
    // Max shift/variation ratio is 1e4 / 1e-1 = 1e5, keeping >= 10 digits in binary64 inputs.
    // Extreme 1e8 + 1e-3 * x offsets are additionally verified to < 1e-11 against SciPy in
    // `shifted_scaled_p3`.
    let shifts = [1.0e4, -2.5e4, 5.0e3, -8.0e3];
    let scales = [1.0e-1, 2.5e2, -4.0e-1, 7.5e1];
    let y_shift = 3.0e3;
    let y_scale = 12.5;

    let x_t: Vec<Vec<f64>> = base
        .x
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(j, &v)| shifts[j] + scales[j] * v)
                .collect()
        })
        .collect();
    let y_t: Vec<f64> = base.y.iter().map(|&v| y_shift + y_scale * v).collect();

    let reg1 = driver_regression(&x_t, &y_t).unwrap();
    let rw1 = johnson_relative_weights(&x_t, &y_t).unwrap();
    let lmg1 = shapley_r_squared(&x_t, &y_t).unwrap();

    assert_close(reg1.r_squared, reg0.r_squared, 1e-10, "shift_scale.r2");
    assert_close(
        reg1.adjusted_r_squared,
        reg0.adjusted_r_squared,
        1e-10,
        "shift_scale.adj_r2",
    );
    assert_slice_close(&reg1.vif, &reg0.vif, 1e-10, "shift_scale.vif");
    assert_slice_close(
        &reg1.p_values,
        &reg0.p_values,
        1e-10,
        "shift_scale.p_values",
    );
    assert_slice_close(
        &rw1.raw_weights,
        &rw0.raw_weights,
        1e-10,
        "shift_scale.johnson.raw",
    );
    assert_slice_close(
        &rw1.normalized_weights,
        &rw0.normalized_weights,
        1e-10,
        "shift_scale.johnson.norm",
    );
    assert_slice_close(
        &lmg1.raw_weights,
        &lmg0.raw_weights,
        1e-10,
        "shift_scale.shapley.raw",
    );
    assert_slice_close(
        &lmg1.normalized_weights,
        &lmg0.normalized_weights,
        1e-10,
        "shift_scale.shapley.norm",
    );

    for (j, &scale) in scales.iter().enumerate() {
        let sign = scale.signum();
        assert_close(
            reg1.standardized_betas[j],
            sign * reg0.standardized_betas[j],
            1e-10,
            &format!("shift_scale.beta_std[{j}]"),
        );
        assert_close(
            reg1.zero_order_correlations[j],
            sign * reg0.zero_order_correlations[j],
            1e-10,
            &format!("shift_scale.r[{j}]"),
        );
        assert_close(
            reg1.partial_correlations[j],
            sign * reg0.partial_correlations[j],
            1e-10,
            &format!("shift_scale.pr[{j}]"),
        );
        assert_close(
            reg1.semipartial_correlations[j],
            sign * reg0.semipartial_correlations[j],
            1e-10,
            &format!("shift_scale.sr[{j}]"),
        );
        assert_close(
            reg1.coefficients[j],
            reg0.coefficients[j] * (y_scale / scale),
            1e-10,
            &format!("shift_scale.coef[{j}]"),
        );
    }

    // Pure wide scaling (12 orders of magnitude across columns) preserves 1e-12 invariance.
    let wide_scales = [1.0e-6, 1.0e6, -1.0e-4, 1.0e5];
    let x_s: Vec<Vec<f64>> = base
        .x
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(j, &v)| wide_scales[j] * v)
                .collect()
        })
        .collect();
    let y_s: Vec<f64> = base.y.iter().map(|&v| 1.0e-5 * v).collect();
    let reg_s = driver_regression(&x_s, &y_s).unwrap();
    let rw_s = johnson_relative_weights(&x_s, &y_s).unwrap();
    let lmg_s = shapley_r_squared(&x_s, &y_s).unwrap();
    assert_close(reg_s.r_squared, reg0.r_squared, 1e-12, "wide_scale.r2");
    assert_slice_close(&reg_s.vif, &reg0.vif, 1e-12, "wide_scale.vif");
    assert_slice_close(&rw_s.raw_weights, &rw0.raw_weights, 1e-12, "wide_scale.rw");
    assert_slice_close(
        &lmg_s.raw_weights,
        &lmg0.raw_weights,
        1e-12,
        "wide_scale.lmg",
    );
}

#[test]
fn shapley_handles_max_predictors_boundary() {
    // Toeplitz SPD correlation matrix at MAX_SHAPLEY_PREDICTORS.
    let p = MAX_SHAPLEY_PREDICTORS;
    let mut r_xx = vec![vec![0.0_f64; p]; p];
    for (i, row) in r_xx.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let diff = i.abs_diff(j) as i32;
            *cell = 0.35_f64.powi(diff);
        }
    }
    let r_xy: Vec<f64> = (0..p).map(|j| 0.05 * ((j % 4) as f64 + 1.0)).collect();

    let lmg = shapley_r_squared_from_correlations(&r_xx, &r_xy).unwrap();
    let rw = johnson_relative_weights_from_correlations(&r_xx, &r_xy).unwrap();

    assert_eq!(lmg.raw_weights.len(), p);
    assert_close(
        lmg.r_squared,
        rw.r_squared,
        1e-12,
        "max_predictors.r2_match",
    );
    let sum_lmg: f64 = lmg.raw_weights.iter().sum();
    let sum_norm: f64 = lmg.normalized_weights.iter().sum();
    assert_close(sum_lmg, lmg.r_squared, 1e-12, "max_predictors.lmg_sum");
    assert_close(sum_norm, 1.0, 1e-12, "max_predictors.lmg_norm_sum");
}

#[test]
fn noiseless_exact_fit_produces_well_defined_diagnostics() {
    let x = [
        [1.0, 2.0],
        [2.0, 1.0],
        [3.0, 4.0],
        [4.0, 3.0],
        [5.0, 6.0],
        [6.0, 5.0],
    ];
    let y: Vec<f64> = x.iter().map(|r| 2.0 + 3.0 * r[0] - 1.5 * r[1]).collect();

    let reg = driver_regression(&x, &y).unwrap();
    assert_close(reg.intercept, 2.0, 1e-12, "noiseless.intercept");
    assert_close(reg.coefficients[0], 3.0, 1e-12, "noiseless.b0");
    assert_close(reg.coefficients[1], -1.5, 1e-12, "noiseless.b1");
    assert_close(reg.r_squared, 1.0, 1e-13, "noiseless.r2");
    assert_close(reg.adjusted_r_squared, 1.0, 1e-13, "noiseless.adj_r2");
    assert!(reg.p_values[0] < 1e-12);
    assert!(reg.p_values[1] < 1e-12);
    assert_close(reg.partial_correlations[0], 1.0, 1e-12, "noiseless.pr0");
    assert_close(reg.partial_correlations[1], -1.0, 1e-12, "noiseless.pr1");
}

#[test]
fn ipa_boundary_and_mixed_threshold_behavior() {
    let imp = [0.25, 0.25, 0.25, 0.25];
    let perf = [3.0, 4.0, 2.0, 5.0];
    // Mean importance is 0.25 (all >= 0.25), mean performance is 3.5.
    let ipa = importance_performance(&imp, &perf, &IpaThresholds::means()).unwrap();
    assert_close(ipa.importance_threshold, 0.25, 1e-15, "ipa.mean_imp");
    assert_close(ipa.performance_threshold, 3.5, 1e-15, "ipa.mean_perf");
    assert_eq!(ipa.drivers[0].quadrant, IpaQuadrant::ConcentrateHere);
    assert_eq!(ipa.drivers[1].quadrant, IpaQuadrant::KeepUpGoodWork);
    assert_eq!(ipa.drivers[2].quadrant, IpaQuadrant::ConcentrateHere);
    assert_eq!(ipa.drivers[3].quadrant, IpaQuadrant::KeepUpGoodWork);

    // Mixed: explicit importance cutoff 0.30, mean performance cutoff 3.5.
    let mixed = IpaThresholds {
        importance: Some(0.30),
        performance: None,
    };
    let ipa2 = importance_performance(&[0.40, 0.40, 0.10, 0.10], &perf, &mixed).unwrap();
    assert_eq!(ipa2.drivers[0].quadrant, IpaQuadrant::ConcentrateHere);
    assert_eq!(ipa2.drivers[1].quadrant, IpaQuadrant::KeepUpGoodWork);
    assert_eq!(ipa2.drivers[2].quadrant, IpaQuadrant::LowPriority);
    assert_eq!(ipa2.drivers[3].quadrant, IpaQuadrant::PossibleOverkill);

    // Extreme magnitudes near f64::MAX must compute the mean threshold without overflowing.
    let big_imp = [1e308, 0.0, 1e308, 0.0];
    let big_perf = [0.0, 1e308, 1e308, 0.0];
    let ipa_big = importance_performance(&big_imp, &big_perf, &IpaThresholds::means()).unwrap();
    assert_close(ipa_big.importance_threshold, 5e307, 1e-14, "ipa.big_imp");
    assert_close(ipa_big.performance_threshold, 5e307, 1e-14, "ipa.big_perf");
    assert_eq!(ipa_big.drivers[0].quadrant, IpaQuadrant::ConcentrateHere);
    assert_eq!(ipa_big.drivers[1].quadrant, IpaQuadrant::PossibleOverkill);
    assert_eq!(ipa_big.drivers[2].quadrant, IpaQuadrant::KeepUpGoodWork);
    assert_eq!(ipa_big.drivers[3].quadrant, IpaQuadrant::LowPriority);
}

#[test]
fn highly_correlated_noiseless_raw_data_succeeds_for_johnson_and_shapley() {
    // Construct valid raw observations with predictor correlation 1 - eps (cond_1 ~ 2/eps)
    // and noiseless outcome aligned with the small-eigenvalue direction (x_1 - x_0).
    let u = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
    let v = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];

    for eps in [1e-8_f64, 1e-9_f64] {
        let c = 1.0 - eps;
        let s = (2.0 * eps - eps * eps).sqrt();
        let scale_y = (2.0 * eps).sqrt();

        let mut x = Vec::with_capacity(8);
        let mut y = Vec::with_capacity(8);
        for i in 0..8 {
            let x0 = u[i];
            let x1 = c * u[i] + s * v[i];
            x.push([x0, x1]);
            y.push((x1 - x0) / scale_y);
        }

        let reg = driver_regression(&x, &y).unwrap();
        let rw = johnson_relative_weights(&x, &y).unwrap();
        let lmg = shapley_r_squared(&x, &y).unwrap();

        assert_close(reg.r_squared, 1.0, 1e-11, "high_cond.reg.r2");
        assert!(
            rw.r_squared >= 1.0 - 1e-5 && rw.r_squared <= 1.0,
            "high_cond eps={eps}: rw.r_squared={} out of [1-1e-5, 1]",
            rw.r_squared
        );
        assert!(
            lmg.r_squared >= 1.0 - 1e-5 && lmg.r_squared <= 1.0,
            "high_cond eps={eps}: lmg.r_squared={} out of [1-1e-5, 1]",
            lmg.r_squared
        );

        let rw_sum: f64 = rw.raw_weights.iter().sum();
        let rw_norm_sum: f64 = rw.normalized_weights.iter().sum();
        let beta_star_sq: f64 = rw.orthogonal_weights.iter().map(|b| b * b).sum();
        assert_close(rw_sum, rw.r_squared, 1e-12, "high_cond.rw.sum");
        assert_close(rw_norm_sum, 1.0, 1e-12, "high_cond.rw.norm_sum");
        assert_close(beta_star_sq, rw.r_squared, 1e-12, "high_cond.rw.beta_sq");

        let lmg_sum: f64 = lmg.raw_weights.iter().sum();
        let lmg_norm_sum: f64 = lmg.normalized_weights.iter().sum();
        assert_close(lmg_sum, lmg.r_squared, 1e-12, "high_cond.lmg.sum");
        assert_close(lmg_norm_sum, 1.0, 1e-12, "high_cond.lmg.norm_sum");
    }
}

#[test]
fn extreme_opposite_scales_preserve_t_stats_p_values_and_intercept() {
    // Non-zero means on predictors and outcome so intercept and intercept_t_stat are non-trivial.
    let base_x = [
        [2.0, 5.0],
        [3.0, 4.0],
        [4.0, 7.0],
        [5.0, 6.0],
        [6.0, 9.0],
        [7.0, 8.0],
        [8.0, 11.0],
        [9.0, 10.0],
    ];
    let base_y = [7.1, 7.8, 12.2, 12.9, 17.0, 18.1, 22.3, 22.8];

    let reg_base = driver_regression(&base_x, &base_y).unwrap();

    // Scale X up by 1e165 and y down by 1e-165 so y_norm / x_norm = O(1e-330) underflows f64.
    let sx = 1e165_f64;
    let sy = 1e-165_f64;
    let ext_x: Vec<[f64; 2]> = base_x.iter().map(|r| [r[0] * sx, r[1] * sx]).collect();
    let ext_y: Vec<f64> = base_y.iter().map(|&v| v * sy).collect();

    let reg_ext = driver_regression(&ext_x, &ext_y).unwrap();

    assert_slice_close(&reg_ext.t_stats, &reg_base.t_stats, 1e-12, "ext_scale.t");
    assert_slice_close(&reg_ext.p_values, &reg_base.p_values, 1e-12, "ext_scale.p");
    assert_slice_close(
        &reg_ext.standardized_betas,
        &reg_base.standardized_betas,
        1e-12,
        "ext_scale.beta_std",
    );
    assert_slice_close(&reg_ext.vif, &reg_base.vif, 1e-12, "ext_scale.vif");
    assert_close(reg_ext.r_squared, reg_base.r_squared, 1e-12, "ext_scale.r2");
    assert_close(
        reg_ext.intercept_t_stat,
        reg_base.intercept_t_stat,
        1e-12,
        "ext_scale.intercept_t",
    );
    assert_close(
        reg_ext.intercept_p_value,
        reg_base.intercept_p_value,
        1e-12,
        "ext_scale.intercept_p",
    );
    let expected_intercept = reg_base.intercept * sy;
    let rel_err = (reg_ext.intercept - expected_intercept).abs() / expected_intercept.abs();
    assert!(
        rel_err < 1e-12,
        "ext_scale.intercept relative error {rel_err:.3e} >= 1e-12 (got={:.16e}, expected={:.16e})",
        reg_ext.intercept,
        expected_intercept
    );
}

#[test]
fn refusals_for_invalid_collinear_constant_and_over_limit_inputs() {
    // 1. Collinear predictors: x_2 = 2 * x_0 - 3 * x_1.
    let x_collinear = [
        [1.0, 2.0, -4.0],
        [2.0, 1.0, 1.0],
        [3.0, 5.0, -9.0],
        [4.0, 2.0, 2.0],
        [5.0, 4.0, -2.0],
        [6.0, 3.0, 3.0],
    ];
    let y_collinear = [1.0, 2.5, 3.2, 4.8, 5.1, 6.7];
    assert_eq!(
        driver_regression(&x_collinear, &y_collinear)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        johnson_relative_weights(&x_collinear, &y_collinear)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        shapley_r_squared(&x_collinear, &y_collinear)
            .unwrap_err()
            .kind(),
        ErrorKind::NotIdentified
    );

    // 2. Near-collinear ill-conditioned R_{XX} exceeding condition 1e10.
    let eps = 1e-11;
    let r_ill = [[1.0, 1.0 - eps], [1.0 - eps, 1.0]];
    let err_j = johnson_relative_weights_from_correlations(&r_ill, &[0.5, 0.5]).unwrap_err();
    assert!(
        matches!(
            err_j.kind(),
            ErrorKind::InsufficientPrecision | ErrorKind::NotIdentified
        ),
        "unexpected kind: {:?}",
        err_j.kind()
    );

    // 3. Constant y.
    let x_ok = [[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0], [5.0, 6.0]];
    let y_const = [4.0; 5];
    assert_eq!(
        driver_regression(&x_ok, &y_const).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        johnson_relative_weights(&x_ok, &y_const)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        shapley_r_squared(&x_ok, &y_const).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // 4. Constant x_j.
    let x_const_col = [[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0], [5.0, 5.0]];
    let y_ok = [1.0, 2.1, 2.9, 4.2, 5.0];
    assert_eq!(
        driver_regression(&x_const_col, &y_ok).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        johnson_relative_weights(&x_const_col, &y_ok)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        shapley_r_squared(&x_const_col, &y_ok).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // 5. Insufficient observations n <= p + 1.
    let x_short = [
        [1.0, 2.0, 3.0],
        [2.0, 1.0, 4.0],
        [3.0, 4.0, 1.0],
        [4.0, 3.0, 2.0],
    ];
    let y_short = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(
        driver_regression(&x_short, &y_short).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        johnson_relative_weights(&x_short, &y_short)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        shapley_r_squared(&x_short, &y_short).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // 6. p > MAX_SHAPLEY_PREDICTORS -> WorkLimit.
    let p_over_shapley = MAX_SHAPLEY_PREDICTORS + 1;
    let mut r_over_limit = vec![vec![0.0_f64; p_over_shapley]; p_over_shapley];
    for (i, row) in r_over_limit.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let r_xy_over_limit = vec![0.1; p_over_shapley];
    assert_eq!(
        shapley_r_squared_from_correlations(&r_over_limit, &r_xy_over_limit)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    let x_over_limit = vec![vec![1.0; p_over_shapley]; p_over_shapley + 3];
    let y_over_limit: Vec<f64> = (0..(p_over_shapley + 3)).map(|i| i as f64).collect();
    assert_eq!(
        shapley_r_squared(&x_over_limit, &y_over_limit)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );

    // 7. p > MAX_PREDICTORS (65) -> WorkLimit.
    let p_over_max = MAX_PREDICTORS + 1;
    let mut r_65 = vec![vec![0.0_f64; p_over_max]; p_over_max];
    for (i, row) in r_65.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let r_xy_65 = vec![0.05; p_over_max];
    assert_eq!(
        johnson_relative_weights_from_correlations(&r_65, &r_xy_65)
            .unwrap_err()
            .kind(),
        ErrorKind::WorkLimit
    );
    let x_65 = vec![vec![1.0; p_over_max]; p_over_max + 3];
    let y_65: Vec<f64> = (0..(p_over_max + 3)).map(|i| i as f64).collect();
    assert_eq!(
        driver_regression(&x_65, &y_65).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );

    // 8. Invalid correlation matrix inputs (non-unit diagonal, asymmetric, out-of-range, impossible R^2 > 1).
    assert_eq!(
        johnson_relative_weights_from_correlations(&[[0.9, 0.0], [0.0, 1.0]], &[0.2, 0.2])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        johnson_relative_weights_from_correlations(&[[1.0, 0.3], [0.5, 1.0]], &[0.2, 0.2])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    // Slightly asymmetric off-diagonal entries whose average is 1.0, but one entry exceeds 1.0.
    assert_eq!(
        johnson_relative_weights_from_correlations(
            &[[1.0, 1.0 + 4e-10], [1.0 - 4e-10, 1.0]],
            &[0.2, 0.2]
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        johnson_relative_weights_from_correlations(&[[1.0, 0.9], [0.9, 1.0]], &[0.9, -0.9])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        shapley_r_squared_from_correlations(&[[1.0, 0.9], [0.9, 1.0]], &[0.9, -0.9])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // 9. Ragged, empty, mismatched, and non-finite inputs.
    let empty: Vec<Vec<f64>> = vec![];
    assert_eq!(
        driver_regression(&empty, &[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let ragged = vec![vec![1.0, 2.0], vec![3.0], vec![4.0, 5.0], vec![6.0, 7.0]];
    assert_eq!(
        driver_regression(&ragged, &[1.0, 2.0, 3.0, 4.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        driver_regression(&x_ok, &[1.0, f64::NAN, 3.0, 4.0, 5.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // 10. IPA refusals.
    assert_eq!(
        importance_performance(&[], &[], &IpaThresholds::means())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        importance_performance(&[0.5, 0.5], &[3.0], &IpaThresholds::means())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        importance_performance(&[0.5, f64::NAN], &[3.0, 4.0], &IpaThresholds::means())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        importance_performance(
            &[0.5, 0.5],
            &[3.0, 4.0],
            &IpaThresholds::explicit(f64::INFINITY, 3.5),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trips_preserve_driver_types() {
    use marketing::driver::{
        DriverRegression, ImportancePerformanceAnalysis, RelativeWeights, ShapleyDecomposition,
    };

    let fixture = load_fixture();
    let case = fixture
        .data_cases
        .iter()
        .find(|c| c.name == "correlated_p4")
        .expect("correlated_p4");

    let reg = driver_regression(&case.x, &case.y).unwrap();
    let rw = johnson_relative_weights(&case.x, &case.y).unwrap();
    let lmg = shapley_r_squared(&case.x, &case.y).unwrap();
    let thresh = IpaThresholds::explicit(0.25, 3.5);
    let ipa =
        importance_performance(&rw.normalized_weights, &[3.1, 4.3, 2.9, 4.5], &thresh).unwrap();

    let reg_rt: DriverRegression =
        serde_json::from_str(&serde_json::to_string(&reg).unwrap()).unwrap();
    assert_eq!(reg_rt, reg);

    let rw_rt: RelativeWeights =
        serde_json::from_str(&serde_json::to_string(&rw).unwrap()).unwrap();
    assert_eq!(rw_rt, rw);

    let lmg_rt: ShapleyDecomposition =
        serde_json::from_str(&serde_json::to_string(&lmg).unwrap()).unwrap();
    assert_eq!(lmg_rt, lmg);

    let thresh_rt: IpaThresholds =
        serde_json::from_str(&serde_json::to_string(&thresh).unwrap()).unwrap();
    assert_eq!(thresh_rt, thresh);

    let ipa_rt: ImportancePerformanceAnalysis =
        serde_json::from_str(&serde_json::to_string(&ipa).unwrap()).unwrap();
    assert_eq!(ipa_rt, ipa);
}

mod numerical_boundaries {
    use marketing::driver::{
        driver_regression, johnson_relative_weights, shapley_r_squared,
        shapley_r_squared_from_correlations,
    };

    fn exact_linear_high_condition() -> (Vec<[f64; 2]>, Vec<f64>) {
        let u = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
        let v = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
        let eps = 1e-9_f64;
        let c = 1.0 - eps;
        let s = (2.0 * eps - eps * eps).sqrt();
        let scale_y = (2.0 * eps).sqrt();
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..8 {
            let x0 = u[i];
            let x1 = c * u[i] + s * v[i];
            x.push([x0, x1]);
            y.push((x1 - x0) / scale_y);
        }
        (x, y)
    }

    #[test]

    fn johnson_and_shapley_r_squared_match_exact_fit_at_condition_2e9() {
        let (x, y) = exact_linear_high_condition();
        let reg = driver_regression(&x, &y).unwrap();
        let rw = johnson_relative_weights(&x, &y).unwrap();
        let lmg = shapley_r_squared(&x, &y).unwrap();
        assert!(
            (reg.r_squared - 1.0).abs() <= 1e-12,
            "regression R^2 {}",
            reg.r_squared
        );
        assert!(
            (rw.r_squared - 1.0).abs() <= 1e-9,
            "Johnson R^2 {:.17e}, exact 1",
            rw.r_squared
        );
        assert!(
            (lmg.r_squared - 1.0).abs() <= 1e-9,
            "LMG R^2 {:.17e}, exact 1",
            lmg.r_squared
        );
    }

    #[test]

    fn johnson_r_squared_is_scale_free_for_subnormal_predictors() {
        let x = [
            [1.0, 2.0, 5.0],
            [2.0, 1.0, 4.0],
            [3.0, 4.0, 3.0],
            [4.0, 3.0, 6.0],
            [5.0, 6.0, 2.0],
            [6.0, 5.0, 5.0],
            [7.0, 8.0, 1.0],
            [8.0, 7.0, 4.0],
        ];
        let y = [4.5, 4.0, 8.2, 8.8, 12.1, 13.0, 16.4, 16.9];
        let xs: Vec<[f64; 3]> = x
            .iter()
            .map(|r| [r[0] * 5e-324, r[1] * 5e-324, r[2] * 5e-324])
            .collect();
        let expected = 0.999_691_890_655_072_4;

        if let Ok(rw) = johnson_relative_weights(&xs, &y) {
            assert!(
                (rw.r_squared - expected).abs() <= 1e-9,
                "Johnson R^2 {:.17e}, exact {expected}",
                rw.r_squared
            );
        }
        if let Ok(s) = shapley_r_squared(&xs, &y) {
            assert!(
                (s.r_squared - expected).abs() <= 1e-9,
                "LMG R^2 {:.17e}, exact {expected}",
                s.r_squared
            );
        }
    }

    #[test]

    fn regression_r_squared_is_scale_free_for_subnormal_outcome() {
        let x = [
            [1.0, 2.0, 5.0],
            [2.0, 1.0, 4.0],
            [3.0, 4.0, 3.0],
            [4.0, 3.0, 6.0],
            [5.0, 6.0, 2.0],
            [6.0, 5.0, 5.0],
            [7.0, 8.0, 1.0],
            [8.0, 7.0, 4.0],
        ];
        let y: Vec<f64> = (0..8).map(|i| (i % 3) as f64 * 5e-324).collect();
        let expected = 0.055_944_055_944_055_944;
        if let Ok(reg) = driver_regression(&x, &y) {
            assert!(
                (reg.r_squared - expected).abs() <= 1e-9,
                "regression R^2 {:.17e}, exact {expected}",
                reg.r_squared
            );
        }
        if let Ok(rw) = johnson_relative_weights(&x, &y) {
            assert!(
                (rw.r_squared - expected).abs() <= 1e-9,
                "Johnson R^2 {:.17e}, exact {expected}",
                rw.r_squared
            );
        }
    }

    #[test]

    fn shapley_accepts_seventeen_predictors() {
        let p = 17;
        let r_xx: Vec<Vec<f64>> = (0..p)
            .map(|i| (0..p).map(|j| if i == j { 1.0 } else { 0.2 }).collect())
            .collect();
        let r_xy = vec![0.1; p];
        let lmg = shapley_r_squared_from_correlations(&r_xx, &r_xy)
            .expect("17 predictors should be decomposed");
        assert!((lmg.r_squared - 0.17 / 4.2).abs() <= 1e-14);
        for w in &lmg.raw_weights {
            assert!((w - 0.002_380_952_380_952_381).abs() <= 1e-15, "LMG {w}");
        }
    }
    #[test]
    fn driver_exact_fit_intercept_not_significant() {
        let x: Vec<[f64; 1]> = (0..8).map(|v| [f64::from(v)]).collect();
        let y: Vec<f64> = (0..8).map(|v| 3.0 * f64::from(v)).collect();
        if let Ok(r) = driver_regression(&x, &y) {
            assert!(
                r.intercept_p_value > 0.05,
                "intercept t = {:e}, p = {:e} on an exact fit with true intercept 0",
                r.intercept_t_stat,
                r.intercept_p_value
            );
        }
    }

    #[test]
    fn exact_and_noisy_intercepts_are_distinct() {
        let x = [[0.0], [1.0], [2.0], [3.0]];
        let fit = driver_regression(&x, &[0.0, 3.0, 6.0, 9.0]).unwrap();
        assert_eq!(fit.intercept_p_value, 1.0);
        assert!(
            driver_regression(&x, &[1.0, 4.0, 7.0, 10.0001])
                .unwrap()
                .intercept_p_value
                < 0.05
        );
        assert_eq!(
            driver_regression(&x, &[0.0, 5e-324, 0.0, 5e-324])
                .unwrap_err()
                .kind(),
            marketing::ErrorKind::BelowNormal
        );
    }
}

#[test]
fn ipa_checks_the_span_only_when_it_computes_a_mean() {
    let tiny = [1e-310, 2e-310];
    let regular = [3., 4.];
    for (x, y) in [(tiny, regular), (regular, tiny)] {
        assert_eq!(
            importance_performance(&x, &y, &IpaThresholds::means())
                .unwrap_err()
                .kind(),
            ErrorKind::BelowNormal
        );
    }
    let cutoffs = IpaThresholds::explicit(1.5e-310, 1.5e-310);
    let result = importance_performance(&tiny, &tiny, &cutoffs).unwrap();
    assert_eq!(result.drivers[0].quadrant, IpaQuadrant::LowPriority);
    assert_eq!(result.drivers[1].quadrant, IpaQuadrant::KeepUpGoodWork);
    let constant = [1e-310; 2];
    let result = importance_performance(&constant, &regular, &IpaThresholds::means()).unwrap();
    assert_eq!(result.importance_threshold, constant[0]);
}

#[test]
fn shapley_shares_match_exact_fractions_over_all_orders() {
    // Correlations chosen for this test. The answers are the mean increase in R squared over the
    // six orders of three predictors, worked out in exact fractions.
    let r_xx = [[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]];
    let r_xy = [0.4, 0.35, 0.5];
    let got = shapley_r_squared_from_correlations(&r_xx, &r_xy).unwrap();
    let shares = [
        1_113_040_891. / 3_767_293_530.,
        1_319_832_347. / 7_534_587_060.,
        3_988_672_931. / 7_534_587_060.,
    ];
    assert_slice_close(&got.normalized_weights, &shares, 1e-14, "shares");
    assert_close(got.r_squared, 13_939. / 34_880., 1e-14, "r_squared");
}
