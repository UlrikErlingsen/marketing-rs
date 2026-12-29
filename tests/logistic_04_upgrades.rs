// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//! Integration and golden-key tests for the logistic regression 0.4.0 upgrades:
//! - Internal column centering and RMS scaling, with answers mapped back to the caller's units;
//! - Event-count, EPV, and binary 2x2 sparse-cell diagnostics;
//! - Firth-type Jeffreys-prior penalized logistic regression and profile penalized
//!   likelihood-ratio tests, as `marketing::logistic` defines them.

use marketing::ErrorKind;
use marketing::logistic::{
    self, Column, Data, Prepared, SPARSE_CELL_THRESHOLD, check_separation, event_counts,
    firth_profile_lr, fit, fit_firth,
};
use serde_json::Value;

fn load_keys() -> Value {
    serde_json::from_str(include_str!("fixtures/logistic_upgrades_keys.json")).unwrap()
}

fn parse_design_and_outcomes(case: &Value) -> Prepared {
    let terms: Vec<String> = case["terms"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let design: Vec<Vec<f64>> = case["design"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect()
        })
        .collect();
    let outcomes: Vec<bool> = case["outcomes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_bool().unwrap())
        .collect();
    Prepared::from_design(design, terms, outcomes).unwrap()
}

fn assert_rel_or_abs(got: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (got - expected).abs();
    let limit = abs_tol.max(rel_tol * expected.abs());
    assert!(
        diff <= limit,
        "{label}: got {got:.17e}, expected {expected:.17e}, diff {diff:.3e} > limit {limit:.3e}"
    );
}

#[test]
fn shifted_and_extreme_scale_mle_match_high_precision_keys() {
    let keys = load_keys();
    let cases = keys["mle_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 5);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let prepared = parse_design_and_outcomes(case);
        let fitted = fit(&prepared).unwrap_or_else(|e| panic!("{name}: fit failed: {e}"));
        assert!(fitted.converged, "{name}: expected converged");

        let expected = &case["expected"];
        let exp_b = expected["coefficients"].as_array().unwrap();
        let exp_se = expected["std_errors"].as_array().unwrap();
        let exp_ll = expected["log_likelihood"].as_f64().unwrap();

        assert_eq!(fitted.coefficients.len(), exp_b.len(), "{name}");
        for (i, c) in fitted.coefficients.iter().enumerate() {
            let b_ref = exp_b[i].as_f64().unwrap();
            let se_ref = exp_se[i].as_f64().unwrap();
            let err_in_se = (c.coefficient - b_ref).abs() / se_ref;
            assert!(
                err_in_se < 1e-10,
                "{name} coef[{i}] ({}) off by {err_in_se:.3e} SEs (got {:.17e}, ref {:.17e})",
                c.term,
                c.coefficient,
                b_ref
            );
            assert_rel_or_abs(
                c.std_error,
                se_ref,
                1e-10,
                0.0,
                &format!("{name} se[{i}] ({})", c.term),
            );
        }
        assert_rel_or_abs(
            fitted.log_likelihood,
            exp_ll,
            1e-12,
            1e-12,
            &format!("{name} log_likelihood"),
        );
    }
}

#[test]
fn centering_and_scaling_preserve_affine_invariance() {
    // Use exact dyadic values so `1e6 + v` and `(1e6 + v) * 0.0625` introduce zero binary64
    // input quantization error, isolating the solver's affine invariance.
    let base_x: Vec<f64> = (0..60).map(|i| (i as f64 - 29.5) * 0.125).collect();
    let y: Vec<Option<bool>> = (0..60)
        .map(|i| Some((i * 11 + 3) % 17 < 8 || (i > 35 && i % 3 != 0)))
        .collect();
    let x_orig: Vec<Option<f64>> = base_x.iter().map(|&v| Some(v)).collect();
    let x_shifted: Vec<Option<f64>> = base_x.iter().map(|&v| Some(1e6 + v)).collect();
    let x_scaled: Vec<Option<f64>> = base_x.iter().map(|&v| Some((1e6 + v) * 0.0625)).collect();

    let f_orig = fit(&logistic::prepare(
        &[Column {
            name: "x",
            data: Data::Numeric(&x_orig),
        }],
        &y,
    )
    .unwrap())
    .unwrap();
    let f_shifted = fit(&logistic::prepare(
        &[Column {
            name: "x",
            data: Data::Numeric(&x_shifted),
        }],
        &y,
    )
    .unwrap())
    .unwrap();
    let f_scaled = fit(&logistic::prepare(
        &[Column {
            name: "x",
            data: Data::Numeric(&x_scaled),
        }],
        &y,
    )
    .unwrap())
    .unwrap();

    assert_rel_or_abs(
        f_shifted.coefficients[1].coefficient,
        f_orig.coefficients[1].coefficient,
        1e-10,
        1e-10,
        "shifted slope",
    );
    assert_rel_or_abs(
        f_shifted.coefficients[1].std_error,
        f_orig.coefficients[1].std_error,
        1e-10,
        1e-10,
        "shifted slope SE",
    );
    assert_rel_or_abs(
        f_scaled.coefficients[1].coefficient * 0.0625,
        f_orig.coefficients[1].coefficient,
        1e-10,
        1e-10,
        "scaled slope",
    );
    assert_rel_or_abs(
        f_scaled.coefficients[1].std_error * 0.0625,
        f_orig.coefficients[1].std_error,
        1e-10,
        1e-10,
        "scaled slope SE",
    );
    assert_rel_or_abs(
        f_shifted.log_likelihood,
        f_orig.log_likelihood,
        1e-12,
        1e-12,
        "shifted ll",
    );
    assert_rel_or_abs(
        f_scaled.log_likelihood,
        f_orig.log_likelihood,
        1e-12,
        1e-12,
        "scaled ll",
    );
    for (i, (p0, p1)) in f_orig
        .predictions
        .iter()
        .zip(&f_scaled.predictions)
        .enumerate()
    {
        assert_rel_or_abs(
            p1.unwrap(),
            p0.unwrap(),
            1e-11,
            1e-11,
            &format!("prediction[{i}]"),
        );
    }
}

#[test]
fn event_count_diagnostics_balanced_sparse_and_separated() {
    assert_eq!(SPARSE_CELL_THRESHOLD, 3);

    // 1. Balanced design: all 2x2 cells >= 4 -> not sparse, not separated.
    let mut x_cont = Vec::new();
    let mut flag = Vec::new();
    let mut y = Vec::new();
    for i in 0..40 {
        x_cont.push(Some(((i * 7 + 3) % 13) as f64 * 0.25));
        let f = i < 16;
        flag.push(Some(if f { 1.0 } else { 0.0 }));
        let yi = if f { i < 6 } else { i < 28 }; // cells: (0,0)=12, (0,1)=12, (1,0)=10, (1,1)=6
        y.push(Some(yi));
    }
    let prep = logistic::prepare(
        &[
            Column {
                name: "x",
                data: Data::Numeric(&x_cont),
            },
            Column {
                name: "flag",
                data: Data::Numeric(&flag),
            },
        ],
        &y,
    )
    .unwrap();
    let diag = event_counts(&prep).unwrap();
    assert_eq!(diag.observations, 40);
    assert_eq!(diag.events, 18);
    assert_eq!(diag.non_events, 22);
    assert_eq!(diag.predictors, 2);
    assert_eq!(diag.events_per_predictor, Some(9.0));
    assert_eq!(diag.binary_predictors.len(), 1);
    let b = &diag.binary_predictors[0];
    assert_eq!(b.term, "flag");
    assert_eq!(b.column_index, 2);
    assert_eq!((b.x0_y0, b.x0_y1, b.x1_y0, b.x1_y1), (12, 12, 10, 6));
    assert_eq!(b.min_cell_count, 6);
    assert!(!b.has_zero_cell);
    assert!(!b.is_sparse);
    assert_eq!(diag.min_binary_cell_count, Some(6));
    assert!(!diag.has_binary_separation);
    assert!(!diag.has_sparse_events);
    let fitted = fit(&prep).unwrap();
    assert_eq!(fitted.event_counts, diag);

    // 2. Sparse binary indicator with 1, 2, 3, and 4 positive outcomes in x=1 group.
    for k_events in 1..=4usize {
        let mut f_col = Vec::new();
        let mut y_col = Vec::new();
        for i in 0..40 {
            let f = i < 10;
            f_col.push(Some(if f { 1.0 } else { 0.0 }));
            let yi = if f { i < k_events } else { i < 25 };
            y_col.push(Some(yi));
        }
        let p = logistic::prepare(
            &[Column {
                name: "rare",
                data: Data::Numeric(&f_col),
            }],
            &y_col,
        )
        .unwrap();
        let d = event_counts(&p).unwrap();
        assert_eq!(d.min_binary_cell_count, Some(k_events));
        assert!(!d.has_binary_separation);
        assert_eq!(d.has_sparse_events, k_events <= SPARSE_CELL_THRESHOLD);
        assert_eq!(
            d.binary_predictors[0].is_sparse,
            k_events <= SPARSE_CELL_THRESHOLD
        );
    }

    // 3. Separated binary indicator (zero cell): event_counts succeeds, fit refuses, fit_firth succeeds.
    let mut cat = Vec::new();
    let mut y_sep = Vec::new();
    for i in 0..30 {
        if i < 6 {
            cat.push(Some("vip"));
            y_sep.push(Some(true)); // zero cell: (vip=1, y=0) == 0
        } else {
            cat.push(Some("base"));
            y_sep.push(Some(i % 2 == 0));
        }
    }
    let p_sep = logistic::prepare(
        &[Column {
            name: "tier",
            data: Data::Categorical(&cat),
        }],
        &y_sep,
    )
    .unwrap();
    let d_sep = event_counts(&p_sep).unwrap();
    assert_eq!(d_sep.min_binary_cell_count, Some(0));
    assert!(d_sep.has_binary_separation);
    assert!(d_sep.has_sparse_events);
    assert_eq!(d_sep.binary_predictors[0].term, "tier_vip");
    assert_eq!(
        (
            d_sep.binary_predictors[0].x0_y0,
            d_sep.binary_predictors[0].x0_y1,
            d_sep.binary_predictors[0].x1_y0,
            d_sep.binary_predictors[0].x1_y1,
        ),
        (12, 12, 0, 6)
    );
    assert_eq!(fit(&p_sep).unwrap_err().kind(), ErrorKind::NotIdentified);
    let firth = fit_firth(&p_sep).unwrap();
    assert_eq!(firth.event_counts, d_sep);

    // 4. Intercept-only design.
    let p_int = logistic::prepare(
        &[],
        &[
            Some(true),
            Some(false),
            Some(false),
            Some(false),
            Some(true),
        ],
    )
    .unwrap();
    let d_int = event_counts(&p_int).unwrap();
    assert_eq!(d_int.predictors, 0);
    assert_eq!(d_int.events_per_predictor, None);
    assert!(d_int.binary_predictors.is_empty());
    assert_eq!(d_int.min_binary_cell_count, None);
    assert!(!d_int.has_binary_separation);
    assert!(d_int.has_sparse_events); // min(2, 3) = 2 <= 3

    // 5. Continuous-only design with 2 total events still flags has_sparse_events.
    let x_only: Vec<Option<f64>> = (0..20).map(|i| Some(i as f64)).collect();
    let y_two: Vec<Option<bool>> = (0..20).map(|i| Some(i == 7 || i == 15)).collect();
    let p_cont = logistic::prepare(
        &[Column {
            name: "score",
            data: Data::Numeric(&x_only),
        }],
        &y_two,
    )
    .unwrap();
    let d_cont = event_counts(&p_cont).unwrap();
    assert!(d_cont.binary_predictors.is_empty());
    assert_eq!(d_cont.events_per_predictor, Some(2.0));
    assert!(!d_cont.has_binary_separation);
    assert!(d_cont.has_sparse_events);
}

#[test]
fn firth_golden_keys_and_profile_lr_tests() {
    let keys = load_keys();
    let cases = keys["firth_cases"].as_array().unwrap();
    assert_eq!(cases.len(), 8);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let prepared = parse_design_and_outcomes(case);
        let fitted =
            fit_firth(&prepared).unwrap_or_else(|e| panic!("{name}: fit_firth failed: {e}"));
        assert!(fitted.converged, "{name}");

        let expected = &case["expected"];
        let exp_b = expected["coefficients"].as_array().unwrap();
        let exp_se = expected["std_errors"].as_array().unwrap();
        let exp_wald = expected["wald"].as_array().unwrap();
        let exp_p = expected["p_values"].as_array().unwrap();
        let exp_cov = expected["covariance"].as_array().unwrap();
        let k = exp_b.len();

        assert_eq!(fitted.coefficients.len(), k, "{name}");
        assert_eq!(fitted.covariance.len(), k * k, "{name}");

        // Covariance matrix must be bit-for-bit symmetric with diagonal matching se^2.
        for i in 0..k {
            for j in 0..k {
                assert_eq!(
                    fitted.covariance[i * k + j].to_bits(),
                    fitted.covariance[j * k + i].to_bits(),
                    "{name}: covariance asymmetry at ({i}, {j})"
                );
            }
            assert_rel_or_abs(
                fitted.covariance[i * k + i],
                fitted.coefficients[i].std_error.powi(2),
                1e-12,
                0.0,
                &format!("{name} cov diag[{i}]"),
            );
        }

        for (i, c) in fitted.coefficients.iter().enumerate() {
            let b_ref = exp_b[i].as_f64().unwrap();
            let se_ref = exp_se[i].as_f64().unwrap();
            let w_ref = exp_wald[i].as_f64().unwrap();
            let p_ref = exp_p[i].as_f64().unwrap();

            let err_in_se = (c.coefficient - b_ref).abs() / se_ref;
            assert!(
                err_in_se < 1e-9,
                "{name} coef[{i}] ({}) off by {err_in_se:.3e} SEs (got {:.17e}, ref {:.17e})",
                c.term,
                c.coefficient,
                b_ref
            );
            assert_rel_or_abs(c.std_error, se_ref, 1e-9, 1e-12, &format!("{name} se[{i}]"));
            assert_rel_or_abs(c.wald, w_ref, 1e-8, 1e-10, &format!("{name} wald[{i}]"));
            assert_rel_or_abs(c.p_value, p_ref, 1e-8, 1e-10, &format!("{name} p[{i}]"));
        }

        for (idx, cov_val) in exp_cov.iter().enumerate().take(k * k) {
            let cov_ref = cov_val.as_f64().unwrap();
            assert_rel_or_abs(
                fitted.covariance[idx],
                cov_ref,
                1e-8,
                1e-10,
                &format!("{name} cov[{idx}]"),
            );
        }

        assert_rel_or_abs(
            fitted.log_likelihood,
            expected["log_likelihood"].as_f64().unwrap(),
            1e-10,
            1e-10,
            &format!("{name} log_likelihood"),
        );
        assert_rel_or_abs(
            fitted.penalized_log_likelihood,
            expected["penalized_log_likelihood"].as_f64().unwrap(),
            1e-10,
            1e-10,
            &format!("{name} penalized_log_likelihood"),
        );
        assert_rel_or_abs(
            fitted.null_penalized_log_likelihood,
            expected["null_penalized_log_likelihood"].as_f64().unwrap(),
            1e-10,
            1e-10,
            &format!("{name} null_penalized_log_likelihood"),
        );
        assert_rel_or_abs(
            fitted.penalized_lr_statistic,
            expected["penalized_lr_statistic"].as_f64().unwrap(),
            1e-9,
            1e-9,
            &format!("{name} penalized_lr_statistic"),
        );
        assert_eq!(fitted.lr_df, expected["lr_df"].as_u64().unwrap() as usize);
        match expected["penalized_lr_p_value"].as_f64() {
            Some(p_ref) => assert_rel_or_abs(
                fitted.penalized_lr_p_value.unwrap(),
                p_ref,
                1e-8,
                1e-10,
                &format!("{name} penalized_lr_p_value"),
            ),
            None => assert!(fitted.penalized_lr_p_value.is_none(), "{name}"),
        }

        // Verify the profile penalized LR test for every term.
        let exp_profiles = expected["profile_lr"].as_array().unwrap();
        assert_eq!(exp_profiles.len(), k, "{name}");
        for (idx, exp_prof) in exp_profiles.iter().enumerate() {
            let prof = firth_profile_lr(&prepared, &fitted, idx)
                .unwrap_or_else(|e| panic!("{name} profile_lr[{idx}] failed: {e}"));
            assert_eq!(prof.term, exp_prof["term"].as_str().unwrap());
            assert_eq!(prof.column_index, idx);
            assert_rel_or_abs(
                prof.constrained_penalized_log_likelihood,
                exp_prof["constrained_penalized_log_likelihood"]
                    .as_f64()
                    .unwrap(),
                1e-9,
                1e-9,
                &format!("{name} profile[{idx}] constrained_pen_ll"),
            );
            assert_rel_or_abs(
                prof.statistic,
                exp_prof["statistic"].as_f64().unwrap(),
                1e-8,
                1e-8,
                &format!("{name} profile[{idx}] statistic"),
            );
            assert_rel_or_abs(
                prof.p_value,
                exp_prof["p_value"].as_f64().unwrap(),
                1e-8,
                1e-10,
                &format!("{name} profile[{idx}] p_value"),
            );
            match exp_prof["profile_std_error"].as_f64() {
                Some(se_ref) => assert_rel_or_abs(
                    prof.profile_std_error.unwrap(),
                    se_ref,
                    1e-8,
                    1e-8,
                    &format!("{name} profile[{idx}] profile_se"),
                ),
                None => assert!(prof.profile_std_error.is_none()),
            }
        }
    }
}

#[test]
fn firth_solves_separated_designs_where_mle_refuses_and_avoids_hauck_donner() {
    let keys = load_keys();
    for target in [
        "complete_separation_1d",
        "quasi_separation_all_flagged_rows_succeed",
        "quasi_separation_flag_plus_continuous",
        "shifted_1e6_complete_separation",
    ] {
        let case = keys["firth_cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"].as_str() == Some(target))
            .unwrap();
        let prepared = parse_design_and_outcomes(case);
        assert!(
            fit(&prepared).is_err(),
            "{target}: unpenalized MLE must refuse separated design"
        );
        let firth = fit_firth(&prepared).unwrap();
        assert!(firth.converged);
        assert!(firth.coefficients.iter().all(|c| c.coefficient.is_finite()));

        // On separated predictor (column 1), profile penalized LR avoids Hauck-Donner collapse.
        let prof = firth_profile_lr(&prepared, &firth, 1).unwrap();
        assert!(
            prof.statistic > firth.coefficients[1].wald,
            "{target}: expected profile PLR ({}) > Wald ({}) under separation",
            prof.statistic,
            firth.coefficients[1].wald
        );
        assert!(prof.p_value < firth.coefficients[1].p_value);
    }

    // Exact symmetric separated design: beta_0 == 0, so profile PLR for const is 0 and
    // profile_std_error is None (0/0 indeterminate).
    let sym_x: Vec<Option<f64>> = (-10..=10)
        .filter(|&v| v != 0)
        .map(|v| Some(v as f64 * 0.25))
        .collect();
    let sym_y: Vec<Option<bool>> = sym_x.iter().map(|v| Some(v.unwrap() > 0.0)).collect();
    let sym_prep = logistic::prepare(
        &[Column {
            name: "x",
            data: Data::Numeric(&sym_x),
        }],
        &sym_y,
    )
    .unwrap();
    let sym_firth = fit_firth(&sym_prep).unwrap();
    assert!(sym_firth.coefficients[0].coefficient.abs() < 1e-12);
    let sym_prof = firth_profile_lr(&sym_prep, &sym_firth, 0).unwrap();
    assert!(sym_prof.statistic <= 1e-14);
    assert!(sym_prof.profile_std_error.is_none());

    // Negative quasi-complete separation: all rows with flag=1 have y=0 (MLE -> -infinity).
    let neg_flag: Vec<Option<f64>> = (0..30)
        .map(|i| Some(if i < 6 { 1.0 } else { 0.0 }))
        .collect();
    let neg_y: Vec<Option<bool>> = (0..30)
        .map(|i| Some(if i < 6 { false } else { i % 2 == 0 }))
        .collect();
    let neg_prep = logistic::prepare(
        &[Column {
            name: "neg_flag",
            data: Data::Numeric(&neg_flag),
        }],
        &neg_y,
    )
    .unwrap();
    assert!(fit(&neg_prep).is_err());
    let neg_firth = fit_firth(&neg_prep).unwrap();
    assert!(neg_firth.coefficients[1].coefficient < -2.0);
    assert!(neg_firth.coefficients[1].coefficient.is_finite());
    assert!(neg_firth.event_counts.has_binary_separation);
}

#[test]
fn firth_reduces_finite_sample_bias_on_sparse_event_flags() {
    // On sparse binary flags with 1 to 3 outcomes in the flag group, Firth shrinks
    // the inflated MLE log-odds estimate toward zero.
    for k_events in 1..=3usize {
        let mut flag = Vec::new();
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..80 {
            let xi = ((i as f64) - 39.5) * 0.05;
            x.push(Some(xi));
            if i < 12 {
                flag.push(Some(1.0));
                y.push(Some(i < k_events));
            } else {
                flag.push(Some(0.0));
                y.push(Some(i % 2 == 0));
            }
        }
        let prep = logistic::prepare(
            &[
                Column {
                    name: "sparse_flag",
                    data: Data::Numeric(&flag),
                },
                Column {
                    name: "x",
                    data: Data::Numeric(&x),
                },
            ],
            &y,
        )
        .unwrap();
        let mle = fit(&prep).unwrap();
        let firth = fit_firth(&prep).unwrap();
        assert!(mle.event_counts.has_sparse_events);
        assert!(firth.event_counts.has_sparse_events);
        assert!(
            firth.coefficients[1].coefficient.abs() < mle.coefficients[1].coefficient.abs(),
            "k_events={k_events}: expected Firth ({}) closer to 0 than MLE ({})",
            firth.coefficients[1].coefficient,
            mle.coefficients[1].coefficient
        );
    }
}

#[test]
fn firth_is_invariant_to_predictor_shifting_and_rescaling() {
    let base_x: Vec<f64> = (0..20)
        .map(|i| {
            if i < 10 {
                -2.0 + 0.18 * i as f64
            } else {
                0.2 + 0.18 * (i - 10) as f64
            }
        })
        .collect();
    let y: Vec<Option<bool>> = (0..20).map(|i| Some(i >= 10)).collect();

    let x0: Vec<Option<f64>> = base_x.iter().map(|&v| Some(v)).collect();
    let x1: Vec<Option<f64>> = base_x.iter().map(|&v| Some((v + 1e5) * 100.0)).collect();

    let p0 = logistic::prepare(
        &[Column {
            name: "x",
            data: Data::Numeric(&x0),
        }],
        &y,
    )
    .unwrap();
    let p1 = logistic::prepare(
        &[Column {
            name: "x",
            data: Data::Numeric(&x1),
        }],
        &y,
    )
    .unwrap();

    let f0 = fit_firth(&p0).unwrap();
    let f1 = fit_firth(&p1).unwrap();
    assert_rel_or_abs(
        f1.coefficients[1].coefficient * 100.0,
        f0.coefficients[1].coefficient,
        1e-9,
        1e-9,
        "firth scaled slope",
    );
    assert_rel_or_abs(
        f1.coefficients[1].std_error * 100.0,
        f0.coefficients[1].std_error,
        1e-9,
        1e-9,
        "firth scaled slope SE",
    );
    assert_rel_or_abs(
        f1.penalized_lr_statistic,
        f0.penalized_lr_statistic,
        1e-9,
        1e-9,
        "firth global PLR invariance",
    );
    assert_rel_or_abs(
        f1.log_likelihood,
        f0.log_likelihood,
        1e-10,
        1e-10,
        "firth unpenalized ll invariance",
    );
    let pr0 = firth_profile_lr(&p0, &f0, 1).unwrap();
    let pr1 = firth_profile_lr(&p1, &f1, 1).unwrap();
    assert_rel_or_abs(
        pr1.statistic,
        pr0.statistic,
        1e-9,
        1e-9,
        "firth profile PLR invariance",
    );
    assert_rel_or_abs(
        pr1.p_value,
        pr0.p_value,
        1e-9,
        1e-10,
        "firth profile p-value invariance",
    );
}

#[test]
fn firth_and_event_counts_refuse_malformed_inputs() {
    // Empty design
    let empty = Prepared::from_design(vec![], vec!["const".into()], vec![]).unwrap();
    assert_eq!(
        event_counts(&empty).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        fit_firth(&empty).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Single outcome class: event_counts still works, fit_firth refuses
    let all_true = logistic::prepare(&[], &[Some(true); 8]).unwrap();
    let diag = event_counts(&all_true).unwrap();
    assert_eq!(diag.events, 8);
    assert_eq!(diag.non_events, 0);
    assert!(diag.has_sparse_events);
    assert_eq!(
        fit_firth(&all_true).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // n <= k
    let too_few = Prepared::from_design(
        vec![vec![1.0, 0.0], vec![1.0, 1.0]],
        vec!["const".into(), "x".into()],
        vec![false, true],
    )
    .unwrap();
    assert_eq!(
        fit_firth(&too_few).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Collinear / constant non-intercept predictor -> InsufficientPrecision
    let collinear = Prepared::from_design(
        vec![
            vec![1.0, 2.0, 2.0],
            vec![1.0, 3.0, 3.0],
            vec![1.0, 4.0, 4.0],
            vec![1.0, 5.0, 5.0],
            vec![1.0, 6.0, 6.0],
        ],
        vec!["const".into(), "x1".into(), "x2".into()],
        vec![false, true, false, true, true],
    )
    .unwrap();
    assert_eq!(
        fit_firth(&collinear).unwrap_err().kind(),
        ErrorKind::InsufficientPrecision
    );

    // Invalid term index or mismatched fit on firth_profile_lr
    let valid = Prepared::from_design(
        vec![
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
            vec![1.0, 1.0],
            vec![1.0, 1.0],
        ],
        vec!["const".into(), "flag".into()],
        vec![false, false, true, true, true],
    )
    .unwrap();
    let firth = fit_firth(&valid).unwrap();
    assert_eq!(
        firth_profile_lr(&valid, &firth, 2).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let other_name = Prepared::from_design(
        valid.design().to_vec(),
        vec!["const".into(), "other".into()],
        valid.outcomes().to_vec(),
    )
    .unwrap();
    assert_eq!(
        firth_profile_lr(&other_name, &firth, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Mutated FirthFit validation checks on firth_profile_lr
    let mut not_converged = firth.clone();
    not_converged.converged = false;
    assert_eq!(
        firth_profile_lr(&valid, &not_converged, 1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let mut wrong_other_term = firth.clone();
    wrong_other_term.coefficients[0].term = "other_intercept".into();
    assert_eq!(
        firth_profile_lr(&valid, &wrong_other_term, 1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let mut nan_coef = firth.clone();
    nan_coef.coefficients[1].coefficient = f64::NAN;
    assert_eq!(
        firth_profile_lr(&valid, &nan_coef, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let mut huge_pen_ll = firth.clone();
    huge_pen_ll.penalized_log_likelihood = 1e308;
    assert_eq!(
        firth_profile_lr(&valid, &huge_pen_ll, 1)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );
}

#[test]
fn event_counts_does_not_flag_constant_zero_or_one_columns_as_separated() {
    let zeros = [Some(0.0); 20];
    let ones = [Some(1.0); 20];
    let all_missing: [Option<f64>; 20] = [None; 20];
    let x: Vec<Option<f64>> = (0..20).map(|i| Some(i as f64 * 0.25)).collect();
    let y: Vec<Option<bool>> = (0..20).map(|i| Some(i % 2 == 0)).collect();

    let prep = logistic::prepare(
        &[
            Column {
                name: "x",
                data: Data::Numeric(&x),
            },
            Column {
                name: "const_zero",
                data: Data::Numeric(&zeros),
            },
            Column {
                name: "const_one",
                data: Data::Numeric(&ones),
            },
            Column {
                name: "all_missing",
                data: Data::Numeric(&all_missing),
            },
        ],
        &y,
    )
    .unwrap();
    let diag = event_counts(&prep).unwrap();
    assert_eq!(diag.events, 10);
    assert_eq!(diag.non_events, 10);
    assert!(diag.binary_predictors.is_empty());
    assert_eq!(diag.min_binary_cell_count, None);
    assert!(!diag.has_binary_separation);
    assert!(!diag.has_sparse_events);
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1. / (1u64 << 53) as f64)
    }
    fn normal(&mut self) -> f64 {
        (0..12).map(|_| self.unit()).sum::<f64>() - 6.
    }
}

fn synthetic_base(rows: usize) -> (Vec<f64>, Vec<f64>, Vec<Option<bool>>) {
    let mut rng = SplitMix64(0xb0_0d_a1);
    let z1: Vec<f64> = (0..rows).map(|_| rng.normal()).collect();
    let z2: Vec<f64> = (0..rows).map(|_| rng.normal()).collect();
    let y = z1
        .iter()
        .map(|v| {
            let t = v / 2.;
            Some(rng.unit() < 0.5 * (1. + t / (1. + t.abs())))
        })
        .collect();
    (z1, z2, y)
}

#[test]
fn firth_converges_on_correlated_and_raw_year_squared_designs() {
    // Raw year (2015..2024) beside its square on 10,000 rows: condition number near 1e7.
    let (z1, _, y) = synthetic_base(10_000);
    let z1_opt: Vec<Option<f64>> = z1.iter().map(|&v| Some(v)).collect();
    let year: Vec<Option<f64>> = (0..10_000)
        .map(|i| Some(2015. + f64::from(i % 10)))
        .collect();
    let square: Vec<Option<f64>> = year.iter().map(|v| v.map(|x| x * x)).collect();
    let from: Vec<Option<f64>> = year.iter().map(|v| v.map(|x| x - 2015.)).collect();
    let from_sq: Vec<Option<f64>> = from.iter().map(|v| v.map(|x| x * x)).collect();

    let raw_prep = logistic::prepare(
        &[
            Column {
                name: "z1",
                data: Data::Numeric(&z1_opt),
            },
            Column {
                name: "year",
                data: Data::Numeric(&year),
            },
            Column {
                name: "year_sq",
                data: Data::Numeric(&square),
            },
        ],
        &y,
    )
    .unwrap();
    let shifted_prep = logistic::prepare(
        &[
            Column {
                name: "z1",
                data: Data::Numeric(&z1_opt),
            },
            Column {
                name: "year",
                data: Data::Numeric(&from),
            },
            Column {
                name: "year_sq",
                data: Data::Numeric(&from_sq),
            },
        ],
        &y,
    )
    .unwrap();

    let raw = fit_firth(&raw_prep).unwrap();
    let shifted = fit_firth(&shifted_prep).unwrap();
    assert!(raw.converged);
    assert!(raw.iterations < 100, "raw iterations: {}", raw.iterations);
    assert_rel_or_abs(
        raw.coefficients[1].coefficient,
        shifted.coefficients[1].coefficient,
        1e-8,
        1e-8,
        "year^2 z1 coef",
    );
    assert_rel_or_abs(
        raw.coefficients[1].std_error,
        shifted.coefficients[1].std_error,
        1e-8,
        1e-8,
        "year^2 z1 se",
    );
    assert_rel_or_abs(
        raw.log_likelihood,
        shifted.log_likelihood,
        1e-11,
        1e-11,
        "year^2 unpenalized ll",
    );

    // Strongly correlated predictors at rho = 0.99999 and 0.999999 on 1,000 rows.
    let (c1, c2, cy) = synthetic_base(1000);
    let c1_opt: Vec<Option<f64>> = c1.iter().map(|&v| Some(v)).collect();
    for rho in [0.99999, 0.999999] {
        let x2_opt: Vec<Option<f64>> = c1
            .iter()
            .zip(&c2)
            .map(|(a, b)| Some(rho * a + (1. - rho * rho).sqrt() * b))
            .collect();
        let prep = logistic::prepare(
            &[
                Column {
                    name: "x1",
                    data: Data::Numeric(&c1_opt),
                },
                Column {
                    name: "x2",
                    data: Data::Numeric(&x2_opt),
                },
            ],
            &cy,
        )
        .unwrap();
        let firth =
            fit_firth(&prep).unwrap_or_else(|e| panic!("rho={rho}: fit_firth failed with {e}"));
        assert!(firth.converged);
        assert!(
            firth.iterations < 100,
            "rho={rho}: too many iterations ({})",
            firth.iterations
        );
        assert!(firth.covariance.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn firth_covariance_preserves_precision_at_scale_1e155() {
    // At scale 1e155, scales[i] * scales[j] = 1e310 overflows binary64, while
    // sequential division keeps finite, nonzero covariance entries matching se[i]^2.
    let (z1, z2, y) = synthetic_base(60);
    let big = 1e155_f64;
    let x1_base: Vec<Option<f64>> = z1.iter().map(|&v| Some(v)).collect();
    let x2_base: Vec<Option<f64>> = z2.iter().map(|&v| Some(v)).collect();
    let x1_big: Vec<Option<f64>> = z1.iter().map(|&v| Some(v * big)).collect();
    let x2_big: Vec<Option<f64>> = z2.iter().map(|&v| Some(v * big)).collect();

    let base_fit = fit_firth(
        &logistic::prepare(
            &[
                Column {
                    name: "x1",
                    data: Data::Numeric(&x1_base),
                },
                Column {
                    name: "x2",
                    data: Data::Numeric(&x2_base),
                },
            ],
            &y,
        )
        .unwrap(),
    )
    .unwrap();
    let big_fit = fit_firth(
        &logistic::prepare(
            &[
                Column {
                    name: "x1",
                    data: Data::Numeric(&x1_big),
                },
                Column {
                    name: "x2",
                    data: Data::Numeric(&x2_big),
                },
            ],
            &y,
        )
        .unwrap(),
    )
    .unwrap();

    let k = 3;
    for i in 0..k {
        let diag = big_fit.covariance[i * k + i];
        let se_sq = big_fit.coefficients[i].std_error.powi(2);
        assert!(diag > 0.0 && diag.is_finite(), "diag[{i}] = {diag}");
        assert_eq!(diag.to_bits(), se_sq.to_bits(), "diag[{i}] != se^2");
    }
    // Check off-diagonal covariance (1, 2) against base_fit rescaled sequentially by 1e155.
    let cov12_big = big_fit.covariance[k + 2];
    let cov12_expected = (base_fit.covariance[k + 2] / big) / big;
    assert!(cov12_big != 0.0 && cov12_big.is_finite());
    assert_eq!(cov12_big.to_bits(), big_fit.covariance[2 * k + 1].to_bits());
    assert_rel_or_abs(cov12_big, cov12_expected, 1e-9, 0.0, "cov(1,2) at 1e155");

    // Mixed opposite extreme scales (1e150 and 1e-150) on a no-intercept design: both
    // variances (~1e-300 and ~1e300) and the off-diagonal covariance (~1) stay representable.
    let outcomes: Vec<bool> = y.iter().map(|v| v.unwrap()).collect();
    let design_base: Vec<Vec<f64>> = z1.iter().zip(&z2).map(|(&a, &b)| vec![a, b]).collect();
    let design_mixed: Vec<Vec<f64>> = z1
        .iter()
        .zip(&z2)
        .map(|(&a, &b)| vec![a * 1e150, b * 1e-150])
        .collect();
    let no_int_base = fit_firth(
        &Prepared::from_design(design_base, vec!["a".into(), "b".into()], outcomes.clone())
            .unwrap(),
    )
    .unwrap();
    let no_int_mixed = fit_firth(
        &Prepared::from_design(design_mixed, vec!["a".into(), "b".into()], outcomes.clone())
            .unwrap(),
    )
    .unwrap();
    // Since scales[0] * scales[1] = 1e150 * 1e-150 = 1, off-diagonal covariance matches base.
    assert_rel_or_abs(
        no_int_mixed.covariance[1],
        no_int_base.covariance[1],
        1e-9,
        1e-12,
        "mixed extreme scale off-diagonal cov",
    );

    // At 1e-160, the variance (~1e320) genuinely overflows binary64 and refuses with OutOfRange.
    let design_overflow: Vec<Vec<f64>> = z1
        .iter()
        .zip(&z2)
        .map(|(&a, &b)| vec![a * 1e160, b * 1e-160])
        .collect();
    assert_eq!(
        fit_firth(
            &Prepared::from_design(design_overflow, vec!["a".into(), "b".into()], outcomes)
                .unwrap()
        )
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );
}

#[cfg(feature = "serde")]
#[test]
fn serde_round_trip_for_diagnostics_firth_fit_and_profile_lr() {
    let flag = [
        Some(0.0),
        Some(0.0),
        Some(0.0),
        Some(0.0),
        Some(1.0),
        Some(1.0),
        Some(1.0),
        Some(1.0),
    ];
    let y = [
        Some(false),
        Some(false),
        Some(true),
        None,
        Some(true),
        Some(true),
        Some(true),
        Some(true),
    ];
    let prep = logistic::prepare(
        &[Column {
            name: "flag",
            data: Data::Numeric(&flag),
        }],
        &y,
    )
    .unwrap();
    let firth = fit_firth(&prep).unwrap();
    assert_eq!(firth.observations, 7);
    assert_eq!(firth.predictions.len(), 8);
    assert!(firth.predictions[3].is_none());
    assert!(
        firth
            .predictions
            .iter()
            .enumerate()
            .all(|(i, p)| (i == 3) == p.is_none())
    );
    let prof = firth_profile_lr(&prep, &firth, 1).unwrap();

    let diag_json = serde_json::to_string(&firth.event_counts).unwrap();
    let diag_rt: logistic::EventCountDiagnostic = serde_json::from_str(&diag_json).unwrap();
    assert_eq!(diag_rt, firth.event_counts);

    let fit_json = serde_json::to_string(&firth).unwrap();
    let fit_rt: logistic::FirthFit = serde_json::from_str(&fit_json).unwrap();
    assert_eq!(fit_rt.observations, firth.observations);
    assert_eq!(fit_rt.iterations, firth.iterations);
    assert_eq!(fit_rt.event_counts, firth.event_counts);
    assert_eq!(
        fit_rt.penalized_log_likelihood.to_bits(),
        firth.penalized_log_likelihood.to_bits()
    );
    assert_eq!(fit_rt.covariance.len(), firth.covariance.len());
    for (a, b) in fit_rt.covariance.iter().zip(&firth.covariance) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let prof_json = serde_json::to_string(&prof).unwrap();
    let prof_rt: logistic::ProfileLrTest = serde_json::from_str(&prof_json).unwrap();
    assert_eq!(prof_rt, prof);
}

#[test]
fn regression_separation_reports_complete_when_strict_witness_exists() {
    // 1D completely separated design x = -15..=15 with y = (x > 0): exact witness d = (-0.5, 1)
    // puts every row strictly inside its half-space (margins >= 0.5).
    let design: Vec<Vec<f64>> = (-15..=15).map(|i| vec![1.0, f64::from(i)]).collect();
    let outcomes: Vec<bool> = (-15..=15).map(|i| i > 0).collect();
    let prep = Prepared::from_design(design, vec!["const".into(), "x".into()], outcomes).unwrap();
    let diag = logistic::check_separation(&prep).unwrap();
    assert!(diag.is_separated);
    assert!(diag.is_complete);
}

#[test]
fn regression_firth_profile_lr_rejects_mismatched_and_tampered_fits() {
    let xs: Vec<f64> = (0..30).map(|i| f64::from(i) * 0.1 - 1.45).collect();
    let design: Vec<Vec<f64>> = xs.iter().map(|&x| vec![1.0, x]).collect();
    let y_a: Vec<bool> = (0..30).map(|i| (i * 7) % 10 < 3 + i / 6).collect();
    let y_b: Vec<bool> = (0..30).map(|i| (i * 3) % 10 < 4 + i / 8).collect();
    let prep_a =
        Prepared::from_design(design.clone(), vec!["const".into(), "x".into()], y_a).unwrap();
    let prep_b = Prepared::from_design(design, vec!["const".into(), "x".into()], y_b).unwrap();
    let fit_a = fit_firth(&prep_a).unwrap();
    let fit_b = fit_firth(&prep_b).unwrap();

    // Different outcomes with identical shape must be refused cleanly.
    assert_eq!(
        firth_profile_lr(&prep_a, &fit_b, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Tampered finite penalized log likelihood or log likelihood must be refused.
    let mut bad_pen = fit_a.clone();
    bad_pen.penalized_log_likelihood -= 0.5;
    assert_eq!(
        firth_profile_lr(&prep_a, &bad_pen, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let mut bad_ll = fit_a.clone();
    bad_ll.log_likelihood += 0.25;
    assert_eq!(
        firth_profile_lr(&prep_a, &bad_ll, 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

mod separated_planes {
    use marketing::logistic::{Prepared, fit_firth};

    struct SplitMix(u64);

    impl SplitMix {
        fn unit(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    #[test]

    fn firth_answers_a_completely_separated_plane() {
        let mut rng = SplitMix(4003);
        let mut design = Vec::new();
        let mut outcomes = Vec::new();
        for _ in 0..3000 {
            let x1 = ((2.0 * rng.unit() - 1.0) * 100.0).round() / 100.0;
            let x2 = ((2.0 * rng.unit() - 1.0) * 100.0).round() / 100.0;
            let z = x1 * 0.3141 + x2 * -0.2718 + 0.001;
            if z.abs() < 1e-9 {
                continue;
            }
            outcomes.push(z > 0.0);
            design.push(vec![1.0, x1, x2]);
        }
        let terms: Vec<String> = vec!["const".into(), "x1".into(), "x2".into()];
        let prepared =
            Prepared::from_design(design.clone(), terms.clone(), outcomes.clone()).unwrap();
        let fit = fit_firth(&prepared);
        assert!(
            fit.is_ok(),
            "fit_firth refused a separated design with a finite maximum: {:?}",
            fit.err()
        );
        let fit = fit.unwrap();
        let expected = [10.2119, 3249.74, -2813.04];
        let reversed =
            Prepared::from_design(design, terms, outcomes.into_iter().map(|b| !b).collect())
                .unwrap();
        let reversed = fit_firth(&reversed).unwrap();
        for (a, b) in fit.coefficients.iter().zip(reversed.coefficients) {
            assert!((a.coefficient + b.coefficient).abs() < 1e-4 * a.coefficient.abs());
        }
        for (c, e) in fit.coefficients.iter().zip(expected) {
            assert!(
                (c.coefficient - e).abs() <= 1e-3 * e.abs(),
                "{}: {} against {e}",
                c.term,
                c.coefficient
            );
        }
    }

    #[test]
    fn separated_binary_contrasts_follow_the_half_count_formula() {
        for s in [1e-4, 1., 1e4] {
            let design: Vec<_> = (0..60)
                .map(|i| vec![1., if i < 30 { -s } else { s }])
                .collect();
            let data = Prepared::from_design(
                design,
                vec!["constant".into(), "side".into()],
                (0..60).map(|i| i >= 30).collect(),
            )
            .unwrap();
            let fit = fit_firth(&data).unwrap();
            assert!((fit.coefficients[1].coefficient * s - 61.0_f64.ln()).abs() < 1e-6);
        }
    }
}

#[test]
fn complete_separation_is_reported_as_complete() {
    let xs: Vec<f64> = (-9..=11)
        .filter(|&i| i != 0)
        .map(|i| f64::from(i) * 0.25)
        .collect();
    let design: Vec<Vec<f64>> = xs.iter().map(|&x| vec![1.0, x]).collect();
    let outcomes: Vec<bool> = xs.iter().map(|&x| x > 0.0).collect();
    let prepared =
        Prepared::from_design(design, vec!["const".into(), "x".into()], outcomes).unwrap();
    let diagnostic = check_separation(&prepared).unwrap();
    assert!(diagnostic.is_separated);
    assert!(
        diagnostic.is_complete,
        "complete separation reported as quasi-complete: {diagnostic:?}"
    );
}

#[test]
fn profile_test_refuses_a_fit_of_other_data() {
    let xs: Vec<f64> = (0..40).map(|i| f64::from(i) * 0.1 - 1.95).collect();
    let design: Vec<Vec<f64>> = xs.iter().map(|&x| vec![1.0, x]).collect();
    let y_a: Vec<bool> = (0..40).map(|i| (i * 7) % 10 < 3 + i / 8).collect();
    let y_b: Vec<bool> = (0..40).map(|i| (i * 3) % 10 < 4 + i / 10).collect();
    let terms = || vec!["const".to_string(), "x".to_string()];
    let a = Prepared::from_design(design.clone(), terms(), y_a).unwrap();
    let b = Prepared::from_design(design, terms(), y_b).unwrap();
    let fit_a = fit_firth(&a).unwrap();
    let fit_b = fit_firth(&b).unwrap();
    let own = firth_profile_lr(&a, &fit_a, 1).unwrap();
    if let Ok(other) = firth_profile_lr(&a, &fit_b, 1) {
        assert!(
            (other.statistic - own.statistic).abs() <= 1e-9 * own.statistic.abs(),
            "a fit of other data was accepted: statistic {} against {} from the matching fit",
            other.statistic,
            own.statistic
        );
    }
}

#[test]
fn firth_reaches_the_stationary_point_on_a_wide_separated_grid() {
    // The intercept vanishes by reflection. On the positive half of
    // the grid, p(-x) = 1 - p(x). The information matrix is diagonal.
    let xs: Vec<_> = (-6000..=6000).filter(|&x| x != 0).map(f64::from).collect();
    let data = Prepared::from_design(
        xs.iter().map(|&x| vec![1., x]).collect(),
        vec!["constant".into(), "x".into()],
        xs.iter().map(|&x| x > 0.).collect(),
    )
    .unwrap();
    let fit = fit_firth(&data).unwrap();
    let slope = fit.coefficients[1].coefficient;
    assert!(fit.coefficients[0].coefficient.abs() < 1e-7);
    assert!(slope > 0.);
    // Differentiate the ordinary log likelihood plus half the log
    // determinant. The two diagonal entries are sums of w and x²w.
    let (mut score, mut a, mut b, mut da, mut db) = (0., 0., 0., 0., 0.);
    for x in 1..=6000 {
        let x = f64::from(x);
        let q = 1. / (1. + (slope * x).exp());
        let w = q * (1. - q);
        let dw = x * w * (2. * q - 1.);
        score += 2. * x * q;
        a += w;
        b += x * x * w;
        da += dw;
        db += x * x * dw;
    }
    let adjusted = score + 0.5 * (da / a + db / b);
    assert!(adjusted.abs() < 1e-6, "adjusted score {adjusted}");
}
