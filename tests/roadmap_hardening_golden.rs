// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Integration and golden tests for:
//! - Pareto/NBD instant `NotIdentified` refusal for all-zero-recency repeat bases
//! - Logistic `check_separation` public diagnostic and non-dyadic/real-valued separation
//! - `allocation::ResponseCurve::Hill`, `calibrate_hill`, `calibrate_hill_least_squares`, and KKT optimization
//! - `clv_prep::assess_cbs_regularity` data-adequacy and timing-regularity diagnostics

use marketing::ErrorKind;
use marketing::allocation::{
    ChannelSpec, ResponseCurve, calibrate_hill, calibrate_hill_least_squares,
    optimize_fixed_budget, optimize_profit,
};
use marketing::clv_prep::{
    CbsConfig, TimeUnit, TimingModelGuidance, Transaction, assess_cbs_regularity,
};
use marketing::logistic::{self, Column, Data};
use marketing::pareto_nbd;

#[test]
fn pareto_nbd_all_zero_recency_repeats_refuse_immediately_as_not_identified() {
    let rows = vec![
        pareto_nbd::History::new(3, 0.0, 20.0),
        pareto_nbd::History::new(1, 0.0, 15.0),
        pareto_nbd::History::new(0, 0.0, 30.0),
    ];
    let err_fit = pareto_nbd::fit(&rows).unwrap_err();
    assert_eq!(err_fit.kind(), ErrorKind::NotIdentified);

    let err_val = pareto_nbd::validate_histories(&rows).unwrap_err();
    assert_eq!(err_val.kind(), ErrorKind::NotIdentified);
    assert_eq!(err_fit.to_string(), err_val.to_string());

    // Zero-weight positive-recency row does not rescue an all-zero-recency positive-weight base.
    let mut with_zero_weight = rows.clone();
    with_zero_weight.push(pareto_nbd::History::new(2, 10.0, 20.0).with_weight(0.0));
    assert_eq!(
        pareto_nbd::fit(&with_zero_weight).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // Adding one positive-weight customer with positive last_repeat_age passes validation.
    let mut valid_rows = rows;
    valid_rows.push(pareto_nbd::History::new(2, 10.0, 20.0));
    assert!(pareto_nbd::validate_histories(&valid_rows).is_ok());
}

#[test]
fn logistic_check_separation_reports_complete_quasi_and_overlapping_designs() {
    // 1. Complete separation on two real-valued predictors (plane).
    let x1 = [
        Some(-2.3),
        Some(-1.1),
        Some(-0.4),
        Some(0.7),
        Some(1.8),
        Some(2.9),
    ];
    let x2 = [
        Some(0.3),
        Some(-0.8),
        Some(-0.2),
        Some(0.5),
        Some(1.1),
        Some(-0.1),
    ];
    let y_complete = [
        Some(false),
        Some(false),
        Some(false),
        Some(true),
        Some(true),
        Some(true),
    ];
    let cols = [
        Column {
            name: "spend",
            data: Data::Numeric(&x1),
        },
        Column {
            name: "visits",
            data: Data::Numeric(&x2),
        },
    ];
    let prep_complete = logistic::prepare(&cols, &y_complete).unwrap();
    let diag_complete = logistic::check_separation(&prep_complete).unwrap();
    assert!(diag_complete.is_separated);
    assert!(diag_complete.is_complete);
    assert!(!diag_complete.separating_terms.is_empty());

    // 2. Quasi-complete separation on a non-dyadic coded dummy (0.1 / 1.1).
    let flag = [
        Some(0.1),
        Some(0.1),
        Some(0.1),
        Some(0.1),
        Some(1.1),
        Some(1.1),
    ];
    let cont = [
        Some(-1.2),
        Some(0.4),
        Some(1.7),
        Some(-0.3),
        Some(0.2),
        Some(-0.9),
    ];
    let y_quasi = [
        Some(false),
        Some(true),
        Some(false),
        Some(true),
        Some(true),
        Some(true),
    ];
    let cols_quasi = [
        Column {
            name: "coded_flag",
            data: Data::Numeric(&flag),
        },
        Column {
            name: "score",
            data: Data::Numeric(&cont),
        },
    ];
    let prep_quasi = logistic::prepare(&cols_quasi, &y_quasi).unwrap();
    let diag_quasi = logistic::check_separation(&prep_quasi).unwrap();
    assert!(diag_quasi.is_separated);
    assert!(!diag_quasi.is_complete);
    assert!(
        diag_quasi
            .separating_terms
            .iter()
            .any(|t| t == "coded_flag")
    );
    assert_eq!(
        logistic::fit(&prep_quasi).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );

    // 3. Overlapping design -> never called separated.
    let y_overlap = [
        Some(false),
        Some(true),
        Some(false),
        Some(true),
        Some(false),
        Some(true),
    ];
    let prep_overlap = logistic::prepare(&cols, &y_overlap).unwrap();
    let diag_overlap = logistic::check_separation(&prep_overlap).unwrap();
    assert!(!diag_overlap.is_separated);
    assert!(!diag_overlap.is_complete);
    assert!(diag_overlap.separating_terms.is_empty());
}

#[test]
fn hill_curve_identities_calibration_and_kkt_allocation() {
    for &(max, k, shape) in &[(120.0, 15.0, 0.65), (250.0, 40.0, 1.0), (500.0, 25.0, 2.4)] {
        let hill = ResponseCurve::Hill {
            max,
            half_saturation: k,
            shape,
        };
        let adbudg = ResponseCurve::Adbudg {
            min: 0.0,
            max,
            shape,
            half_saturation: k.powf(shape),
        };

        assert_eq!(hill.evaluate(0.0).unwrap(), 0.0);
        assert!((hill.evaluate(k).unwrap() - 0.5 * max).abs() < 1e-12);
        assert!((hill.elasticity(k).unwrap() - 0.5 * shape).abs() < 1e-12);

        for &x in &[0.5, 4.0, k, 2.5 * k, 10.0 * k] {
            let yh = hill.evaluate(x).unwrap();
            let ya = adbudg.evaluate(x).unwrap();
            assert!((yh - ya).abs() < 1e-11 * (1.0 + ya.abs()));

            let dh = hill.derivative(x).unwrap();
            let da = adbudg.derivative(x).unwrap();
            assert!((dh - da).abs() < 1e-11 * (1.0 + da.abs()));

            let eh = hill.elasticity(x).unwrap();
            let exact_e = shape / (1.0 + (x / k).powf(shape));
            assert!((eh - exact_e).abs() < 1e-12);
        }

        // Closed-form calibration recovers parameters exactly.
        let y1 = hill.evaluate(0.6 * k).unwrap();
        let y2 = hill.evaluate(2.2 * k).unwrap();
        let cal = calibrate_hill(0.6 * k, y1, 2.2 * k, y2, max).unwrap();
        if let ResponseCurve::Hill {
            max: cm,
            half_saturation: ck,
            shape: cs,
        } = cal
        {
            assert!((cm - max).abs() < 1e-12);
            assert!((ck - k).abs() < 1e-11 * k);
            assert!((cs - shape).abs() < 1e-11 * shape);
        } else {
            panic!("expected Hill variant");
        }

        // Nonlinear least-squares calibration recovers true curve.
        let pts: Vec<(f64, f64)> = [0.0, 0.25, 0.5, 1.0, 1.8, 3.0, 5.0]
            .into_iter()
            .map(|m| {
                let x = m * k;
                (x, hill.evaluate(x).unwrap())
            })
            .collect();
        let fit = calibrate_hill_least_squares(&pts).unwrap();
        for &(x, y) in &pts {
            assert!((fit.evaluate(x).unwrap() - y).abs() < 1e-5 * max);
        }
    }

    // Multi-channel Hill optimization matches equivalent ADBUDG optimization and satisfies KKT.
    let hill_channels = [
        ChannelSpec {
            curve: ResponseCurve::Hill {
                max: 200.0,
                half_saturation: 20.0,
                shape: 0.8,
            },
            unit_cost: 2.0,
            unit_margin: 1.5,
            min_effort: 0.0,
            max_effort: None,
        },
        ChannelSpec {
            curve: ResponseCurve::Hill {
                max: 350.0,
                half_saturation: 30.0,
                shape: 2.2,
            },
            unit_cost: 2.5,
            unit_margin: 1.8,
            min_effort: 0.0,
            max_effort: None,
        },
    ];
    let adbudg_channels = [
        ChannelSpec {
            curve: ResponseCurve::Adbudg {
                min: 0.0,
                max: 200.0,
                shape: 0.8,
                half_saturation: 20.0_f64.powf(0.8),
            },
            unit_cost: 2.0,
            unit_margin: 1.5,
            min_effort: 0.0,
            max_effort: None,
        },
        ChannelSpec {
            curve: ResponseCurve::Adbudg {
                min: 0.0,
                max: 350.0,
                shape: 2.2,
                half_saturation: 30.0_f64.powf(2.2),
            },
            unit_cost: 2.5,
            unit_margin: 1.8,
            min_effort: 0.0,
            max_effort: None,
        },
    ];
    let unc_h = optimize_profit(&hill_channels).unwrap();
    let unc_a = optimize_profit(&adbudg_channels).unwrap();
    assert!((unc_h.total_net_profit - unc_a.total_net_profit).abs() < 1e-8);
    for &mr in &unc_h.marginal_returns {
        assert!((mr - 1.0).abs() < 1e-8);
    }

    let budget = unc_h.total_cost * 0.65;
    let con_h = optimize_fixed_budget(&hill_channels, budget).unwrap();
    let con_a = optimize_fixed_budget(&adbudg_channels, budget).unwrap();
    assert!((con_h.total_net_profit - con_a.total_net_profit).abs() < 1e-7);
    assert!((con_h.marginal_returns[0] - con_h.marginal_returns[1]).abs() < 1e-6);
}

#[test]
fn clv_prep_regularity_diagnostic_distinguishes_sparse_regular_poisson_and_clumped() {
    let cfg = CbsConfig::new(200, TimeUnit::Days).unwrap();

    // 1. Sparse data -> InsufficientData + warnings.
    let sparse_txns = vec![
        Transaction::new(1, 0, 50.0),
        Transaction::new(1, 20, 50.0),
        Transaction::new(2, 0, 40.0),
    ];
    let d_sparse = assess_cbs_regularity(&sparse_txns, &cfg).unwrap();
    assert_eq!(d_sparse.guidance, TimingModelGuidance::InsufficientData);
    assert!(!d_sparse.warnings.is_empty());
    assert_eq!(d_sparse.total_repeat_purchases, 1);

    // 2. Regular buyers (gaps ~ 14 days with ±1 day jitter) -> RegularTiming.
    let mut regular_txns = Vec::new();
    for cid in 1..=15_u64 {
        let mut day = 0_i64;
        regular_txns.push(Transaction::new(cid, day, 30.0));
        for step in 0..6_i64 {
            day += 14 + ((cid as i64 + step) % 3) - 1;
            regular_txns.push(Transaction::new(cid, day, 30.0));
        }
    }
    let d_reg = assess_cbs_regularity(&regular_txns, &cfg).unwrap();
    assert_eq!(d_reg.guidance, TimingModelGuidance::RegularTiming);
    assert!(d_reg.warnings.is_empty());
    assert!(d_reg.within_customer_cv_mean.unwrap() < 0.2);
    assert!(d_reg.implied_erlang_k.unwrap() > 25.0);

    // 3. Exponential-like gaps (within-customer CV near 1.0) -> PoissonCompatible.
    let mut exp_txns = Vec::new();
    // Exact gaps [2, 5, 11, 24, 52] have mean = 18.8, sample std = 20.413, CV = 1.086.
    for cid in 1..=15_u64 {
        let mut day = 0_i64;
        exp_txns.push(Transaction::new(cid, day, 30.0));
        for gap in [2_i64, 5, 11, 24, 52] {
            day += gap;
            exp_txns.push(Transaction::new(cid, day, 30.0));
        }
    }
    let d_exp = assess_cbs_regularity(&exp_txns, &cfg).unwrap();
    assert_eq!(d_exp.guidance, TimingModelGuidance::PoissonCompatible);
    let cv_exp = d_exp.within_customer_cv_mean.unwrap();
    assert!(cv_exp > 0.9 && cv_exp < 1.2);

    // 4. Clumped bursty gaps ([1, 1, 1, 1, 120] -> CV >> 1.25) -> ClumpedTiming.
    let mut clump_txns = Vec::new();
    for cid in 1..=15_u64 {
        let mut day = 0_i64;
        clump_txns.push(Transaction::new(cid, day, 30.0));
        for gap in [1_i64, 1, 1, 1, 120] {
            day += gap;
            clump_txns.push(Transaction::new(cid, day, 30.0));
        }
    }
    let d_clump = assess_cbs_regularity(&clump_txns, &cfg).unwrap();
    assert_eq!(d_clump.guidance, TimingModelGuidance::ClumpedTiming);
    assert!(d_clump.within_customer_cv_mean.unwrap() > 1.8);
}
