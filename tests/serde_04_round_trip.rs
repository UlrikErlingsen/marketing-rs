// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Optional `serde` round-trip tests for types of the modules added in 0.4.0.
//!
//! Verifies that serialized JSON parses back without error and preserves exact IEEE-754
//! `f64::to_bits()` values for types of the new 0.4.0 modules plus the new `sbg` and `logistic`
//! result types. Run with `cargo test --features serde --test serde_04_round_trip`.
#![cfg(feature = "serde")]

use marketing::{
    allocation, attribution, bass, bgbb, bgcnbdk, bgnbd, clustering, clv_extended, clv_prep,
    conjoint, driver, experiment, funnel, gamma_gamma, logistic, markov, measure, panel,
    pareto_nbd, positioning, pricing, projections, reach, recommend, sbg, targeting,
};
use serde::{Serialize, de::DeserializeOwned};

fn round_trip<T: Serialize + DeserializeOwned + std::fmt::Debug>(value: &T) -> T {
    let text = serde_json::to_string(value).expect("serialize to JSON");
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("deserialize failed for {text}: {e}"))
}

fn assert_bits_eq(a: f64, b: f64, label: &str) {
    assert_eq!(
        a.to_bits(),
        b.to_bits(),
        "{label}: bit mismatch ({a:?} vs {b:?})"
    );
}

fn assert_vec_bits_eq(a: &[f64], b: &[f64], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}[{idx}]: bit mismatch ({x:?} vs {y:?})"
        );
    }
}

#[test]
fn serde_round_trip_clv_prep_clv_extended_and_projections() {
    let d0 = clv_prep::CivilDate::new(2024, 1, 1).unwrap();
    let d1 = clv_prep::CivilDate::new(2024, 2, 10).unwrap();
    let d2 = clv_prep::CivilDate::new(2024, 4, 20).unwrap();
    let cal_end = clv_prep::CivilDate::new(2024, 6, 30).unwrap();
    let hold_end = clv_prep::CivilDate::new(2024, 9, 30).unwrap();

    assert_eq!(round_trip(&d0), d0);

    let txns = vec![
        clv_prep::Transaction::from_date(1, d0, 45.5).unwrap(),
        clv_prep::Transaction::from_date(1, d1, 52.25).unwrap(),
        clv_prep::Transaction::from_date(1, d2, 61.75).unwrap(),
        clv_prep::Transaction::from_date(2, d0, 30.0).unwrap(),
    ];
    let cbs_cfg = clv_prep::CbsConfig::from_date(cal_end, clv_prep::TimeUnit::Weeks)
        .unwrap()
        .with_holdout_date(hold_end)
        .unwrap();
    let cbs_cfg_rt = round_trip(&cbs_cfg);
    assert_eq!(cbs_cfg_rt.calibration_end, cbs_cfg.calibration_end);

    let split = clv_prep::prepare_cbs_split(&txns, &cbs_cfg).unwrap();
    let split_rt = round_trip(&split);
    assert_eq!(split_rt.customers.len(), split.customers.len());
    assert_bits_eq(
        split_rt.customers[0].calibration.t_x,
        split.customers[0].calibration.t_x,
        "clv_prep calibration.t_x",
    );
    assert_bits_eq(
        split_rt.customers[0].calibration.t_cal,
        split.customers[0].calibration.t_cal,
        "clv_prep calibration.t_cal",
    );

    let gg = gamma_gamma::Parameters {
        p: 3.5,
        q: 6.0,
        v: 120.0,
    };
    let spend = clv_extended::SpendMarginSpec {
        gamma_gamma: gg,
        observed_mean_spend: Some(57.0),
        profit_margin: 0.35,
        zero_repeat_fallback: clv_extended::ZeroRepeatFallback::PriorMean,
    };
    let spend_rt = round_trip(&spend);
    assert_bits_eq(
        spend_rt.profit_margin,
        spend.profit_margin,
        "SpendMarginSpec profit_margin",
    );

    let bg_res = clv_extended::bgnbd_clv(
        bgnbd::Parameters {
            r: 0.8,
            alpha: 7.5,
            a: 1.4,
            b: 3.2,
        },
        bgnbd::History::new(2, 12.0, 26.0),
        clv_extended::DiscountedHorizon::DiscreteFinite {
            rate_per_period: 0.01,
            periods: 12,
        },
        &spend,
    )
    .unwrap();
    let bg_res_rt = round_trip(&bg_res);
    assert_bits_eq(bg_res_rt.clv, bg_res.clv, "bgnbd ResidualClv clv");
    assert_bits_eq(
        bg_res_rt.discounted_transactions,
        bg_res.discounted_transactions,
        "bgnbd ResidualClv discounted_transactions",
    );

    let pnbd_res = clv_extended::pareto_nbd_clv(
        pareto_nbd::Parameters {
            r: 0.7,
            alpha: 9.5,
            s: 0.8,
            beta: 12.5,
        },
        pareto_nbd::History::new(2, 12.0, 26.0),
        clv_extended::DiscountedHorizon::ContinuousInfinite {
            continuous_rate: 0.01,
        },
        &spend,
    )
    .unwrap();
    let pnbd_res_rt = round_trip(&pnbd_res);
    assert_bits_eq(pnbd_res_rt.clv, pnbd_res.clv, "pareto_nbd ResidualClv clv");

    let bgbb_res = clv_extended::bgbb_clv(
        bgbb::Parameters {
            alpha: 1.8,
            beta: 2.4,
            gamma: 1.2,
            delta: 4.1,
        },
        bgbb::History::new(6, 4, 2),
        0.05,
        Some(6),
        &spend,
    )
    .unwrap();
    let bgbb_res_rt = round_trip(&bgbb_res);
    assert_bits_eq(bgbb_res_rt.clv, bgbb_res.clv, "bgbb ResidualClv clv");

    let gm = clv_extended::growing_margin_clv(&clv_extended::GrowingMarginSpec {
        initial_margin: 120.0,
        retention: 0.85,
        discount_rate: 0.10,
        growth_rate: 0.03,
        retention_cost: 5.0,
        acquisition_cost: 60.0,
        timing: clv_extended::Timing::EndOfPeriod,
        horizon: Some(10),
    })
    .unwrap();
    let gm_rt = round_trip(&gm);
    assert_bits_eq(gm_rt.net_clv, gm.net_clv, "GrowingMarginClv net_clv");

    let sbg_clv = clv_extended::sbg_clv(
        sbg::Parameters {
            alpha: 1.5,
            beta: 4.5,
        },
        0.10,
        clv_extended::SbgValuationPoint::BeforeAcquisition,
        100.0,
        5.0,
        60.0,
    )
    .unwrap();
    let sbg_clv_rt = round_trip(&sbg_clv);
    assert_bits_eq(sbg_clv_rt.net_clv, sbg_clv.net_clv, "SbgClvResult net_clv");

    let plan = projections::CohortPlan {
        acquisition_period: 0,
        initial_customers: 500.0,
        cac_per_customer: 50.0,
        revenue_per_active: 120.0,
        variable_cost_rate: 0.25,
        retention_cost_per_active: 4.0,
        revenue_growth_rate: 0.01,
        survival: projections::SurvivalModel::ShiftedBetaGeometric {
            alpha: 1.5,
            beta: 6.5,
        },
    };
    let plan_rt = round_trip(&plan);
    assert_bits_eq(
        plan_rt.cac_per_customer,
        plan.cac_per_customer,
        "CohortPlan cac",
    );

    let cfg = projections::ProjectionConfig {
        horizon: 12,
        discount_rate: 0.08,
        fixed_overhead_per_period: 5_000.0,
        tax_rate: 0.22,
        terminal_growth_rate: Some(0.02),
    };
    let cfg_rt = round_trip(&cfg);
    assert_bits_eq(cfg_rt.tax_rate, cfg.tax_rate, "ProjectionConfig tax_rate");

    let proj = projections::project_cohorts(&[plan], &cfg).unwrap();
    let proj_rt = round_trip(&proj);
    assert_bits_eq(
        proj_rt.total_free_cash_flow,
        proj.total_free_cash_flow,
        "ProjectionResult total_free_cash_flow",
    );
    assert_bits_eq(
        proj_rt.enterprise_value,
        proj.enterprise_value,
        "ProjectionResult enterprise_value",
    );
}

#[test]
fn serde_round_trip_bgcnbdk_sbg_mp_markov_and_logistic_firth() {
    let params = bgcnbdk::BgCnbdKParams::new(2, 1.5, 4.0, 0.8, 2.4).unwrap();
    let params_rt = round_trip(&params);
    assert_eq!(params_rt.k, params.k);
    assert_bits_eq(params_rt.r, params.r, "BgCnbdKParams r");

    let hist = bgcnbdk::CustomerHistory {
        x: 3,
        tx: 9.0,
        t: 12.0,
    };
    let hist_rt = round_trip(&hist);
    assert_eq!(hist_rt.x, hist.x);
    assert_bits_eq(hist_rt.tx, hist.tx, "bgcnbdk CustomerHistory tx");

    let mp = sbg::MeanPolarization::from_parameters(sbg::Parameters {
        alpha: 1.5,
        beta: 4.5,
    })
    .unwrap();
    let mp_rt = round_trip(&mp);
    assert_bits_eq(mp_rt.mean_churn, mp.mean_churn, "MeanPolarization mean");
    assert_bits_eq(
        mp_rt.polarization,
        mp.polarization,
        "MeanPolarization polarization",
    );

    let mp_fit = sbg::fit_mean_polarization(&[1000, 780, 650, 565, 502]).unwrap();
    let mp_fit_rt = round_trip(&mp_fit);
    assert_bits_eq(
        mp_fit_rt.log_likelihood,
        mp_fit.log_likelihood,
        "MeanPolarizationFit ll",
    );

    let tm = markov::TransitionMatrix::from_rows(&[[0.8, 0.2], [0.0, 1.0]]).unwrap();
    let tm_rt = round_trip(&tm);
    assert_vec_bits_eq(
        tm_rt.row(0).unwrap(),
        tm.row(0).unwrap(),
        "TransitionMatrix row 0",
    );
    let mclv = markov::clv_infinite(&tm, &[50.0, 0.0], 0.1, markov::Timing::EndOfPeriod).unwrap();
    let mclv_rt = round_trip(&mclv);
    assert_vec_bits_eq(&mclv_rt, &mclv, "markov clv_infinite");

    let x_col = [
        Some(0.0),
        Some(0.0),
        Some(0.0),
        Some(1.0),
        Some(1.0),
        Some(1.0),
    ];
    let y_col = [
        Some(false),
        Some(false),
        Some(false),
        Some(true),
        Some(true),
        Some(true),
    ];
    let prep = logistic::prepare(
        &[logistic::Column {
            name: "sep",
            data: logistic::Data::Numeric(&x_col),
        }],
        &y_col,
    )
    .unwrap();
    let counts = logistic::event_counts(&prep).unwrap();
    let counts_rt = round_trip(&counts);
    assert_eq!(counts_rt.events, counts.events);
    let firth = logistic::fit_firth(&prep).unwrap();
    let firth_rt = round_trip(&firth);
    assert_bits_eq(
        firth_rt.penalized_log_likelihood,
        firth.penalized_log_likelihood,
        "FirthFit penalized_log_likelihood",
    );
}

#[test]
fn serde_round_trip_pricing_conjoint_bass_reach_allocation_attribution() {
    let elast = pricing::constant_elasticity_fit(
        &[10.0, 12.0, 15.0, 18.0, 20.0],
        &[100.0, 76.0, 54.0, 41.0, 35.0],
    )
    .unwrap();
    let elast_rt = round_trip(&elast);
    assert_bits_eq(
        elast_rt.elasticity,
        elast.elasticity,
        "ConstantElasticityFit",
    );

    let vw_rows = [
        pricing::VanWestendorpResponse::new(10.0, 18.0, 30.0, 42.0),
        pricing::VanWestendorpResponse::new(12.0, 20.0, 32.0, 45.0),
        pricing::VanWestendorpResponse::new(15.0, 22.0, 35.0, 48.0),
        pricing::VanWestendorpResponse::new(11.0, 19.0, 31.0, 44.0),
    ];
    let vw = pricing::van_westendorp(&vw_rows).unwrap();
    let vw_rt = round_trip(&vw);
    assert_bits_eq(vw_rt.opp, vw.opp, "VanWestendorp opp");

    let levels = [2, 2];
    let profiles = [[0, 0], [0, 1], [1, 0], [1, 1]];
    let ratings = [[4.0, 6.0, 7.0, 9.0], [3.0, 5.0, 8.0, 10.0]];
    let cj = conjoint::fit_conjoint(&levels, &profiles, &ratings, 0.01).unwrap();
    let cj_rt = round_trip(&cj);
    assert_vec_bits_eq(
        &cj_rt.mean_importances,
        &cj.mean_importances,
        "ConjointResult mean_importances",
    );

    let bass_p = bass::BassParams {
        p: 0.0467,
        q: 0.4931,
        m: 13_879.0,
    };
    let bass_p_rt = round_trip(&bass_p);
    assert_bits_eq(bass_p_rt.p, bass_p.p, "BassParams p");
    let bass_series: Vec<f64> = (1..=8)
        .map(|t| bass::incremental(&bass_p, t).unwrap())
        .collect();
    let bass_fit = bass::fit(&bass_series).unwrap();
    let bass_fit_rt = round_trip(&bass_fit);
    assert_bits_eq(bass_fit_rt.params.m, bass_fit.params.m, "BassFit params.m");

    let huff = reach::huff_trade_area(
        &[500.0, 750.0],
        &[[2.0, 5.0], [4.0, 2.5]],
        &[1000.0, 800.0],
        1.0,
        2.0,
    )
    .unwrap();
    let huff_rt = round_trip(&huff);
    assert_vec_bits_eq(
        &huff_rt.expected_demand,
        &huff.expected_demand,
        "HuffResult expected_demand",
    );

    let chs = vec![
        allocation::ChannelSpec {
            curve: allocation::ResponseCurve::Adbudg {
                min: 0.0,
                max: 100.0,
                shape: 1.5,
                half_saturation: 25.0,
            },
            unit_cost: 1.0,
            unit_margin: 2.0,
            min_effort: 0.0,
            max_effort: Some(40.0),
        },
        allocation::ChannelSpec {
            curve: allocation::ResponseCurve::Adbudg {
                min: 0.0,
                max: 80.0,
                shape: 1.2,
                half_saturation: 20.0,
            },
            unit_cost: 1.0,
            unit_margin: 2.0,
            min_effort: 0.0,
            max_effort: Some(40.0),
        },
    ];
    let alloc = allocation::optimize_fixed_budget(&chs, 50.0).unwrap();
    let alloc_rt = round_trip(&alloc);
    assert_vec_bits_eq(
        &alloc_rt.responses,
        &alloc.responses,
        "AllocationResult responses",
    );

    let journeys = vec![
        attribution::Journey::new(vec![0, 1], true, 100.0),
        attribution::Journey::new(vec![1, 0], true, 80.0),
        attribution::Journey::new(vec![0], false, 0.0),
    ];
    let mk = attribution::markov_attribution(&journeys, 2, 1).unwrap();
    let mk_rt = round_trip(&mk);
    assert_vec_bits_eq(
        &mk_rt.channel_shares,
        &mk.channel_shares,
        "MarkovAttribution channel_shares",
    );
}

#[test]
fn serde_round_trip_experiment_funnel_targeting_recommend_driver_measure_clustering_positioning_panel()
 {
    let wt = experiment::welch_t_test(&[10.0, 12.0, 11.0, 13.0], &[14.0, 15.0, 16.0, 14.5], 0.95)
        .unwrap();
    let wt_rt = round_trip(&wt);
    assert_bits_eq(wt_rt.p_value, wt.p_value, "WelchTestResult p_value");

    let obs = [
        funnel::SurvivalObs::new(1.0, true),
        funnel::SurvivalObs::new(2.0, false),
        funnel::SurvivalObs::new(3.0, true),
        funnel::SurvivalObs::new(4.0, true),
    ];
    let km = funnel::kaplan_meier(&obs, 0.95).unwrap();
    let km_rt = round_trip(&km);
    assert_bits_eq(
        km_rt.rmst(4.0).unwrap(),
        km.rmst(4.0).unwrap(),
        "KaplanMeierResult rmst(4.0)",
    );

    // A cross-class tie gives half credit in one of the twelve pairs.
    let roc = targeting::auroc_and_gini(
        &[0.583, 0.271, 0.842, 0.139, 0.583, 0.713, 0.327],
        &[true, false, true, false, false, false, true],
    )
    .unwrap();
    let roc_rt = round_trip(&roc);
    assert_bits_eq(roc_rt.auroc, roc.auroc, "AurocGiniResult auroc");

    let rules = recommend::mine_pair_rules(
        &[vec![0, 1], vec![0, 1, 2], vec![1, 2], vec![0, 2]],
        3,
        0.2,
        0.2,
        0.0,
    )
    .unwrap();
    let rules_rt = round_trip(&rules);
    assert_eq!(rules_rt.len(), rules.len());
    assert_bits_eq(
        rules_rt[0].metrics.lift,
        rules[0].metrics.lift,
        "AssociationRule lift",
    );

    let x_drv = vec![
        vec![1.0, 2.0],
        vec![2.0, 1.0],
        vec![3.0, 4.0],
        vec![4.0, 3.5],
        vec![5.0, 6.0],
    ];
    let y_drv = vec![3.1, 3.8, 7.2, 7.9, 11.1];
    let rwa = driver::johnson_relative_weights(&x_drv, &y_drv).unwrap();
    let rwa_rt = round_trip(&rwa);
    assert_vec_bits_eq(
        &rwa_rt.raw_weights,
        &rwa.raw_weights,
        "RelativeWeightsResult raw_weights",
    );

    let items = vec![
        vec![4.0, 4.2, 3.9],
        vec![5.0, 4.8, 5.1],
        vec![2.0, 2.1, 1.9],
        vec![3.0, 3.2, 2.8],
        vec![4.5, 4.4, 4.6],
    ];
    let rel = measure::scale_reliability(&items).unwrap();
    let rel_rt = round_trip(&rel);
    assert_bits_eq(
        rel_rt.cronbach_alpha,
        rel.cronbach_alpha,
        "ScaleReliabilityResult alpha",
    );

    let pts = vec![
        vec![0.0, 0.0],
        vec![0.2, 0.1],
        vec![5.0, 5.0],
        vec![5.2, 4.9],
    ];
    let km_cfg = clustering::KMeansConfig::new(2);
    let km_cfg_rt = round_trip(&km_cfg);
    assert_eq!(km_cfg_rt.k, km_cfg.k);
    let km_res = clustering::kmeans(&pts, &km_cfg).unwrap();
    let km_res_rt = round_trip(&km_res);
    assert_bits_eq(km_res_rt.inertia, km_res.inertia, "KMeansResult inertia");

    let brands = vec![
        vec![1.0, 2.0, 3.0],
        vec![2.0, 3.5, 1.5],
        vec![4.0, 1.0, 2.5],
        vec![3.0, 4.0, 4.5],
    ];
    let pmap =
        positioning::perceptual_map(&brands, &positioning::PerceptualMapConfig::new(2, true))
            .unwrap();
    let pmap_rt = round_trip(&pmap);
    assert_vec_bits_eq(
        &pmap_rt.explained_variance_ratio,
        &pmap.explained_variance_ratio,
        "PerceptualMap explained_variance_ratio",
    );

    let pobs = vec![
        panel::PanelObservation {
            entity_id: 0,
            y: 2.1,
            x: vec![1.0],
        },
        panel::PanelObservation {
            entity_id: 0,
            y: 4.0,
            x: vec![2.0],
        },
        panel::PanelObservation {
            entity_id: 0,
            y: 6.2,
            x: vec![3.0],
        },
        panel::PanelObservation {
            entity_id: 1,
            y: 3.5,
            x: vec![1.5],
        },
        panel::PanelObservation {
            entity_id: 1,
            y: 5.6,
            x: vec![2.5],
        },
        panel::PanelObservation {
            entity_id: 1,
            y: 7.4,
            x: vec![3.5],
        },
    ];
    let pdata = panel::PanelData::new(pobs).unwrap();
    let fe = panel::fixed_effects(&pdata).unwrap();
    let fe_rt = round_trip(&fe);
    assert_vec_bits_eq(&fe_rt.coefficients, &fe.coefficients, "PanelFeResult coefs");
}

#[test]
fn round_trip_customer_equity() {
    use marketing::customer_equity;

    let acq = customer_equity::CeilingCurve::calibrate(0.40, 25.0, 0.20).unwrap();
    let ret = customer_equity::CeilingCurve::calibrate(0.85, 20.0, 0.60).unwrap();
    let spec = customer_equity::CustomerEquitySpec {
        acquisition: acq,
        retention: ret,
        initial_margin: 90.0,
        recurring_margin: 90.0,
        discount_rate: 0.12,
        horizon: customer_equity::Horizon::Infinite,
        retention_cost_timing: customer_equity::RetentionCostTiming::IncurredBeforeRenewal,
    };
    let spec_rt = round_trip(&spec);
    assert_eq!(spec_rt, spec);
    assert_bits_eq(
        spec_rt.acquisition.rate,
        spec.acquisition.rate,
        "CeilingCurve rate",
    );

    let joint = customer_equity::optimize_unconstrained(&spec).unwrap();
    let joint_rt = round_trip(&joint);
    assert_bits_eq(
        joint_rt.optimal_acquisition_spend,
        joint.optimal_acquisition_spend,
        "JointOptimum A*",
    );
    assert_bits_eq(
        joint_rt.optimal_retention_spend,
        joint.optimal_retention_spend,
        "JointOptimum R*",
    );

    let alloc =
        customer_equity::optimize_constrained_budget(&spec, 1_000.0, 400.0, 30_000.0).unwrap();
    let alloc_rt = round_trip(&alloc);
    assert_bits_eq(
        alloc_rt.total_customer_equity,
        alloc.total_customer_equity,
        "BudgetAllocationResult CE",
    );

    let diag =
        customer_equity::diagnose_allocation_imbalance(&spec, 1_000.0, 400.0, 28.0, 5.0).unwrap();
    let diag_rt = round_trip(&diag);
    assert_bits_eq(
        diag_rt.reallocation_gain,
        diag.reallocation_gain,
        "ImbalanceDiagnostic gain",
    );

    let romi = customer_equity::return_on_marketing(100_000.0, 145_000.0, 30_000.0).unwrap();
    let romi_rt = round_trip(&romi);
    assert_bits_eq(romi_rt.romi, romi.romi, "RomiResult romi");
}

#[test]
fn round_trip_bundling() {
    use marketing::bundling;

    let profiles = [
        bundling::ReservationProfile::additive(14.375, 1.125),
        bundling::ReservationProfile::additive(8.625, 9.25),
        bundling::ReservationProfile::additive(1.875, 13.375),
    ];
    let costs = bundling::UnitCosts::additive(2.875, 3.125);
    let cmp = bundling::compare_bundling_strategies(&profiles, costs).unwrap();
    let cmp_rt = round_trip(&cmp);
    assert_bits_eq(
        cmp_rt.mixed_bundling.profit,
        cmp.mixed_bundling.profit,
        "BundlingComparison mixed profit",
    );
    assert_eq!(cmp_rt.optimal_strategy, cmp.optimal_strategy);

    let params = bundling::ReferencePriceParams::new(1.0, 0.4, 1.0).unwrap();
    let tu = bundling::reference_price_utility(60.0, 40.0, 50.0, params).unwrap();
    let tu_rt = round_trip(&tu);
    assert_bits_eq(
        tu_rt.total_utility,
        tu.total_utility,
        "TransactionUtilityResult total",
    );

    let bd = bundling::bundle_perceived_savings(
        111.625,
        &[78.875, 41.375],
        &[67.625, 47.625],
        97.125,
        params,
    )
    .unwrap();
    let bd_rt = round_trip(&bd);
    assert_bits_eq(
        bd_rt.total_perceived_value,
        bd.total_perceived_value,
        "BundleSavingsDecomposition total",
    );
}

#[test]
fn round_trip_decision_and_experiment_anova_did() {
    use marketing::decision;

    let problem = decision::DecisionProblem::new(
        vec![0.40, 0.60],
        vec![vec![200_000.0, -100_000.0], vec![0.0, 0.0]],
    )
    .unwrap();
    let problem_rt = round_trip(&problem);
    assert_eq!(problem_rt, problem);

    let prior = decision::prior_analysis(&problem).unwrap();
    let prior_rt = round_trip(&prior);
    assert_bits_eq(prior_rt.evpi, prior.evpi, "PriorAnalysis evpi");

    let likelihood = vec![vec![0.80, 0.20], vec![0.20, 0.80]];
    let bayes = decision::bayes_update(&problem.priors, &likelihood).unwrap();
    let bayes_rt = round_trip(&bayes);
    assert_vec_bits_eq(
        &bayes_rt.signal_probabilities,
        &bayes.signal_probabilities,
        "BayesUpdate signal_probabilities",
    );

    let evsi_res = decision::evsi(&problem, &likelihood, 10_000.0).unwrap();
    let evsi_rt = round_trip(&evsi_res);
    assert_bits_eq(evsi_rt.evsi, evsi_res.evsi, "EvsiResult evsi");
    assert_bits_eq(evsi_rt.engs, evsi_res.engs, "EvsiResult engs");

    let opt_n =
        decision::optimal_test_sample_size(&problem, &[0.35, 0.15], 2_000.0, 300.0, 45).unwrap();
    let opt_n_rt = round_trip(&opt_n);
    assert_eq!(opt_n_rt.optimal_sample_size, opt_n.optimal_sample_size);
    assert_bits_eq(opt_n_rt.engs, opt_n.engs, "OptimalSampleSizeResult engs");

    let g0 = [12.4, 15.1, 13.8, 14.2];
    let g1 = [16.5, 18.2, 17.0, 15.8];
    let g2 = [20.2, 24.8, 19.5, 26.1];
    let aov = experiment::anova_one_way(&[&g0, &g1, &g2]).unwrap();
    let aov_rt = round_trip(&aov);
    assert_bits_eq(aov_rt.f_statistic, aov.f_statistic, "OneWayAnovaResult F");
    assert_bits_eq(
        aov_rt.omega_squared,
        aov.omega_squared,
        "OneWayAnovaResult omega^2",
    );

    let waov = experiment::welch_anova(&[&g0, &g1, &g2]).unwrap();
    let waov_rt = round_trip(&waov);
    assert_bits_eq(waov_rt.f_statistic, waov.f_statistic, "WelchAnovaResult F");
    assert_bits_eq(waov_rt.df2, waov.df2, "WelchAnovaResult df2");

    let obs = [
        experiment::DidObservation {
            outcome: 10.0,
            treated: false,
            post: false,
            cluster_id: Some(1),
        },
        experiment::DidObservation {
            outcome: 11.5,
            treated: false,
            post: false,
            cluster_id: Some(2),
        },
        experiment::DidObservation {
            outcome: 11.0,
            treated: false,
            post: true,
            cluster_id: Some(1),
        },
        experiment::DidObservation {
            outcome: 12.8,
            treated: false,
            post: true,
            cluster_id: Some(2),
        },
        experiment::DidObservation {
            outcome: 14.0,
            treated: true,
            post: false,
            cluster_id: Some(3),
        },
        experiment::DidObservation {
            outcome: 15.5,
            treated: true,
            post: false,
            cluster_id: Some(4),
        },
        experiment::DidObservation {
            outcome: 19.0,
            treated: true,
            post: true,
            cluster_id: Some(3),
        },
        experiment::DidObservation {
            outcome: 20.8,
            treated: true,
            post: true,
            cluster_id: Some(4),
        },
    ];
    let obs_rt = round_trip(&obs[0]);
    assert_eq!(obs_rt, obs[0]);
    let did =
        experiment::difference_in_differences(&obs, experiment::DidSeMethod::ClusterCr1, 0.95)
            .unwrap();
    let did_rt = round_trip(&did);
    assert_bits_eq(did_rt.estimate, did.estimate, "DidResult estimate");
    assert_bits_eq(did_rt.standard_error, did.standard_error, "DidResult SE");
    assert_eq!(did_rt.num_clusters, did.num_clusters);
}

#[test]
fn serde_round_trip_bgnbd_complaints() {
    use marketing::bgnbd_complaints;

    let p = bgnbd_complaints::ComplaintParams::new(
        0.85, 9.5, 0.75, 4.2, 0.35, 3.8, 0.45, 18.0, 2.2, 1.9,
    )
    .unwrap();
    let p_rt = round_trip(&p);
    assert_bits_eq(p_rt.r, p.r, "ComplaintParams r");
    assert_bits_eq(p_rt.v_c, p.v_c, "ComplaintParams v_c");

    let h = bgnbd_complaints::ComplaintHistory::new(4, 1, 1, true, 30.0, 52.0).unwrap();
    let h_rt = round_trip(&h);
    assert_eq!(h_rt, h);
    let h_no_weight: bgnbd_complaints::ComplaintHistory = serde_json::from_str(
        r#"{"repeat_purchases":2,"same_day_complaints":0,"lagged_complaints":1,"last_event_had_complaint":true,"last_event_age":10.0,"observed_age":26.0}"#,
    )
    .unwrap();
    assert_bits_eq(h_no_weight.weight, 1.0, "ComplaintHistory default weight");

    let pred = bgnbd_complaints::predict(&p, &h, 26.0).unwrap();
    let pred_rt = round_trip(&pred);
    assert_bits_eq(
        pred_rt.probability_active_at_t,
        pred.probability_active_at_t,
        "ComplaintPrediction p_t",
    );
    assert_bits_eq(
        pred_rt.expected_purchases,
        pred.expected_purchases,
        "ComplaintPrediction ey",
    );

    let mp = bgnbd_complaints::MbgNbdParams::new(0.85, 9.5, 0.75, 4.2).unwrap();
    let mp_rt = round_trip(&mp);
    assert_bits_eq(mp_rt.alpha, mp.alpha, "MbgNbdParams alpha");

    let mh = bgnbd_complaints::MbgNbdHistory::new(3, 18.0, 52.0).unwrap();
    let mh_rt = round_trip(&mh);
    assert_eq!(mh_rt, mh);
    let mh_no_weight: bgnbd_complaints::MbgNbdHistory =
        serde_json::from_str(r#"{"repeat_purchases":1,"last_repeat_age":8.0,"observed_age":26.0}"#)
            .unwrap();
    assert_bits_eq(mh_no_weight.weight, 1.0, "MbgNbdHistory default weight");

    let mpred = bgnbd_complaints::mbgnbd_predict(&mp, &mh, 26.0).unwrap();
    let mpred_rt = round_trip(&mpred);
    assert_bits_eq(
        mpred_rt.expected_purchases,
        mpred.expected_purchases,
        "MbgNbdPrediction ey",
    );
}

#[test]
fn serde_round_trip_roadmap_hardening_types() {
    // 1. ResponseCurve::Hill
    let hill = allocation::ResponseCurve::Hill {
        max: 250.0,
        half_saturation: 35.0,
        shape: 1.75,
    };
    let hill_rt = round_trip(&hill);
    assert_eq!(hill_rt, hill);

    // 2. logistic::SeparationDiagnostic
    let x = [Some(0.1), Some(0.1), Some(1.1), Some(1.1)];
    let y = [Some(false), Some(true), Some(true), Some(true)];
    let prep = logistic::prepare(
        &[logistic::Column {
            name: "flag",
            data: logistic::Data::Numeric(&x),
        }],
        &y,
    )
    .unwrap();
    let sep = logistic::check_separation(&prep).unwrap();
    let sep_rt = round_trip(&sep);
    assert_eq!(sep_rt, sep);

    // 3. clv_prep::TimingRegularityDiagnostic
    let txns = [
        clv_prep::Transaction::new(1, 0, 50.0),
        clv_prep::Transaction::new(1, 14, 50.0),
        clv_prep::Transaction::new(1, 28, 50.0),
    ];
    let cfg = clv_prep::CbsConfig::new(60, clv_prep::TimeUnit::Days).unwrap();
    let reg = clv_prep::assess_cbs_regularity(&txns, &cfg).unwrap();
    let reg_rt = round_trip(&reg);
    assert_eq!(reg_rt.guidance, reg.guidance);
    assert_eq!(reg_rt.total_repeat_purchases, reg.total_repeat_purchases);
    assert_bits_eq(
        reg_rt.pooled_gap_mean.unwrap(),
        reg.pooled_gap_mean.unwrap(),
        "TimingRegularityDiagnostic pooled_gap_mean",
    );
}

#[test]
fn serde_round_trip_tracking_and_cart() {
    use marketing::tracking;

    let kish = tracking::kish_summary(&[0.8, 1.0, 1.2, 1.6]).unwrap();
    let kish_rt = round_trip(&kish);
    assert_bits_eq(
        kish_rt.effective_sample_size,
        kish.effective_sample_size,
        "KishSummary n_eff",
    );

    let wp = tracking::weighted_proportion(
        &[true, false, true, true],
        Some(&[0.8, 1.0, 1.2, 1.6]),
        0.95,
    )
    .unwrap();
    let wp_rt = round_trip(&wp);
    assert_bits_eq(wp_rt.proportion, wp.proportion, "WeightedProportion p");

    let wm = tracking::weighted_mean(&[10.0, 12.5, 14.0, 16.5], Some(&[0.8, 1.0, 1.2, 1.6]), 0.95)
        .unwrap();
    let wm_rt = round_trip(&wm);
    assert_bits_eq(wm_rt.mean, wm.mean, "WeightedMean mean");

    let cmp = tracking::compare_waves_proportion(0.40, 400.0, 0.47, 450.0, 0.5, 0.5, 0.95).unwrap();
    let cmp_rt = round_trip(&cmp);
    assert_bits_eq(
        cmp_rt.standard_error,
        cmp.standard_error,
        "WaveComparison se",
    );

    let trend = tracking::cochran_armitage_trend(&[
        tracking::TrendWave {
            score: 1.0,
            successes: 30.0,
            total: 100.0,
        },
        tracking::TrendWave {
            score: 2.0,
            successes: 42.0,
            total: 100.0,
        },
        tracking::TrendWave {
            score: 3.0,
            successes: 55.0,
            total: 100.0,
        },
    ])
    .unwrap();
    let trend_rt = round_trip(&trend);
    assert_bits_eq(trend_rt.z_statistic, trend.z_statistic, "CochranArmitage Z");

    let nps = tracking::nps_from_counts(120.0, 50.0, 30.0, 0.95).unwrap();
    let nps_rt = round_trip(&nps);
    assert_bits_eq(nps_rt.nps_points, nps.nps_points, "NpsSummary nps_points");

    let cell_tbl = targeting::rfm_cell_response(
        &["1-1-1", "1-1-1", "3-3-3", "3-3-3"],
        &[true, true, false, false],
        5.0,
        20.0,
        0.95,
    )
    .unwrap();
    let cell_rt = round_trip(&cell_tbl);
    assert_eq!(cell_rt.cells.len(), cell_tbl.cells.len());
    assert_bits_eq(
        cell_rt.recommended_total_profit,
        cell_tbl.recommended_total_profit,
        "RfmCellResponseTable profit",
    );

    let rows: [&[f64]; 6] = [
        &[1.0, 0.5],
        &[2.0, 0.5],
        &[3.0, 0.5],
        &[7.0, 1.5],
        &[8.0, 1.5],
        &[9.0, 1.5],
    ];
    let y = [false, false, false, true, true, true];
    let cfg = targeting::CartConfig {
        max_depth: 2,
        min_samples_split: 2,
        min_samples_leaf: 1,
        min_impurity_decrease: 0.0,
        criterion: targeting::SplitCriterion::Gini,
    };
    let tree = targeting::fit_classification_tree(&rows, &y, &cfg).unwrap();
    let tree_rt = round_trip(&tree);
    assert_eq!(tree_rt, tree);
}
