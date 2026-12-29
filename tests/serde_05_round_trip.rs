// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Optional `serde` round-trip tests for types of the modules and extensions added for `0.5.0`.
//!
//! Run with `cargo test --locked --features serde --test serde_05_round_trip`.
#![cfg(feature = "serde")]

use marketing::{
    assortment, changepoint, conformal, costing, discrete_choice, experiment, forecast_accuracy,
    funnel, geo_experiment, price_index, pricing, recommend, reconciliation, risk, sensitivity,
    stockout, targeting, tracking,
};
use serde::{Serialize, de::DeserializeOwned};

fn round_trip<T: Serialize + DeserializeOwned + std::fmt::Debug>(value: &T) -> T {
    let text = serde_json::to_string(value).expect("serialize to JSON");
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("deserialize failed for {text}: {e}"))
}

/// Two numbers that are both there.
fn assert_same_bits(a: Option<f64>, b: Option<f64>, label: &str) {
    assert_bits_eq(a.expect(label), b.expect(label), label);
}

fn assert_bits_eq(a: f64, b: f64, label: &str) {
    assert_eq!(
        a.to_bits(),
        b.to_bits(),
        "{label}: bit mismatch ({a:?} vs {b:?})"
    );
}

#[test]
fn serde_round_trip_incremental_roas() {
    let margin = experiment::OutcomeMargin::GrossMarginFraction(0.35);
    assert_eq!(round_trip(&margin), margin);
    let unit_margin = experiment::OutcomeMargin::UnitContribution(4.5);
    assert_eq!(round_trip(&unit_margin), unit_margin);

    let res = experiment::incremental_roas(&experiment::IncrementalRoasInput {
        control_outcomes: &[80.0, 80.0],
        control_spend: &[10.0, 10.0],
        treatment_outcomes: &[120.0, 100.0],
        treatment_spend: &[30.0, 20.0],
        contribution_margin: Some(margin),
    })
    .unwrap();
    let rt = round_trip(&res);
    assert_eq!(rt.treatment_n, res.treatment_n);
    assert_eq!(rt.control_n, res.control_n);
    assert_bits_eq(rt.iroas, res.iroas, "iroas");
    assert_bits_eq(
        rt.contribution_iroas.unwrap(),
        res.contribution_iroas.unwrap(),
        "contribution_iroas",
    );
}

#[test]
fn serde_round_trip_sensitivity_e_value() {
    let pt = sensitivity::e_value_risk_ratio(2.0).unwrap();
    let pt_rt = round_trip(&pt);
    assert_bits_eq(pt_rt.e_value, pt.e_value, "e_value");
    assert_eq!(pt_rt.is_protective, pt.is_protective);

    let ci_in = sensitivity::EValueCiInput {
        risk_ratio: 15.0 / 64.0,
        ci_lower: 1.0 / 8.0,
        ci_upper: 7.0 / 16.0,
    };
    assert_eq!(round_trip(&ci_in), ci_in);
    let full = sensitivity::e_value_risk_ratio_ci(&ci_in).unwrap();
    let full_rt = round_trip(&full);
    assert_bits_eq(full_rt.point_e_value, full.point_e_value, "point_e_value");
    assert_bits_eq(full_rt.ci_e_value, full.ci_e_value, "ci_e_value");
    assert_eq!(full_rt.ci_includes_null, full.ci_includes_null);
}

#[test]
fn serde_round_trip_costing_tdabc() {
    let cases = [costing::TdabcCase {
        base_time: 5.0,
        driver_counts: &[2.0, 1.0],
    }];
    let report = costing::tdabc_pool(&costing::TdabcPoolInput {
        supplied_cost: 1800.0,
        practical_capacity: 120.0,
        driver_unit_times: &[3.0, 8.0],
        cases: &cases,
    })
    .unwrap();
    let rt = round_trip(&report);
    assert_bits_eq(rt.capacity_cost_rate, report.capacity_cost_rate, "rate");
    assert_bits_eq(
        rt.assigned_cost_total,
        report.assigned_cost_total,
        "assigned",
    );
    assert_bits_eq(
        rt.unused_capacity_cost,
        report.unused_capacity_cost,
        "unused",
    );
    assert_eq!(rt.over_capacity, report.over_capacity);
}

#[test]
fn serde_round_trip_switchback() {
    let arms = [
        experiment::SwitchbackArm::Treatment,
        experiment::SwitchbackArm::Control,
        experiment::SwitchbackArm::Treatment,
        experiment::SwitchbackArm::Control,
    ];
    let res = experiment::switchback_zero_carryover(&experiment::SwitchbackInput {
        assignments: &arms,
        outcomes: &[12.0, 8.0, 14.0, 10.0],
        carryover_order: 0,
        assignment_probability: 0.5,
    })
    .unwrap();
    let rt = round_trip(&res);
    assert_eq!(rt.treatment_blocks, res.treatment_blocks);
    assert_eq!(rt.control_blocks, res.control_blocks);
    assert_bits_eq(rt.treatment_mean, res.treatment_mean, "treatment_mean");
    assert_bits_eq(rt.control_mean, res.control_mean, "control_mean");
    assert_bits_eq(rt.effect, res.effect, "effect");
    assert_same_bits(rt.variance, res.variance, "variance");
    assert_same_bits(rt.standard_error, res.standard_error, "standard_error");

    let arm_rt = round_trip(&arms);
    assert_eq!(arm_rt, arms);
}

#[test]
fn serde_round_trip_ppi_mean() {
    let res = tracking::ppi_mean(&tracking::PpiMeanInput {
        labeled_predictions: &[1.0, 0.0, 0.0, 0.0],
        labeled_outcomes: &[1.0, 1.0, 0.0, 0.0],
        unlabeled_predictions: &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        confidence_level: 0.95,
    })
    .unwrap();
    let rt = round_trip(&res);
    assert_bits_eq(rt.estimate, res.estimate, "estimate");
    assert_same_bits(rt.standard_error, res.standard_error, "se");
    assert_same_bits(rt.ci_lower, res.ci_lower, "ci_lower");
    assert_same_bits(rt.ci_upper, res.ci_upper, "ci_upper");
}

#[test]
fn serde_round_trip_price_index() {
    let products = [
        price_index::MatchedProduct {
            base: Some(price_index::PeriodObservation {
                price: 2.0,
                quantity: 2.0,
            }),
            current: Some(price_index::PeriodObservation {
                price: 3.0,
                quantity: 1.0,
            }),
        },
        price_index::MatchedProduct {
            base: Some(price_index::PeriodObservation {
                price: 1.0,
                quantity: 2.0,
            }),
            current: Some(price_index::PeriodObservation {
                price: 1.0,
                quantity: 3.0,
            }),
        },
    ];
    let idx = price_index::bilateral_indexes(&products).unwrap();
    let rt = round_trip(&idx);
    assert_bits_eq(rt.fisher_price, idx.fisher_price, "fisher_price");
    assert_bits_eq(rt.fisher_volume, idx.fisher_volume, "fisher_volume");
    let prod_rt = round_trip(&products);
    assert_eq!(prod_rt, products);
}

#[test]
fn serde_round_trip_conformal_aci() {
    let step_in = conformal::AciStepInput {
        alpha_t: 0.1,
        target_alpha: 0.1,
        gamma: 0.05,
        missed: true,
    };
    assert_eq!(round_trip(&step_in), step_in);
    let step = conformal::aci_step(&step_in).unwrap();
    let step_rt = round_trip(&step);
    assert_bits_eq(step_rt.next_alpha, step.next_alpha, "next_alpha");
    assert_eq!(step_rt.next_regime, step.next_regime);

    let traj = conformal::aci_trajectory(&conformal::AciTrajectoryInput {
        initial_alpha: 0.1,
        target_alpha: 0.1,
        gamma: 0.05,
        missed_history: &[true, false],
    })
    .unwrap();
    let traj_rt = round_trip(&traj);
    assert_bits_eq(traj_rt.final_alpha, traj.final_alpha, "final_alpha");
    assert_bits_eq(
        traj_rt.long_run_bound.unwrap(),
        traj.long_run_bound.unwrap(),
        "long_run_bound",
    );
}

#[test]
fn serde_round_trip_split_conformal_and_cqr() {
    let split = conformal::split_conformal_interval(&conformal::SplitConformalInput {
        calibration_residuals: &[1.0, 2.0, 3.0, 7.0],
        prediction: 12.0,
        alpha: 0.4,
    })
    .unwrap();
    let split_rt = round_trip(&split);
    assert_bits_eq(split_rt.radius, split.radius, "radius");
    assert_bits_eq(split_rt.lower, split.lower, "lower");
    assert_bits_eq(split_rt.upper, split.upper, "upper");

    let cqr = conformal::cqr_interval(&conformal::CqrInput {
        cal_lower: &[10.0, 12.0, 14.0, 16.0, 18.0],
        cal_upper: &[15.0, 17.0, 19.0, 21.0, 23.0],
        cal_y: &[11.0, 18.0, 12.5, 20.0, 25.5],
        pred_lower: 20.0,
        pred_upper: 25.0,
        alpha: 0.2,
    })
    .unwrap();
    let cqr_rt = round_trip(&cqr);
    assert_bits_eq(cqr_rt.adjustment, cqr.adjustment, "adjustment");
    assert_bits_eq(cqr_rt.lower, cqr.lower, "cqr_lower");
    assert_bits_eq(cqr_rt.upper, cqr.upper, "cqr_upper");
}

#[test]
fn serde_round_trip_lee_bounds() {
    let bounds = experiment::lee_bounds(&experiment::LeeBoundsInput {
        control_invited: 5,
        control_outcomes: &[2.0, 4.0, 6.0],
        treatment_invited: 5,
        treatment_outcomes: &[2.0, 4.0, 6.0, 8.0],
    })
    .unwrap();
    let rt = round_trip(&bounds);
    assert_eq!(rt.trimmed_arm, experiment::TrimmedArm::Treatment);
    assert_bits_eq(rt.trimmed_share, bounds.trimmed_share, "trimmed_share");
    assert_bits_eq(rt.lower_bound, bounds.lower_bound, "lower_bound");
    assert_bits_eq(rt.upper_bound, bounds.upper_bound, "upper_bound");
}

#[test]
fn serde_round_trip_ips_ranking() {
    let obs = [
        recommend::LoggedRankingObservation {
            query_id: 1,
            clicked: true,
            loss: 1.0,
            propensity: 0.5,
        },
        recommend::LoggedRankingObservation {
            query_id: 2,
            clicked: true,
            loss: 2.0,
            propensity: 0.25,
        },
    ];
    let obs_rt = round_trip(&obs.to_vec());
    assert_eq!(obs_rt, obs);

    let eval = recommend::ips_ranking_evaluation(&recommend::IpsRankingInput {
        observations: &obs,
        propensity_clip_floor: Some(0.3),
    })
    .unwrap();
    let eval_rt = round_trip(&eval);
    assert_eq!(eval_rt.query_count, eval.query_count);
    assert_eq!(eval_rt.observation_count, eval.observation_count);
    assert_eq!(eval_rt.clicked_count, eval.clicked_count);
    assert_eq!(eval_rt.clip_threshold, eval.clip_threshold);
    assert_bits_eq(
        eval_rt.max_weight.unwrap(),
        eval.max_weight.unwrap(),
        "max_weight",
    );
    assert_bits_eq(
        eval_rt.total_weighted_loss,
        eval.total_weighted_loss,
        "total_weighted_loss",
    );
    assert_bits_eq(eval_rt.ips_loss, eval.ips_loss, "ips_loss");
    assert_eq!(
        eval_rt.weighted_contributions.len(),
        eval.weighted_contributions.len()
    );
    for (i, (a, b)) in eval_rt
        .weighted_contributions
        .iter()
        .zip(eval.weighted_contributions.iter())
        .enumerate()
    {
        assert_bits_eq(*a, *b, &format!("weighted_contributions[{i}]"));
    }
}

#[test]
fn serde_round_trip_staggered_did() {
    let obs = [
        experiment::StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 10.0,
            cohort: Some(2),
        },
        experiment::StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 14.0,
            cohort: Some(2),
        },
        experiment::StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 5.0,
            cohort: None,
        },
        experiment::StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 7.0,
            cohort: None,
        },
    ];
    let obs_rt = round_trip(&obs.to_vec());
    assert_eq!(obs_rt, obs);

    let cs =
        experiment::callaway_santanna_att(&obs, experiment::StaggeredControlGroup::NeverTreated)
            .unwrap();
    let cs_rt = round_trip(&cs);
    assert_eq!(cs_rt, cs);

    let sa = experiment::sun_abraham_event_study(&obs).unwrap();
    let sa_rt = round_trip(&sa);
    assert_eq!(sa_rt, sa);
}

#[test]
fn serde_round_trip_competing_risks() {
    let obs = [
        funnel::CompetingRiskObs {
            time: 1.0,
            cause: Some(1),
        },
        funnel::CompetingRiskObs {
            time: 2.0,
            cause: Some(0),
        },
        funnel::CompetingRiskObs {
            time: 3.0,
            cause: None,
        },
    ];
    let obs_rt = round_trip(&obs.to_vec());
    assert_eq!(obs_rt, obs);

    let res = funnel::competing_risks_cif(&funnel::CompetingRisksInput {
        observations: &obs,
        n_causes: 2,
    })
    .unwrap();
    let res_rt = round_trip(&res);
    assert_eq!(res_rt, res);
}

#[test]
fn serde_round_trip_risk_cvar() {
    let r = risk::cvar(&risk::CvarInput {
        losses: &[1.0, 3.0, 9.0, 15.0],
        confidence_level: 0.5,
    })
    .unwrap();
    let r_rt = round_trip(&r);
    assert_bits_eq(r_rt.var, r.var, "var");
    assert_bits_eq(r_rt.var_upper, r.var_upper, "var_upper");
    assert_bits_eq(r_rt.cvar, r.cvar, "cvar");
}

#[test]
fn serde_round_trip_recommend_apriori() {
    let baskets: [&[usize]; 3] = [&[0, 1, 2], &[0, 1, 2], &[0, 1]];
    let cfg = recommend::AprioriConfig {
        min_support: 0.5,
        min_confidence: 0.5,
        min_count: 2,
        max_itemset_len: 3,
        max_consequent_len: 1,
        ..recommend::AprioriConfig::default()
    };
    let cfg_rt = round_trip(&cfg);
    assert_eq!(cfg_rt, cfg);

    let res = recommend::mine_itemset_rules(&baskets, &cfg).unwrap();
    let res_rt = round_trip(&res);
    assert_eq!(res_rt, res);
}

#[test]
fn serde_round_trip_geo_experiment_tbr() {
    let tbr = geo_experiment::time_based_regression(&geo_experiment::TimeBasedRegressionInput {
        pre_control: &[10.0, 20.0, 30.0, 40.0],
        pre_treated: &[25.0, 45.0, 65.0, 85.0],
        post_control: &[20.0, 30.0],
        post_treated: &[55.0, 75.0],
        confidence_level: 0.95,
        incremental_cost: Some(10.0),
    })
    .unwrap();
    let tbr_rt = round_trip(&tbr);
    assert_eq!(tbr_rt, tbr);
}

#[test]
fn serde_round_trip_reconciliation() {
    let s = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
    let y = [100.0, 40.0, 45.0];
    let res = reconciliation::reconcile_forecasts(&reconciliation::ReconciliationInput {
        summing_matrix: &s,
        total_series: 3,
        bottom_series: 2,
        base_forecasts: &y,
        method: reconciliation::ReconciliationMethod::Ols,
    })
    .unwrap();
    let res_rt = round_trip(&res);
    assert_eq!(res_rt, res);
}

#[test]
fn serde_round_trip_changepoint_pelt() {
    let cost_rt = round_trip(&changepoint::PeltCost::QuadraticMean);
    assert_eq!(cost_rt, changepoint::PeltCost::QuadraticMean);

    let sic_in = changepoint::SicPenaltyInput {
        series_len: 100,
        params_per_changepoint: 2,
    };
    assert_eq!(round_trip(&sic_in), sic_in);

    let res = changepoint::pelt_segment(&changepoint::PeltInput {
        series: &[1.0, 1.1, 0.9, 5.0, 5.1, 4.9],
        cost: changepoint::PeltCost::QuadraticMean,
        penalty: 2.0,
        min_segment_len: 2,
    })
    .unwrap();
    let res_rt = round_trip(&res);
    assert_eq!(res_rt, res);
}

#[test]
fn serde_round_trip_pricing_portfolio_and_bid_response() {
    let p1 = [10.0, 12.0, 11.0, 14.0, 13.0, 15.0];
    let p2 = [20.0, 18.0, 22.0, 19.0, 21.0, 17.0];
    let q1 = [86.0, 81.0, 87.0, 77.0, 81.0, 74.0];
    let q2 = [65.0, 71.0, 62.0, 71.0, 66.0, 76.0];
    let fit = pricing::linear_cross_demand_fit(&pricing::CrossDemandInput {
        prices: &[&p1, &p2],
        quantities: &[&q1, &q2],
    })
    .unwrap();
    assert_eq!(round_trip(&fit), fit);

    let eq = pricing::bertrand_linear_equilibrium(&pricing::BertrandEquilibriumInput {
        intercepts: &[100.0, 100.0],
        slopes: &[-2.0, 0.5, 0.5, -2.0],
        marginal_costs: &[10.0, 10.0],
        ownership: &[1.0, 0.0, 0.0, 1.0],
    })
    .unwrap();
    assert_eq!(round_trip(&eq), eq);

    let imp = pricing::bertrand_implied_marginal_costs(&pricing::BertrandImpliedCostsInput {
        prices: &eq.prices,
        quantities: &eq.quantities,
        slopes: &[-2.0, 0.5, 0.5, -2.0],
        ownership: &[1.0, 0.0, 0.0, 1.0],
    })
    .unwrap();
    assert_eq!(round_trip(&imp), imp);

    let bid_prices = [8.0, 9.0, 10.0, 10.5, 11.0, 12.0, 13.0, 14.0];
    let won = [true, true, true, false, true, false, false, false];
    let bid_fit = pricing::fit_bid_response(&pricing::BidResponseFitInput {
        prices: &bid_prices,
        covariates: &[],
        won: &won,
    })
    .unwrap();
    assert_eq!(round_trip(&bid_fit), bid_fit);

    let opt_in = pricing::OptimalBidInput {
        base_logit: bid_fit.intercept,
        price_slope: bid_fit.price_slope,
        unit_cost: 6.0,
        quantity: 10.0,
    };
    assert_eq!(round_trip(&opt_in), opt_in);
    let opt = pricing::optimal_bid_price(&opt_in).unwrap();
    assert_eq!(round_trip(&opt), opt);

    let grid = pricing::evaluate_bid_grid(&pricing::BidGridInput {
        base_logit: bid_fit.intercept,
        price_slope: bid_fit.price_slope,
        unit_cost: 6.0,
        quantity: 10.0,
        candidate_prices: &[8.0, 10.0, 12.0],
    })
    .unwrap();
    assert_eq!(round_trip(&grid), grid);
}

#[test]
fn serde_round_trip_discrete_choice_and_assortment() {
    let tasks = vec![
        discrete_choice::ChoiceTask {
            alternatives: vec![
                discrete_choice::ChoiceAlternative {
                    features: vec![1.0, 5.0],
                    chosen_count: 14.0,
                },
                discrete_choice::ChoiceAlternative {
                    features: vec![0.0, 3.0],
                    chosen_count: 6.0,
                },
            ],
        },
        discrete_choice::ChoiceTask {
            alternatives: vec![
                discrete_choice::ChoiceAlternative {
                    features: vec![1.0, 8.0],
                    chosen_count: 7.0,
                },
                discrete_choice::ChoiceAlternative {
                    features: vec![0.0, 3.0],
                    chosen_count: 13.0,
                },
            ],
        },
    ];
    assert_eq!(round_trip(&tasks), tasks);

    let fit = discrete_choice::fit_conditional_logit(&tasks).unwrap();
    assert_eq!(round_trip(&fit), fit);

    let wtp_idx = discrete_choice::WtpIndices {
        feature_index: 0,
        price_index: 1,
    };
    assert_eq!(round_trip(&wtp_idx), wtp_idx);
    let wtp = fit.marginal_wtp(wtp_idx).unwrap();
    assert_eq!(round_trip(&wtp), wtp);

    let wtp_in = discrete_choice::MarginalWtpInput {
        feature_coef: 1.5,
        price_coef: -0.3,
    };
    assert_eq!(round_trip(&wtp_in), wtp_in);

    let tiers = [
        discrete_choice::TierSpec {
            utility: 0.0,
            price: 5.0,
            unit_cost: 3.0,
        },
        discrete_choice::TierSpec {
            utility: 1.0,
            price: 9.0,
            unit_cost: 5.0,
        },
    ];
    assert_eq!(round_trip(&tiers), tiers);

    let menu = discrete_choice::evaluate_price_tiers(&discrete_choice::PriceTiersInput {
        tiers: &tiers,
        outside_utility: Some(0.0),
    })
    .unwrap();
    assert_eq!(round_trip(&menu), menu);

    let assort = assortment::optimize_mnl_assortment(&assortment::AssortmentOptimizeInput {
        preference_weights: &[1.0, 3.0],
        unit_margins: &[6.0, 5.0],
        outside_weight: 1.0,
        capacity: 1,
    })
    .unwrap();
    assert_eq!(round_trip(&assort), assort);
}

#[test]
fn serde_round_trip_targeting_policy_and_ope() {
    let knap = targeting::budgeted_uplift_knapsack(&targeting::UpliftKnapsackInput {
        uplifts: &[6.0, 5.0, 5.0],
        costs: &[4, 3, 3],
        budget: 6,
    })
    .unwrap();
    assert_eq!(round_trip(&knap), knap);

    let frac = targeting::fractional_uplift_allocation(&targeting::FractionalUpliftInput {
        uplifts: &[6.0, 5.0, 5.0],
        costs: &[4.0, 3.0, 3.0],
        budget: 6.0,
    })
    .unwrap();
    assert_eq!(round_trip(&frac), frac);

    let obs = vec![
        targeting::OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 0.5,
            outcome: 12.0,
            predicted_logged_outcome: Some(10.0),
            predicted_policy_outcome: Some(10.0),
        },
        targeting::OpeObservation {
            logged_action: 0,
            policy_action: 1,
            propensity: 0.5,
            outcome: 4.0,
            predicted_logged_outcome: Some(5.0),
            predicted_policy_outcome: Some(9.0),
        },
    ];
    assert_eq!(round_trip(&obs), obs);

    let ope = targeting::evaluate_policy_ope(&targeting::PolicyOpeInput {
        observations: &obs,
        confidence_level: Some(0.95),
    })
    .unwrap();
    assert_eq!(round_trip(&ope), ope);
}

#[test]
fn serde_round_trip_geo_experiment_scm_ascm_sdid() {
    let sc = geo_experiment::synthetic_control(&geo_experiment::SyntheticControlInput {
        treated_pre: &[2.0],
        donors_pre: &[&[1.0], &[3.0]],
        predictor_weights: None,
        treated_post: &[7.0],
        donors_post: &[&[3.0], &[5.0]],
    })
    .unwrap();
    assert_eq!(round_trip(&sc), sc);

    let ascm = geo_experiment::augmented_synthetic_control(&geo_experiment::AugmentedScmInput {
        treated_pre: &[35.0, 38.0, 42.0],
        donors_pre: &[
            &[10.0, 11.0, 13.0],
            &[20.0, 22.0, 25.0],
            &[25.0, 27.0, 29.0],
        ],
        treated_post: &[55.0],
        donors_post: &[&[15.0], &[30.0], &[31.0]],
        ridge_lambda: 2.0,
    })
    .unwrap();
    assert_eq!(round_trip(&ascm), ascm);

    let sdid = geo_experiment::synthetic_did(&geo_experiment::SdidInput {
        control_outcomes: &[
            &[10.0, 12.0, 13.5, 16.0, 18.0],
            &[20.0, 21.0, 23.0, 24.5, 27.0],
        ],
        treated_outcomes: &[&[14.0, 16.5, 18.0, 21.0, 28.0]],
        pre_periods: 4,
    })
    .unwrap();
    assert_eq!(round_trip(&sdid), sdid);
}

#[test]
fn serde_round_trip_stockout() {
    let div_in = stockout::StockoutDiversionInput {
        full_focal_sales: 6.0,
        full_substitute_sales: 3.0,
        full_visits: 12.0,
        outage_substitute_sales: 6.0,
        outage_visits: 12.0,
    };
    assert_eq!(round_trip(&div_in), div_in);
    let div = stockout::stockout_diversion(&div_in).unwrap();
    assert_eq!(round_trip(&div), div);

    let regimes = vec![
        stockout::AvailabilityRegime {
            available: vec![true, true],
            sales: vec![40.0, 20.0],
            outside_sales: 40.0,
        },
        stockout::AvailabilityRegime {
            available: vec![false, true],
            sales: vec![0.0, 35.0],
            outside_sales: 65.0,
        },
    ];
    assert_eq!(round_trip(&regimes), regimes);
    let mnl = stockout::fit_availability_mnl(&regimes).unwrap();
    assert_eq!(round_trip(&mnl), mnl);

    let periods = vec![
        stockout::LatentStockoutPeriod {
            arrivals: 10,
            focal_stock: 10,
            focal_sales: 4,
            substitute_sales: 3,
        },
        stockout::LatentStockoutPeriod {
            arrivals: 10,
            focal_stock: 0,
            focal_sales: 0,
            substitute_sales: 5,
        },
        stockout::LatentStockoutPeriod {
            arrivals: 10,
            focal_stock: 3,
            focal_sales: 3,
            substitute_sales: 4,
        },
    ];
    assert_eq!(round_trip(&periods), periods);
    let latent = stockout::fit_latent_stockout(&periods).unwrap();
    assert_eq!(round_trip(&latent), latent);
}

#[test]
fn serde_round_trip_sequential_ab() {
    let rho_in = experiment::OptimalRhoInput {
        target_variance_time: 100.0,
        alpha: 0.05,
    };
    assert_eq!(round_trip(&rho_in), rho_in);

    let step_in = experiment::MsprtNormalStepInput {
        sample_mean: 1.8,
        sample_size: 10,
        null_mean: 0.0,
        variance: 1.0,
        mixing_variance: 0.5,
        alpha: 0.05,
    };
    assert_eq!(round_trip(&step_in), step_in);
    let step = experiment::msprt_normal_step(&step_in).unwrap();
    assert_eq!(round_trip(&step), step);

    let traj = experiment::msprt_normal_trajectory(&experiment::MsprtNormalTrajectoryInput {
        observations: &[1.8, 1.4, 2.1],
        null_mean: 0.0,
        variance: 1.0,
        mixing_variance: 0.5,
        alpha: 0.05,
    })
    .unwrap();
    assert_eq!(round_trip(&traj), traj);

    let cs = experiment::bounded_confidence_sequence(&experiment::BoundedCsInput {
        observations: &[1.0, 0.0, 1.0],
        lower_bound: 0.0,
        upper_bound: 1.0,
        rho: 2.0,
        alpha: 0.05,
    })
    .unwrap();
    assert_eq!(round_trip(&cs), cs);
}

#[test]
fn serde_round_trip_forecast_accuracy() {
    let acc = forecast_accuracy::forecast_accuracy(&forecast_accuracy::ForecastAccuracyInput {
        actual: &[12.0, 15.0, 14.0],
        forecast: &[11.0, 14.0, 16.0],
        in_sample: Some(&[10.0, 12.0, 11.0, 13.0]),
        seasonal_period: 1,
    })
    .unwrap();
    assert_eq!(round_trip(&acc), acc);
    let cmp = forecast_accuracy::rolling_seasonal_naive_comparison(
        &forecast_accuracy::RollingComparisonInput {
            series: &[10.0, 20.0, 30.0, 15.0, 12.0, 22.0, 33.0, 18.0, 14.0, 25.0],
            model_forecasts: &[13.5, 24.0],
            initial_window: 8,
            horizon: 1,
            seasonal_period: 4,
        },
    )
    .unwrap();
    assert_eq!(round_trip(&cmp), cmp);
}

#[test]
fn serde_round_trip_randomized_response() {
    let designs = [
        tracking::RandomizedResponseDesign::Mirrored { p: 0.75 },
        tracking::RandomizedResponseDesign::Forced {
            p_forced_yes: 0.15,
            p_forced_no: 0.15,
        },
        tracking::RandomizedResponseDesign::Disguised { p: 0.8 },
        tracking::RandomizedResponseDesign::UnrelatedQuestion {
            p_sensitive: 0.6,
            p_unrelated_yes: 0.5,
        },
    ];
    for design in designs {
        assert_eq!(round_trip(&design), design);
        let rr_in = tracking::RandomizedResponseInput {
            yes_count: 400,
            total_count: 1000,
            design,
            confidence_level: 0.95,
        };
        assert_eq!(round_trip(&rr_in), rr_in);
        let res = tracking::randomized_response_prevalence(&rr_in).unwrap();
        assert_eq!(round_trip(&res), res);

        let pwr_in = tracking::RandomizedResponsePowerInput {
            design,
            sample_size: 500,
            null_prevalence: 0.10,
            alt_prevalence: 0.20,
            alpha: 0.05,
        };
        assert_eq!(round_trip(&pwr_in), pwr_in);
    }
}

#[test]
fn serde_round_trip_chart_outputs() {
    let contour_in = sensitivity::EValueContourCurveInput {
        risk_ratio: 2.0,
        max_rr_ud: 10.0,
        n_points: 12,
    };
    assert_eq!(round_trip(&contour_in), contour_in);
    let contour = sensitivity::e_value_contour_curve(&contour_in).unwrap();
    assert_eq!(round_trip(&contour), contour);

    let curve = risk::weighted_exceedance_curve(&risk::WeightedExceedanceInput {
        losses: &[1.0, 3.0, 9.0, 15.0],
        weights: None,
        quantiles: &[0.25, 0.5, 0.75],
    })
    .unwrap();
    assert_eq!(round_trip(&curve), curve);

    let regimes = vec![
        stockout::AvailabilityRegime {
            available: vec![true, true],
            sales: vec![40.0, 20.0],
            outside_sales: 40.0,
        },
        stockout::AvailabilityRegime {
            available: vec![false, true],
            sales: vec![0.0, 35.0],
            outside_sales: 65.0,
        },
    ];
    let mnl = stockout::fit_availability_mnl(&regimes).unwrap();
    let reg_shares = mnl.predict_regime_shares(&regimes).unwrap();
    assert_eq!(round_trip(&reg_shares), reg_shares);
    let impacts = mnl.single_stockout_impacts().unwrap();
    assert_eq!(round_trip(&impacts), impacts);

    let periods = vec![
        stockout::LatentStockoutPeriod {
            arrivals: 10,
            focal_stock: 10,
            focal_sales: 4,
            substitute_sales: 3,
        },
        stockout::LatentStockoutPeriod {
            arrivals: 10,
            focal_stock: 0,
            focal_sales: 0,
            substitute_sales: 5,
        },
        stockout::LatentStockoutPeriod {
            arrivals: 10,
            focal_stock: 3,
            focal_sales: 3,
            substitute_sales: 4,
        },
    ];
    let latent = stockout::fit_latent_stockout(&periods).unwrap();
    let demand = latent.predict_period_demand(&periods).unwrap();
    assert_eq!(round_trip(&demand), demand);

    let pelt = changepoint::pelt_segment(&changepoint::PeltInput {
        series: &[1.0, 1.1, 0.9, 5.0, 5.1, 4.9],
        cost: changepoint::PeltCost::QuadraticMean,
        penalty: 2.0,
        min_segment_len: 2,
    })
    .unwrap();
    let jumps = pelt.mean_jumps();
    assert_eq!(round_trip(&jumps), jumps);
}
