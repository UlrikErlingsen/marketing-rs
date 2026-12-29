// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Refusal tests for mixed-up arguments in the functions added for 0.5.0, numbered 01 to 31.
//!
//! `compile_fail` doctests in the source cover mix-ups that the compiler can catch, such as
//! swapped positions and omitted fields. This suite passes values that compile but look mixed
//! up: percentages for fractions, swapped counts, bounds or signs, a weight cap for a
//! propensity floor, 1-based codes, inverted availability flags and slices of different
//! lengths. Each case checks the `ErrorKind` and a word or phrase that the message must contain.

use marketing::ErrorKind;
use marketing::assortment::{
    AssortmentOptimizeInput, AssortmentProfitInput, mnl_assortment_profit, optimize_mnl_assortment,
};
use marketing::changepoint::{PeltCost, PeltInput, SicPenaltyInput, pelt_segment, sic_penalty};
use marketing::conformal::{
    AciStepInput, AciTrajectoryInput, CqrInput, SplitConformalInput, aci_step, aci_trajectory,
    cqr_interval, split_conformal_interval,
};
use marketing::costing::{TdabcCase, TdabcPoolInput, tdabc_pool};
use marketing::discrete_choice::{
    ChoiceAlternative, ChoiceTask, MarginalWtpInput, PriceTiersInput, TierSpec, WtpIndices,
    evaluate_price_tiers, fit_conditional_logit, marginal_wtp,
};
use marketing::experiment::{
    BoundedCsInput, IncrementalRoasInput, LeeBoundsInput, MsprtNormalStepInput,
    MsprtNormalTrajectoryInput, MsprtTwoSampleInput, NormalMixtureCsInput, OptimalRhoInput,
    OutcomeMargin, StaggeredControlGroup, StaggeredObservation, SwitchbackArm, SwitchbackInput,
    bounded_confidence_sequence, callaway_santanna_att, incremental_roas, lee_bounds,
    msprt_normal_step, msprt_normal_trajectory, msprt_two_sample_trajectory,
    normal_mixture_confidence_sequence, optimal_normal_mixture_rho, sun_abraham_event_study,
    switchback_zero_carryover,
};
use marketing::forecast_accuracy::{
    ForecastAccuracyInput, RollingComparisonInput, forecast_accuracy,
    rolling_seasonal_naive_comparison,
};
use marketing::funnel::{CompetingRiskObs, CompetingRisksInput, competing_risks_cif};
use marketing::geo_experiment::{
    AugmentedScmInput, SdidContrastInput, SdidInput, SyntheticControlInput,
    TimeBasedRegressionInput, augmented_synthetic_control, sdid_weighted_contrast,
    synthetic_control, synthetic_did, time_based_regression,
};
use marketing::price_index::{MatchedProduct, PeriodObservation, bilateral_indexes};
use marketing::pricing::{
    BertrandEquilibriumInput, BertrandImpliedCostsInput, BidDeal, BidGridInput, BidQuote,
    BidResponseFitInput, CrossDemandInput, OptimalBidInput, bertrand_implied_marginal_costs,
    bertrand_linear_equilibrium, evaluate_bid_grid, fit_bid_response, linear_cross_demand_fit,
    optimal_bid_price,
};
use marketing::recommend::{
    AprioriConfig, IpsRankingInput, LoggedRankingObservation, ips_ranking_evaluation,
    mine_itemset_rules,
};
use marketing::reconciliation::{ReconciliationInput, ReconciliationMethod, reconcile_forecasts};
use marketing::risk::{
    CvarInput, WeightedCvarInput, WeightedExceedanceInput, cvar, weighted_cvar,
    weighted_exceedance_curve,
};
use marketing::sensitivity::{
    EValueCiInput, EValueContourCurveInput, e_value_contour, e_value_contour_curve,
    e_value_risk_ratio, e_value_risk_ratio_ci,
};
use marketing::stockout::{
    AvailabilityRegime, LatentStockoutPeriod, StockoutDiversionInput, fit_availability_mnl,
    fit_latent_stockout, stockout_diversion,
};
use marketing::targeting::{
    FractionalUpliftInput, OpeObservation, PolicyOpeInput, UpliftKnapsackInput,
    budgeted_uplift_knapsack, evaluate_policy_ope, fractional_uplift_allocation,
};
use marketing::tracking::{
    PpiMeanInput, RandomizedResponseDesign, RandomizedResponseInput, RandomizedResponsePowerInput,
    ppi_mean, randomized_response_power, randomized_response_prevalence,
};

fn assert_refused<T: std::fmt::Debug>(
    res: Result<T, marketing::Error>,
    expected_kind: ErrorKind,
    expected_fragment: &str,
) {
    let err = res.expect_err("expected refusal for mixed-up inputs");
    assert_eq!(err.kind(), expected_kind, "unexpected error: {err}");
    let msg = err.to_string();
    assert!(
        msg.contains(expected_fragment),
        "refusal message {msg:?} did not mention {expected_fragment:?}"
    );
}

#[test]
fn caller_safety_01_incremental_roas() {
    // Percentage (45.0) passed as GrossMarginFraction instead of 0.45.
    assert_refused(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[100.0, 110.0],
            control_spend: &[0.0, 0.0],
            treatment_outcomes: &[150.0, 170.0],
            treatment_spend: &[20.0, 20.0],
            contribution_margin: Some(OutcomeMargin::GrossMarginFraction(45.0)),
        }),
        ErrorKind::InvalidInput,
        "UnitContribution",
    );
    // Negative spend (e.g., passing net profit or refunds into spend).
    assert_refused(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[100.0, 110.0],
            control_spend: &[-5.0, 0.0],
            treatment_outcomes: &[150.0, 170.0],
            treatment_spend: &[20.0, 20.0],
            contribution_margin: None,
        }),
        ErrorKind::InvalidInput,
        "non-negative",
    );
    // Mismatched arm lengths (mixing control and treatment vectors of different sizes).
    assert_refused(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[100.0, 110.0],
            control_spend: &[0.0, 0.0, 0.0],
            treatment_outcomes: &[150.0, 170.0],
            treatment_spend: &[20.0, 20.0],
            contribution_margin: None,
        }),
        ErrorKind::InvalidInput,
        "same length",
    );
}

#[test]
fn caller_safety_02_e_value_sensitivity() {
    // Passing a negative risk difference or log risk ratio instead of a ratio > 0.
    assert_refused(
        e_value_risk_ratio(-0.25),
        ErrorKind::InvalidInput,
        "ratio > 0",
    );
    // Swapped confidence interval bounds (ci_lower > ci_upper).
    assert_refused(
        e_value_risk_ratio_ci(&EValueCiInput {
            risk_ratio: 2.0,
            ci_lower: 3.1,
            ci_upper: 1.4,
        }),
        ErrorKind::InvalidInput,
        "ci_lower",
    );
    // Contour grid point below the standardized risk ratio R*.
    assert_refused(
        e_value_contour(2.5, &[1.5, 4.0]),
        ErrorKind::InvalidInput,
        "rr_ud",
    );
    // Contour curve max_rr_ud below R*.
    assert_refused(
        e_value_contour_curve(&EValueContourCurveInput {
            risk_ratio: 2.5,
            max_rr_ud: 2.0,
            n_points: 10,
        }),
        ErrorKind::InvalidInput,
        "max_rr_ud",
    );
}

#[test]
fn caller_safety_03_tdabc_pool() {
    // Mismatched driver count vector vs driver_unit_times.
    assert_refused(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 500_000.0,
            practical_capacity: 10_000.0,
            driver_unit_times: &[8.0, 15.0],
            cases: &[TdabcCase {
                base_time: 10.0,
                driver_counts: &[4.0],
            }],
        }),
        ErrorKind::InvalidInput,
        "driver",
    );
    // Zero practical capacity (e.g., passing unused capacity or zero denominator).
    assert_refused(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 500_000.0,
            practical_capacity: 0.0,
            driver_unit_times: &[8.0],
            cases: &[TdabcCase {
                base_time: 10.0,
                driver_counts: &[4.0],
            }],
        }),
        ErrorKind::InvalidInput,
        "capacity",
    );
}

#[test]
fn caller_safety_04_switchback() {
    let arms = [
        SwitchbackArm::Treatment,
        SwitchbackArm::Control,
        SwitchbackArm::Treatment,
        SwitchbackArm::Control,
    ];
    let outcomes = [12.0, 10.0, 14.0, 11.0];
    // Passing 50.0 (percentage) instead of 0.5 for assignment_probability.
    assert_refused(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &outcomes,
            carryover_order: 0,
            assignment_probability: 50.0,
        }),
        ErrorKind::InvalidInput,
        "fraction",
    );
    // Non-zero carryover order refused explicitly.
    assert_refused(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &arms,
            outcomes: &outcomes,
            carryover_order: 1,
            assignment_probability: 0.5,
        }),
        ErrorKind::InvalidInput,
        "carryover",
    );
    // Single-arm realization refused explicitly as NotIdentified.
    assert_refused(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[
                SwitchbackArm::Treatment,
                SwitchbackArm::Treatment,
                SwitchbackArm::Treatment,
                SwitchbackArm::Treatment,
            ],
            outcomes: &outcomes,
            carryover_order: 0,
            assignment_probability: 0.5,
        }),
        ErrorKind::NotIdentified,
        "control block",
    );
}

#[test]
fn caller_safety_05_ppi_mean() {
    // Passing 95.0 instead of 0.95 for confidence_level.
    assert_refused(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[10.0, 12.0, 14.0],
            labeled_outcomes: &[11.0, 12.5, 13.5],
            unlabeled_predictions: &[9.0, 11.0, 13.0, 15.0],
            confidence_level: 95.0,
        }),
        ErrorKind::InvalidInput,
        "0.95",
    );
    // Mixing unlabeled predictions into labeled_predictions (length mismatch).
    assert_refused(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[9.0, 11.0, 13.0, 15.0],
            labeled_outcomes: &[11.0, 12.5, 13.5],
            unlabeled_predictions: &[10.0, 12.0, 14.0],
            confidence_level: 0.95,
        }),
        ErrorKind::InvalidInput,
        "length",
    );
}

#[test]
fn caller_safety_06_price_index() {
    // Zero price (typical result of swapping price and zero quantity).
    assert_refused(
        bilateral_indexes(&[MatchedProduct {
            base: Some(PeriodObservation {
                price: 0.0,
                quantity: 10.0,
            }),
            current: Some(PeriodObservation {
                price: 12.0,
                quantity: 10.0,
            }),
        }]),
        ErrorKind::InvalidInput,
        "swapped",
    );
}

#[test]
fn caller_safety_07_aci() {
    // Passing 10.0 (percentage) instead of 0.10 for target_alpha.
    assert_refused(
        aci_step(&AciStepInput {
            alpha_t: 0.10,
            target_alpha: 10.0,
            gamma: 0.05,
            missed: true,
        }),
        ErrorKind::InvalidInput,
        "0.10",
    );
    // Passing 90.0 (coverage percentage) instead of 0.10 in aci_trajectory.
    assert_refused(
        aci_trajectory(&AciTrajectoryInput {
            initial_alpha: 0.10,
            target_alpha: 90.0,
            gamma: 0.05,
            missed_history: &[false, true, false],
        }),
        ErrorKind::InvalidInput,
        "0.10",
    );
}

#[test]
fn caller_safety_08_split_conformal_and_cqr() {
    // Passing signed errors (y - y_hat) instead of absolute residuals |y - y_hat|.
    assert_refused(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[0.4, -1.2, 0.8, 0.5],
            prediction: 10.0,
            alpha: 0.25,
        }),
        ErrorKind::InvalidInput,
        "|y - y_hat|",
    );
    // Passing 10.0 instead of 0.10 for alpha.
    assert_refused(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[0.4, 1.2, 0.8, 0.5],
            prediction: 10.0,
            alpha: 10.0,
        }),
        ErrorKind::InvalidInput,
        "0.10",
    );
    // Inverted quantile bounds (cal_lower > cal_upper) in CQR.
    assert_refused(
        cqr_interval(&CqrInput {
            cal_lower: &[12.0, 11.0, 10.0],
            cal_upper: &[9.0, 13.0, 12.0],
            cal_y: &[10.0, 12.0, 11.0],
            pred_lower: 10.0,
            pred_upper: 14.0,
            alpha: 0.3,
        }),
        ErrorKind::InvalidInput,
        "cal_lower",
    );
    // Inverted prediction bounds (pred_lower > pred_upper) in CQR.
    assert_refused(
        cqr_interval(&CqrInput {
            cal_lower: &[8.0, 9.0, 10.0],
            cal_upper: &[12.0, 13.0, 14.0],
            cal_y: &[10.0, 12.0, 11.0],
            pred_lower: 15.0,
            pred_upper: 11.0,
            alpha: 0.3,
        }),
        ErrorKind::InvalidInput,
        "pred_lower",
    );
}

#[test]
fn caller_safety_09_lee_bounds() {
    // More observed control respondents than invited (e.g., passing non-respondent count or mismatched arm count).
    assert_refused(
        lee_bounds(&LeeBoundsInput {
            control_invited: 2,
            control_outcomes: &[10.0, 12.0, 14.0],
            treatment_invited: 5,
            treatment_outcomes: &[11.0, 13.0, 15.0],
        }),
        ErrorKind::InvalidInput,
        "control_invited",
    );
    assert_refused(
        lee_bounds(&LeeBoundsInput {
            control_invited: 5,
            control_outcomes: &[10.0, 12.0, 14.0],
            treatment_invited: 2,
            treatment_outcomes: &[11.0, 13.0, 15.0],
        }),
        ErrorKind::InvalidInput,
        "treatment_invited",
    );
}

#[test]
fn caller_safety_10_ips_ranking() {
    let valid_obs = [
        LoggedRankingObservation {
            query_id: 1,
            clicked: true,
            loss: 1.0,
            propensity: 0.5,
        },
        LoggedRankingObservation {
            query_id: 2,
            clicked: true,
            loss: 2.0,
            propensity: 0.25,
        },
    ];
    // Passing a weight cap (10.0) instead of a minimum propensity floor (0.10).
    assert_refused(
        ips_ranking_evaluation(&IpsRankingInput {
            observations: &valid_obs,
            propensity_clip_floor: Some(10.0),
        }),
        ErrorKind::InvalidInput,
        "weight cap",
    );
    // Passing a percentage or rank position (> 1.0) into propensity.
    assert_refused(
        ips_ranking_evaluation(&IpsRankingInput {
            observations: &[LoggedRankingObservation {
                query_id: 1,
                clicked: true,
                loss: 1.0,
                propensity: 25.0,
            }],
            propensity_clip_floor: None,
        }),
        ErrorKind::InvalidInput,
        "percentage",
    );
}

#[test]
fn caller_safety_11_staggered_did() {
    // Passing cohort: Some(0) for never-treated units instead of cohort: None.
    let obs_zero_cohort = [
        StaggeredObservation {
            unit_id: 1,
            period: 1,
            outcome: 10.0,
            cohort: Some(0),
        },
        StaggeredObservation {
            unit_id: 1,
            period: 2,
            outcome: 12.0,
            cohort: Some(0),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 1,
            outcome: 10.0,
            cohort: Some(2),
        },
        StaggeredObservation {
            unit_id: 2,
            period: 2,
            outcome: 15.0,
            cohort: Some(2),
        },
    ];
    assert_refused(
        callaway_santanna_att(&obs_zero_cohort, StaggeredControlGroup::NeverTreated),
        ErrorKind::NotIdentified,
        "cohort: None",
    );
    assert_refused(
        sun_abraham_event_study(&obs_zero_cohort),
        ErrorKind::NotIdentified,
        "cohort: None",
    );
}

#[test]
fn caller_safety_12_competing_risks() {
    // Passing 1-based cause codes (1, 2) with n_causes: 2 instead of 0-based (0, 1).
    assert_refused(
        competing_risks_cif(&CompetingRisksInput {
            observations: &[
                CompetingRiskObs {
                    time: 1.0,
                    cause: Some(1),
                },
                CompetingRiskObs {
                    time: 2.0,
                    cause: Some(2),
                },
            ],
            n_causes: 2,
        }),
        ErrorKind::InvalidInput,
        "0-based",
    );
}

#[test]
fn caller_safety_13_cvar_and_exceedance() {
    let losses = [10.0, 20.0, 30.0, 40.0];
    // Passing 95.0 instead of 0.95 for confidence_level.
    assert_refused(
        cvar(&CvarInput {
            losses: &losses,
            confidence_level: 95.0,
        }),
        ErrorKind::InvalidInput,
        "0.95",
    );
    assert_refused(
        weighted_cvar(&WeightedCvarInput {
            losses: &losses,
            weights: &[1.0, 1.0, 1.0, 1.0],
            confidence_level: 95.0,
        }),
        ErrorKind::InvalidInput,
        "0.95",
    );
    assert_refused(
        weighted_exceedance_curve(&WeightedExceedanceInput {
            losses: &losses,
            weights: None,
            quantiles: &[50.0, 95.0],
        }),
        ErrorKind::InvalidInput,
        "0.95",
    );
}

#[test]
fn caller_safety_14_apriori() {
    let baskets: [&[usize]; 3] = [&[1, 2], &[1, 2, 3], &[2, 3]];
    // Passing a basket count or percentage (20.0) into min_support instead of 0.20.
    assert_refused(
        mine_itemset_rules(
            &baskets,
            &AprioriConfig {
                min_support: 20.0,
                ..AprioriConfig::default()
            },
        ),
        ErrorKind::InvalidInput,
        "min_count",
    );
    // Passing 80.0 into min_confidence instead of 0.80.
    assert_refused(
        mine_itemset_rules(
            &baskets,
            &AprioriConfig {
                min_confidence: 80.0,
                ..AprioriConfig::default()
            },
        ),
        ErrorKind::InvalidInput,
        "0.80",
    );
}

#[test]
fn caller_safety_16_tbr() {
    // Passing 95.0 instead of 0.95 for confidence_level.
    assert_refused(
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[10.0, 20.0, 30.0, 40.0],
            pre_treated: &[12.0, 22.0, 33.0, 44.0],
            post_control: &[25.0, 35.0],
            post_treated: &[35.0, 48.0],
            confidence_level: 95.0,
            incremental_cost: None,
        }),
        ErrorKind::InvalidInput,
        "0.95",
    );
    // Swapped pre/post slice lengths (pre_control has post length).
    assert_refused(
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[25.0, 35.0],
            pre_treated: &[12.0, 22.0, 33.0, 44.0],
            post_control: &[10.0, 20.0, 30.0, 40.0],
            post_treated: &[35.0, 48.0],
            confidence_level: 0.95,
            incremental_cost: None,
        }),
        ErrorKind::InvalidInput,
        "length",
    );
}

#[test]
fn caller_safety_17_reconciliation() {
    let s = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
    let y = [100.0, 45.0, 50.0];
    // Swapped total_series (2) and bottom_series (3).
    assert_refused(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 2,
            bottom_series: 3,
            base_forecasts: &y,
            method: ReconciliationMethod::Ols,
        }),
        ErrorKind::InvalidInput,
        "bottom_series",
    );
    // Passing only bottom forecasts (len 2) instead of full hierarchy (len 3).
    assert_refused(
        reconcile_forecasts(&ReconciliationInput {
            summing_matrix: &s,
            total_series: 3,
            bottom_series: 2,
            base_forecasts: &[45.0, 50.0],
            method: ReconciliationMethod::Ols,
        }),
        ErrorKind::InvalidInput,
        "base_forecasts",
    );
}

#[test]
fn caller_safety_18_pelt() {
    // Negative penalty beta.
    assert_refused(
        pelt_segment(&PeltInput {
            series: &[1.0, 1.1, 5.0, 5.2],
            cost: PeltCost::QuadraticMean,
            penalty: -2.0,
            min_segment_len: 2,
        }),
        ErrorKind::InvalidInput,
        "non-negative",
    );
    // Swapped series_len and params_per_changepoint (series_len = 1 < 2).
    assert_refused(
        sic_penalty(&SicPenaltyInput {
            series_len: 1,
            params_per_changepoint: 100,
        }),
        ErrorKind::InvalidInput,
        "series_len",
    );
}

#[test]
fn caller_safety_19_portfolio_pricing() {
    // Positive own-price slopes (passing positive sensitivities or swapping slopes with ownership).
    assert_refused(
        bertrand_linear_equilibrium(&BertrandEquilibriumInput {
            intercepts: &[100.0, 100.0],
            slopes: &[2.0, 0.5, 0.5, 2.0],
            marginal_costs: &[10.0, 10.0],
            ownership: &[1.0, 0.0, 0.0, 1.0],
        }),
        ErrorKind::NotIdentified,
        "swapped",
    );
    // Passing slopes into ownership (diagonal != 1).
    assert_refused(
        bertrand_implied_marginal_costs(&BertrandImpliedCostsInput {
            prices: &[20.0, 20.0],
            quantities: &[50.0, 50.0],
            slopes: &[-2.0, 0.5, 0.5, -2.0],
            ownership: &[-2.0, 0.5, 0.5, -2.0],
        }),
        ErrorKind::InvalidInput,
        "diagonal",
    );
    // Mismatched product counts between prices and quantities.
    assert_refused(
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&[10.0, 11.0, 12.0, 13.0]],
            quantities: &[&[50.0, 48.0, 45.0, 42.0], &[30.0, 29.0, 28.0, 27.0]],
        }),
        ErrorKind::InvalidInput,
        "same number of products",
    );

    // A stored fit that lost or gained entries, or whose product count was changed.
    let fit = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[
            &[10.0, 12.0, 8.0, 14.0, 9.0, 11.0],
            &[6.0, 9.0, 11.0, 7.0, 8.0, 10.0],
        ],
        quantities: &[
            &[76.5, 73.0, 87.0, 64.5, 81.5, 77.0],
            &[61.0, 56.5, 48.0, 62.0, 55.5, 53.0],
        ],
    })
    .unwrap();
    assert!(fit.predict_quantities(&[10.0, 8.0]).is_ok());
    for len in [0, 1, 3] {
        let mut broken = fit.clone();
        broken.intercepts.resize(len, 1.0);
        assert_refused(
            broken.predict_quantities(&[10.0, 8.0]),
            ErrorKind::InvalidInput,
            "intercepts",
        );
    }
    for len in [0, 3, 5] {
        let mut broken = fit.clone();
        broken.slopes.resize(len, -1.0);
        assert_refused(
            broken.predict_quantities(&[10.0, 8.0]),
            ErrorKind::InvalidInput,
            "slopes",
        );
    }
    let mut broken = fit.clone();
    broken.n_products = 3;
    assert_refused(
        broken.predict_quantities(&[10.0, 8.0, 9.0]),
        ErrorKind::InvalidInput,
        "intercepts",
    );
}

#[test]
fn caller_safety_20_bid_response() {
    // Positive price_slope (passing positive price sensitivity instead of signed negative slope).
    assert_refused(
        optimal_bid_price(&OptimalBidInput {
            base_logit: 4.0,
            price_slope: 0.05,
            unit_cost: 50.0,
            quantity: 10.0,
        }),
        ErrorKind::NotIdentified,
        "price_sensitivity",
    );
    assert_refused(
        evaluate_bid_grid(&BidGridInput {
            base_logit: 4.0,
            price_slope: -0.05,
            unit_cost: 50.0,
            quantity: 0.0,
            candidate_prices: &[60.0, 70.0],
        }),
        ErrorKind::InvalidInput,
        "quantity",
    );
    // Mismatched covariate dimension on fitted model methods.
    let fit = fit_bid_response(&BidResponseFitInput {
        prices: &[10.0, 12.0, 14.0, 15.0, 18.0, 20.0, 22.0, 25.0],
        covariates: &[&[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]],
        won: &[true, true, false, true, true, false, false, false],
    })
    .unwrap();
    assert_refused(
        fit.optimal_bid(&BidDeal {
            unit_cost: 8.0,
            quantity: 5.0,
            covariates: &[],
        }),
        ErrorKind::InvalidInput,
        "Covariate",
    );
    assert_refused(
        fit.expected_contribution(&BidQuote {
            price: 14.0,
            unit_cost: 8.0,
            quantity: 0.0,
            covariates: &[1.0],
        }),
        ErrorKind::InvalidInput,
        "quantity",
    );
}

#[test]
fn caller_safety_21_discrete_choice_wtp() {
    // Swapping feature_coef and price_coef (positive price_coef).
    assert_refused(
        marginal_wtp(&MarginalWtpInput {
            feature_coef: -0.25,
            price_coef: 1.5,
        }),
        ErrorKind::NotIdentified,
        "swapped",
    );
    // Passing identical feature_index and price_index on a fitted model.
    let tasks = [
        ChoiceTask {
            alternatives: vec![
                ChoiceAlternative {
                    features: vec![0.0, 10.0],
                    chosen_count: 15.0,
                },
                ChoiceAlternative {
                    features: vec![1.0, 15.0],
                    chosen_count: 20.0,
                },
                ChoiceAlternative {
                    features: vec![1.0, 22.0],
                    chosen_count: 5.0,
                },
            ],
        },
        ChoiceTask {
            alternatives: vec![
                ChoiceAlternative {
                    features: vec![0.0, 12.0],
                    chosen_count: 10.0,
                },
                ChoiceAlternative {
                    features: vec![1.0, 14.0],
                    chosen_count: 25.0,
                },
                ChoiceAlternative {
                    features: vec![1.0, 25.0],
                    chosen_count: 5.0,
                },
            ],
        },
    ];
    let fit = fit_conditional_logit(&tasks).unwrap();
    assert_refused(
        fit.marginal_wtp(WtpIndices {
            feature_index: 1,
            price_index: 1,
        }),
        ErrorKind::InvalidInput,
        "distinct",
    );

    // A stored fit that lost entries, gained one or holds a value that is not finite.
    let indices = WtpIndices {
        feature_index: 0,
        price_index: 1,
    };
    assert!(fit.marginal_wtp(indices).is_ok());
    for len in [0, 3, 5] {
        let mut broken = fit.clone();
        broken.covariance.resize(len, 0.1);
        assert_refused(
            broken.marginal_wtp(indices),
            ErrorKind::InvalidInput,
            "covariance",
        );
    }
    for at in [0, 1, 3] {
        let mut broken = fit.clone();
        broken.covariance[at] = f64::NAN;
        assert_refused(
            broken.marginal_wtp(indices),
            ErrorKind::InvalidInput,
            "covariance",
        );
    }
}

#[test]
fn caller_safety_22_price_tiers() {
    // Empty tier list or non-finite values.
    assert_refused(
        evaluate_price_tiers(&PriceTiersInput {
            tiers: &[],
            outside_utility: Some(0.0),
        }),
        ErrorKind::InvalidInput,
        "tier",
    );
    assert_refused(
        evaluate_price_tiers(&PriceTiersInput {
            tiers: &[TierSpec {
                utility: f64::NAN,
                price: 29.0,
                unit_cost: 5.0,
            }],
            outside_utility: Some(0.0),
        }),
        ErrorKind::InvalidInput,
        "finite",
    );
}

#[test]
fn caller_safety_23_assortment() {
    // Passing negative log-utilities instead of positive preference weights v_i = exp(u_i).
    assert_refused(
        optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: &[-0.5, 1.2],
            unit_margins: &[10.0, 15.0],
            outside_weight: 1.0,
            capacity: 2,
        }),
        ErrorKind::InvalidInput,
        "strictly positive",
    );
    // Duplicate selected indices in mnl_assortment_profit.
    assert_refused(
        mnl_assortment_profit(&AssortmentProfitInput {
            preference_weights: &[1.0, 2.0],
            unit_margins: &[10.0, 15.0],
            outside_weight: 1.0,
            selected_indices: &[0, 0],
        }),
        ErrorKind::InvalidInput,
        "duplicate",
    );
}

#[test]
fn caller_safety_24_targeting_and_ope() {
    // Mismatched uplifts/costs lengths.
    assert_refused(
        budgeted_uplift_knapsack(&UpliftKnapsackInput {
            uplifts: &[5.0, 8.0],
            costs: &[2],
            budget: 5,
        }),
        ErrorKind::InvalidInput,
        "length",
    );
    // Negative cost in fractional allocation.
    assert_refused(
        fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &[5.0, 8.0],
            costs: &[-1.0, 2.0],
            budget: 5.0,
        }),
        ErrorKind::InvalidInput,
        "non-negative",
    );
    // Passing percentage 95.0 into confidence_level for OPE.
    let valid_ope = [
        OpeObservation {
            logged_action: 1,
            policy_action: 1,
            propensity: 0.5,
            outcome: 10.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
        OpeObservation {
            logged_action: 0,
            policy_action: 1,
            propensity: 0.5,
            outcome: 4.0,
            predicted_logged_outcome: None,
            predicted_policy_outcome: None,
        },
    ];
    assert_refused(
        evaluate_policy_ope(&PolicyOpeInput {
            observations: &valid_ope,
            confidence_level: Some(95.0),
        }),
        ErrorKind::InvalidInput,
        "0.95",
    );
    // Passing inverse weight (4.0) or percentage (25.0) into propensity.
    assert_refused(
        evaluate_policy_ope(&PolicyOpeInput {
            observations: &[OpeObservation {
                logged_action: 1,
                policy_action: 1,
                propensity: 4.0,
                outcome: 10.0,
                predicted_logged_outcome: None,
                predicted_policy_outcome: None,
            }],
            confidence_level: None,
        }),
        ErrorKind::InvalidInput,
        "inverse weight",
    );
}

#[test]
fn caller_safety_26_scm_and_ascm() {
    // Pre/post mismatch between treated_pre and donors_pre.
    assert_refused(
        synthetic_control(&SyntheticControlInput {
            treated_pre: &[10.0, 12.0, 14.0],
            donors_pre: &[&[9.0, 11.0]],
            predictor_weights: None,
            treated_post: &[16.0, 18.0],
            donors_post: &[&[13.0, 15.0]],
        }),
        ErrorKind::InvalidInput,
        "length",
    );
    // Negative ridge_lambda in ASCM.
    assert_refused(
        augmented_synthetic_control(&AugmentedScmInput {
            treated_pre: &[10.0, 12.0, 14.0],
            donors_pre: &[&[9.0, 11.0, 13.0], &[11.0, 13.0, 15.0]],
            treated_post: &[18.0],
            donors_post: &[&[14.0], &[16.0]],
            ridge_lambda: -1.0,
        }),
        ErrorKind::InvalidInput,
        "ridge_lambda",
    );
}

#[test]
fn caller_safety_27_sdid() {
    let c0 = [10.0, 11.0, 12.0, 13.0];
    let c1 = [20.0, 21.0, 22.0, 23.0];
    let tr = [15.0, 16.0, 20.0, 21.0];
    // pre_periods equal to total periods (leaves zero post periods).
    assert_refused(
        synthetic_did(&SdidInput {
            control_outcomes: &[&c0, &c1],
            treated_outcomes: &[&tr],
            pre_periods: 4,
        }),
        ErrorKind::InvalidInput,
        "post-treatment period",
    );
    // Swapping unit_weights (len 2) and time_weights (len 3) when they differ in length.
    assert_refused(
        sdid_weighted_contrast(&SdidContrastInput {
            control_outcomes: &[&c0, &c1],
            treated_outcomes: &[&tr],
            pre_periods: 3,
            unit_weights: &[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            time_weights: &[0.5, 0.5],
        }),
        ErrorKind::InvalidInput,
        "unit_weights",
    );
}

#[test]
fn caller_safety_28_stockout() {
    // Sales exceeding visits (swapping sales and visits in stockout_diversion).
    assert_refused(
        stockout_diversion(&StockoutDiversionInput {
            full_focal_sales: 100.0,
            full_substitute_sales: 20.0,
            full_visits: 40.0,
            outage_substitute_sales: 30.0,
            outage_visits: 100.0,
        }),
        ErrorKind::InvalidInput,
        "exceed full_visits",
    );
    // Inverted availability flag (treating available=false as in-stock with positive sales).
    assert_refused(
        fit_availability_mnl(&[AvailabilityRegime {
            available: vec![false, true],
            sales: vec![25.0, 15.0],
            outside_sales: 60.0,
        }]),
        ErrorKind::InvalidInput,
        "available=true",
    );
    // Swapped focal_sales and focal_stock in fit_latent_stockout.
    assert_refused(
        fit_latent_stockout(&[LatentStockoutPeriod {
            arrivals: 30,
            focal_stock: 4,
            focal_sales: 10,
            substitute_sales: 5,
        }]),
        ErrorKind::InvalidInput,
        "swapped",
    );
    // Swapped arrivals and sales in fit_latent_stockout.
    assert_refused(
        fit_latent_stockout(&[LatentStockoutPeriod {
            arrivals: 10,
            focal_stock: 10,
            focal_sales: 8,
            substitute_sales: 5,
        }]),
        ErrorKind::InvalidInput,
        "swapped",
    );
}

#[test]
fn caller_safety_29_sequential_ab() {
    // Passing 5.0 (percentage) instead of 0.05 for alpha.
    assert_refused(
        optimal_normal_mixture_rho(&OptimalRhoInput {
            target_variance_time: 100.0,
            alpha: 5.0,
        }),
        ErrorKind::InvalidInput,
        "0.05",
    );
    assert_refused(
        msprt_normal_step(&MsprtNormalStepInput {
            sample_mean: 0.2,
            sample_size: 50,
            null_mean: 0.0,
            variance: 1.0,
            mixing_variance: 0.25,
            alpha: 5.0,
        }),
        ErrorKind::InvalidInput,
        "0.05",
    );
    assert_refused(
        msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: &[0.1, 0.2, 0.3],
            null_mean: 0.0,
            variance: 1.0,
            mixing_variance: 0.25,
            alpha: 5.0,
        }),
        ErrorKind::InvalidInput,
        "0.05",
    );
    // Mismatched paired stream lengths.
    assert_refused(
        msprt_two_sample_trajectory(&MsprtTwoSampleInput {
            control: &[0.1, 0.2],
            treatment: &[0.3, 0.4, 0.5],
            null_diff: 0.0,
            variance: 1.0,
            mixing_variance: 0.25,
            alpha: 0.05,
        }),
        ErrorKind::InvalidInput,
        "equal length",
    );
    // Non-positive sub_gaussian_scale.
    assert_refused(
        normal_mixture_confidence_sequence(&NormalMixtureCsInput {
            observations: &[0.1, 0.2, 0.3],
            sub_gaussian_scale: 0.0,
            rho: 1.0,
            alpha: 0.05,
        }),
        ErrorKind::InvalidInput,
        "sub_gaussian_scale",
    );
    // Inverted lower_bound / upper_bound in bounded confidence sequence.
    assert_refused(
        bounded_confidence_sequence(&BoundedCsInput {
            observations: &[0.2, 0.5, 0.8],
            lower_bound: 1.0,
            upper_bound: 0.0,
            rho: 1.0,
            alpha: 0.05,
        }),
        ErrorKind::InvalidInput,
        "swapped",
    );
}

#[test]
fn caller_safety_30_forecast_accuracy() {
    // Mismatched actual and forecast lengths.
    assert_refused(
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &[10.0, 12.0, 14.0],
            forecast: &[11.0, 13.0],
            in_sample: None,
            seasonal_period: 1,
        }),
        ErrorKind::InvalidInput,
        "length",
    );
    // Swapping initial_window (4) and seasonal_period (12) in rolling comparison.
    assert_refused(
        rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &[
                10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0,
            ],
            model_forecasts: &[22.5, 23.5],
            initial_window: 4,
            horizon: 1,
            seasonal_period: 12,
        }),
        ErrorKind::InvalidInput,
        "initial_window",
    );
}

#[test]
fn caller_safety_31_randomized_response() {
    let design = RandomizedResponseDesign::Mirrored { p: 0.75 };
    // Swapping yes_count (200) and total_count (90).
    assert_refused(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 200,
            total_count: 90,
            design,
            confidence_level: 0.95,
        }),
        ErrorKind::InvalidInput,
        "swapped",
    );
    // Passing 95.0 instead of 0.95 for confidence_level.
    assert_refused(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 90,
            total_count: 200,
            design,
            confidence_level: 95.0,
        }),
        ErrorKind::InvalidInput,
        "0.95",
    );
    // Passing percentage 75.0 into Mirrored design probability.
    assert_refused(
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: 90,
            total_count: 200,
            design: RandomizedResponseDesign::Mirrored { p: 75.0 },
            confidence_level: 0.95,
        }),
        ErrorKind::InvalidInput,
        "0.75",
    );
    // Passing percentage 5.0 as alpha in power calculation.
    assert_refused(
        randomized_response_power(&RandomizedResponsePowerInput {
            design,
            sample_size: 400,
            null_prevalence: 0.15,
            alt_prevalence: 0.25,
            alpha: 5.0,
        }),
        ErrorKind::InvalidInput,
        "0.05",
    );
}
