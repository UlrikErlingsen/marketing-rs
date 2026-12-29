// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Answers of the functions added for 0.5.0 where the exact value lies on a boundary, so that a last digit lost to
//! rounding must not decide them, and refusals of saved results that contradict themselves.
//!
//! The expected answers come from whole numbers: every line, budget and design here is built so that the boundary is
//! met exactly on paper.

use marketing::assortment::{AssortmentOptimizeInput, optimize_mnl_assortment};
use marketing::changepoint::{PeltCost, PeltInput, pelt_segment};
use marketing::clustering::{
    KMeansConfig, classify_nearest_centroid, kmeans, profile_clusters, standardize,
};
use marketing::conformal::{AciTrajectoryInput, aci_trajectory};
use marketing::conjoint::fit_conjoint;
use marketing::costing::{TdabcCase, TdabcPoolInput, tdabc_pool};
use marketing::discrete_choice::{
    ChoiceAlternative, ChoiceTask, ConditionalLogitFit, MAX_CHOICE_FEATURES, WtpIndices,
    fit_conditional_logit,
};
use marketing::driver::{driver_regression, johnson_relative_weights, shapley_r_squared};
use marketing::experiment::{
    DidObservation, DidSeMethod, IncrementalRoasInput, LeeBoundsInput, RobustSe, SwitchbackArm,
    SwitchbackInput, cuped_test, difference_in_differences, incremental_roas, lee_bounds,
    lin_ancova_test, switchback_zero_carryover, welch_t_test,
};
use marketing::forecast_accuracy::{
    ForecastAccuracyInput, RollingComparisonInput, forecast_accuracy,
    rolling_seasonal_naive_comparison,
};
use marketing::funnel::{
    CompetingRiskObs, CompetingRisksInput, CompetingRisksResult, competing_risks_cif,
};
use marketing::geo_experiment::{
    AugmentedScmInput, SdidContrastInput, SdidInput, SyntheticControlInput, SyntheticControlResult,
    TimeBasedRegressionInput, augmented_synthetic_control, sdid_weighted_contrast,
    synthetic_control, synthetic_did, time_based_regression,
};
use marketing::logistic::{self, Prepared, fit_firth};
use marketing::panel::{PanelData, fixed_effects, hausman_test_panel, pooled_ols, random_effects};
use marketing::pricing::{
    BidDeal, BidQuote, BidResponseFit, BidResponseFitInput, CrossDemandInput, LinearCrossDemandFit,
    MAX_PORTFOLIO_PRODUCTS, cross_price_elasticity, fit_bid_response, linear_cross_demand_fit,
};
use marketing::recommend::{AprioriConfig, mine_itemset_rules};
use marketing::sensitivity::{EValueContourCurveInput, e_value_contour_curve};
use marketing::stockout::{
    AvailabilityMnlFit, AvailabilityRegime, LatentStockoutPeriod, MAX_AVAILABILITY_PRODUCTS,
    StockoutDiversionInput, fit_availability_mnl, fit_latent_stockout, stockout_diversion,
};
use marketing::targeting::{
    FractionalUpliftInput, OpeObservation, PolicyOpeInput, evaluate_policy_ope,
    fractional_uplift_allocation,
};
use marketing::tracking::{
    PpiMeanInput, RandomizedResponseDesign, RandomizedResponseInput, TrendWave,
    cochran_armitage_trend, ppi_mean, randomized_response_prevalence,
};
use marketing::{Error, ErrorKind};

/// A repeatable stream of whole numbers in `0..below`.
struct Draws(u64);

impl Draws {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % below
    }
}

#[test]
fn a_test_period_on_the_fitted_line_has_no_effect_and_no_odds() {
    let r = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &[1.0, 2.0, 4.0],
        pre_treated: &[3.0, 4.0, 6.0],
        post_control: &[7.0],
        post_treated: &[9.0],
        confidence_level: 0.95,
        incremental_cost: Some(2.0),
    })
    .unwrap();
    assert_eq!((r.residual_std, r.cumulative_effect), (0.0, 0.0));
    assert_eq!((r.prob_positive, r.iroas), (None, Some(0.0)));

    // Whole numbers on the line `treated = level + slope * control`, with the slope a multiple of an eighth.
    let mut draws = Draws(20_261_223);
    for case in 0..4_000 {
        let n = 3 + draws.next(12) as usize;
        let t = 1 + draws.next(6) as usize;
        // Every other case draws from a few small numbers, so that effects and deviations often cancel in a sum.
        let below = if case % 2 == 0 { 1_000 } else { 5 };
        let (level, eighths) = (draws.next(2_000) as f64, draws.next(41) as f64 - 20.0);
        let line = |x: &f64| level + eighths * x / 8.0;
        let mut control: Vec<f64> = (0..n + t).map(|_| draws.next(below) as f64).collect();
        control[0] = below as f64;
        let treated: Vec<f64> = control.iter().map(line).collect();
        for lift in [0.0, 1.0, -1.0] {
            let post: Vec<f64> = treated[n..].iter().map(|y| y + lift).collect();
            let r = time_based_regression(&TimeBasedRegressionInput {
                pre_control: &control[..n],
                pre_treated: &treated[..n],
                post_control: &control[n..],
                post_treated: &post,
                confidence_level: 0.9,
                incremental_cost: None,
            })
            .unwrap();
            assert_eq!(r.residual_std, 0.0, "case {case}");
            assert_eq!(r.prob_positive, None, "case {case}, lift {lift}");
            for step in &r.cumulative_trajectory {
                assert_eq!(step.prob_positive, None, "case {case}, lift {lift}");
            }
            for (phi, point) in r.pointwise_effects.iter().zip(&r.pointwise_predictions) {
                assert_eq!(*phi, point.effect);
                assert!(
                    (phi - lift).abs() < 1e-9 && (*phi == 0.0) == (lift == 0.0),
                    "case {case}: {phi} for a lift of {lift}"
                );
            }
        }
    }
}

#[test]
fn a_small_effect_next_to_large_ones_that_cancel_is_kept() {
    let r = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &[1.0, 2.0, 3.0, 4.0],
        pre_treated: &[1.0, 2.0, 3.0, 4.0],
        post_control: &[0.0; 4],
        post_treated: &[1e40, 5.0, -1e40, -5.0],
        confidence_level: 0.95,
        incremental_cost: None,
    })
    .unwrap();
    let running: Vec<f64> = r
        .cumulative_trajectory
        .iter()
        .map(|s| s.cumulative_effect)
        .collect();
    assert_eq!(running, [1e40, 1e40, 5.0, 0.0]);
}

#[test]
fn a_small_real_spread_is_not_taken_for_rounding() {
    // Sales near a billion that differ from the line by a single unit.
    let control = [1e9, 1e9 + 1e6, 1e9 + 2e6, 1e9 + 3e6];
    let treated = [2e9 + 1.0, 2e9 + 2e6 - 1.0, 2e9 + 4e6 - 1.0, 2e9 + 6e6 + 1.0];
    let r = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &control,
        pre_treated: &treated,
        post_control: &[1e9],
        post_treated: &[2e9],
        confidence_level: 0.95,
        incremental_cost: None,
    })
    .unwrap();
    // The residuals are 1, -1, -1 and 1, so that s = sqrt(4 / 2).
    assert!((r.residual_std - 2.0_f64.sqrt()).abs() < 1e-6);
    assert!((r.prob_positive.unwrap() - 0.5).abs() < 1e-6);
}

#[test]
fn a_budget_used_up_exactly_is_priced_by_the_next_candidate() {
    let r = fractional_uplift_allocation(&FractionalUpliftInput {
        uplifts: &[0.3, 3.7, 0.46, 0.1],
        costs: &[0.03, 0.74, 0.23, 1.0],
        budget: 1.0,
    })
    .unwrap();
    assert_eq!(r.probabilities, [1.0, 1.0, 1.0, 0.0]);
    assert!((r.marginal_ratio - 0.1).abs() < 1e-15);

    // Costs in whole cents, and a budget that is the sum of the best candidates' cents.
    let mut draws = Draws(7);
    for case in 0..4_000 {
        let chosen = 2 + draws.next(30) as usize;
        let cents: Vec<u64> = (0..=chosen).map(|_| 1 + draws.next(5_000)).collect();
        let costs: Vec<f64> = cents.iter().map(|&c| c as f64 / 100.0).collect();
        // The ratio falls by one from candidate to candidate, down to 1.
        let uplifts: Vec<f64> = costs
            .iter()
            .enumerate()
            .map(|(i, c)| c * (chosen + 1 - i) as f64)
            .collect();
        let used: u64 = cents[..chosen].iter().sum();
        let allocate = |budget_cents: u64| {
            fractional_uplift_allocation(&FractionalUpliftInput {
                uplifts: &uplifts,
                costs: &costs,
                budget: budget_cents as f64 / 100.0,
            })
            .unwrap()
        };
        let r = allocate(used);
        assert!(
            r.probabilities[..chosen].iter().all(|&p| p == 1.0),
            "case {case}"
        );
        assert!(r.probabilities[chosen] < 1e-9, "case {case}");
        assert!((r.marginal_ratio - 1.0).abs() < 1e-12, "case {case}");
        // One cent less leaves the last of them partly funded.
        let r = allocate(used - 1);
        let short = 1.0 - 1.0 / cents[chosen - 1] as f64;
        assert!(
            (r.probabilities[chosen - 1] - short).abs() < 1e-8,
            "case {case}"
        );
        assert!((r.marginal_ratio - 2.0).abs() < 1e-12, "case {case}");
    }
}

#[test]
fn a_yes_rate_on_the_edge_of_the_design_is_in_bounds() {
    let estimate = |yes: u64, design| {
        randomized_response_prevalence(&RandomizedResponseInput {
            yes_count: yes as usize,
            total_count: 100,
            design,
            confidence_level: 0.95,
        })
        .unwrap()
    };
    let check = |none: u64, all: u64, design| {
        for (yes, share) in [(none, 0.0), (all, 1.0)] {
            let r = estimate(yes, design);
            assert_eq!(
                r.prevalence_unconstrained, share,
                "{yes} of 100, {design:?}"
            );
            assert!(r.in_bounds && r.prevalence_mle == share);
        }
        // One answer beyond either end is out of bounds.
        let (low, high) = (none.min(all), none.max(all));
        if low > 0 {
            assert!(!estimate(low - 1, design).in_bounds, "{design:?}");
        }
        if high < 100 {
            assert!(!estimate(high + 1, design).in_bounds, "{design:?}");
        }
    };
    for a in 0..=100_u64 {
        if a != 50 {
            let p = a as f64 / 100.0;
            check(100 - a, a, RandomizedResponseDesign::Mirrored { p });
            check(100 - a, a, RandomizedResponseDesign::Disguised { p });
        }
        for b in 0..100 - a {
            let design = RandomizedResponseDesign::Forced {
                p_forced_yes: a as f64 / 100.0,
                p_forced_no: b as f64 / 100.0,
            };
            check(a, 100 - b, design);
        }
    }
}

#[test]
fn a_saved_curve_without_its_incidences_is_refused() {
    let mut r = competing_risks_cif(&CompetingRisksInput {
        observations: &[
            CompetingRiskObs {
                time: 1.0,
                cause: Some(0),
            },
            CompetingRiskObs {
                time: 2.0,
                cause: None,
            },
        ],
        n_causes: 1,
    })
    .unwrap();
    assert_eq!(r.cif_at(0, 1.0).unwrap(), 0.5);
    r.steps[0].cumulative_incidence.clear();
    assert_eq!(
        r.cif_at(0, 1.0).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn saved_fits_above_the_size_limits_are_refused() {
    let shares = |products: usize| {
        let mut fit: AvailabilityMnlFit = fit_availability_mnl(&[AvailabilityRegime {
            available: vec![true, true],
            sales: vec![40.0, 20.0],
            outside_sales: 40.0,
        }])
        .unwrap();
        fit.utilities = vec![0.0; products];
        fit.standard_errors = vec![0.0; products];
        // Equal utilities of zero share the choices equally with the outside option.
        let share = 1.0 / (products + 1) as f64;
        fit.full_assortment_shares = vec![share; products];
        fit.full_outside_share = share;
        fit.full_capture_rate = products as f64 * share;
        fit.diversion_matrix = vec![1.0 / products as f64; products * products];
        (0..products).for_each(|i| fit.diversion_matrix[i * products + i] = 0.0);
        let mask = vec![true; products];
        let regime = AvailabilityRegime {
            available: mask.clone(),
            sales: vec![1.0; products],
            outside_sales: 1.0,
        };
        [
            fit.predict_shares(&mask).map(|_| ()),
            fit.predict_regime_shares(&[regime]).map(|_| ()),
            fit.single_stockout_impacts().map(|_| ()),
        ]
    };
    assert!(shares(MAX_AVAILABILITY_PRODUCTS).iter().all(Result::is_ok));
    for refused in shares(MAX_AVAILABILITY_PRODUCTS + 1) {
        assert_eq!(refused.unwrap_err().kind(), ErrorKind::WorkLimit);
    }

    let choice = |features: usize| {
        let option = |value: f64, count: f64| ChoiceAlternative {
            features: vec![value],
            chosen_count: count,
        };
        let mut fit: ConditionalLogitFit = fit_conditional_logit(&[ChoiceTask {
            alternatives: vec![option(0.0, 40.0), option(1.0, 60.0)],
        }])
        .unwrap();
        fit.coefficients = vec![0.0; features];
        fit.standard_errors = vec![1.0; features];
        fit.z_statistics = vec![0.0; features];
        fit.p_values = vec![1.0; features];
        fit.covariance = vec![0.0; features * features];
        (0..features).for_each(|i| fit.covariance[i * features + i] = 1.0);
        let (low, high) = (vec![0.0; features], vec![1.0; features]);
        let task = ChoiceTask {
            alternatives: vec![
                ChoiceAlternative {
                    features: low.clone(),
                    chosen_count: 1.0,
                },
                ChoiceAlternative {
                    features: high.clone(),
                    chosen_count: 1.0,
                },
            ],
        };
        [
            fit.predict_shares(&[&low, &high]).map(|_| ()),
            fit.predict_task_probabilities(&task).map(|_| ()),
        ]
    };
    assert!(choice(MAX_CHOICE_FEATURES).iter().all(Result::is_ok));
    for refused in choice(MAX_CHOICE_FEATURES + 1) {
        assert_eq!(refused.unwrap_err().kind(), ErrorKind::WorkLimit);
    }

    let demand = |products: usize| {
        let mut fit: LinearCrossDemandFit = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&[1.0, 2.0, 3.0, 5.0]],
            quantities: &[&[9.0, 7.0, 6.0, 1.0]],
        })
        .unwrap();
        fit.n_products = products;
        fit.intercepts = vec![1.0; products];
        fit.slopes = vec![0.0; products * products];
        fit.slope_standard_errors = vec![Some(1.0); products * products];
        fit.t_statistics = vec![Some(0.0); products * products];
        fit.p_values = vec![Some(1.0); products * products];
        fit.predict_quantities(&vec![2.0; products])
    };
    assert!(demand(MAX_PORTFOLIO_PRODUCTS).is_ok());
    assert_eq!(
        demand(MAX_PORTFOLIO_PRODUCTS + 1).unwrap_err().kind(),
        ErrorKind::WorkLimit
    );
}

#[test]
fn a_demand_line_without_a_cross_effect_shows_none() {
    let p1 = [
        11.0, 20.0, 11.0, 11.0, 16.0, 12.0, 13.0, 21.0, 13.0, 21.0, 10.0,
    ];
    let p2 = [
        19.0, 13.0, 11.0, 20.0, 20.0, 13.0, 12.0, 13.0, 15.0, 15.0, 19.0,
    ];
    let q1 = p1.map(|p| 300.0 - 6.0 * p);
    let q2 = p2.map(|p| 300.0 - 2.0 * p);
    let fit = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&p1, &p2],
        quantities: &[&q1, &q2],
    })
    .unwrap();
    assert_eq!((fit.slopes[1], fit.slopes[2]), (0.0, 0.0));
    assert_eq!(fit.residual_stds, [0.0, 0.0]);
    for list in [&fit.slope_standard_errors, &fit.t_statistics, &fit.p_values] {
        assert_eq!(list[..], [None; 4]);
    }
    assert_eq!(fit.r_squared, [1.0, 1.0]);

    // Three products, prices in units that binary64 holds exactly, and slopes that are often zero.
    let mut draws = Draws(5);
    for case in 0..4_000 {
        let n = 6 + draws.next(20) as usize;
        let unit = [1.0, 8.0, 64.0][case % 3];
        let prices: Vec<Vec<u64>> = (0..3)
            .map(|_| (0..n).map(|_| 100 + draws.next(100)).collect())
            .collect();
        let slopes: Vec<i64> = (0..9)
            .map(|_| [0, 0, -3, 2, 7][draws.next(5) as usize])
            .collect();
        let quantities: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                (0..n)
                    .map(|t| {
                        let moved: i64 = (0..3)
                            .map(|j| slopes[3 * i + j] * prices[j][t] as i64)
                            .sum();
                        (9_000 + moved) as f64 / unit
                    })
                    .collect()
            })
            .collect();
        let prices: Vec<Vec<f64>> = prices
            .iter()
            .map(|p| p.iter().map(|&p| p as f64 / unit).collect())
            .collect();
        let fit = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&prices[0], &prices[1], &prices[2]],
            quantities: &[&quantities[0], &quantities[1], &quantities[2]],
        });
        let Ok(fit) = fit else { continue };
        for (k, &slope) in slopes.iter().enumerate() {
            assert!((fit.slopes[k] - slope as f64).abs() < 1e-10, "case {case}");
            assert!(slope != 0 || fit.slopes[k] == 0.0, "case {case}, slope {k}");
            assert_eq!(fit.p_values[k], None, "case {case}, slope {k}: {fit:?}");
        }
    }
}

#[test]
fn a_small_spread_around_a_demand_line_is_kept() {
    // One unit of sales off the line, among sales of a billion.
    let p1 = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
    let p2 = [7.0, 9.0, 6.0, 9.0, 5.0, 8.0];
    let mut q1 = p1.map(|p| 1e9 - 1e6 * p);
    q1[2] += 1.0;
    let fit = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&p1, &p2],
        quantities: &[&q1, &p1],
    })
    .unwrap();
    assert!(fit.residual_stds[0] > 0.1);
    let p = fit.p_values[1].unwrap();
    assert!(p > 0.01 && p < 1.0);
    // The other product lies on a plane.
    assert_eq!(fit.p_values[2..], [None, None]);
}

#[test]
fn an_exact_mix_of_donors_has_no_ratio_of_errors() {
    let run = |unit: f64, pre: &[u64], a: &[u64], b: &[u64], post: [u64; 3]| {
        let of = |v: &[u64]| -> Vec<f64> { v.iter().map(|&v| v as f64 / unit).collect() };
        let (pre, a, b, post) = (of(pre), of(a), of(b), of(&post));
        synthetic_control(&SyntheticControlInput {
            treated_pre: &pre,
            donors_pre: &[&a, &b],
            predictor_weights: None,
            treated_post: &post[..1],
            donors_post: &[&post[1..2], &post[2..]],
        })
        .unwrap()
    };
    let r = run(1.0, &[3, 4], &[1, 2], &[6, 7], [8, 1, 6]);
    assert_eq!((r.pre_rmse, r.post_pre_rmse_ratio), (0.0, None));
    for unit in [1.0, 8.0, 64.0] {
        for a in 1..10 {
            for b in a + 1..=10 {
                for t in a..=b {
                    let rows = [t, a, b].map(|v| [v, v + 1, v + 3]);
                    let r = run(unit, &rows[0], &rows[1], &rows[2], [t + 3, a + 2, b + 2]);
                    assert_eq!(r.post_pre_rmse_ratio, None, "{unit} {a} {b} {t}: {r:?}");
                    assert_eq!(r.pre_gaps, [0.0; 3]);
                }
            }
        }
    }
    // One unit off the mix, among outcomes of a billion, still counts.
    let r = run(
        1.0,
        &[1_000_000_003, 1_000_000_005],
        &[1_000_000_001, 1_000_000_002],
        &[1_000_000_006, 1_000_000_007],
        [1_000_000_008, 1_000_000_001, 1_000_000_006],
    );
    assert!(r.pre_rmse > 0.1 && r.post_pre_rmse_ratio.is_some());
}

#[test]
fn capacity_used_to_the_last_minute_is_not_exceeded() {
    let run = |times: &[f64], counts: &[f64], capacity: f64| {
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 700.0,
            practical_capacity: capacity,
            driver_unit_times: times,
            cases: &[TdabcCase {
                base_time: 0.0,
                driver_counts: counts,
            }],
        })
        .unwrap()
    };
    for r in [run(&[0.1, 0.3], &[6.0, 1.0], 0.9), run(&[0.1], &[3.0], 0.3)] {
        assert!(!r.over_capacity);
        assert_eq!((r.unused_capacity, r.unused_capacity_cost), (0.0, 0.0));
        assert_eq!(r.utilization_ratio, 1.0);
    }
    // Times in tenths and hundredths, against the capacity they use and one hundredth to either side.
    for time in 1..100u32 {
        for count in 1..100u32 {
            let used = time * count;
            let at = |hundredths: u32| {
                run(
                    &[f64::from(time) / 100.0],
                    &[f64::from(count)],
                    f64::from(hundredths) / 100.0,
                )
            };
            assert!(!at(used).over_capacity && at(used).unused_capacity == 0.0);
            assert!(!at(used + 1).over_capacity && at(used + 1).unused_capacity > 0.0);
            if used > 1 {
                assert!(at(used - 1).over_capacity && at(used - 1).unused_capacity < 0.0);
            }
        }
    }
}

#[test]
fn a_period_with_a_zero_counterfactual_has_no_relative_effect() {
    let control = [12.0, 15.0, 11.0, 14.0, 18.0, 13.0, 16.0];
    let r = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &control,
        pre_treated: &control.map(|c| 3.0 * c),
        post_control: &[0.0, 10.0],
        post_treated: &[1.0, 33.0],
        confidence_level: 0.9,
        incremental_cost: None,
    })
    .unwrap();
    assert_eq!(r.pointwise_predictions[0].relative_effect, None);
    let lift = r.pointwise_predictions[1].relative_effect.unwrap();
    assert!((lift - 0.1).abs() < 1e-14);
}

#[test]
fn a_forecast_that_ties_with_the_naive_one_is_not_better() {
    let run = |forecast: f64| {
        rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &[9.0, 0.4, 0.3],
            model_forecasts: &[forecast],
            initial_window: 2,
            horizon: 1,
            seasonal_period: 1,
        })
        .unwrap()
        .percent_better
    };
    assert_eq!(run(0.2), 0.0);
    assert_eq!(run(0.2001), 100.0);
    assert_eq!(run(0.1999), 0.0);
}

#[test]
fn a_level_that_reaches_zero_covers_all() {
    let mut history = vec![true; 10];
    history.push(false);
    let t = aci_trajectory(&AciTrajectoryInput {
        initial_alpha: 0.5,
        target_alpha: 0.5,
        gamma: 0.1,
        missed_history: &history,
    })
    .unwrap();
    assert!(t.levels[10] <= 0.0 && t.levels[10] > -1e-15);
    assert_eq!((t.cover_all_steps, t.interior_steps), (1, 10));
}

#[test]
fn a_curve_that_ends_at_the_e_value_keeps_its_length() {
    for (risk_ratio, max_rr_ud) in [(1.0125, 1.125), (1.056_25, 1.3)] {
        let curve = e_value_contour_curve(&EValueContourCurveInput {
            risk_ratio,
            max_rr_ud,
            n_points: 5,
        })
        .unwrap();
        let start = risk_ratio + 0.05 * (max_rr_ud - risk_ratio);
        assert!((curve.points[0].rr_ud - start).abs() < 1e-12);
    }
}

fn kind<T: std::fmt::Debug>(r: Result<T, marketing::Error>) -> ErrorKind {
    r.unwrap_err().kind()
}

#[test]
fn a_saved_curve_that_contradicts_itself_is_refused() {
    let observations: Vec<_> = (1..=5)
        .map(|t| CompetingRiskObs {
            time: f64::from(t),
            cause: (t < 4).then_some(t as usize % 2),
        })
        .collect();
    let good = competing_risks_cif(&CompetingRisksInput {
        observations: &observations,
        n_causes: 2,
    })
    .unwrap();
    assert!((good.overall_survival_at(2.5).unwrap() - 0.6).abs() < 1e-12);
    let refused = |change: &dyn Fn(&mut CompetingRisksResult)| {
        let mut r = good.clone();
        change(&mut r);
        let kinds = [kind(r.overall_survival_at(2.5)), kind(r.cif_at(0, 2.5))];
        assert_eq!(kinds[0], kinds[1]);
        kinds[0]
    };
    assert_eq!(refused(&|r| r.steps.reverse()), ErrorKind::InvalidInput);
    assert_eq!(
        refused(&|r| r.steps[0].time = f64::NAN),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        refused(&|r| r.steps[1].overall_survival = f64::NAN),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        refused(&|r| r.steps[1].cumulative_incidence[1] = 7.0),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        refused(&|r| r.steps[1].cumulative_incidence.push(0.0)),
        ErrorKind::InvalidInput
    );
    assert_eq!(refused(&|r| r.n_causes = 300), ErrorKind::WorkLimit);
}

#[test]
fn a_saved_stockout_fit_with_a_missing_product_is_refused() {
    let mut fit = fit_availability_mnl(&[AvailabilityRegime {
        available: vec![true; 3],
        sales: vec![10.0; 3],
        outside_sales: 40.0,
    }])
    .unwrap();
    assert!(fit.single_stockout_impacts().is_ok());
    fit.utilities.pop();
    assert_eq!(kind(fit.single_stockout_impacts()), ErrorKind::InvalidInput);
}

#[test]
fn a_saved_bid_fit_out_of_range_is_refused() {
    let fit = fit_bid_response(&BidResponseFitInput {
        prices: &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
        covariates: &[],
        won: &[true, true, false, true, false, false],
    })
    .unwrap();
    let all = |fit: &BidResponseFit| {
        let covariates = vec![0.0; fit.covariate_slopes.len()];
        let column = [0.0];
        let columns: Vec<&[f64]> = covariates.iter().map(|_| &column[..]).collect();
        [
            fit.win_probability(1.5, &covariates).map(|_| ()),
            fit.expected_contribution(&BidQuote {
                price: 1.5,
                unit_cost: 0.5,
                quantity: 1.0,
                covariates: &covariates,
            })
            .map(|_| ()),
            fit.optimal_bid(&BidDeal {
                unit_cost: 0.5,
                quantity: 1.0,
                covariates: &covariates,
            })
            .map(|_| ()),
            fit.predict_win_probabilities(&[1.5], &columns).map(|_| ()),
        ]
    };
    for (slopes, intercept, expected) in [
        (62, 1.0, None),
        (63, 1.0, Some(ErrorKind::WorkLimit)),
        (0, f64::NAN, Some(ErrorKind::InvalidInput)),
        (0, f64::INFINITY, Some(ErrorKind::InvalidInput)),
    ] {
        let mut fit = fit.clone();
        fit.covariate_slopes = vec![0.0; slopes];
        fit.standard_errors = vec![1.0; 2 + slopes];
        fit.intercept = intercept;
        for r in all(&fit) {
            assert_eq!(r.err().map(|e| e.kind()), expected);
        }
    }

    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        let mut fit = fit.clone();
        fit.standard_errors[1] = bad;
        for r in all(&fit) {
            assert_eq!(kind(r), ErrorKind::InvalidInput);
        }
    }

    let mut demand: LinearCrossDemandFit = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&[1.0, 2.0, 3.0, 5.0]],
        quantities: &[&[9.0, 7.0, 6.0, 1.0]],
    })
    .unwrap();
    demand.intercepts[0] = f64::INFINITY;
    assert_eq!(
        kind(demand.predict_quantities(&[2.0])),
        ErrorKind::InvalidInput
    );
}

#[test]
fn a_saved_choice_fit_without_its_weights_is_refused() {
    let mut choice = fit_conditional_logit(&[ChoiceTask {
        alternatives: [(0.0, 40.0), (1.0, 60.0)]
            .map(|(value, chosen_count)| ChoiceAlternative {
                features: vec![value],
                chosen_count,
            })
            .to_vec(),
    }])
    .unwrap();
    choice.coefficients.clear();
    assert_eq!(
        kind(choice.predict_shares(&[&[], &[]])),
        ErrorKind::InvalidInput
    );
}

#[test]
fn a_gap_in_a_period_without_weight_is_kept() {
    let run = |pre: &[f64], donors: &[&[f64]], weights: &[f64]| {
        let post: Vec<[f64; 1]> = (0..donors.len())
            .map(|j| [30.0 + 10.0 * j as f64])
            .collect();
        let post: Vec<&[f64]> = post.iter().map(|p| &p[..]).collect();
        synthetic_control(&SyntheticControlInput {
            treated_pre: pre,
            donors_pre: donors,
            predictor_weights: Some(weights),
            treated_post: &[40.0],
            donors_post: &post,
        })
        .unwrap()
    };
    let r = run(&[5.0, 30.0], &[&[2.0, 10.0], &[8.0, 20.0]], &[1.0, 0.0]);
    assert_eq!(
        (&r.pre_fitted[..], &r.pre_gaps[..]),
        (&[5.0, 15.0][..], &[0.0, 15.0][..])
    );
    assert_eq!((r.pre_rmse, r.post_pre_rmse_ratio), (0.0, None));
    let r = run(&[5.0, 30.0], &[&[5.0, 10.0]], &[1.0, 0.0]);
    assert_eq!((&r.pre_gaps[..], r.pre_rmse), (&[0.0, 20.0][..], 0.0));

    // Treated outcomes at one third of the way between the donors, and one last digit off it in one period.
    let step = 2.0_f64.powi(-50);
    let donors: [&[f64]; 2] = [&[0.0, 3.0, 6.0], &[3.0, 9.0, 0.0]];
    assert_eq!(run(&[1.0, 5.0, 4.0], &donors, &[1.0; 3]).pre_gaps, [0.0; 3]);
    let r = run(&[1.0, 5.0 + step, 4.0], &donors, &[1.0; 3]);
    // The differences between the donors are 3, 6 and -6, so that the best share moves by 6 / 81 of the step.
    let left = step * (1.0 - 36.0 / 81.0_f64).sqrt() / 3.0_f64.sqrt();
    assert!((r.pre_rmse / left - 1.0).abs() < 1e-9, "{r:?}");
    assert!(r.post_pre_rmse_ratio.is_some());
}

#[test]
fn a_real_slope_between_nearly_equal_prices_is_kept() {
    let d = 2.0_f64.powi(-20);
    let x = [10.0, 10.0, 30.0, 30.0];
    let y = [100.0 - d, 100.0 + d, 100.0625 - d, 100.0625 + d];
    let q: Vec<f64> = x
        .iter()
        .zip(&y)
        .map(|(x, y)| 4000.0 - 100.0 * x + y / 4.0)
        .collect();
    let fit = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&x, &y],
        quantities: &[&q, &x],
    })
    .unwrap();
    assert!((fit.slopes[0] + 100.0).abs() < 1e-12 && (fit.slopes[1] - 0.25).abs() < 1e-12);
    assert_eq!((fit.slopes[2], fit.slopes[3]), (1.0, 0.0));
    assert!(fit.p_values[1].is_none_or(|p| p < 1e-6), "{fit:?}");
    assert_eq!(fit.p_values[3], None);
    let predicted = fit.predict_quantities(&[x[0], y[0]]).unwrap()[0];
    assert!((predicted - q[0]).abs() < 1e-9);

    // The residuals are d, -d, -d and d around `4 + p`.
    let fit = |d: f64| {
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&[0.0, 1.0, 3.0, 4.0]],
            quantities: &[&[4.0 + d, 5.0 - d, 7.0 - d, 8.0 + 2.0 * d]],
        })
        .unwrap()
    };
    // One last digit is no spread, because the rounding of calculated quantities explains it.
    let last_digit = fit(2.0_f64.powi(-50));
    assert_eq!(last_digit.residual_stds, [0.0]);
    assert_eq!(last_digit.p_values, [None]);
    let d = 2.0_f64.powi(-16);
    let fit = fit(d);
    // The last residual is 2 d, which the store holds near 8. The fit takes up part of it: squares of 7 less
    // 1 / 4 for the level and 4 / 10 for the slope.
    let expected = d * ((7.0 - 0.25 - 0.4) / 2.0_f64).sqrt();
    assert!(
        (fit.residual_stds[0] / expected - 1.0).abs() < 1e-9,
        "{fit:?} {expected}"
    );
}

#[test]
fn a_spread_above_the_last_digits_leaves_doubt() {
    let run = |d: f64, scale: f64| {
        time_based_regression(&TimeBasedRegressionInput {
            pre_control: &[0.0, scale, 3.0 * scale, 4.0 * scale],
            pre_treated: &[d, scale - d, 3.0 * scale - d, 4.0 * scale + d],
            post_control: &[2.0 * scale],
            post_treated: &[2.0 * scale + d],
            confidence_level: 0.95,
            incremental_cost: None,
        })
        .unwrap()
    };
    // The rounding of calculated sales explains a few last digits. Whole numbers have none, so one unit is a spread.
    let last_digits = run(2.0_f64.powi(-50), 1.0);
    assert_eq!(
        (last_digits.residual_std, last_digits.prob_positive),
        (0.0, None)
    );
    for (d, scale) in [(2.0_f64.powi(-16), 1.0), (1.0, 2.0_f64.powi(48))] {
        let r = run(d, scale);
        // The residuals are d, -d, -d and d, and Student's t with 2 degrees of freedom gives 1/2 + 1 / (2 sqrt 6).
        assert!((r.residual_std / d - 2.0_f64.sqrt()).abs() < 1e-12);
        assert!((r.cumulative_scale.unwrap() / d - 2.5_f64.sqrt()).abs() < 1e-12);
        assert!((r.prob_positive.unwrap() - (0.5 + 0.5 / 6.0_f64.sqrt())).abs() < 1e-12);
    }

    // Around a perfect line, the effect of the first period is the whole effect.
    let d = 2.0_f64.powi(-48);
    let line = [0.0, 1.0, 3.0, 4.0];
    let r = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &line,
        pre_treated: &line,
        post_control: &[0.0, 4.0],
        post_treated: &[d, 4.0],
        confidence_level: 0.95,
        incremental_cost: None,
    })
    .unwrap();
    assert_eq!(
        (&r.pointwise_effects[..], r.cumulative_effect),
        (&[d, 0.0][..], d)
    );
    assert_eq!((r.residual_std, r.prob_positive), (0.0, None));
}

/// Gives the curve `observed` people with one event in each of its two steps, `first` and `second` at risk.
fn follow(r: &mut CompetingRisksResult, observed: u64, first: u64, second: u64) {
    (r.n_observations, r.total_censored) = (observed, observed - 2);
    let (mut survival, mut hazard) = (1.0, 0.0);
    for (step, at_risk) in r.steps.iter_mut().zip([first, second]) {
        let share = 1.0 / at_risk as f64;
        step.at_risk = at_risk;
        (step.total_hazard, step.cause_hazards[0]) = (share, share);
        step.cif_increments[0] = survival * share;
        survival *= 1.0 - share;
        hazard += share;
        step.cumulative_hazards[0] = hazard;
        step.overall_survival = survival;
        (step.total_cif, step.cumulative_incidence[0]) = (1.0 - survival, 1.0 - survival);
    }
}

#[test]
fn a_saved_curve_that_does_not_follow_from_its_counts_is_refused() {
    let observations = [1.0, 2.0, 3.0, 4.0].map(|time| CompetingRiskObs {
        time,
        cause: (time < 3.0).then_some(0),
    });
    let good = competing_risks_cif(&CompetingRisksInput {
        observations: &observations,
        n_causes: 1,
    })
    .unwrap();
    // The survival goes through a logarithm, whose last digit differs between platforms.
    assert!((good.cif_at(0, 2.0).unwrap() - 0.5).abs() < 1e-15);
    assert!((good.overall_survival_at(2.0).unwrap() - 0.5).abs() < 1e-15);
    let changes: [&dyn Fn(&mut CompetingRisksResult); 25] = [
        &|r| r.steps[0].cumulative_incidence[0] = 1.0000000000005,
        &|r| r.steps[1].overall_survival = 1.0000000000005,
        &|r| r.steps[1].cumulative_incidence[0] = 0.125,
        &|r| r.steps[1].cumulative_incidence[0] = 0.75,
        &|r| r.steps[1].overall_survival = 0.6,
        &|r| r.steps[1].cause_events[0] = 9,
        &|r| r.steps[0].at_risk = 0,
        // Counts that contradict each other, although every step follows from its own.
        &|r| r.steps[1].total_events = 2,
        &|r| r.steps[1].total_hazard = 2.0,
        &|r| drop(r.steps.pop()),
        &|r| {
            let step = &mut r.steps[1];
            (step.at_risk, step.total_events, step.cause_events[0]) = (6, 2, 2);
            (step.total_hazard, step.cause_hazards[0]) = (2.0 / 6.0, 2.0 / 6.0);
        },
        &|r| r.steps[1].at_risk = 4,
        &|r| r.steps[0].censored = 1,
        &|r| r.total_events[0] = 3,
        &|r| r.total_censored = 3,
        &|r| r.n_observations = 5,
        &|r| r.max_time = 2.0,
        &|r| r.steps[0].cause_hazards[0] = 0.5,
        &|r| r.steps[0].cif_increments[0] = 0.5,
        &|r| r.steps[1].cumulative_hazards[0] = 0.5,
        &|r| r.steps[1].total_cif = 0.4,
        &|r| r.steps[1].cumulative_hazards.clear(),
        // Nobody can leave before the first step at time zero, or between two times that touch.
        &|r| {
            (r.n_observations, r.total_censored) = (5, 3);
            r.steps[0].time = 0.0;
        },
        &|r| {
            follow(r, 5, 4, 2);
            r.steps[1].time = 1.0_f64.next_up();
        },
        &|r| (r.n_causes, r.total_events) = (0, vec![]),
    ];
    // The same curve with someone censored between the steps, or before the first, is one the function returns.
    let mut between = good.clone();
    follow(&mut between, 5, 4, 2);
    assert!(between.cif_at(0, 2.0).is_ok(), "{between:?}");
    between.steps[1].time = 1.0_f64.next_up().next_up();
    assert!(between.cif_at(0, 2.0).is_ok());
    // More people than the function takes.
    let many = CompetingRisksResult {
        n_observations: 2_000_001,
        total_censored: 2_000_001,
        total_events: vec![0],
        steps: vec![],
        ..good.clone()
    };
    assert_eq!(kind(many.cif_at(0, 2.0)), ErrorKind::WorkLimit);
    for (i, change) in changes.iter().enumerate() {
        let mut r = good.clone();
        change(&mut r);
        assert_eq!(
            kind(r.cif_at(0, 2.0)),
            ErrorKind::InvalidInput,
            "change {i}"
        );
        assert_eq!(
            kind(r.overall_survival_at(2.0)),
            ErrorKind::InvalidInput,
            "change {i}"
        );
    }

    // Every curve that the function returns passes the check, also a long one with many causes.
    let mut draws = Draws(77);
    for case in 0..300 {
        let n_causes = 1 + draws.next(6) as usize;
        let count = if case < 295 { 40 } else { 20_000 };
        let observations: Vec<_> = (0..1 + draws.next(count))
            .map(|_| CompetingRiskObs {
                time: draws.next(3 * count) as f64 / 7.0,
                cause: Some(draws.next(8) as usize).filter(|&k| k < n_causes),
            })
            .collect();
        let r = competing_risks_cif(&CompetingRisksInput {
            observations: &observations,
            n_causes,
        })
        .unwrap();
        assert!(r.cif_at(0, 5.0).is_ok() && r.overall_survival_at(5.0).is_ok());
    }
}

#[test]
fn a_saved_fit_above_the_limit_is_refused_whatever_is_asked() {
    let stockout = |n: usize| {
        let mut fit = fit_availability_mnl(&[AvailabilityRegime {
            available: vec![true; MAX_AVAILABILITY_PRODUCTS],
            sales: vec![30.0; MAX_AVAILABILITY_PRODUCTS],
            outside_sales: 50.0,
        }])
        .unwrap();
        fit.utilities.resize(n, 0.0);
        fit
    };
    assert_eq!(
        stockout(MAX_AVAILABILITY_PRODUCTS)
            .predict_regime_shares(&[])
            .unwrap(),
        []
    );
    assert_eq!(
        kind(stockout(MAX_AVAILABILITY_PRODUCTS + 1).predict_regime_shares(&[])),
        ErrorKind::WorkLimit
    );

    let alternative = |features: Vec<f64>, chosen_count| ChoiceAlternative {
        features,
        chosen_count,
    };
    let fit = fit_conditional_logit(&[ChoiceTask {
        alternatives: vec![
            alternative(vec![0.0, 0.0], 10.0),
            alternative(vec![1.0, 2.0], 20.0),
            alternative(vec![2.0, 5.0], 10.0),
        ],
    }])
    .unwrap();
    let choice = |n: usize| {
        let mut coefficients = vec![0.0; n];
        (coefficients[0], coefficients[1]) = (4.0, -2.0);
        let mut covariance = vec![0.0; n * n];
        (0..n).for_each(|i| covariance[i * n + i] = 1.0);
        let mut p_values = vec![1.0; n];
        (p_values[0], p_values[1]) = (6.334_248_366_623_973e-5, 0.045_500_263_896_358_42);
        ConditionalLogitFit {
            covariance,
            standard_errors: vec![1.0; n],
            z_statistics: coefficients.clone(),
            p_values,
            coefficients,
            ..fit.clone()
        }
        .marginal_wtp(WtpIndices {
            feature_index: 0,
            price_index: 1,
        })
    };
    assert_eq!(choice(MAX_CHOICE_FEATURES).unwrap().wtp, 2.0);
    assert_eq!(kind(choice(MAX_CHOICE_FEATURES + 1)), ErrorKind::WorkLimit);
}

#[test]
fn amounts_near_the_largest_number_follow_the_same_rules() {
    let share = |unit: f64| {
        let r = fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &[1.5 * unit],
            costs: &[1.5 * unit],
            budget: unit,
        })
        .unwrap();
        (r.probabilities[0], r.expected_cost / unit, r.marginal_ratio)
    };
    assert_eq!(share(1e308), share(1.0));
    assert!((share(1e308).0 - 2.0 / 3.0).abs() < 1e-15);
}

#[test]
fn a_decimal_budget_used_up_exactly_leaves_nothing_for_the_next_candidate() {
    // Costs and budget in cents. The uplift falls from candidate to candidate, and is far above the cost.
    let allocate = |cents: &[u64], budget: u64| {
        let r = fractional_uplift_allocation(&FractionalUpliftInput {
            uplifts: &(cents.iter().enumerate())
                .map(|(i, &c)| c as f64 * (2_000 - i) as f64)
                .collect::<Vec<_>>(),
            costs: &cents.iter().map(|&c| c as f64 / 100.0).collect::<Vec<_>>(),
            budget: budget as f64 / 100.0,
        });
        r.unwrap()
    };
    let close = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 1e-12, "{a} and {b}");
    let used_up = |cents: &[u64], funded: usize| {
        let budget: u64 = cents[..funded].iter().sum();
        let r = allocate(cents, budget);
        let (all, none) = r.probabilities.split_at(funded);
        assert!(all.iter().all(|&p| p == 1.0), "{} for {funded}", cents[0]);
        assert!(none.iter().all(|&p| p == 0.0), "{} for {funded}", cents[0]);
        assert_eq!(r.expected_cost, budget as f64 / 100.0);
        let uplift = |i: usize| cents[i] * (2_000 - i as u64);
        close(
            r.expected_uplift,
            (0..funded).map(uplift).sum::<u64>() as f64,
        );
        // More budget goes to the next candidate, if there is one.
        if funded < cents.len() {
            close(r.marginal_ratio, 100.0 * (2_000 - funded) as f64);
        } else {
            assert_eq!(r.marginal_ratio, 0.0);
        }
    };
    // 1,000 messages at 0.15 are a little less than 150 as stored, and 1,000 at 0.10 a little more than 100.
    used_up(&[15; 1_500], 1_000);
    used_up(&[10; 1_500], 1_000);
    for cost in 1..100 {
        for funded in [2, 5, 10, 20, 50, 100] {
            used_up(&vec![cost; funded + 1], funded);
            used_up(&vec![cost; funded], funded);
        }
    }

    // One cent that is left is a real chance for the next message, also after a candidate at 1,000,000.
    let one_cent_left = |cents: &[u64], funded: usize| {
        let budget = cents[..funded].iter().sum::<u64>() + 1;
        let r = allocate(cents, budget);
        assert!(r.probabilities[..funded].iter().all(|&p| p == 1.0));
        assert!((r.probabilities[funded] - 1.0 / cents[funded] as f64).abs() < 1e-8);
        assert_eq!(r.expected_cost, budget as f64 / 100.0);
        close(r.marginal_ratio, 100.0 * (2_000 - funded) as f64);
    };
    one_cent_left(&[15; 1_500], 1_000);
    let mut with_a_large_one = vec![15; 1_500];
    with_a_large_one[0] = 100_000_000;
    one_cent_left(&with_a_large_one, 1);
    one_cent_left(&with_a_large_one, 1_000);
    used_up(&with_a_large_one, 1_000);
}

#[test]
fn a_bound_of_no_effect_is_zero_when_answers_are_missing() {
    let r = lee_bounds(&LeeBoundsInput {
        control_invited: 11,
        control_outcomes: &[1.0, 0.0, 0.0, 0.0, 0.0],
        treatment_invited: 11,
        treatment_outcomes: &[1.0, 0.0, 0.0],
    })
    .unwrap();
    assert_eq!(r.lower_bound, 0.0);
}

#[test]
fn a_bound_of_signed_outcomes_that_cancel_is_zero() {
    let bounds = |control: &[f64], treatment: &[f64], invited| {
        lee_bounds(&LeeBoundsInput {
            control_invited: invited,
            control_outcomes: control,
            treatment_invited: invited,
            treatment_outcomes: treatment,
        })
        .unwrap()
    };
    let treatment = [-6.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 30.0];
    let r = bounds(&[0.0; 7], &treatment, 8);
    assert_eq!((r.lower_bound, r.upper_bound), (0.0, 36.0 / 7.0));
    let r = bounds(&treatment, &[0.0; 7], 8);
    assert_eq!((r.lower_bound, r.upper_bound), (-36.0 / 7.0, 0.0));
    for m in 3..=12 {
        for a in 1..=15 {
            for b in 0..=a {
                let (a, b) = (f64::from(a), f64::from(b));
                let mut treatment = vec![0.0; m + 1];
                treatment[..4].copy_from_slice(&[-a, b, a - b, 30.0]);
                let r = bounds(&vec![0.0; m], &treatment, m + 1);
                assert_eq!(r.lower_bound, 0.0, "{m} {a} {b}");
                // A real difference of one last digit keeps its size.
                treatment[0] += 2.0_f64.powi(-49);
                let r = bounds(&vec![0.0; m], &treatment, m + 1);
                let expected = (treatment[0] + a) / m as f64;
                assert!(expected > 0.0 && (r.lower_bound / expected - 1.0).abs() < 1e-15);
            }
        }
    }

    // Arms of different size with the same mean of one third.
    let r = bounds(&[1.0, 0.0, 0.0], &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0], 6);
    assert_eq!(r.naive_difference, 0.0);
}

#[test]
fn an_exact_mix_far_from_the_size_of_the_donors_is_exact() {
    let run = |pre: &[f64], donors: &[&[f64]]| {
        synthetic_control(&SyntheticControlInput {
            treated_pre: pre,
            donors_pre: donors,
            predictor_weights: None,
            treated_post: &[20.0],
            donors_post: &[&[3.0], &[6.0], &[9.0]],
        })
        .unwrap()
    };
    // The second value fixes the middle weight at one third, and the first the other two.
    for x in (1..=1000).map(f64::from).chain([1e6, 1e9, 1e12]) {
        for level in [0.0, 1000.0] {
            let r = run(
                &[x + level, 1.0 + level],
                &[
                    &[level, level],
                    &[x + level, 3.0 + level],
                    &[2.0 * x + level, level],
                ],
            );
            assert_eq!(r.pre_gaps, [0.0, 0.0], "{x} {level}");
            assert_eq!((r.pre_rmse, r.post_pre_rmse_ratio), (0.0, None));
            assert!((r.post_effects[0] - 14.0).abs() < 1e-12);
        }
    }
    // A third period that asks for a little more than one third. The two real gaps are kept.
    let step = 2.0_f64.powi(-49);
    let r = run(
        &[461.0, 1.0, 1.0 + step],
        &[&[0.0; 3], &[461.0, 3.0, 3.0], &[922.0, 0.0, 0.0]],
    );
    assert!((r.pre_gaps[1] / (-step / 2.0) - 1.0).abs() < 1e-9, "{r:?}");
    assert!((r.pre_gaps[2] / (step / 2.0) - 1.0).abs() < 1e-9, "{r:?}");
    assert!(r.post_pre_rmse_ratio.is_some());
}

#[test]
fn an_interval_for_a_sensitive_answer_reaches_its_estimate() {
    for (yes_count, share) in [(0, 0.0), (5, 1.0)] {
        for confidence_level in [0.5, 0.8, 0.9, 0.95, 0.99] {
            let r = randomized_response_prevalence(&RandomizedResponseInput {
                yes_count,
                total_count: 5,
                design: RandomizedResponseDesign::Mirrored { p: 1.0 },
                confidence_level,
            })
            .unwrap();
            assert_eq!(r.prevalence_mle, share);
            let end = if yes_count == 0 {
                r.ci_lower
            } else {
                r.ci_upper
            };
            assert_eq!(end, Some(share));
        }
    }
}

#[test]
fn whole_forecast_errors_have_a_whole_sum_of_squares() {
    let mse = |errors: &[f64]| {
        forecast_accuracy(&ForecastAccuracyInput {
            actual: errors,
            forecast: &vec![0.0; errors.len()],
            in_sample: None,
            seasonal_period: 1,
        })
        .unwrap()
        .mse
    };
    assert_eq!(mse(&[1.0, 2.0]), 2.5);
    assert_eq!(mse(&[3.0, 1.0]), 5.0);
    let mut draws = Draws(11);
    for _ in 0..200 {
        let n = 1 + draws.next(9) as usize;
        let errors: Vec<f64> = (0..n).map(|_| 1.0 + draws.next(99) as f64).collect();
        let squares: f64 = errors.iter().map(|e| e * e).sum();
        assert_eq!(mse(&errors), squares / n as f64, "{errors:?}");
    }
}

fn mix(treated: &[f64], donors: &[&[f64]], after: &[f64]) -> Result<SyntheticControlResult, Error> {
    let donors_post: Vec<&[f64]> = after.chunks(1).collect();
    synthetic_control(&SyntheticControlInput {
        treated_pre: treated,
        donors_pre: donors,
        predictor_weights: None,
        treated_post: &[0.0],
        donors_post: &donors_post,
    })
}

#[test]
fn one_very_large_donor_value_does_not_make_the_mix_tied() {
    let near = |found: &[f64], exact: &[f64]| {
        assert!(
            found.iter().zip(exact).all(|(a, b)| (a - b).abs() < 1e-6),
            "{found:?} {exact:?}"
        );
    };
    let r = mix(
        &[41.0, 53.0, 58.0],
        &[
            &[35.0, 47.0, 44.0],
            &[17.0, 29.0, 38.0],
            &[62_700_000.0, 60_000_000.0, 60_300_000.0],
        ],
        &[0.0, 1.0, 4.0],
    )
    .unwrap();
    near(&r.weights, &[0.309_719, 0.690_280, 0.0]);
    let r = mix(&[2.0], &[&[2_000_000.0], &[3.0], &[2.0]], &[5.0, 7.0, 11.0]).unwrap();
    assert_eq!(r.weights, [0.0, 0.0, 1.0]);
    // Two mixes that fit equally well and predict different outcomes are still refused.
    for scale in [1.0, 1e6] {
        let refused = mix(
            &[2.0 * scale],
            &[&[scale], &[3.0 * scale], &[2.0 * scale]],
            &[5.0, 7.0, 11.0],
        );
        assert_eq!(kind(refused), ErrorKind::NotIdentified);
    }
}

#[test]
fn both_synthetic_controls_agree_that_an_exact_fit_is_exact() {
    let donors: [&[f64]; 2] = [&[10.0, 95.0, 60.0], &[5.0, 5.0, 100.0]];
    let treated = [7.5, 50.0, 80.0];
    let (treated_post, donors_post) = ([89.0], [&[95.0][..], &[83.0]]);
    let plain = synthetic_control(&SyntheticControlInput {
        treated_pre: &treated,
        donors_pre: &donors,
        predictor_weights: None,
        treated_post: &treated_post,
        donors_post: &donors_post,
    })
    .unwrap();
    assert_eq!(plain.weights, [0.5, 0.5]);
    assert_eq!((plain.pre_rmse, plain.post_effects[0]), (0.0, 0.0));
    let augmented = augmented_synthetic_control(&AugmentedScmInput {
        treated_pre: &treated,
        donors_pre: &donors,
        treated_post: &treated_post,
        donors_post: &donors_post,
        ridge_lambda: 1.0,
    })
    .unwrap();
    assert_eq!((augmented.pre_rmse_scm, augmented.pre_l2_scm), (0.0, 0.0));
}

#[test]
fn a_saved_result_that_contradicts_itself_is_refused() {
    use marketing::changepoint::*;
    use marketing::pricing::*;
    use marketing::stockout::*;

    let bid = fit_bid_response(&BidResponseFitInput {
        prices: &[10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
        covariates: &[],
        won: &[true, true, false, true, false, false],
    })
    .unwrap();
    assert!(bid.win_probability(14.0, &[]).is_ok());
    let mut changed = bid.clone();
    changed.price_slope = -changed.price_slope;
    assert_eq!(
        kind(changed.win_probability(14.0, &[])),
        ErrorKind::InvalidInput
    );
    let mut changed = bid;
    changed.covariate_slopes.push(1.0);
    assert_eq!(
        kind(changed.win_probability(14.0, &[1.0])),
        ErrorKind::InvalidInput
    );

    let task = |counts: [f64; 3]| ChoiceTask {
        alternatives: [[0.0, 0.0], [1.0, 2.0], [2.0, 5.0]]
            .iter()
            .zip(counts)
            .map(|(x, chosen_count)| ChoiceAlternative {
                features: x.to_vec(),
                chosen_count,
            })
            .collect(),
    };
    let choice = fit_conditional_logit(&[task([10.0, 20.0, 10.0])]).unwrap();
    let ask = |fit: &ConditionalLogitFit| {
        fit.marginal_wtp(WtpIndices {
            feature_index: 0,
            price_index: 1,
        })
    };
    assert!(ask(&choice).is_ok());
    let mut changed = choice.clone();
    changed.covariance[1] *= 3.0;
    assert_eq!(kind(ask(&changed)), ErrorKind::InvalidInput);
    let mut changed = choice.clone();
    changed.coefficients[0] = -changed.coefficients[0];
    assert_eq!(kind(ask(&changed)), ErrorKind::InvalidInput);
    let mut changed = choice;
    changed.coefficients.pop();
    assert_eq!(
        kind(changed.predict_shares(&[&[0.0]])),
        ErrorKind::InvalidInput
    );

    let mut stock = fit_availability_mnl(&[AvailabilityRegime {
        available: vec![true, true],
        sales: vec![30.0, 20.0],
        outside_sales: 50.0,
    }])
    .unwrap();
    assert!(stock.predict_shares(&[true, true]).is_ok());
    stock.utilities.swap(0, 1);
    assert_eq!(
        kind(stock.predict_shares(&[true, true])),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind(stock.predict_regime_shares(&[])),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind(stock.single_stockout_impacts()),
        ErrorKind::InvalidInput
    );

    let period = |focal_stock, focal_sales, substitute_sales| LatentStockoutPeriod {
        arrivals: 10,
        focal_stock,
        focal_sales,
        substitute_sales,
    };
    let periods = [period(10, 4, 3), period(0, 0, 5), period(3, 3, 4)];
    let mut latent = fit_latent_stockout(&periods).unwrap();
    assert!(latent.predict_period_demand(&periods).is_ok());
    latent.focal_full_share = 0.9;
    assert_eq!(
        kind(latent.predict_period_demand(&periods)),
        ErrorKind::InvalidInput
    );

    let mut demand = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[
            &[10.0, 12.0, 8.0, 14.0, 9.0, 11.0],
            &[6.0, 9.0, 11.0, 7.0, 8.0, 10.0],
        ],
        quantities: &[
            &[76.5, 73.0, 87.0, 64.0, 81.5, 77.0],
            &[61.0, 56.5, 48.0, 62.0, 55.0, 53.0],
        ],
    })
    .unwrap();
    assert!(demand.predict_quantities(&[10.0, 8.0]).is_ok());
    demand.slopes.swap(0, 1);
    assert_eq!(
        kind(demand.predict_quantities(&[10.0, 8.0])),
        ErrorKind::InvalidInput
    );

    let steps = pelt_segment(&PeltInput {
        series: &[1.0, 1.5, 5.0, 5.5, 9.0, 9.5],
        cost: PeltCost::QuadraticMean,
        penalty: 1.0,
        min_segment_len: 1,
    })
    .unwrap();
    assert_eq!(
        (steps.segments.len(), steps.fitted_means().unwrap().len()),
        (3, 6)
    );
    let mut changed = steps.clone();
    changed.segments.pop();
    assert_eq!(kind(changed.fitted_means()), ErrorKind::InvalidInput);
    let mut changed = steps;
    changed.segments[0].cost += 1.0;
    assert_eq!(kind(changed.fitted_means()), ErrorKind::InvalidInput);
}

#[test]
fn gains_and_losses_that_cancel_leave_exactly_nothing() {
    use marketing::assortment::*;
    use marketing::price_index::*;
    let profit = mnl_assortment_profit(&AssortmentProfitInput {
        preference_weights: &[1.0, 5.0],
        unit_margins: &[-5.0, 1.0],
        outside_weight: 9.0,
        selected_indices: &[0, 1],
    });
    assert_eq!(profit.unwrap(), 0.0);
    let r = switchback_zero_carryover(&SwitchbackInput {
        assignments: &[
            SwitchbackArm::Control,
            SwitchbackArm::Treatment,
            SwitchbackArm::Treatment,
        ],
        outcomes: &[6.0, 3.0, 7.0],
        carryover_order: 0,
        assignment_probability: 0.625,
    })
    .unwrap();
    assert_eq!(r.effect, 0.0);
    let at = |price, quantity| Some(PeriodObservation { price, quantity });
    let r = bilateral_indexes(&[
        MatchedProduct {
            base: at(3.0, 2.0),
            current: at(4.0, 5.0),
        },
        MatchedProduct {
            base: at(4.0, 5.0),
            current: at(3.0, 2.0),
        },
    ])
    .unwrap();
    assert_eq!((r.fisher_price, r.fisher_volume), (1.0, 1.0));
}

#[test]
fn a_donor_worth_next_to_nothing_does_not_stop_the_search() {
    // The first donor would get a weight near 1e-28.
    let r = mix(
        &[100.0, 100.0, 100.2, 100.1, 100.2, 100.1],
        &[
            &[100.2, 100.3, 100.2, 100.1, 100.1, 100.2],
            &[100.1, 100.0, 100.1, 100.1, 100.3, 100.1],
            &[100.0, 100.0, 100.3, 100.2, 100.2, 100.2],
        ],
        &[0.2, 0.6, 0.6],
    )
    .unwrap();
    assert!((r.weights[1] - 0.5).abs() < 1e-12 && (r.weights[2] - 0.5).abs() < 1e-12);
    assert!(r.weights[0] < 1e-20);
}

type WeightsAndEffects = (Vec<f64>, Vec<f64>);

/// The weights and the effects of both synthetic controls for one period after treatment.
fn both_controls(
    treated: &[f64],
    donors: &[&[f64]],
    treated_after: f64,
    after: &[f64],
) -> [Result<WeightsAndEffects, Error>; 2] {
    let after: Vec<&[f64]> = after.chunks(1).collect();
    let a = synthetic_control(&SyntheticControlInput {
        treated_pre: treated,
        donors_pre: donors,
        predictor_weights: None,
        treated_post: &[treated_after],
        donors_post: &after,
    });
    let b = augmented_synthetic_control(&AugmentedScmInput {
        treated_pre: treated,
        donors_pre: donors,
        treated_post: &[treated_after],
        donors_post: &after,
        ridge_lambda: 1.0,
    });
    [
        a.map(|a| (a.weights, a.post_effects)),
        b.map(|b| (b.scm_weights, b.post_effects)),
    ]
}

/// Every order of `0..n`.
fn orders(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let shorter = orders(n - 1);
    (0..n)
        .flat_map(|at| {
            shorter.iter().map(move |order| {
                let mut order = order.clone();
                order.insert(at, n - 1);
                order
            })
        })
        .collect()
}

#[test]
fn a_tie_between_donors_does_not_depend_on_their_order() {
    // The first three donors lie on a line through the treated unit, and the other three to one side of it. An exact mix
    // can therefore use the first three only, and they predict the same.
    type Panel = ([f64; 2], [[f64; 2]; 6]);
    let panels: [Panel; 2] = [
        (
            [5e6, 2e6],
            [
                [5e6, 2e6],
                [1e7, 4e6],
                [0.0, 0.0],
                [1e7, 4_000_001.0],
                [0.0, 1.0],
                [5e6, 1.2e7],
            ],
        ),
        (
            [20.0, 20.0],
            [
                [20.0, 20.0],
                [21.0, 26.0],
                [19.0, 14.0],
                [21.0, 26.000_000_1],
                [19.0, 14.000_000_1],
                [20.0, 30.0],
            ],
        ),
    ];
    let after = [10.0, 10.0, 10.0, 50.0, 100.0, 10.0];
    for (treated, donors) in panels {
        for order in orders(6) {
            let sorted: Vec<&[f64]> = order.iter().map(|&j| &donors[j][..]).collect();
            let after: Vec<f64> = order.iter().map(|&j| after[j]).collect();
            for r in both_controls(&treated, &sorted, 20.0, &after) {
                assert_eq!(r.unwrap().1, [10.0], "{order:?}");
            }
        }
    }
}

#[test]
fn a_large_donor_that_all_mixes_share_does_not_hide_a_tie() {
    // Every exact mix gives the large donor one part in 1e7 and shares the rest between the other two.
    let run = |gap: f64| {
        both_controls(
            &[1.0],
            &[&[0.0], &[0.0], &[1e7]],
            1.999_999_905,
            &[1.0, 1.0 + gap, 1e7],
        )
    };
    for gap in [1e-12, 1e-8, 1e-7, 1.0] {
        for r in run(gap) {
            assert_eq!(kind(r), ErrorKind::NotIdentified, "{gap}");
        }
    }
    for r in run(0.0) {
        assert!((r.unwrap().1[0] - 5e-9).abs() < 1e-15);
    }
}

#[test]
fn a_tie_on_paper_counts_when_the_stored_values_miss_it_by_their_last_digit() {
    let refused = |treated: &[f64], donors: &[&[f64]], after: &[f64]| {
        for r in both_controls(treated, donors, 4.0, after) {
            assert_eq!(kind(r), ErrorKind::NotIdentified);
        }
    };
    // The fourth donor is the treated unit, and two thirds of the third with one third of the last are it as well.
    refused(
        &[0.1, 0.1, 0.0],
        &[
            &[0.4, 0.0, 1.0],
            &[-0.3, -0.1, 0.0],
            &[0.2, 0.0, 0.0],
            &[0.1, 0.1, 0.0],
            &[-0.1, 0.3, 0.0],
        ],
        &[8.0, 8.0, 3.0, 7.0, 9.0],
    );
    // Two donors with the same history, in a panel where no donor differs in the last period.
    refused(
        &[100_000.2, 100_000.1, 100_000.1],
        &[
            &[100_000.0, 100_000.1, 100_000.0],
            &[100_000.2, 100_000.0, 100_000.0],
            &[100_000.2, 100_000.0, 100_000.0],
        ],
        &[0.9, 0.8, 0.6],
    );
    // Only half of the first and half of the last fit in exact
    // tenths. The other weights come from rounding the large levels.
    for fit in both_controls(
        &[-0.1, -0.1],
        &[
            &[318_109.1, -51_117.3],
            &[-238_581.8, 38_338.0],
            &[-238_581.5, 38_338.3],
            &[-318_109.3, 51_117.1],
        ],
        4.0,
        &[2.0, 4.0, 9.0, 2.0],
    ) {
        assert!((fit.unwrap().1[0] - 2.).abs() <= 1e-9);
    }
}

#[test]
fn a_tie_among_far_larger_donors_or_with_large_outcomes_is_found() {
    let refused = |treated: &[f64], donors: &[&[f64]], after: &[f64]| {
        for r in both_controls(treated, donors, 0.0, after) {
            assert_eq!(kind(r), ErrorKind::NotIdentified, "{treated:?}");
        }
    };
    refused(
        &[5_008.0, 2_000_003.0],
        &[
            &[-6_994_991.0, 2_000_006.0],
            &[-12_994_992.0, 2_000_009.0],
            &[14_005_008.0, 1_999_997.0],
            &[-6_994_992.0, 2_000_006.0],
            &[15_005_008.0, 1_999_997.0],
            &[5_008.0, 2_000_003.0],
        ],
        &[3.0, 4.0, 9.0, 2.0, 1.0, 9.0],
    );
    refused(
        &[20.0],
        &[
            &[20.0],
            &[28.0],
            &[-5_999_973.0],
            &[1_000_027.0],
            &[-3_999_986.0],
        ],
        &[
            30_000_000_000.0,
            30_000_000_000.0,
            30_000_000_000.0,
            30_000_000_000.0,
            30_000_000_001.0,
        ],
    );
    refused(
        &[20.0, 2_000_004.0],
        &[
            &[20.0, 2_000_003.0],
            &[20.0, 2_000_005.0],
            &[16.0, -4_007_996.0],
            &[20.0, 2_000_003.0],
            &[12.0, -4_015_996.0],
            &[16.0, -1_007_996.0],
            &[12.0, 1_984_004.0],
            &[32.0, 2_024_004.0],
        ],
        &[
            -20_000_200_000.0,
            -20_000_220_000.0,
            40_079_830_000.0,
            -20_000_200_000.0,
            40_159_870_000.0,
            10_079_830_000.0,
            -19_840_130_000.0,
            -20_240_329_999.0,
        ],
    );
    refused(
        &[5_000_000.0],
        &[
            &[4_999_993.0],
            &[30_000_014.0],
            &[-22_000_021.0],
            &[13_999_986.0],
            &[31_999_991.0],
            &[5_000_000.0],
            &[30_000_000.0],
            &[31_999_991.0],
        ],
        &[
            -99_999_830_000.0,
            -600_000_250_000.0,
            440_000_450_000.0,
            -279_999_689_999.0,
            -639_999_790_000.0,
            -99_999_970_000.0,
            -599_999_970_000.0,
            -639_999_790_000.0,
        ],
    );
    refused(
        &[-1.0, 0.0, -18_926.0],
        &[
            &[763_289.0, 1.0, -24.0],
            &[-3_053_158.0, -4.0, -37_866.0],
            &[-1_526_579.0, -2.0, -18_918.0],
            &[1_526_577.0, 2.0, -18_934.0],
        ],
        &[0.0, 8.0, 0.0, 6.0],
    );
    refused(
        &[0.6, 500.3, 0.5],
        &[
            &[300_001.0, 500.6, 499_999.5],
            &[-899_998.8, 499.4, -1_500_001.1],
            &[0.6, 500.3, 0.5],
            &[899_999.7, 501.2, 1_500_002.9],
            &[299_999.5, 500.6, 500_003.5],
            &[0.9, 500.3, -0.3],
            &[-399_998.8, 500.0, -200_001.1],
        ],
        &[
            -5_004_998.0,
            14_995_020.0,
            -5_005.0,
            -15_005_037.0,
            -5_005_038.0,
            -4_997.0,
            1_995_014.0,
        ],
    );
    refused(
        &[5.005, 0.025],
        &[
            &[10_005.005, 10_000.025],
            &[5.004, 0.024],
            &[4.978, 24.025],
            &[5.023, -15.975],
            &[5.004, 0.024],
            &[5.01, -7.981],
        ],
        &[
            -100_050_020_000.0,
            -50_010_000.0,
            -49_750_000.0,
            -50_200_000.0,
            -50_010_000.0,
            -50_069_999.0,
        ],
    );
    // On paper one quarter of the third donor and three quarters of the fifth. In the stored decimals the second or the
    // sixth has part of the weight. They have the same history and predict 8 and 0, so nothing settles the outcome.
    refused(
        &[200_000.4, 2.2, 0.0, 200_000.9],
        &[
            &[200_000.4, 1_000_002.2, 0.0, 200_001.0],
            &[200_000.4, 2.1, 0.0, 200_000.9],
            &[200_000.7, 4.9, -1.8, 2_600_000.9],
            &[0.6, 100_004.0, 99_998.8, 1_800_000.9],
            &[200_000.3, 1.3, 0.6, -599_999.1],
            &[200_000.4, 2.1, 0.0, 200_000.9],
            &[199_999.7, -0.3, 2.0, -2_199_999.1],
        ],
        &[8.0, 8.0, 0.0, 7.0, 0.0, 0.0, 0.0],
    );
}

#[test]
fn a_donor_with_a_tiny_weight_can_tie_too() {
    // Every exact mix gives the last two donors 2^-20 together, in any split. The second period says nothing, whatever
    // its level.
    let (gap, far) = (0.5_f64.powi(30), 0.5_f64.powi(10));
    let m = 1_048_576.0;
    for level in [0.0, 1.0, m, m * m] {
        let donors: [&[f64]; 3] = [&[0.0, level], &[far, level], &[far, level]];
        for after in [[0.0, 0.0, m], [0.0, m, 0.0]] {
            for r in both_controls(&[gap, level], &donors, 0.5, &after) {
                assert_eq!(kind(r), ErrorKind::NotIdentified, "{level}");
            }
        }
        for r in both_controls(&[gap, level], &donors, 0.5, &[0.0, m, m]) {
            let (weights, effects) = r.unwrap();
            assert_eq!(effects, [-0.5]);
            assert_eq!(weights[1..], [0.5 / m; 2]);
        }
    }
    // A chain: each donor has one thousandth of the weight of the one before. The last two share the smallest.
    let treated = [1.0, 1.0, 1.0, 1.0, 1000.0, 1e6];
    let mut donors = [treated; 7];
    donors.iter_mut().for_each(|d| d[0] = 0.0);
    donors[1][0] = 1000.0;
    for j in 1..4 {
        (donors[j][j], donors[j + 1][j]) = (0.0, 1001.0);
    }
    (donors[4][4], donors[5][4], donors[6][4]) = (0.0, 1001.0, 1001.0);
    let donors: Vec<&[f64]> = donors.iter().map(|d| &d[..]).collect();
    for first in [0.0, 1e6] {
        let after = [0.0, 0.0, 0.0, 0.0, 0.0, first, 1e6 - first];
        for r in both_controls(&treated, &donors, 0.0005, &after) {
            assert_eq!(kind(r), ErrorKind::NotIdentified);
        }
    }
}

#[test]
fn an_assortment_that_can_do_without_a_product_is_tied() {
    let run = |weights: &[f64], margins: &[f64], capacity: usize| {
        optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: weights,
            unit_margins: margins,
            outside_weight: 1.0,
            capacity,
        })
        .unwrap()
        .has_tie_within_tolerance
    };
    // Four small products add one part in 1e12 or less, so that one of them can go. With 1e-9 more each, none can.
    let small = |margin: f64, large: f64| [large, margin, margin, margin, margin];
    let margins = small(100.000_000_006, 101.0);
    let weights = small(1.0, 100.0);
    assert!(run(&weights, &margins, 5));
    assert!(run(&weights, &margins, 7));
    assert!(!run(&weights, &small(100.000_001, 101.0), 5));
    assert!(run(&small(1.0, 1e6), &small(10_000.006, 10_000.01), 5));
    // Each of the two is worth offering.
    assert!(!run(&[1.0, 1.0], &[10.0, 9.0], 2));
}

#[test]
fn the_best_assortment_is_found_among_near_ties() {
    let profit = |weights: &[f64], margins: &[f64], set: &[usize]| {
        let (earned, weight) = set.iter().fold((0.0, 1.0), |(earned, weight), &i| {
            (earned + weights[i] * margins[i], weight + weights[i])
        });
        earned / weight
    };
    let cases: [(&[f64], &[f64], usize, bool); 2] = [
        // The last product may stay or go.
        (
            &[2.0, 1.0, 1e3, 3e3],
            &[1.542e12, 1.028e12 + 360.0, 1.028e12, 1.028e12 + 200.0],
            5,
            true,
        ),
        // Three nearly equal products compete for two places.
        (
            &[3e3, 2.0, 200.0, 15.0, 100.0],
            &[
                1_958_000_000_000.0,
                1_957_347_550_967.0,
                1_957_347_550_816.0,
                1_957_347_550_872.0,
                1_957_347_550_885.0,
            ],
            3,
            true,
        ),
    ];
    for (weights, margins, capacity, is_tied) in cases {
        let r = optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: weights,
            unit_margins: margins,
            outside_weight: 1.0,
            capacity,
        })
        .unwrap();
        let best = (1_usize..1 << weights.len())
            .map(|bits| (0..weights.len()).filter(|i| bits >> i & 1 == 1).collect())
            .filter(|set: &Vec<usize>| set.len() <= capacity)
            .map(|set| profit(weights, margins, &set))
            .fold(0.0, f64::max);
        assert!(best - r.expected_profit <= 1.1e-12 * best, "{r:?} {best}");
        assert_eq!(r.has_tie_within_tolerance, is_tied, "{r:?}");
    }
}

#[test]
fn a_tie_between_donors_is_decided_by_the_data_and_the_documented_width() {
    // The fourth and the fifth donor lie to the same side of the treated unit. No donor lies to the other side at the
    // same level except far above, so none of the two can be in an exact mix.
    for (level, up) in [
        (100.0, 0.01),
        (1e4, 1.0),
        (1e6, 0.01),
        (1.0, 1e-6),
        (1e3, 1e-4),
    ] {
        let donors: [&[f64]; 6] = [
            &[level, level],
            &[2.0 * level, level],
            &[0.0, level],
            &[2.0 * level, level + up],
            &[0.0, level + up],
            &[level, 2.0 * level],
        ];
        for r in both_controls(
            &[level, level],
            &donors,
            20.0,
            &[10.0, 10.0, 10.0, 50.0, 100.0, 10.0],
        ) {
            let (weights, effects) = r.unwrap();
            assert_eq!(effects, [10.0]);
            assert_eq!(weights[3..], [0.0; 3]);
            assert!(weights[..3].iter().all(|w| (w - 1.0 / 3.0).abs() < 1e-15));
        }
    }
    // The donor in the middle alone fits exactly, and so do the outer two together. They agree when the gap
    // is far below the documented 1e-12 of the outcomes.
    for scale in [1.0, 1e8, 1e-6] {
        for gap in [0.0, 1e-14, 1e-12, 5e-11, 1e-8, 1.0] {
            let donors: [&[f64]; 3] = [&[scale], &[2.0 * scale], &[3.0 * scale]];
            let after = [scale, 2.0 * scale * (1.0 + gap), 3.0 * scale];
            for r in both_controls(&[2.0 * scale], &donors, 2.0 * scale, &after) {
                if gap < 1e-13 {
                    assert!(r.unwrap().1[0].abs() <= 2.0 * scale * gap);
                } else {
                    assert_eq!(kind(r), ErrorKind::NotIdentified, "{scale} {gap}");
                }
            }
        }
    }
}

#[test]
fn every_statistic_of_a_saved_fit_is_compared() {
    // A perfect plane, whose ratios are too large to store.
    let demand = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&[1.0, 2.0, 3.0, 4.0]],
        quantities: &[&[8.0, 6.0, 4.0, 2.0]],
    })
    .unwrap();
    assert_eq!(
        (
            demand.slopes[0],
            demand.slope_standard_errors[0],
            demand.t_statistics[0]
        ),
        (-2.0, None, None)
    );
    assert_eq!(demand.predict_quantities(&[2.0]).unwrap(), [6.0]);
    let half: [&dyn Fn(&mut LinearCrossDemandFit); 4] = [
        &|f| f.slope_standard_errors[0] = Some(0.0),
        &|f| f.t_statistics[0] = Some(-f64::MAX),
        &|f| f.p_values[0] = Some(0.0),
        &|f| f.slopes[0] = -5e-324,
    ];
    for change in half {
        let mut fit = demand.clone();
        change(&mut fit);
        let refused = fit.predict_quantities(&[2.0]);
        assert_eq!(kind(refused), ErrorKind::InvalidInput);
    }
    // The same slope with an error of zero, and with the ratio that stands for "too large to store".
    let demand = LinearCrossDemandFit {
        slope_standard_errors: vec![Some(0.0)],
        t_statistics: vec![Some(-f64::MAX)],
        p_values: vec![Some(0.0)],
        ..demand
    };
    assert_eq!(demand.predict_quantities(&[2.0]).unwrap(), [6.0]);
    let changes: [&dyn Fn(&mut LinearCrossDemandFit); 12] = [
        // Large ratios that are not the one that stands for "too large".
        &|f| (f.slopes[0], f.t_statistics[0]) = (2.0, Some((-f64::MAX).next_up())),
        &|f| (f.slopes[0], f.t_statistics[0]) = (2.0, Some(-1e308)),
        &|f| {
            f.slopes[0] = 2.0;
            f.slope_standard_errors.clear();
        },
        &|f| {
            f.slopes[0] = 0.0;
            f.slope_standard_errors.clear();
        },
        &|f| f.slope_standard_errors.clear(),
        &|f| f.t_statistics.clear(),
        &|f| f.slopes[0] = 2.0,
        &|f| f.slopes[0] = 0.0,
        &|f| f.t_statistics[0] = Some(f64::MAX),
        &|f| f.t_statistics[0] = Some(0.0),
        &|f| f.slope_standard_errors[0] = Some(1.0),
        &|f| f.p_values.push(Some(0.5)),
    ];
    for (i, change) in changes.iter().enumerate() {
        let mut fit = demand.clone();
        change(&mut fit);
        let refused = fit.predict_quantities(&[2.0]);
        assert_eq!(kind(refused), ErrorKind::InvalidInput, "change {i}");
    }

    let choice = fit_conditional_logit(&[ChoiceTask {
        alternatives: [([0.0, 0.0], 10.0), ([1.0, 2.0], 20.0), ([2.0, 5.0], 10.0)]
            .iter()
            .map(|(x, chosen_count)| ChoiceAlternative {
                features: x.to_vec(),
                chosen_count: *chosen_count,
            })
            .collect(),
    }])
    .unwrap();
    let changes: [&dyn Fn(&mut ConditionalLogitFit); 17] = [
        // A list that is not there compares with nothing, and no fit lacks one.
        &|f| f.standard_errors.clear(),
        &|f| f.p_values.clear(),
        &|f| f.covariance.clear(),
        &|f| {
            f.z_statistics.clear();
            f.coefficients[0] = 0.0;
        },
        &|f| {
            f.z_statistics.clear();
            f.coefficients[0] *= 10.0;
        },
        &|f| {
            f.z_statistics.clear();
            f.standard_errors[0] = -f.standard_errors[0];
        },
        &|f| {
            f.standard_errors.clear();
            f.coefficients[0] = -f.coefficients[0];
        },
        &|f| {
            f.standard_errors.clear();
            f.coefficients[0] *= 2.0;
        },
        &|f| {
            f.standard_errors.clear();
            f.covariance[0] *= 4.0;
        },
        &|f| f.covariance[0] *= 4.0,
        &|f| f.covariance[3] *= 4.0,
        &|f| f.covariance[2] = 0.0,
        &|f| f.covariance[1] = f64::NAN,
        &|f| f.standard_errors[0] *= 2.0,
        &|f| f.z_statistics[1] = 0.0,
        &|f| f.p_values[0] = 0.5,
        &|f| f.p_values.truncate(1),
    ];
    let pair = WtpIndices {
        feature_index: 0,
        price_index: 1,
    };
    assert!(choice.marginal_wtp(pair).is_ok());
    for (i, change) in changes.iter().enumerate() {
        let mut fit = choice.clone();
        change(&mut fit);
        let refused = fit.predict_shares(&[&[0.0, 0.0], &[1.0, 2.0]]);
        assert_eq!(kind(refused), ErrorKind::InvalidInput, "change {i}");
        assert_eq!(kind(fit.marginal_wtp(pair)), ErrorKind::InvalidInput);
    }

    // The outside share is about one in 1e9.
    let stock = fit_availability_mnl(&[AvailabilityRegime {
        available: vec![true, true],
        sales: vec![1e9, 1.0],
        outside_sales: 1.0,
    }])
    .unwrap();
    assert!(stock.predict_shares(&[true, true]).is_ok());
    let changes: [&dyn Fn(&mut AvailabilityMnlFit); 5] = [
        &|f| f.standard_errors[0] = -1.0,
        &|f| f.diversion_matrix[1] = 0.99,
        &|f| f.full_outside_share *= 1.5,
        &|f| f.full_capture_rate = 0.5,
        &|f| f.utilities[1] += 1.5_f64.ln(),
    ];
    for (i, change) in changes.iter().enumerate() {
        let mut fit = stock.clone();
        change(&mut fit);
        let refused = fit.predict_shares(&[true, true]);
        assert_eq!(kind(refused), ErrorKind::InvalidInput, "change {i}");
    }
}

#[test]
fn a_choice_fit_answers_or_refuses_whatever_the_unit_of_a_feature() {
    let run_times = |x: f64, y: f64, times: f64| {
        fit_conditional_logit(&[ChoiceTask {
            alternatives: [([0.0, 0.0], 20.0), ([x, 0.0], 40.0), ([0.0, y], 10.0)]
                .iter()
                .map(|(features, chosen_count)| ChoiceAlternative {
                    features: features.to_vec(),
                    chosen_count: *chosen_count * times,
                })
                .collect(),
        }])
    };
    let run = |x: f64| run_times(x, 1.0, 1.0);
    let pair = WtpIndices {
        feature_index: 0,
        price_index: 1,
    };
    // The variance is 0.075 / x^2. The shares are those of the counts, and the feature is worth 1 / x.
    for power in (-150..=150).step_by(10) {
        let x = 10.0_f64.powi(power);
        let fit = run(x).unwrap();
        let shares = fit.predict_shares(&[&[0.0, 0.0], &[x, 0.0], &[0.0, 1.0]]);
        for (share, count) in shares.unwrap().iter().zip([2.0, 4.0, 1.0]) {
            assert!((share - count / 7.0).abs() < 1e-9, "{power}");
        }
        let worth = fit.marginal_wtp(pair).unwrap();
        assert!((worth.wtp * x - 1.0).abs() < 1e-9, "{power}");
        let error = 0.325_f64.sqrt() / 2.0_f64.ln();
        assert!((worth.standard_error * x / error - 1.0).abs() < 1e-9);
    }
    for power in [155, 161, 162, 180, 280] {
        assert_eq!(kind(run(10.0_f64.powi(power))), ErrorKind::OutOfRange);
    }
    // Also when so many people chose that the standard error is too small as well.
    for (x, times) in [
        (1e300, 1e40),
        (1e300, 1e100),
        (1e280, 1e110),
        (1e305, 1e100),
    ] {
        assert_eq!(kind(run_times(x, 1.0, times)), ErrorKind::OutOfRange);
    }
    // The error of the worth is y / x times the same number, also when the variances lie far apart.
    for (x, y) in [(1e100, 1e-100), (1e-100, 1e100), (1e150, 1e-150)] {
        let worth = run_times(x, y, 1.0).unwrap().marginal_wtp(pair).unwrap();
        let ratio = y / x;
        assert!((worth.wtp / ratio - 1.0).abs() < 1e-9);
        let error = 0.325_f64.sqrt() / 2.0_f64.ln();
        assert!((worth.standard_error / ratio / error - 1.0).abs() < 1e-9);
    }
}

#[test]
fn a_saved_curve_cannot_drift_from_its_counts_a_little_at_every_step() {
    let steps = 10_000_u32;
    let events = (1..=steps).map(|t| (f64::from(t), Some(0)));
    let run = |later: u32, n_causes: usize| {
        let later = (0..later).map(|_| (f64::from(steps + 1), None));
        let observations: Vec<CompetingRiskObs> = (events.clone().chain(later))
            .map(|(time, cause)| CompetingRiskObs { time, cause })
            .collect();
        competing_risks_cif(&CompetingRisksInput {
            observations: &observations,
            n_causes,
        })
        .unwrap()
    };
    let end = f64::from(steps);

    // A cause without any event.
    let mut r = run(0, 2);
    assert_eq!(
        (r.cif_at(0, end).unwrap(), r.cif_at(1, end).unwrap()),
        (1.0, 0.0)
    );
    for (step, j) in r.steps.iter_mut().zip(1..) {
        step.cumulative_incidence[1] = f64::from(j) * 5e-10;
    }
    assert_eq!(kind(r.cif_at(1, end)), ErrorKind::InvalidInput);

    // Half of the people have an event, and the others are censored after it.
    let good = run(steps, 1);
    assert!((good.overall_survival_at(end).unwrap() - 0.5).abs() < 1e-12);
    let mut r = good.clone();
    let mut survival = 1.0;
    for step in &mut r.steps {
        survival = survival * (1.0 - 1.0 / step.at_risk as f64) + 5e-10;
        (step.overall_survival, step.total_cif) = (survival, 1.0 - survival);
    }
    assert_eq!(kind(r.overall_survival_at(end)), ErrorKind::InvalidInput);
    let mut r = good;
    for (step, j) in r.steps.iter_mut().zip(1..) {
        step.cumulative_hazards[0] += f64::from(j) * 5e-10;
    }
    assert_eq!(kind(r.cif_at(0, end)), ErrorKind::InvalidInput);
}

#[test]
fn donors_that_were_alike_before_must_be_alike_afterwards() {
    // Numbers that are stored exactly although their last digits are not zero. The second and the third donor share the
    // weight in any way, and the effect is 1/8 with the one and -3/8 with the other.
    for add in [0.0, 2_f64.powi(-15), 2_f64.powi(-14)] {
        let level = 1e8 + add;
        let donors: [&[f64]; 3] = [&[level], &[level + 0.125], &[level + 0.125]];
        let run = |last| both_controls(&[level + 0.0625], &donors, 500_000.125, &[0.0, 1e6, last]);
        for r in run(1_000_001.0) {
            assert_eq!(kind(r), ErrorKind::NotIdentified, "{add}");
        }
        for r in run(1e6) {
            assert_eq!(r.unwrap().1, [0.125], "{add}");
        }
    }

    // One pair of donors for each of eight periods. Every pair shares a weight of 2^-27, so that each choice moves the
    // prediction by less than its last digit, and all of them together by eight digits.
    let large = 2_f64.powi(27);
    let mut donors = vec![vec![0.0; 8]];
    let mut after = vec![large];
    for period in 0..8 {
        for outcome in [0.0, 2.0] {
            let mut donor = vec![0.0; 8];
            donor[period] = large;
            donors.push(donor);
            after.push(outcome);
        }
    }
    let donors: Vec<&[f64]> = donors.iter().map(Vec::as_slice).collect();
    let treated_after = large - 8.0 + 2_f64.powi(-25);
    for r in both_controls(&[1.0; 8], &donors, treated_after, &after) {
        assert_eq!(kind(r), ErrorKind::NotIdentified);
    }
}

/// The treated unit and the donors before treatment, and the outcomes of the donors.
type Panel<'a> = (&'a [f64], &'a [&'a [f64]], &'a [f64]);

#[test]
fn a_tie_is_found_when_one_period_is_far_larger_than_the_others() {
    // Decimals. On paper two or more mixes fit exactly, and they predict different outcomes.
    let panels: [Panel<'_>; 6] = [
        (
            &[2.9, 200_000.8, 0.6],
            &[
                &[3.3, 200_001.4, 0.4],
                &[3.5, 200_001.7, 0.3],
                &[1_000_002.9, 1_200_000.8, 0.7],
                &[2.5, 200_000.2, 0.8],
                &[2.3, 199_999.9, 0.9],
                &[3.1, 200_001.1, 0.5],
                &[2.8, 200_000.8, 0.6],
                &[2.8, 200_000.8, 0.6],
            ],
            &[9.0, 0.0, 2.0, 7.0, 0.0, 5.0, 7.0, 9.0],
        ),
        (
            &[200_000.3, 0.4, 1.0, 1.0],
            &[
                &[199_999.6, -0.3, 0.0, 1.8],
                &[199_997.6, -1.7, -3.8, 2.2],
                &[200_001.2, 1.1, 2.6, 0.6],
                &[199_998.5, -1.0, -2.2, 1.8],
            ],
            &[5.0, 1.0, 0.0, 4.0],
        ),
        (
            &[0.7, 0.8, 200_000.2, 2.0],
            &[
                &[1.9, 2.2, 199_999.0, 2.0],
                &[1.9, 1.1, 199_999.8, 1.8],
                &[0.1, 0.1, 200_000.8, 2.0],
                &[2.5, 2.9, 199_998.4, 2.0],
                &[2.5, 2.9, 199_998.4, 2.0],
                &[-0.2, -0.8, 200_001.5, 1.9],
            ],
            &[5.0, 2.0, 3.0, 3.0, 1.0, 6.0],
        ),
        (
            &[0.4, 200_000.4],
            &[
                &[-0.2, 199_999.5],
                &[-399_999.2, -199_999.0],
                &[0.8, 200_001.0],
                &[0.0, 199_999.8],
                &[0.8, 200_001.1],
            ],
            &[1.0, 8.0, 8.0, 4.0, 1.0],
        ),
        (
            &[200_000.6, 500.6],
            &[
                &[200_001.2, 499.6],
                &[200_002.2, 498.8],
                &[199_999.8, 501.5],
                &[1.4, -99_500.3],
                &[200_003.0, 497.9],
            ],
            &[0.0, 8.0, 9.0, 8.0, 9.0],
        ),
        (
            &[0.1, 2.3, 0.2],
            &[
                &[0.0, 2.2, 0.1],
                &[-1.1, -1197.7, -2699.8],
                &[0.2, 2.4, 0.3],
                &[0.0, 2.2, 0.1],
                &[1.3, 1202.3, 2700.2],
                &[1.9, 1201.7, 2700.4],
                &[1.6, 1202.0, 2700.3],
                &[0.3, -398.3, -899.6],
            ],
            &[
                -19.0, 38_967.0, -22.0, -19.0, -39_009.0, -38_998.0, -39_003.0, 12_985.0,
            ],
        ),
    ];
    for (treated, donors, after) in panels {
        for r in both_controls(treated, donors, 0.0, after) {
            assert_eq!(kind(r), ErrorKind::NotIdentified, "{treated:?}");
        }
    }
}

#[test]
fn exact_ties_between_assortments_are_flagged_and_go_to_the_first_products() {
    let run = |weights: &[f64], margins: &[f64], capacity: usize| {
        let r = optimize_mnl_assortment(&AssortmentOptimizeInput {
            preference_weights: weights,
            unit_margins: margins,
            outside_weight: 1.0,
            capacity,
        })
        .unwrap();
        (r.selected_indices, r.has_tie_within_tolerance)
    };
    // At the best profit, 1,000,000, the first product adds exactly nothing.
    assert_eq!(
        run(
            &[200_061.0, 1.0, 1.0],
            &[1_000_000.0, 1_999_999.0, 1_000_001.0],
            3
        ),
        (vec![1, 2], true)
    );
    // The first and the last product add the same.
    assert_eq!(
        run(
            &[1.0, 1.0, 1.0, 200_003.0],
            &[1_200_003.0, 1_599_993.0, 1_200_004.0, 1_000_001.0],
            3
        ),
        (vec![0, 1, 2], true)
    );
    // One place, and two products that earn the same alone.
    for large in (1..=20_000).step_by(7).chain([18_094]) {
        let large = f64::from(large);
        let r = run(&[1.0, large], &[2.0 * large, large + 1.0], 1);
        assert_eq!(r, (vec![0], true), "{large}");
    }
}

/// A change of a saved fit.
type Change = dyn Fn(&mut LinearCrossDemandFit);

#[test]
fn a_saved_statistic_that_is_infinite_or_belongs_to_no_slope_is_refused() {
    let fit = |quantities: &[f64]| {
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&[1.0, 2.0, 3.0, 4.0]],
            quantities: &[quantities],
        })
        .unwrap()
    };
    let flat = fit(&[10.0; 4]);
    assert_eq!(flat.predict_quantities(&[2.0]).unwrap(), [10.0]);
    let sloped = fit(&[1000.0, 997.0, 996.0, 997.0]);
    assert!(sloped.predict_quantities(&[2.5]).is_ok());
    let changes: [(&LinearCrossDemandFit, &Change); 4] = [
        (&flat, &|f| f.t_statistics[0] = Some(42.0)),
        (&sloped, &|f| {
            f.slope_standard_errors[0] = Some(f64::INFINITY)
        }),
        (&sloped, &|f| {
            (f.slopes[0], f.slope_standard_errors[0]) = (-2.0, Some(f64::INFINITY));
        }),
        (&sloped, &|f| {
            (f.slopes[0], f.t_statistics[0]) = (-2.0, Some(f64::NEG_INFINITY));
        }),
    ];
    for (i, (fit, change)) in changes.iter().enumerate() {
        let mut fit = (*fit).clone();
        change(&mut fit);
        let refused = fit.predict_quantities(&[2.5]);
        assert_eq!(kind(refused), ErrorKind::InvalidInput, "change {i}");
    }

    let mut choice = fit_conditional_logit(&[ChoiceTask {
        alternatives: [
            ([0.0, 0.0], 200_000.0),
            ([1.0, 0.0], 400_000.0),
            ([0.0, 1.0], 100_000.0),
        ]
        .iter()
        .map(|(x, chosen_count)| ChoiceAlternative {
            features: x.to_vec(),
            chosen_count: *chosen_count,
        })
        .collect(),
    }])
    .unwrap();
    let pair = WtpIndices {
        feature_index: 0,
        price_index: 1,
    };
    assert!((choice.marginal_wtp(pair).unwrap().wtp - 1.0).abs() < 1e-9);
    choice.coefficients[0] *= 2.0;
    choice.z_statistics[0] = f64::INFINITY;
    assert_eq!(kind(choice.marginal_wtp(pair)), ErrorKind::InvalidInput);
    let shares = choice.predict_shares(&[&[0.0, 0.0], &[1.0, 0.0]]);
    assert_eq!(kind(shares), ErrorKind::InvalidInput);
}

#[test]
fn a_demand_fit_answers_or_refuses_however_small_the_quantities() {
    for price_unit in [1.0, 1e3, 1e8, 1e20] {
        for quantity_unit in [1e-300, 1e-310, 1e-318, 1e-320, 1e-322] {
            for shape in [[4.0, 1.0, 2.0, 1.0, 3.0], [10.0, 9.0, 8.0, 7.0, 5.5]] {
                let prices = [1.0, 2.0, 3.0, 4.0, 6.0].map(|p| p * price_unit);
                let fit = linear_cross_demand_fit(&CrossDemandInput {
                    prices: &[&prices],
                    quantities: &[&shape.map(|q| q * quantity_unit)],
                });
                match fit {
                    Ok(fit) => assert!(fit.predict_quantities(&prices[..1]).is_ok(), "{fit:?}"),
                    Err(e) => assert_eq!(e.kind(), ErrorKind::OutOfRange),
                }
            }
        }
    }
}

#[test]
fn a_period_that_moves_no_weight_excuses_no_difference() {
    // The donor in the middle alone and the outer two together both fit exactly, and predict 1/64 apart.
    let level = 1e8 + 2_f64.powi(-15);
    let after = [16_777_216.0, 33_554_432.015_625, 50_331_648.0];
    let treated_after = 33_554_432.007_812_5;
    for constant in [level, 0.0, 0.1, 1e8] {
        let donors: [&[f64]; 3] = [
            &[1_000_000.0, constant],
            &[1_000_001.0, constant],
            &[1_000_002.0, constant],
        ];
        let treated = [1_000_001.0, constant];
        for r in both_controls(&treated, &donors, treated_after, &after) {
            assert_eq!(kind(r), ErrorKind::NotIdentified, "{constant}");
        }
        let whole = [1e9, 2e9 + 1.0, 3e9];
        for r in both_controls(&treated, &donors, 2e9 + 0.5, &whole) {
            assert_eq!(kind(r), ErrorKind::NotIdentified, "{constant}");
        }
        // Without a weight the second period has no say, whatever its values are.
        let columns: Vec<&[f64]> = after.chunks(1).collect();
        let r = synthetic_control(&SyntheticControlInput {
            treated_pre: &treated,
            donors_pre: &[
                &[1_000_000.0, constant],
                &[1_000_001.0, 7.3],
                &[1_000_002.0, constant],
            ],
            predictor_weights: Some(&[1.0, 0.0]),
            treated_post: &[treated_after],
            donors_post: &columns,
        });
        assert_eq!(kind(r), ErrorKind::NotIdentified, "{constant}");
    }
}

#[test]
fn the_order_of_equal_donors_does_not_change_the_verdict() {
    // Three donors that fit alone. In the first set the outcomes differ by a few of their last digits.
    let low = 1_000_000.1_f64;
    for (step, agrees) in [(2_f64.powi(-33), true), (1e-5, false)] {
        let outcomes = [low, low + 7.0 * step, low + 14.0 * step];
        for order in orders(3) {
            let after: Vec<f64> = order.iter().map(|&i| outcomes[i]).collect();
            for r in both_controls(&[1.0], &[&[1.0], &[1.0], &[1.0]], outcomes[1], &after) {
                if agrees {
                    assert!(r.unwrap().1[0].abs() <= 1e-12 * low);
                } else {
                    assert_eq!(kind(r), ErrorKind::NotIdentified);
                }
            }
        }
    }
}

#[test]
fn a_demand_slope_below_the_normal_numbers_is_refused_on_a_perfect_line_too() {
    let fit = |exponent: i32, last: f64| {
        let quantity = 2_f64.powi(exponent);
        let price = 2_f64.powi(500);
        linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&[1.0, 2.0, 3.0, 4.0].map(|p| p * price)],
            quantities: &[&[4.0, 3.0, 2.0, last].map(|q| q * quantity)],
        })
    };
    for last in [1.0, 1.5] {
        for exponent in [-580, -576, -574, -530] {
            assert_eq!(kind(fit(exponent, last)), ErrorKind::OutOfRange);
        }
    }
    // The slope is 2^-1020 here, and all its digits are there.
    let line = fit(-520, 1.0).unwrap();
    assert_eq!(line.slopes, [-(2_f64.powi(-1020))]);
    let quantities = line.predict_quantities(&[2_f64.powi(500)]).unwrap();
    assert_eq!(quantities, [4.0 * 2_f64.powi(-520)]);
}

#[test]
fn a_saved_ratio_that_overflows_with_its_error_is_refused() {
    let fit = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&[1.0, 2.0, 3.0, 4.0]],
        quantities: &[&[1000.0, 997.0, 996.0, 997.0]],
    })
    .unwrap();
    for size in [1e150, 1e200, 1e307, 9e307, 1e308, f64::MAX] {
        let mut changed = fit.clone();
        changed.slopes[0] = -2.0;
        changed.slope_standard_errors[0] = Some(size);
        changed.t_statistics[0] = Some(-size);
        let refused = changed.predict_quantities(&[2.5]);
        assert_eq!(kind(refused), ErrorKind::InvalidInput, "{size:e}");
    }
}

#[test]
fn sales_above_the_visits_are_refused_to_the_last_one() {
    let run = |focal: f64, substitute: f64, taken: f64, visits: f64| {
        stockout_diversion(&StockoutDiversionInput {
            full_focal_sales: focal,
            full_substitute_sales: substitute,
            full_visits: visits,
            outage_substitute_sales: taken,
            outage_visits: visits,
        })
    };
    for visits in [20.0, 1e9, 2e12, 6e15] {
        let one_too_many = [(visits, visits), (visits - 1.0, visits + 1.0)];
        for (substitute, taken) in one_too_many {
            let refused = run(1.0, substitute, taken, visits);
            assert_eq!(kind(refused), ErrorKind::InvalidInput, "{visits:e}");
        }
        // Every visit but one bought the substitute before, and all of them do without the focal product.
        let r = run(1.0, visits - 1.0, visits, visits).unwrap();
        assert!((r.diversion_ratio - 1.0).abs() < 1e-15, "{r:?}");
    }
    // The stored decimals add up to a little more than the stored total.
    let r = run(0.1, 0.2, 0.3, 0.3).unwrap();
    assert!((r.diversion_ratio - 1.0).abs() < 1e-14, "{r:?}");
    assert!(r.outage_substitute_share <= 1.0);
}

#[test]
fn a_far_level_that_all_donors_share_leaves_the_weights_to_the_other_periods() {
    // No donor comes near the treated unit in the second period, and all of them miss it by the same.
    for level in [1.0, 1e9, 1e15 + 0.125, 1e100] {
        for r in both_controls(
            &[-0.5, 2.0 * level],
            &[&[1.0, level], &[0.5, level], &[2.0, level]],
            3.0,
            &[7.0, 5.0, 1.0],
        ) {
            let (weights, _) = r.unwrap();
            assert_eq!(weights, [0.0, 1.0, 0.0], "{level:e}");
        }
        for r in both_controls(
            &[2.0, 2.0 * level],
            &[&[1.0, level], &[2.0, level], &[3.0, level]],
            0.0,
            &[7.0, 1.0, 5.0],
        ) {
            assert_eq!(kind(r), ErrorKind::NotIdentified, "{level:e}");
        }
    }
}

/// Every rotation of a list, so that each row comes first once.
fn rotations<T: Clone>(rows: &[T]) -> Vec<Vec<T>> {
    (0..rows.len())
        .map(|k| [&rows[k..], &rows[..k]].concat())
        .collect()
}

#[test]
fn a_panel_that_follows_a_formula_exactly_has_no_random_effects_weights() {
    // y = fee + 2x, with a fee of its own for each store: nothing is left within the stores.
    let rows: Vec<(usize, f64, Vec<f64>)> = [
        (1, 3, 1),
        (1, 5, 2),
        (1, 9, 4),
        (2, 10, 1),
        (2, 14, 3),
        (2, 20, 6),
        (3, 2, 2),
        (3, 4, 3),
        (3, 12, 7),
        (4, 7, 1),
        (4, 9, 2),
        (4, 15, 5),
    ]
    .iter()
    .map(|&(store, y, x)| (store, f64::from(y), vec![f64::from(x)]))
    .collect();
    for rows in rotations(&rows) {
        let data = PanelData::from_tuples(&rows).unwrap();
        assert_eq!(kind(random_effects(&data)), ErrorKind::NotIdentified);
        assert_eq!(kind(hausman_test_panel(&data)), ErrorKind::NotIdentified);
        let fixed = fixed_effects(&data).unwrap();
        assert_eq!(
            (fixed.coefficients[0], fixed.standard_errors[0]),
            (2.0, 0.0)
        );
        assert_eq!((fixed.t_stats[0], fixed.r_squared), (f64::INFINITY, 1.0));
    }
    // One fee for all stores: every fit is the same perfect line.
    let same: Vec<_> = rows
        .iter()
        .map(|(store, _, x)| (*store, 7.0 + 2.0 * x[0], x.clone()))
        .collect();
    for rows in rotations(&same) {
        let data = PanelData::from_tuples(&rows).unwrap();
        let random = random_effects(&data).unwrap();
        assert_eq!(random.coefficients, [7.0, 2.0]);
        assert_eq!((random.sigma_e, random.sigma_u), (0.0, 0.0));
        assert_eq!(random.clustered_t_stats, [f64::INFINITY; 2]);
        assert_eq!(pooled_ols(&data).unwrap().coefficients, [7.0, 2.0]);
    }
}

#[test]
fn prices_in_cents_give_a_random_effects_intercept_that_is_the_mean_fee() {
    // y = fee + 1.10 x is stored rounded. What that leaves within the stores is so small next to
    // the fees that every store counts the same, and the intercept is the mean fee.
    let fees = [10.5, 24.9, 39.0, 61.2, 18.4];
    let rows: Vec<(usize, f64, Vec<f64>)> = fees
        .iter()
        .enumerate()
        .flat_map(|(store, fee)| {
            [3.0, 8.0, 12.0, 19.0].map(|x: f64| {
                let y = ((fee + 1.1 * x) * 100.0).round() / 100.0;
                (store, y, vec![x])
            })
        })
        .collect();
    for rows in rotations(&rows) {
        let data = PanelData::from_tuples(&rows).unwrap();
        let r = random_effects(&data).unwrap();
        assert!((r.coefficients[0] - 30.8).abs() < 1e-13, "{r:?}");
        assert!((r.coefficients[1] - 1.1).abs() < 1e-14, "{r:?}");
        // The reference has 60 digits and takes the numbers as they are stored.
        assert!((r.sigma_e / 2.783_424_712_109_309e-15 - 1.0).abs() < 1e-12);
        assert!((r.sigma_u / 19.950_313_280_748_25 - 1.0).abs() < 1e-12);
        // The two slopes differ by less than their last digits, so that there is no test to make.
        assert!(hausman_test_panel(&data).is_err());
    }
}

#[test]
fn an_outcome_that_is_a_multiple_of_the_covariate_leaves_cuped_nothing_to_test() {
    let whole = [46.0, 42.0, 59.0, 32.0, 40.0, 20.0, 33.0, 40.0, 54.0, 36.0];
    let cents = [4.61, 4.23, 5.94, 3.27, 4.05, 2.09, 3.31, 4.0, 5.43, 3.68];
    let refused = |x: &[f64], y: &dyn Fn(&f64) -> f64| {
        for x in rotations(x) {
            let y: Vec<f64> = x.iter().map(y).collect();
            let r = cuped_test(&y[..3], &x[..3], &y[3..], &x[3..], 0.95);
            assert_eq!(kind(r), ErrorKind::NotIdentified, "{x:?} {y:?}");
        }
    };
    refused(&cents, &|x| *x);
    for (factor, level) in [(1.0, 0.0), (5.0, 0.0), (5.0, 1e3), (-3.0, 1e9)] {
        refused(&whole, &|x| level + factor * x);
    }
    // One arm keeps a spread, and the exact difference is 1/2: theta is zero by symmetry.
    let r = cuped_test(
        &[1.0, 1.0],
        &[0.0, 2.0],
        &[1.0, 2.0, 1.5],
        &[1.0, 1.0, 1.0],
        0.95,
    )
    .unwrap();
    assert_eq!((r.theta, r.difference), (0.0, 0.5));
    assert!((r.standard_error - (0.25_f64 / 3.0).sqrt()).abs() < 1e-16);
}

#[test]
fn lin_adjustment_refuses_exact_lines_and_leverage_one_at_every_level() {
    let refused = |cy: &[f64], cx: &[f64], ty: &[f64], tx: &[f64]| {
        for robust in [RobustSe::Hc2, RobustSe::Hc3] {
            let r = lin_ancova_test(cy, cx, ty, tx, 0.95, robust);
            assert_eq!(kind(r), ErrorKind::NotIdentified);
        }
    };
    let up = |values: &[f64], by: f64| values.iter().map(|v| v + by).collect::<Vec<_>>();
    let (cx, tx) = ([0.0, 2.0, 1.0, 1.0, 4.0], [3.0, 4.0, 0.0, 0.0, 4.0, 4.0]);
    let odd = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let spread = [0.0, 5.0, 8.0, 3.0, 7.0, 3.0, 4.0, 6.0];
    let (cy, ty) = (
        [80.0, 70.0, 15.0, 33.0, 61.0, 4.0, 95.0],
        [97.0, 52.0, 20.0, 7.0, 7.0, 34.0, 65.0, 21.0],
    );
    for level in [0.0, 100.0, 19_990.0, 1e6, 1e9, 1e12] {
        refused(&up(&cx, level), &cx, &up(&tx, level + 2.0), &tx);
        refused(
            &up(&cx, 3.0),
            &up(&cx, level),
            &up(&tx, 5.0),
            &up(&tx, level),
        );
        // Only the last customer has another covariate, so that the line of the arm goes through it.
        refused(&cy, &up(&odd, level), &ty, &up(&spread, level));
    }
}

#[test]
fn equal_decimals_have_no_spread() {
    for value in [0.1, 0.7, 9.99, 1234.56, -0.3] {
        for n in 2..40 {
            let rows: Vec<[f64; 2]> = (0..n).map(|i| [value, i as f64]).collect();
            let r = standardize(&rows).unwrap();
            assert_eq!((r.means[0], r.std_devs[0]), (value, 0.0));
            assert!(r.data.iter().all(|row| row[0] == 0.0));
            let labels: Vec<usize> = (0..n).map(|i| i % 2).collect();
            let profile = profile_clusters(&rows, &labels, 2).unwrap();
            for segment in &profile.clusters {
                assert_eq!(segment.standardized_diffs[0], 0.0, "{value} {n}");
            }

            let same = vec![value; n];
            let r = ppi_mean(&PpiMeanInput {
                labeled_predictions: &[1.0, 0.0, 1.0],
                labeled_outcomes: &[1.0, 1.0, 0.0],
                unlabeled_predictions: &same,
                confidence_level: 0.95,
            })
            .unwrap();
            assert_eq!((r.imputed_mean, r.imputed_variance), (value, 0.0));

            let record = OpeObservation {
                logged_action: 1,
                policy_action: 1,
                propensity: 0.25,
                outcome: value,
                predicted_logged_outcome: None,
                predicted_policy_outcome: None,
            };
            let r = evaluate_policy_ope(&PolicyOpeInput {
                observations: &vec![record; n],
                confidence_level: Some(0.95),
            })
            .unwrap();
            assert_eq!((r.ips_standard_error, r.ips_ci_lower), (None, None));
        }
    }
}

#[test]
fn nearly_collinear_prices_keep_the_clustered_standard_error_of_the_intercept() {
    // A price without and with a tax of 25 percent, a cent off here and there. The reference uses
    // exact fractions. The entries of the inverse are a hundred million times the answer.
    let rows = [
        (0_usize, 19.0, vec![800.0, 1000.0]),
        (0, 15.0, vec![800.0, 999.99]),
        (1, 22.0, vec![400.0, 500.01]),
        (1, 3.0, vec![700.0, 874.99]),
        (2, 17.0, vec![100.0, 124.99]),
        (2, 8.0, vec![200.0, 250.0]),
    ];
    for shift in 0..rows.len() {
        for flip in [false, true] {
            let mut rows = [&rows[shift..], &rows[..shift]].concat();
            if flip {
                rows.reverse();
            }
            let r = pooled_ols(&PanelData::from_tuples(&rows).unwrap()).unwrap();
            let got = r.clustered_standard_errors[0];
            assert!((got / 1.578_974_319 - 1.0).abs() < 1e-6, "{got}");
        }
    }
}

#[test]
fn a_hausman_test_of_equal_estimators_is_refused_in_every_order() {
    // Every store has the same weeks, so that both estimators and their covariances are the same.
    let rows = [
        (0_usize, 10.7, vec![1.0]),
        (0, 11.9, vec![2.0]),
        (0, 13.4, vec![3.0]),
        (1, 30.3, vec![1.0]),
        (1, 33.0, vec![2.0]),
        (1, 30.6, vec![3.0]),
        (2, 52.1, vec![1.0]),
        (2, 50.4, vec![2.0]),
        (2, 50.1, vec![3.0]),
    ];
    for step in [1, 2, 4, 5, 7, 8] {
        for start in 0..rows.len() {
            let order = (0..rows.len()).map(|i| (start + i * step) % rows.len());
            let rows: Vec<_> = order.map(|i| rows[i].clone()).collect();
            let data = PanelData::from_tuples(&rows).unwrap();
            assert_eq!(kind(hausman_test_panel(&data)), ErrorKind::NotIdentified);
        }
    }
}

#[test]
fn an_exact_panel_in_a_tiny_unit_stays_exact() {
    let unit = 2.0_f64.powi(-400);
    let rows: Vec<_> = [
        (1.0, [1.0, 2.0, 4.0]),
        (8.0, [1.0, 3.0, 6.0]),
        (-2.0, [2.0, 3.0, 7.0]),
    ]
    .iter()
    .enumerate()
    .flat_map(|(store, (fee, xs))| xs.map(|x| (store, (fee + 2.0 * x) * unit, vec![x])))
    .collect();
    let data = PanelData::from_tuples(&rows).unwrap();
    let fixed = fixed_effects(&data).unwrap();
    assert_eq!(
        (fixed.coefficients[0], fixed.standard_errors[0]),
        (2.0 * unit, 0.0)
    );
    assert_eq!(kind(random_effects(&data)), ErrorKind::NotIdentified);
}

#[cfg(feature = "serde")]
#[test]
fn a_result_with_an_infinite_number_is_read_back_as_it_was() {
    use marketing::allocation::{ChannelSpec, ResponseCurve, optimize_fixed_budget};
    use marketing::pricing::linear_demand_fit;

    fn read_back<T>(value: &T) -> T
    where
        T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let text = serde_json::to_string(value).unwrap();
        assert!(!text.contains("null"), "{text}");
        let again: T = serde_json::from_str(&text).unwrap();
        assert_eq!(&again, value);
        again
    }
    // Sales of 7 at every price: the level is certain and the price has no effect.
    let demand = linear_demand_fit(&[1.0, 2.0, 3.0, 4.0], &[7.0; 4]).unwrap();
    assert_eq!(read_back(&demand).intercept_t_stat, f64::INFINITY);

    // Nothing goes to a channel with a steep start, because it may not spend.
    let paused = ChannelSpec {
        curve: ResponseCurve::Adbudg {
            min: 0.0,
            max: 100.0,
            shape: 0.5,
            half_saturation: 5.0,
        },
        unit_cost: 1.0,
        unit_margin: 2.0,
        min_effort: 0.0,
        max_effort: Some(0.0),
    };
    let budget = optimize_fixed_budget(&[paused], 0.0).unwrap();
    assert_eq!(read_back(&budget).marginal_returns, [f64::INFINITY]);

    // The same line, 7 - 2x, in every store.
    let rows: Vec<_> = [1.0, 2.0, 4.0, 3.0, 5.0, 9.0, 2.0, 6.0, 7.0]
        .iter()
        .enumerate()
        .map(|(i, x)| (i / 3, 7.0 - 2.0 * x, vec![*x]))
        .collect();
    let data = PanelData::from_tuples(&rows).unwrap();
    let random = read_back(&random_effects(&data).unwrap());
    assert_eq!(random.t_stats, [f64::INFINITY, f64::NEG_INFINITY]);
    read_back(&pooled_ols(&data).unwrap());
    read_back(&fixed_effects(&data).unwrap());
}

#[test]
fn a_predictor_without_an_effect_has_a_t_statistic_of_zero_in_a_perfect_panel() {
    // The outcome is three times the first predictor. The two columns do not move together.
    let store = [0_usize, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3];
    let x = [2.0, 6.0, 12.0, 3.0, 13.0, 8.0, 5.0, 4.0, 5.0, 8.0, 13.0];
    let z = [0.0, 2.0, 6.0, 5.0, 6.0, 2.0, 0.0, 0.0, 2.0, 6.0, 5.0];
    // A real effect of a billionth stays.
    for effect in [0.0, 2.0_f64.powi(-30), -(2.0_f64.powi(-30))] {
        let rows: Vec<_> = (0..11)
            .map(|i| (store[i], 3.0 * x[i] + effect * z[i], vec![x[i], z[i]]))
            .collect();
        let data = PanelData::from_tuples(&rows).unwrap();
        let t = if effect == 0.0 {
            0.0
        } else {
            f64::INFINITY.copysign(effect)
        };
        let pooled = pooled_ols(&data).unwrap();
        let fixed = fixed_effects(&data).unwrap();
        let random = random_effects(&data).unwrap();
        for (coefficients, t_stats) in [
            (&pooled.coefficients, &pooled.t_stats),
            (&pooled.coefficients, &pooled.clustered_t_stats),
            (&random.coefficients, &random.t_stats),
            (&random.coefficients, &random.clustered_t_stats),
        ] {
            assert_eq!(coefficients[..], [0.0, 3.0, effect]);
            assert_eq!(t_stats[..], [0.0, f64::INFINITY, t]);
        }
        assert_eq!(fixed.coefficients, [3.0, effect]);
        assert_eq!(fixed.t_stats, [f64::INFINITY, t]);
        assert_eq!(fixed.clustered_t_stats, [f64::INFINITY, t]);
    }
}

#[test]
fn many_rows_of_nearly_collinear_prices_keep_their_clustered_standard_errors() {
    // 128 copies of 20 weeks in five stores. The second price is 1.25 times the first, a cent off
    // here and there. The reference uses exact fractions of the stored values.
    let y = [
        46.0, 18.0, 19.0, 45.0, 23.0, 22.0, 58.0, 52.0, 32.0, 54.0, 45.0, 71.0, 24.0, 51.0, 74.0,
        50.0, 49.0, 69.0, 70.0, 56.0,
    ];
    let price = [
        500, 600, 700, 100, 600, 700, 800, 500, 500, 500, 900, 700, 500, 100, 900, 600, 200, 700,
        200, 700,
    ];
    let cents = [
        1, 0, -1, 1, 0, 1, -1, -1, 0, 0, 1, 1, 0, 1, -1, 0, 0, -1, 0, -1,
    ];
    let rows: Vec<_> = (0..128 * 20)
        .map(|i| {
            let i = i % 20;
            let second = f64::from(125 * price[i] + cents[i]) / 100.0;
            (i / 4, y[i], vec![f64::from(price[i]), second])
        })
        .collect();
    let data = PanelData::from_tuples(&rows).unwrap();
    let pooled = pooled_ols(&data).unwrap().clustered_standard_errors[0];
    let random = random_effects(&data).unwrap().clustered_standard_errors[0];
    let fixed = fixed_effects(&data).unwrap().clustered_standard_errors[0];
    for (got, exact) in [
        (pooled, 8.368_160_159_867_275),
        (random, 5.783_493_089_277_774),
        (fixed, 990.316_852_929_559_3),
    ] {
        assert!((got / exact - 1.0).abs() < 1e-9, "{got} {exact}");
    }
}

#[test]
fn cuped_keeps_the_differences_within_a_group() {
    let x = [1.0, 2.0, 3.0, 4.0];
    let treatment = [11.0, 12.0, 13.0, 14.0];
    // As typed each arm lies on a line with slope 1. These two cases used to expect the errors that the
    // last digits of the stored decimals leave, 9.3e-17 and 4.6e-17. Whether an error is zero is now
    // asked of the numbers as typed, so that decimals behave like whole numbers.
    for control in [[1.1, 2.1, 3.1, 4.1], [1.2, 2.2, 3.2, 4.2]] {
        let r = cuped_test(&control, &x, &treatment, &x, 0.95);
        assert_eq!(kind(r), ErrorKind::NotIdentified);
    }
    // The stored numbers leave an error of 2.4e-27 here, far below their last digits. It counts as zero.
    let d = 2.0_f64.powi(-42);
    let moved = [1.0 + d, 2.0, 3.0, 4.0];
    let r = cuped_test(&x, &x, &moved.map(|v| v + d), &moved, 0.95);
    assert_eq!(kind(r), ErrorKind::NotIdentified);
    // Without a covariate that varies it is the test of the outcomes themselves.
    let arm = |step: f64| [1.0, 1.0 + step, 1.0, 1.0 + step];
    let step = 2.0_f64.powi(-36);
    let control = arm(step);
    let r = cuped_test(&control, &[1.0; 4], &[100.0; 4], &[1.0; 4], 0.95).unwrap();
    assert!((r.standard_error / (step / 12.0_f64.sqrt()) - 1.0).abs() < 1e-14);
    let plain = welch_t_test(&control, &[100.0; 4], 0.95).unwrap();
    assert_eq!(r.difference, plain.difference);
    // Rounding explains a step below 1e-12 of the outcomes, so both tests see two arms of equal numbers.
    let control = arm(2.0_f64.powi(-48));
    let r = cuped_test(&control, &[1.0; 4], &[100.0; 4], &[1.0; 4], 0.95);
    assert_eq!(kind(r), ErrorKind::NotIdentified);
    let plain = welch_t_test(&control, &[100.0; 4], 0.95);
    assert_eq!(kind(plain), ErrorKind::NotIdentified);
}

#[test]
fn the_order_of_the_donors_does_not_decide_about_a_tie() {
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    // Differences below 1e-13 of the outcomes count as none, and those above 1e-12 count. Between
    // the two only the order must not matter.
    for (step, expected) in [
        (4e-14, Some(true)),
        (1.1e-13, None),
        (1.5e-13, None),
        (1.9e-13, None),
        (6e-13, Some(false)),
    ] {
        let after = [[1.0], [1.0 + step], [1.0 - step]];
        let answers: Vec<[bool; 2]> = orders
            .iter()
            .map(|order| {
                let donors_post = order.map(|j| &after[j][..]);
                let donors_pre = [&[2.0][..]; 3];
                let plain = synthetic_control(&SyntheticControlInput {
                    treated_pre: &[2.0],
                    donors_pre: &donors_pre,
                    predictor_weights: None,
                    treated_post: &[2.0],
                    donors_post: &donors_post,
                });
                let augmented = augmented_synthetic_control(&AugmentedScmInput {
                    treated_pre: &[2.0],
                    donors_pre: &donors_pre,
                    treated_post: &[2.0],
                    donors_post: &donors_post,
                    ridge_lambda: 1.0,
                });
                [plain.is_ok(), augmented.is_ok()]
            })
            .collect();
        assert!(
            answers.iter().all(|a| *a == answers[0]),
            "{step} {answers:?}"
        );
        if let Some(expected) = expected {
            assert_eq!(answers[0], [expected; 2], "{step}");
        }
    }

    // The weights go back to the donors that they belong to.
    let r = synthetic_control(&SyntheticControlInput {
        treated_pre: &[4.0, 4.0],
        donors_pre: &[&[8.0, 0.0], &[9.0, 9.0], &[0.0, 8.0]],
        predictor_weights: None,
        treated_post: &[5.0],
        donors_post: &[&[1.0], &[50.0], &[3.0]],
    })
    .unwrap();
    assert!((r.weights[0] - 0.5).abs() < 1e-12 && (r.weights[2] - 0.5).abs() < 1e-12);
    assert_eq!((r.weights[1], r.post_effects[0]), (0.0, 3.0));
}

#[test]
fn a_perfect_common_line_through_the_means_too_is_pooled() {
    // Every store has a fee of its own, and the fees lie on a line with the means of x.
    let rows: Vec<_> = (0..12)
        .map(|i| {
            let (g, t) = (i / 3, i % 3);
            let x = (g + t) as f64;
            (g, g as f64 + 2.0 * x, vec![x])
        })
        .collect();
    let data = PanelData::from_tuples(&rows).unwrap();
    let random = random_effects(&data).unwrap();
    assert_eq!((random.sigma_e, random.sigma_u), (0.0, 0.0));
    assert!((random.coefficients[0] + 3.0 / 23.0).abs() < 1e-14);
    assert!((random.coefficients[1] - 61.0 / 23.0).abs() < 1e-14);
}

#[test]
fn a_perfect_panel_through_the_origin_has_no_intercept() {
    let x = [-1.0, 4.0, -6.0, 3.0, -3.0, -7.0, 8.0, 8.0, -6.0];
    for turn in 0..9 {
        for slope in 1..=16 {
            for (nudge, level) in [
                (0.0, 0.0),
                (2.0_f64.powi(-45), 0.0),
                (0.0, 2.0_f64.powi(-30)),
            ] {
                // Products that are stored without rounding.
                if nudge != 0.0 && slope > 7 {
                    continue;
                }
                let rows: Vec<_> = (0..9)
                    .map(|i| {
                        let x = x[(i + turn) % 9] + if i == 0 { nudge } else { 0.0 };
                        (i / 3, f64::from(slope) * x + level, vec![x])
                    })
                    .collect();
                let data = PanelData::from_tuples(&rows).unwrap();
                let pooled = pooled_ols(&data).unwrap();
                assert_eq!(pooled.coefficients, [level, f64::from(slope)]);
                let expected = if level == 0.0 { 0.0 } else { f64::INFINITY };
                assert_eq!(pooled.t_stats[0], expected);
                assert_eq!(pooled.clustered_t_stats[0], expected);
                let random = random_effects(&data).unwrap();
                assert_eq!(random.coefficients, [level, f64::from(slope)]);
                assert_eq!(random.t_stats[0], expected);
                assert_eq!(random.clustered_t_stats[0], expected);
            }
        }
    }
}

#[test]
fn a_predictor_without_a_share_in_the_outcome_is_not_significant() {
    // Tenths are stored rounded, so that the residuals are not zero. The expected values are exact
    // fractions of the stored numbers and the integral of the Student density.
    let z = [
        2.0, 5.0, 10.0, 4.0, 13.0, 11.0, 11.0, 13.0, 4.0, 10.0, 5.0, 2.0, 1.0, 2.0,
    ];
    let x: Vec<[f64; 2]> = (1..=14)
        .map(f64::from)
        .zip(z)
        .map(|(x, z)| [x, z])
        .collect();
    let y: Vec<f64> = (1..=14).map(|x| f64::from(x) / 10.0).collect();
    let fit = driver_regression(&x, &y).unwrap();
    let close = |got: f64, expected: f64| (got / expected - 1.0).abs() < 1e-9;
    assert!(close(fit.intercept, 1.201_010_666_940_014_5e-17));
    assert!(close(fit.intercept_t_stat, 0.308_559_492_581_142_2));
    assert!(close(fit.coefficients[1], -2.499_893_616_792_283e-19));
    assert!(close(fit.std_errors[1], 3.118_263_771_377_595_6e-18));
    assert!(close(fit.t_stats[1], -0.080_169_408_365_600_6));
    assert!(close(fit.p_values[1], 0.937_542_485_508_605_6));

    // Whole numbers on a plane: a predictor without a share has a coefficient of zero.
    let z = [3.0, 7.0, 13.0, 8.0, 5.0, 4.0, 5.0, 8.0];
    for turn in 0..8 {
        let row = |i: usize| (i + turn) % 8;
        let x: Vec<[f64; 2]> = (0..8).map(|i| [row(i) as f64 + 1.0, z[row(i)]]).collect();
        let y: Vec<f64> = x.iter().map(|x| 10.0 + 3.0 * x[0]).collect();
        let fit = driver_regression(&x, &y).unwrap();
        assert_eq!(
            (fit.coefficients[1], fit.t_stats[1], fit.p_values[1]),
            (0.0, 0.0, 1.0)
        );
        assert_eq!((fit.p_values[0], fit.std_errors[0]), (0.0, 0.0));
        assert_eq!(
            (fit.intercept_t_stat, fit.intercept_p_value),
            (f64::INFINITY, 0.0)
        );
        assert!((fit.intercept - 10.0).abs() < 1e-14);
    }
}

#[test]
fn sales_that_follow_one_price_show_no_cross_effect() {
    let prices: Vec<[f64; 2]> = (1..=6)
        .map(f64::from)
        .zip([8.0, 4.0, 2.0, 2.0, 4.0, 8.0])
        .map(|(a, b)| [a, b])
        .collect();
    // The second follows its price as a power law, also stored without rounding.
    let quantities: Vec<[f64; 2]> = prices.iter().map(|p| [p[0], p[1] * p[1]]).collect();
    let fit = cross_price_elasticity(&prices, &quantities).unwrap();
    for (own, cross) in [(0, 1), (1, 0)] {
        assert_eq!(fit.elasticities[own][cross], 0.0);
        assert_eq!(
            (fit.t_stats[own][cross], fit.p_values[own][cross]),
            (0.0, 1.0)
        );
        assert_eq!(
            (fit.t_stats[own][own], fit.p_values[own][own]),
            (f64::INFINITY, 0.0)
        );
        assert!((fit.elasticities[own][own] - (own + 1) as f64).abs() < 1e-15);
        assert_eq!((fit.intercepts[own], fit.intercept_se[own]), (0.0, 0.0));
    }
}

#[test]
fn cuped_with_a_constant_covariate_is_the_plain_test() {
    // One arm varies in its last digit only, next to an arm at a million. On paper neither arm varies.
    let a = 0.00001_f64;
    let control = [a, a.next_up(), a, a.next_up()];
    let treatment = [1e6; 4];
    let plain = welch_t_test(&control, &treatment, 0.95);
    assert_eq!(kind(plain), ErrorKind::NotIdentified);
    let r = cuped_test(&control, &[1.0; 4], &treatment, &[1.0; 4], 0.95);
    assert_eq!(kind(r), ErrorKind::NotIdentified);
    // A difference in the eleventh digit is a real one.
    let b = 0.000_010_000_000_001_f64;
    let control = [a, b, a, b];
    let plain = welch_t_test(&control, &treatment, 0.95).unwrap();
    let r = cuped_test(&control, &[1.0; 4], &treatment, &[1.0; 4], 0.95).unwrap();
    assert!((r.standard_error / ((b - a) / 12.0_f64.sqrt()) - 1.0).abs() < 1e-12);
    assert_eq!(
        (r.standard_error, r.t_statistic, r.df, r.p_value),
        (
            plain.standard_error,
            plain.t_statistic,
            plain.df,
            plain.p_value
        )
    );
    assert_eq!((r.theta, r.variance_reduction_ratio), (0.0, 1.0));
}

/// In each arm the rows at a covariate of 2, the pooled mean, share one outcome. All other rows have no weight there.
#[test]
fn rows_without_weight_leave_no_robust_error() {
    for (unit, level) in [(1., 0.), (1., 1e6), (10., 0.), (10., 1e4), (100., 1e5)] {
        let x = |v: [f64; 5]| v.map(|v| (v + level) / unit);
        let y = |v: [f64; 5]| v.map(|v| (v + level) / 10.);
        let (cy, ty) = ([1., 3., 3., 3., 3.], [1., 3., 4., 4., 4.]);
        let (cx, tx) = ([1., 1., 2., 2., 2.], [3., 3., 2., 2., 2.]);
        for se in [RobustSe::Hc2, RobustSe::Hc3] {
            for r in [
                lin_ancova_test(&cy, &x(cx), &ty, &x(tx), 0.95, se),
                lin_ancova_test(&y(cy), &x(cx), &y(ty), &x(tx), 0.95, se),
            ] {
                assert_eq!(kind(r), ErrorKind::NotIdentified);
            }
        }
        // One of those outcomes off the line is enough for an error.
        let other = [1., 3., 4., 4., 5.];
        let r = lin_ancova_test(&cy, &x(cx), &other, &x(tx), 0.95, RobustSe::Hc2).unwrap();
        assert!(r.standard_error > 0.1);
    }
}

/// Two groups of rows, one with no weight at the pooled mean. The spend of 0.3 and of 0.1 + 0.2 differs in the last digit.
#[test]
fn last_digits_on_rows_without_weight_are_no_error() {
    let two = [0.3, 0.1 + 0.2];
    assert_ne!(two[0], two[1]);
    for unit in [1., 100.] {
        for (n, m) in (2..=12).flat_map(|n| (2..=12).map(move |m| (n, m))) {
            let arm = |x: f64, at_mean: f64| {
                let ys = (0..n).map(|i| two[i % 2]).chain(vec![at_mean; m]);
                let xs = (0..n + m).map(|i| if i < n { x * unit } else { 2. * unit });
                (ys.collect::<Vec<_>>(), xs.collect::<Vec<_>>())
            };
            let ((cy, cx), (ty, tx)) = (arm(1., 0.4), arm(3., 0.5));
            let line: Vec<_> = tx.iter().map(|x| 4. - x / unit).collect();
            for se in [RobustSe::Hc2, RobustSe::Hc3] {
                for ty in [&ty, &line] {
                    let r = lin_ancova_test(&cy, &cx, ty, &tx, 0.95, se);
                    assert_eq!(kind(r), ErrorKind::NotIdentified);
                    let r = lin_ancova_test(ty, &tx, &cy, &cx, 0.95, se);
                    assert_eq!(kind(r), ErrorKind::NotIdentified);
                }
            }
        }
    }
}

/// Two batches of events one microsecond apart, in Unix seconds. Every row has a weight of 1/4 and a leverage of 1/2.
#[test]
fn time_stamps_close_together_keep_the_robust_error() {
    let (t, u) = (1_700_000_000., 1_700_000_000.000_001);
    let stamps = [t, t, u, u];
    let cases = [
        ([0., 20., 0., 20.], [9., 11., 19., 21.], 50.5),
        ([1., 3., 1., 3.], [2., 4., 2., 4.], 1.),
    ];
    for (cy, ty, hc2) in cases {
        for (se, variance) in [(RobustSe::Hc2, hc2), (RobustSe::Hc3, 2. * hc2)] {
            let r = lin_ancova_test(&cy, &stamps, &ty, &stamps, 0.95, se).unwrap();
            assert!((r.standard_error / f64::sqrt(variance) - 1.).abs() < 1e-14);
            let coded = [0., 0., 1., 1.];
            let plain = lin_ancova_test(&cy, &coded, &ty, &coded, 0.95, se).unwrap();
            assert!((r.p_value - plain.p_value).abs() < 1e-14);
        }
    }
}

/// The rows of an arm: covariate, outcomes in turn, and how many rows.
fn batches(groups: &[(f64, &[f64], usize)]) -> [Vec<f64>; 2] {
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for &(x, outcomes, n) in groups {
        xs.extend(vec![x; n]);
        ys.extend(outcomes.iter().cycle().take(n));
    }
    [xs, ys]
}

/// Many rows share a send time and so a small weight each. Errors of the exact fractions of the stored numbers.
#[test]
fn a_late_batch_keeps_its_robust_error() {
    let t = 1_700_000_000.;
    type Groups<'a> = &'a [(f64, &'a [f64], usize)];
    let odd: &[f64] = &[1., 3.];
    let even: &[f64] = &[2., 4.];
    let cases: [(Groups, Groups, Option<[f64; 3]>); 7] = [
        (
            &[(t - 600., odd, 2000), (t, &[2.], 2)],
            &[(t + 600.001, even, 2000), (t, &[2.], 2)],
            Some([8.324391061685e-7, 2.633064130735e-8, 2.6337226437207e-8]),
        ),
        (
            &[(t - 60., odd, 100), (t, &[2.], 2)],
            &[(t + 60.000_005, even, 100), (t, &[2.], 2)],
            Some([4.0905144961877e-8, 5.8140043815806e-9, 5.8432942615713e-9]),
        ),
        // One late row on the line.
        (
            &[(t - 600., odd, 2000), (t, &[2.], 2)],
            &[(t + 600., even, 2000), (t, &[2.], 1), (t + 0.001, &[2.], 1)],
            Some([-8.328567133652e-7, 8.3348251028207e-7, 1.1785751417485e-6]),
        ),
        // Ten rows a tenth of a millisecond late among 12,010.
        (
            &[(t - 119.9, odd, 5000), (t + 0.1, &[2.], 2000)],
            &[(t + 60_000.100_1, odd, 10), (t + 0.1, &[2.], 5000)],
            Some([0., 9.8379697243996e-12, 9.8401629216107e-12]),
        ),
        // Nobody is late.
        (
            &[(t - 600., odd, 2000), (t, &[2.], 2)],
            &[(t + 600., even, 2000), (t, &[2.], 2)],
            None,
        ),
        (
            &[(t - 59.9, odd, 100), (t + 0.1, &[2.], 2)],
            &[(t + 60.1, even, 100), (t + 0.1, &[2.], 2)],
            None,
        ),
        (
            &[(t - 119.9, odd, 5000), (t + 0.1, &[2.], 2000)],
            &[(t + 60_000.1, odd, 10), (t + 0.1, &[2.], 5000)],
            None,
        ),
    ];
    for (control, treatment, right) in cases {
        let ([cx, cy], [tx, ty]) = (batches(control), batches(treatment));
        let back = |v: &[f64]| v.iter().rev().copied().collect::<Vec<_>>();
        for (k, se) in [RobustSe::Hc2, RobustSe::Hc3].into_iter().enumerate() {
            for (r, sign) in [
                (lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, se), 1.),
                (lin_ancova_test(&ty, &tx, &cy, &cx, 0.95, se), -1.),
                (
                    lin_ancova_test(&back(&cy), &back(&cx), &back(&ty), &back(&tx), 0.95, se),
                    1.,
                ),
            ] {
                let Some(right) = right else {
                    assert_eq!(kind(r), ErrorKind::NotIdentified);
                    continue;
                };
                let r = r.unwrap();
                assert!((r.estimate - sign * right[0]).abs() <= 1e-15);
                assert!((r.standard_error / right[1 + k] - 1.).abs() < 1e-12);
            }
        }
    }
}

/// Send times 1 and 3 microseconds from the plan are stored 4 and 13 last digits from it. As 13 * 4 = 4 * 13, the stored weights are zero, though 13 * 1 is not 4 * 3.
#[test]
fn stored_time_stamps_without_weight_are_refused() {
    let t = 1_700_000_000.;
    let odd: &[f64] = &[3., 1.];
    let arms = |early: f64, plan: f64, late: f64| {
        let control = batches(&[(early, odd, 12), (early, &[2.], 1), (plan, &[2.], 3)]);
        (control, batches(&[(late, &[4., 2.], 4), (plan, &[3.], 3)]))
    };
    let ([cx, cy], [tx, ty]) = arms(t - 1e-6, t, t + 3e-6);
    // Microseconds from the plan keep the answer.
    let ([near_cx, _], [near_tx, _]) = arms(-1., 0., 3.);
    for (se, right) in [(RobustSe::Hc2, 0.014677382), (RobustSe::Hc3, 0.015839223)] {
        for r in [
            lin_ancova_test(&cy, &cx, &ty, &tx, 0.95, se),
            lin_ancova_test(&ty, &tx, &cy, &cx, 0.95, se),
        ] {
            assert_eq!(kind(r), ErrorKind::NotIdentified);
        }
        let r = lin_ancova_test(&cy, &near_cx, &ty, &near_tx, 0.95, se).unwrap();
        assert!((r.standard_error - right).abs() < 1e-9);
    }
}

type Arm<'a> = (&'a [f64], &'a [f64]);

/// Both orders of the arms, each also with reversed rows. `right` holds the errors by HC2 and HC3, if the test answers.
fn lin_errors((cx, cy): Arm, (tx, ty): Arm, right: Option<[f64; 2]>) {
    let back = |v: &[f64]| v.iter().rev().copied().collect::<Vec<_>>();
    for (k, se) in [RobustSe::Hc2, RobustSe::Hc3].into_iter().enumerate() {
        for r in [
            lin_ancova_test(cy, cx, ty, tx, 0.95, se),
            lin_ancova_test(ty, tx, cy, cx, 0.95, se),
            lin_ancova_test(&back(cy), &back(cx), &back(ty), &back(tx), 0.95, se),
            lin_ancova_test(&back(ty), &back(tx), &back(cy), &back(cx), 0.95, se),
        ] {
            match right {
                None => assert_eq!(kind(r), ErrorKind::NotIdentified),
                Some(right) => assert!((r.unwrap().standard_error / right[k] - 1.).abs() < 1e-12),
            }
        }
    }
}

/// At the pooled mean the two rows that differ in each arm have no weight. All others lie on the line. The errors are the exact fractions of the stored numbers.
#[test]
fn typed_prices_and_times_on_a_slope_leave_no_robust_error() {
    let prices = |start: i64| {
        let dollars = |cents: [i64; 4]| cents.map(|c| (start + c) as f64 / 100.);
        (dollars([0, 0, 3, 6]), dollars([10, 10, 7, 4]))
    };
    let cy = [14_999_999., 15_000_001., 15_001_500., 15_003_000.];
    let ty = [15_005_099., 15_005_101., 15_003_600., 15_002_100.];
    for start in 30_000..30_100 {
        let (cx, tx) = prices(start);
        lin_errors((&cx, &cy), (&tx, &ty), None);
    }
    let (cx, tx) = prices(30_000);
    // Seconds since midnight.
    let cs = [40_000., 40_000., 40_000.003, 40_000.006];
    let ts = [40_000.01, 40_000.01, 40_000.007, 40_000.004];
    let (cn, tn) = ([19., 21., 23., 26.], [39., 41., 37., 34.]);
    // One outcome a step higher, in whole numbers and in thirds.
    let cases = [
        (
            (cx, cy),
            (tx, ty),
            [3.1782086217888e-1, 6.8718426898324e-1],
            [1.0594028729430e-1, 2.2906142278108e-1],
        ),
        (
            (cs, cn),
            (ts, tn),
            [3.1782086110051e-1, 6.8718426583275e-1],
            [1.0594028703350e-1, 2.2906142194425e-1],
        ),
    ];
    for ((cx, cy), (tx, ty), whole, thirds) in cases {
        let moved = [ty[0], ty[1], ty[2], ty[3] + 1.];
        let third = |y: [f64; 4]| y.map(|y| y / 3.);
        lin_errors((&cx, &cy), (&tx, &ty), None);
        lin_errors((&cx, &cy), (&tx, &moved), Some(whole));
        lin_errors((&cx, &third(cy)), (&tx, &third(ty)), None);
        lin_errors((&cx, &third(cy)), (&tx, &third(moved)), Some(thirds));
    }
}

/// All rows of an arm on one line: a price with ten percent added, thirds, and tenths as typed.
#[test]
fn lines_in_decimals_leave_no_robust_error() {
    let (k, m) = ([0., 1., 2., 4., 7.], [1., 3., 4., 6., 9.]);
    let price = |k: f64| (100. + k) / 100.;
    let (cx, tx) = (k.map(price), m.map(price));
    let (cy, ty) = (cx.map(|x| x * 1.1), tx.map(|x| (x + 0.02) * 1.1));
    let up = |mut y: [f64; 5], by: f64| {
        y[4] += by;
        y
    };
    lin_errors((&cx, &cy), (&tx, &ty), None);
    lin_errors(
        (&cx, &cy),
        (&tx, &up(ty, 0.01)),
        Some([1.3291763478677e-03, 1.9287683950129e-03]),
    );
    let third = |level: f64| move |k: f64| (k + level) / 3.;
    let (cy, ty) = (k.map(third(5.)), m.map(third(7.)));
    lin_errors((&k, &cy), (&m, &ty), None);
    lin_errors(
        (&k, &cy),
        (&m, &up(ty, 1. / 3.)),
        Some([4.4305878262257e-02, 6.4292279833760e-02]),
    );
    let tenth = |level: f64| move |k: f64| (k + level) / 10.;
    lin_errors((&k, &k.map(tenth(23.))), (&m, &m.map(tenth(25.))), None);
}

/// Amounts above a threshold times a rate, from the stored amounts. The errors are the exact fractions of the stored numbers.
#[test]
fn rebates_calculated_from_the_amount_leave_no_robust_error() {
    let x = [10.1, 10.2, 10.3, 10.4, 10.5];
    let rebate = |rate: f64| x.map(|x| (x - 10.0) * rate);
    let (low, high) = (rebate(0.10), rebate(0.15));
    let typed = [0.015, 0.03, 0.045, 0.06, 0.075];
    lin_errors((&x, &low), (&x, &high), None);
    lin_errors((&x, &low), (&x, &typed), None);
    let mut moved = high;
    moved[4] += 0.01;
    let right = [1.764733893335116e-3, 2.5604926184192725e-3];
    lin_errors((&x, &low), (&x, &moved), Some(right));
}

/// Both orders of the arms, each also with reversed rows. `right` is the error, if the test answers.
fn cuped_errors((cx, cy): Arm, (tx, ty): Arm, right: Option<f64>) {
    let back = |v: &[f64]| v.iter().rev().copied().collect::<Vec<_>>();
    for r in [
        cuped_test(cy, cx, ty, tx, 0.95),
        cuped_test(ty, tx, cy, cx, 0.95),
        cuped_test(&back(cy), &back(cx), &back(ty), &back(tx), 0.95),
    ] {
        match right {
            None => assert_eq!(kind(r), ErrorKind::NotIdentified),
            Some(right) => assert!((r.unwrap().standard_error / right - 1.).abs() < 1e-12),
        }
    }
}

/// $1.10 per item. With one total a cent higher the error is the one of the stored numbers in exact fractions.
#[test]
fn totals_at_one_price_leave_cuped_no_error() {
    let up = |mut y: [f64; 4]| {
        y[3] += 0.01;
        y
    };
    let (cx, cy) = ([17., 20., 23., 26.], [18.7, 22., 25.3, 28.6]);
    let (tx, ty) = ([19., 22., 25., 28.], [20.9, 24.2, 27.5, 30.8]);
    cuped_errors((&cx, &cy), (&tx, &ty), None);
    cuped_errors((&cx, &cy), (&tx, &up(ty)), Some(2.098359665579786e-3));
    let (cx, tx) = (tx, [20., 23., 26., 29.]);
    let (cy, ty) = (cx.map(|x| x * 1.1), tx.map(|x| x * 1.1));
    cuped_errors((&cx, &cy), (&tx, &ty), None);
    cuped_errors((&cx, &cy), (&tx, &up(ty)), Some(2.095036442108622e-3));
}

/// A total less 1,000 keeps the rounding of the total. Single precision keeps its own.
#[test]
fn differences_of_larger_numbers_leave_no_error() {
    let up = |mut y: [f64; 4]| {
        y[3] += 0.01;
        y
    };
    let less = |x: [f64; 4]| x.map(|x| x - 1000.);
    let (ct, tt) = (
        [1000.1, 1000.4, 1000.6, 1000.9],
        [1000.2, 1000.3, 1000.7, 1001.1],
    );
    let (cx, tx) = (less(ct), less(tt));
    let cy = [0.2, 0.8, 1.2, 1.8];
    let (steeper, same) = ([0.6, 0.9, 2.1, 3.3], [0.4, 0.6, 1.4, 2.2]);
    lin_errors((&cx, &cy), (&tx, &steeper), None);
    let right = [1.551537137360874e-3, 2.5987132833825907e-3];
    lin_errors((&cx, &cy), (&tx, &up(steeper)), Some(right));
    cuped_errors((&cx, &cy), (&tx, &same), None);
    cuped_errors((&cx, &cy), (&tx, &up(same)), Some(1.8838126296996341e-3));
    let single = |x: [f64; 4]| x.map(|x| f64::from((x - 1000.) as f32));
    lin_errors((&single(ct), &cy), (&single(tt), &steeper), None);
    cuped_errors((&single(ct), &cy), (&single(tt), &same), None);
}

/// Six stores that all change by 1.8. With one outcome a cent higher the error is the one of the stored numbers in exact fractions.
#[test]
fn the_same_change_in_every_store_leaves_no_clustered_error() {
    let stores = [
        (7.2, 9.0),
        (20.6, 22.4),
        (17.1, 18.9),
        (5.3, 7.1),
        (11.4, 13.2),
        (8.8, 10.6),
    ];
    let check = |of: &dyn Fn(f64) -> f64, right: f64| {
        for (moved, swapped) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut rows = Vec::new();
            for (i, (before, after)) in stores.into_iter().enumerate() {
                for (post, y) in [(false, of(before)), (true, of(after))] {
                    rows.push(DidObservation {
                        outcome: if moved && post && i == 5 { y + 0.01 } else { y },
                        treated: (i > 2) != swapped,
                        post,
                        cluster_id: Some(i as u64),
                    });
                }
            }
            let r = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95);
            if moved {
                assert!((r.unwrap().standard_error / right - 1.).abs() < 1e-12);
            } else {
                assert_eq!(kind(r), ErrorKind::NotIdentified);
            }
        }
    };
    check(&|y| y, 3.496029493900275e-3);
    check(&|y| y / 3., 3.4960294939004304e-3);
    check(&|y| (y + 1000.) - 1000., 3.4960294939004304e-3);
}

/// Outcomes of one cluster in the cells control before and after, treated before and after. Each is repeated `times` times.
fn cell_rows(clusters: &[[&[f64]; 4]], times: usize) -> Vec<DidObservation> {
    let mut rows = Vec::new();
    for cell in 0..4 {
        for (id, cluster) in clusters.iter().enumerate() {
            let row = |&outcome: &f64| DidObservation {
                outcome,
                treated: cell > 1,
                post: cell % 2 == 1,
                cluster_id: Some(id as u64),
            };
            let own = cluster[cell].iter().map(row);
            rows.extend(own.flat_map(|row| std::iter::repeat_n(row, times)));
        }
    }
    rows
}

/// Both row orders and both arm orders. `right` is the error, if the test answers.
fn clustered_errors(mut rows: Vec<DidObservation>, right: Option<f64>) {
    for turn in 0..4 {
        let r = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95);
        match right {
            None => assert_eq!(kind(r), ErrorKind::NotIdentified),
            Some(right) => {
                let gap = (r.unwrap().standard_error / right - 1.).abs();
                assert!(gap < 1e-9, "{gap}");
            }
        }
        rows.reverse();
        if turn == 1 {
            rows.iter_mut().for_each(|row| row.treated = !row.treated);
        }
    }
}

/// Every store keeps its total or gains the same per row, next to one much larger account.
#[test]
fn stores_without_a_score_are_found_next_to_a_large_account() {
    let credits = |last: f64| {
        let stores: [[&[f64]; 4]; 4] = [
            [&[0.1, 0.2], &[last, 0.], &[], &[]],
            [&[100.], &[100.], &[], &[]],
            [&[], &[], &[1.], &[3.]],
            [&[], &[], &[2.], &[4.]],
        ];
        cell_rows(&stores, 1)
    };
    clustered_errors(credits(0.3), None);
    clustered_errors(credits(0.31), Some(1. / 450.));
    let sales: [[&[f64]; 4]; 4] = [
        [&[7.2], &[9.], &[], &[]],
        [&[20.6], &[22.4], &[], &[]],
        [&[], &[], &[2.], &[5.]],
        [&[], &[], &[4.], &[7.]],
    ];
    clustered_errors(cell_rows(&sales, 500), None);
}

/// Two regions with rows in all four cells gain the same. The number of rows has no limit.
#[test]
fn regions_in_all_four_cells_are_decided_at_any_size() {
    let regions: [[&[f64]; 4]; 2] = [
        [&[0.1], &[0.2], &[1.], &[3.]],
        [&[0.2], &[0.3], &[2.], &[4.]],
    ];
    for times in [32_767, 32_768, 65_536] {
        let mut rows = cell_rows(&regions, times);
        clustered_errors(rows.clone(), None);
        // One row a step higher: a score of 0.1 / 4 per row in each region, with G/(G - 1) = 2.
        rows[0].outcome += 0.1;
        let n = 8. * times as f64;
        let right = 0.1 / (4. * times as f64) * (4. * (n - 1.) / (n - 4.)).sqrt();
        clustered_errors(rows, Some(right));
    }
}

/// The share that still visits after 20 to 68,000 steps at 0.99 each. The smallest is 1e-297. Which campaign has it does not matter.
#[test]
fn a_tiny_share_never_stops_the_clustered_test() {
    let share = |steps: i32| 0.99f64.powi(steps);
    let steps = [[68_000, 20], [20, 30], [30, 40], [40, 50]];
    for ids in [[0, 1, 2, 3], [2, 3, 0, 1], [3, 2, 1, 0]] {
        let mut rows = Vec::new();
        for (campaign, steps) in steps.into_iter().enumerate() {
            rows.extend([false, true].map(|post| DidObservation {
                outcome: share(steps[usize::from(post)]),
                treated: campaign > 1,
                post,
                cluster_id: Some(ids[campaign]),
            }));
        }
        let r = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95).unwrap();
        assert!((r.estimate / -0.437197339819512 - 1.).abs() < 1e-14);
        clustered_errors(rows, Some(0.483970385490531));
    }
}

/// 50,000 sales per store and period, of which three are a millionth higher. The answer is the one of the stored numbers in fractions, in any order of the rows and with any cluster numbers.
#[test]
fn three_sales_a_millionth_higher_give_one_answer_in_any_order() {
    let times = 50_000;
    let stores: [[&[f64]; 4]; 4] = [
        [&[7.2], &[9.], &[], &[]],
        [&[20.6], &[22.4], &[], &[]],
        [&[], &[], &[2.], &[3.8]],
        [&[], &[], &[4.], &[5.8]],
    ];
    let mut rows = cell_rows(&stores, times);
    for (first, outcome) in [(0, 7.200001), (6, 3.800001), (7, 5.800001)] {
        rows[first * times].outcome = outcome;
    }
    let by_store = |rows: &[DidObservation]| {
        let mut rows = rows.to_vec();
        rows.sort_by_key(|row| row.cluster_id);
        rows
    };
    let mixed: Vec<_> = (0..times)
        .flat_map(|i| (0..8).map(move |cell| cell * times + i))
        .map(|i| rows[i])
        .collect();
    let mut orders = vec![by_store(&rows), mixed, rows];
    let back = |rows: &Vec<DidObservation>| rows.iter().rev().cloned().collect::<Vec<_>>();
    orders.extend(orders.iter().map(back).collect::<Vec<_>>());
    for mut rows in orders {
        for _ in 0..2 {
            let r = difference_in_differences(&rows, DidSeMethod::ClusterCr1, 0.95).unwrap();
            assert_eq!(r.estimate, 3.000133227182289e-11);
            assert!((r.standard_error / 8.163908633245449e-12 - 1.).abs() < 1e-14);
            assert!((r.p_value - 0.034881461045724045).abs() < 1e-14);
            for row in &mut rows {
                row.cluster_id = row.cluster_id.map(|id| (id + 2) % 4);
            }
        }
    }
}

/// A cluster whose only row is the mean of its cell has no score, next to clusters that have one.
#[test]
fn a_cluster_at_the_mean_adds_nothing_to_the_error() {
    let clusters: [[&[f64]; 4]; 4] = [
        [&[0.], &[1.], &[], &[]],
        [&[0.1, 0.2, -0.1, -0.2], &[1.], &[], &[]],
        [&[], &[], &[1.], &[3.]],
        [&[], &[], &[1.], &[4.]],
    ];
    // Two scores of a quarter with their sign, and G / (G - 1) = 4 / 3, (n - 1) / (n - 4) = 10 / 7.
    let right = (2. / 16. * 4. / 3. * 10. / 7.0_f64).sqrt();
    clustered_errors(cell_rows(&clusters, 1), Some(right));
    // With the same rows from one cluster in two of the cells, those cells cannot show how clusters differ.
    let alone: [[&[f64]; 4]; 4] = [
        [&[0.], &[], &[], &[]],
        [&[0.1, 0.2, -0.1, -0.2], &[1., 1.], &[], &[]],
        [&[], &[], &[1., 1.], &[3.]],
        [&[], &[], &[], &[4.]],
    ];
    clustered_errors(cell_rows(&alone, 1), None);
}

/// Two rates that differ in the seventh digit, next to an outcome of a half. The errors are the exact fractions of the stored numbers.
#[test]
fn a_small_residual_with_weight_counts_next_to_a_large_one_without() {
    let (cx, cy) = (
        [0., 0., 1., 1.],
        [0., 0.5, 1. / 5_000_000., 1. / 5_000_001.],
    );
    let (tx, ty) = ([1., 1., 2., 2.], [0.; 4]);
    lin_errors(
        (&cx, &cy),
        (&tx, &ty),
        Some([1.9999995996203816e-14, 2.8284265585239036e-14]),
    );
}

/// Outcomes in steps of 1/4096 are stored without rounding. The rows off the line have no weight, and what the calculation itself rounds is no error.
#[test]
fn outcomes_in_binary_fractions_leave_no_robust_error() {
    let (cx, tx) = ([23., 23., 30., 37., 51.], [65., 65., 58., 51., 37.]);
    let part = |y: [f64; 5]| y.map(|y| y / 4096.);
    let cy = part([1., -1., 14_917., 29_834., 59_668.]);
    let ty = part([89_503., 89_501., 74_585., 59_668., 29_834.]);
    lin_errors((&cx, &cy), (&tx, &ty), None);
    let thousandth = |x: [f64; 5]| x.map(|x| x / 1024.);
    lin_errors((&thousandth(cx), &cy), (&thousandth(tx), &ty), None);
}

/// One impression less in each large campaign, and budget tiers a millionth off. The errors are the exact fractions of the stored numbers.
#[test]
fn one_unit_far_from_the_mean_is_a_real_error() {
    let (cx, cy) = ([100_000., 5_100_000.], [100_000., 5_099_999.]);
    let (tx, ty) = ([100_001., 5_100_001.], [100_001., 5_100_000.]);
    cuped_errors((&cx, &cy), (&tx, &ty), Some(2.828427124746077e-14));
    cuped_errors((&cx, &cx), (&tx, &tx), None);
    let (x, y) = ([0., 6000., 12000.000001], [0., 6000.000001, 12000.000003]);
    cuped_errors((&x, &y), (&x, &y), Some(4.2877919775218173e-13));
    lin_errors(
        (&x, &y),
        (&x, &y),
        Some([6.063853567245907e-13, 1.2863375932565451e-12]),
    );
    let line = [0., 6000.000001, 12000.000002];
    let even = [0., 6000., 12000.];
    cuped_errors((&even, &line), (&even, &line), None);
    lin_errors((&even, &line), (&even, &line), None);
}

#[test]
fn a_week_without_weight_has_no_part_in_the_contrast() {
    let run = |treated: &[f64], time_weights: &[f64]| {
        sdid_weighted_contrast(&SdidContrastInput {
            control_outcomes: &[&[1e6; 5]],
            treated_outcomes: &[treated],
            pre_periods: 4,
            unit_weights: &[1.],
            time_weights,
        })
        .unwrap()
    };
    let third = 0.333333333;
    let after = 1_000_000.01;
    let first = run(&[51e6, 1e6, 1e6, 1e6, after], &[0., third, third, third]);
    let last = run(&[1e6, 1e6, 1e6, 51e6, after], &[third, third, third, 0.]);
    assert_eq!(first, after - 1e6);
    assert_eq!(last, first);
}

#[test]
fn one_line_through_every_store_has_no_store_effect() {
    let prices = [[1.99, 2.01], [1.98, 2.02], [1.97, 2.03]];
    let rows = |fee: f64| -> Vec<_> {
        let store = |(i, pair): (usize, &[f64; 2])| {
            let fee = if i == 2 { fee } else { 0. };
            pair.map(|x| (i, 2. * x + fee, vec![x]))
        };
        prices.iter().enumerate().flat_map(store).collect()
    };
    let data = PanelData::from_tuples(&rows(0.)).unwrap();
    let (re, pooled) = (random_effects(&data).unwrap(), pooled_ols(&data).unwrap());
    assert_eq!(re.coefficients, [0., 2.]);
    assert_eq!(re.coefficients, pooled.coefficients);
    assert_eq!(re.standard_errors, pooled.standard_errors);
    assert_eq!((re.sigma_u, re.sigma_e), (0., 0.));
    // A level of its own for one store is refused, however small.
    for fee in [2f64.powi(-20), 2f64.powi(-30), 2f64.powi(-48)] {
        let data = PanelData::from_tuples(&rows(fee)).unwrap();
        assert_eq!(kind(random_effects(&data)), ErrorKind::NotIdentified);
    }
}

#[test]
fn a_part_worth_that_is_not_a_number_is_refused_at_every_level() {
    let profiles = [[0, 0], [0, 1], [1, 0], [1, 1]];
    let fit = fit_conjoint(&[2, 2], &profiles, &[[1., 2., 3., 4.]], 0.).unwrap();
    for bad in [f64::NAN, f64::INFINITY] {
        let mut fit = fit.clone();
        fit.pooled_part_worths[1][1] = bad;
        fit.respondents[0].part_worths[1][1] = bad;
        for profile in &profiles {
            assert_eq!(kind(fit.pooled_utility(profile)), ErrorKind::InvalidInput);
            assert_eq!(
                kind(fit.respondents[0].utility(profile)),
                ErrorKind::InvalidInput
            );
        }
    }
}

#[test]
fn equal_readings_have_themselves_as_mean() {
    let reading = 39. * 0.1;
    let r = pelt_segment(&PeltInput {
        series: &[reading; 78],
        cost: PeltCost::QuadraticMean,
        penalty: 1.,
        min_segment_len: 1,
    })
    .unwrap();
    assert_eq!(r.segments.len(), 1);
    assert_eq!(r.segments[0].mean, reading);
}

/// List prices, and the same prices less a sale price that is 1.50 lower.
fn one_discount(list: &[f64]) -> Vec<f64> {
    list.iter()
        .map(|p| p - ((p - 1.5) * 100.).round() / 100.)
        .collect()
}

#[test]
fn a_calculated_discount_that_never_changes_has_no_slope_in_a_logistic_fit() {
    let list = [
        52.95, 32.95, 32.95, 32.95, 37.95, 47.95, 26.95, 23.95, 56.95, 45.95, 53.95, 36.95,
    ];
    let won = [1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1].map(|v| v == 1);
    let calculated = one_discount(&list);
    assert!(calculated.iter().any(|v| *v != calculated[0]));
    let prepared = |discount: &[f64]| {
        let design = list.iter().zip(discount).map(|(&p, &d)| vec![1., p, d]);
        let terms = ["const", "price", "discount"].map(String::from).to_vec();
        Prepared::from_design(design.collect(), terms, won.to_vec()).unwrap()
    };
    let bid = |discount: &[f64]| {
        fit_bid_response(&BidResponseFitInput {
            prices: &list,
            covariates: &[discount],
            won: &won,
        })
    };
    for discount in [&calculated[..], &[1.5; 12]] {
        let refusals = [
            logistic::fit(&prepared(discount)).unwrap_err(),
            fit_firth(&prepared(discount)).unwrap_err(),
            bid(discount).unwrap_err(),
        ];
        for error in refusals {
            assert_eq!(error.kind(), ErrorKind::NotIdentified);
            assert_eq!(
                error.to_string(),
                "A predictor is constant within rounding."
            );
        }
    }
    // A rate that moves by a tenth of a percent is a predictor.
    let rate = [0, 9, 4, 7, 2, 5, 8, 1, 3, 6, 0, 5].map(|v| 1.5 + f64::from(v) / 1e4);
    assert!(logistic::fit(&prepared(&rate)).is_ok() && bid(&rate).is_ok());
    // A design without a column of ones may hold its constant in another column.
    let design = list.iter().zip(&calculated).map(|(&p, &d)| vec![p, d]);
    let terms = ["price", "discount"].map(String::from).to_vec();
    let own = Prepared::from_design(design.collect(), terms, won.to_vec()).unwrap();
    let by_ones = logistic::fit(
        &Prepared::from_design(
            list.iter().map(|&p| vec![1., p]).collect(),
            ["const", "price"].map(String::from).to_vec(),
            won.to_vec(),
        )
        .unwrap(),
    )
    .unwrap();
    let own = logistic::fit(&own).unwrap();
    let [a, b] = [&own, &by_ones].map(|f| f.log_likelihood);
    assert!((a - b).abs() < 1e-9);
}

#[test]
fn a_calculated_discount_that_is_equal_within_every_choice_has_no_coefficient() {
    let shelves = [
        [33.95, 35.95, 37.95],
        [54.95, 30.95, 20.95],
        [44.95, 49.95, 50.95],
        [45.95, 36.95, 48.95],
        [32.95, 41.95, 44.95],
        [52.95, 32.95, 34.95],
        [51.95, 54.95, 27.95],
        [41.95, 39.95, 34.95],
    ];
    let chosen = [0, 2, 1, 1, 0, 2, 2, 2];
    let fit = |discount: &dyn Fn(usize, usize) -> f64, others: f64| {
        let tasks: Vec<_> = (0..8)
            .map(|t| ChoiceTask {
                alternatives: (0..3)
                    .map(|j| ChoiceAlternative {
                        features: vec![shelves[t][j], discount(t, j)],
                        chosen_count: if chosen[t] == j { 1. } else { others },
                    })
                    .collect(),
            })
            .collect();
        fit_conditional_logit(&tasks)
    };
    for discount in [
        &(|t: usize, j: usize| one_discount(&shelves[t])[j]) as &dyn Fn(usize, usize) -> f64,
        // The discount differs between the weeks and is the same for all products of a week.
        &|t, j| one_discount(&shelves[t])[j] + 0.5 * t as f64,
        &|_, _| 1.5,
    ] {
        assert_eq!(kind(fit(discount, 0.)), ErrorKind::NotIdentified);
    }
    // A tenth of a cent between the products is a difference.
    let small = |t, j| 1.5 + [0., 1e-3, 2e-3][(t + j * (1 + t % 2)) % 3];
    assert!(fit(&small, 0.5).is_ok());
}

#[test]
fn the_baskets_of_a_shop_are_mined() {
    // 10,000 baskets of two or three of 50 products.
    let mut draws = Draws(11);
    let baskets: Vec<Vec<usize>> = (0..10_000)
        .map(|i| (0..2 + i % 2).map(|_| draws.next(50) as usize).collect())
        .collect();
    let config = AprioriConfig {
        min_support: 0.001,
        ..AprioriConfig::default()
    };
    let result = mine_itemset_rules(&baskets, &config).unwrap();
    let pairs: Vec<_> = result
        .frequent_itemsets
        .iter()
        .filter(|set| set.items.len() == 2)
        .collect();
    assert!(!pairs.is_empty());
    for pair in pairs {
        let holds = |basket: &&Vec<usize>| pair.items.iter().all(|item| basket.contains(item));
        assert_eq!(pair.count, baskets.iter().filter(holds).count());
    }
}

#[test]
fn a_year_of_days_with_hidden_stockouts_is_fitted() {
    // 365 days with about 200 visitors. A third of them wants the product, of which 50 are in stock.
    let mut draws = Draws(5);
    let days: Vec<_> = (0..365)
        .map(|_| {
            let arrivals = 150 + draws.next(101) as usize;
            let (mut focal_sales, mut substitute_sales) = (0, 0);
            for _ in 0..arrivals {
                let wish = draws.next(100);
                if focal_sales < 50 {
                    focal_sales += usize::from(wish < 30);
                    substitute_sales += usize::from((30..50).contains(&wish));
                } else {
                    substitute_sales += usize::from(wish < 35);
                }
            }
            LatentStockoutPeriod {
                arrivals,
                focal_stock: 50,
                focal_sales,
                substitute_sales,
            }
        })
        .collect();
    let fit = fit_latent_stockout(&days).unwrap();
    for (share, truth) in [
        (fit.focal_full_share, 0.30),
        (fit.substitute_full_share, 0.20),
        (fit.substitute_outage_share, 0.35),
    ] {
        assert!((share - truth).abs() < 0.02, "{share} for {truth}");
    }
}

#[test]
fn a_calculated_discount_that_never_changes_explains_nothing() {
    let list = [
        52.95, 32.95, 32.95, 32.95, 37.95, 47.95, 26.95, 23.95, 56.95, 45.95, 53.95, 36.95,
    ];
    let sold = [31., 58., 61., 55., 49., 40., 70., 77., 20., 38., 29., 52.];
    let rows = |discount: &[f64]| -> Vec<[f64; 2]> {
        list.iter().zip(discount).map(|(&p, &d)| [p, d]).collect()
    };
    let calculated = rows(&one_discount(&list));
    for error in [
        driver_regression(&calculated, &sold).unwrap_err(),
        johnson_relative_weights(&calculated, &sold).unwrap_err(),
        shapley_r_squared(&calculated, &sold).unwrap_err(),
    ] {
        assert_eq!(error.kind(), ErrorKind::NotIdentified);
        assert_eq!(
            error.to_string(),
            "A predictor is constant within rounding."
        );
    }
    // A rate that moves by a tenth of a percent is a predictor.
    let rate = rows(&[0, 9, 4, 7, 2, 5, 8, 1, 3, 6, 0, 5].map(|v| 1.5 + f64::from(v) / 1e4));
    assert!(johnson_relative_weights(&rate, &sold).is_ok());
    assert!(shapley_r_squared(&rate, &sold).is_ok());
}

#[test]
fn a_calculated_discount_that_never_changes_separates_no_customers() {
    // Two groups of prices, and a discount of 1.50 on each.
    let list = [
        23.95, 26.95, 28.95, 32.95, 36.95, 82.95, 85.95, 87.95, 90.95, 95.95,
    ];
    let discount = one_discount(&list);
    assert!(discount.iter().any(|v| *v != discount[0]));
    let rows: Vec<[f64; 2]> = list.iter().zip(discount).map(|(&p, d)| [p, d]).collect();
    let typed = list.map(|p| [p, 1.5]);
    let labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

    let scores = standardize(&rows).unwrap();
    assert_eq!(scores.std_devs[1], 0.);
    assert!((scores.means[1] - 1.5).abs() < 1e-14);
    assert_eq!(scores.data, standardize(&typed).unwrap().data);
    // The stored mean and spread give the same scores, and zero for a new discount.
    assert_eq!(scores.transform(&rows).unwrap()[0][1], 0.);
    assert_eq!(scores.transform(&[[30., 2.5]]).unwrap()[0][1], 0.);
    for (a, b) in scores.transform(&rows).unwrap().iter().zip(&scores.data) {
        assert!((a[0] - b[0]).abs() < 1e-15 && a[1] == b[1]);
    }
    let groups = kmeans(&scores.data, &KMeansConfig::new(2)).unwrap();
    assert_eq!(groups.labels, labels);
    let again = classify_nearest_centroid(&scores.transform(&rows).unwrap(), &groups.centroids);
    assert_eq!(again.unwrap(), labels);

    let profiles = profile_clusters(&rows, &labels, 2).unwrap();
    assert_eq!(profiles.overall_std_devs, scores.std_devs);
    assert_eq!(profiles.overall_means, scores.means);
    for cluster in &profiles.clusters {
        assert_eq!(cluster.standardized_diffs[1], 0.);
        assert!((cluster.feature_means[1] - 1.5).abs() < 1e-14);
    }
    // The order of the rows does not matter.
    let mut turned = rows.clone();
    turned.reverse();
    assert_eq!(standardize(&turned).unwrap().means[1], scores.means[1]);

    // Small real differences keep their spread.
    for [low, high] in [
        [1_000_000., 1_000_000.01],
        [1.77e9, 1.77e9 + 0.01],
        [9_007_199_254_740_991., 9_007_199_254_740_992.],
        [1.5, 1.501],
    ] {
        let scores = standardize(&[[low], [high], [low], [high]]).unwrap();
        assert!(scores.std_devs[0] > 0.);
        for (row, expected) in scores.data.iter().zip([-1., 1., -1., 1.]) {
            assert!((row[0] - expected).abs() < 1e-9, "{low} {high}");
        }
    }
}

/// A discount of 1.50 on every row, calculated as list price less sale price, and the outcomes of the rows.
fn fixed_discount() -> [Vec<f64>; 4] {
    let [a, b, c] = [9.95 - 8.45, 128.02 - 126.52, 2.20 - 0.70];
    let five = |v: [f64; 6]| v.repeat(5);
    [
        five([10., 12., 10., 12., 20., 22.]),
        five([a, c, a, c, b, b]),
        five([10., 12., 20., 22., 20., 22.]),
        five([a, c, b, b, b, b]),
    ]
}

/// The same discount in every row is no covariate. The answer is the one without it, with an error of sqrt(418) / sqrt(261).
#[test]
fn cuped_ignores_a_fixed_discount() {
    let [cy, cx, ty, tx] = fixed_discount();
    let typed = [1.5; 30];
    let same = cuped_test(&cy, &typed, &ty, &typed, 0.95).unwrap();
    let back = |v: &[f64]| v.iter().rev().copied().collect::<Vec<_>>();
    let r = cuped_test(&cy, &cx, &ty, &tx, 0.95).unwrap();
    assert_eq!(r, same);
    assert_eq!((r.theta, r.correlation), (0., 0.));
    assert!((r.difference - 10. / 3.).abs() < 1e-14);
    assert!((r.standard_error - (418. / 261_f64).sqrt()).abs() < 1e-14);
    assert!((r.p_value - 0.0108024951).abs() < 1e-10);
    let turned = cuped_test(&back(&cy), &back(&cx), &back(&ty), &back(&tx), 0.95).unwrap();
    assert!((turned.p_value - r.p_value).abs() < 1e-14);
    let swapped = cuped_test(&ty, &tx, &cy, &cx, 0.95).unwrap();
    assert_eq!(
        (swapped.difference, swapped.p_value),
        (-r.difference, r.p_value)
    );
}

#[test]
fn a_fixed_discount_has_no_slope_in_lin_and_time_based_regression() {
    let [cy, cx, ty, tx] = fixed_discount();
    lin_errors((&cx, &cy), (&tx, &ty), None);
    // One arm with a covariate that varies does not help the other.
    let real: Vec<_> = (0..30).map(|i| 1.5 + f64::from(i % 7) / 100.).collect();
    lin_errors((&cx, &cy), (&real, &ty), None);
    for post in [cx[0], cx[4]] {
        let r = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &cx,
            pre_treated: &cy,
            post_control: &[post],
            post_treated: &[16.],
            confidence_level: 0.95,
            incremental_cost: Some(2.),
        });
        assert_eq!(kind(r), ErrorKind::NotIdentified);
    }
}

/// A discount of 1.51 instead of 1.50 in some rows is a real covariate in all three tests.
#[test]
fn one_cent_more_discount_still_has_a_slope() {
    let cents = [150., 150., 151., 150., 151., 151.];
    let y = [10., 12., 21., 11., 20., 22.];
    let calculated = cents.map(|c| (1000. + c) / 100. - 10.);
    let typed = cents.map(|c| c / 100.);
    // Three rows of each, with means 11 and 21.
    for x in [calculated, typed] {
        let r = cuped_test(&y, &x, &y.map(|y| y + 1.), &x, 0.95).unwrap();
        assert!((r.theta / 1000. - 1.).abs() < 1e-11);
        let r = lin_ancova_test(&y, &x, &y.map(|y| y + 1.), &x, 0.95, RobustSe::Hc2).unwrap();
        assert!((r.control_slope / 1000. - 1.).abs() < 1e-11);
        let r = time_based_regression(&TimeBasedRegressionInput {
            pre_control: &x,
            pre_treated: &y,
            post_control: &x[..1],
            post_treated: &[16.],
            confidence_level: 0.95,
            incremental_cost: None,
        });
        assert!((r.unwrap().slope / 1000. - 1.).abs() < 1e-11);
    }
}

/// The same discount calculated in the pilot and in the test, 25, 50 and 75 cents. Each pair of columns differs by a last digit, so nothing is left after the adjustment.
#[test]
fn equal_discounts_leave_no_cuped_error() {
    let less = |list: f64, sale: [f64; 3]| sale.map(|sale| list - sale);
    let c = less(3.00, [2.75, 2.50, 2.25]);
    let tx = less(2.14, [1.89, 1.64, 1.39]);
    let ty = less(4.03, [3.78, 3.53, 3.28]);
    for times in [1, 5, 20] {
        for first in 0..3 {
            let turn = |v: [f64; 3]| [v[first], v[(first + 1) % 3], v[(first + 2) % 3]];
            let many = |v: [f64; 3]| turn(v).repeat(times);
            let (c, tx, ty) = (many(c), many(tx), many(ty));
            cuped_errors((&c, &c), (&tx, &ty), None);
        }
    }
    let cent = [ty[0] + 0.01, ty[1], ty[2]];
    let r = cuped_test(&c, &c, &cent, &tx, 0.95).unwrap();
    assert!((r.difference - 0.01 / 3.).abs() < 1e-15);
    assert!((r.standard_error - 0.00263523138).abs() < 1e-11);
}

/// List price less sale price for a discount in cents, from four list prices.
fn discounts(cents: [i32; 4]) -> [f64; 4] {
    let list = [995, 12802, 1999, 6550];
    std::array::from_fn(|i| f64::from(list[i]) / 100. - f64::from(list[i] - cents[i]) / 100.)
}

/// A discount of 4.83 in one arm and 6.21 in the other. With outcomes that are the same all through each arm nothing is left, as with typed discounts.
#[test]
fn a_fixed_discount_per_arm_leaves_no_cuped_error() {
    let (cx, tx) = (discounts([483; 4]), discounts([621; 4]));
    cuped_errors((&[4.83; 4], &[5.; 4]), (&[6.21; 4], &[7.; 4]), None);
    cuped_errors((&cx, &[5.; 4]), (&tx, &[7.; 4]), None);
    let (cy, ty) = ([5., 6., 8., 5.], [7., 9., 6., 7.]);
    let r = cuped_test(&cy, &cx, &ty, &tx, 0.95).unwrap();
    let typed = cuped_test(&cy, &[4.83; 4], &ty, &[6.21; 4], 0.95).unwrap();
    assert!((r.standard_error / typed.standard_error - 1.).abs() < 1e-12);
}

/// Thirds formed in two ways differ by a last digit. The outcome is the covariate times 3, plus 1,000 in one arm, and rounding of the covariate turns the common slope.
#[test]
fn thirds_with_a_shift_leave_no_cuped_error() {
    let k = [5., 10., 20., 7., 1.];
    let (cx, tx) = (k.map(|k| k / 3.), k.map(|k| k * (1. / 3.)));
    assert_ne!(cx, tx);
    cuped_errors((&cx, &k), (&tx, &k.map(|k| k + 1000.)), None);
}

/// In each arm two rows lie 1,000 above and below the line, but have no weight at the pooled mean, 5/3. The covariate comes from thirds, and one of them is a last digit too high.
#[test]
fn thirds_without_weight_leave_no_robust_error() {
    let k = [0_f64, 0., 3., 6., 10., 10., 7., 4.];
    let y = [-1000., 1000., 3., 6., -990., 1010., 7., 4.];
    for level in [0., 1., 100., 40_000.] {
        let exact = k.map(|k| (k + level) / 3.);
        for row in 0..8 {
            let mut x = exact;
            x[row] = x[row].next_up();
            lin_errors((&x[..4], &y[..4]), (&x[4..], &y[4..]), None);
        }
    }
}

/// The same fixed amounts as spend, as the change of every control store and as the score of every wave.
#[test]
fn fixed_amounts_give_no_ratio_of_rounding() {
    let roas = |spend: [f64; 4], more: [f64; 4]| {
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[5., 6., 8., 5.],
            control_spend: &spend,
            treatment_outcomes: &[7., 9., 6., 7.],
            treatment_spend: &more,
            contribution_margin: None,
        })
    };
    let spend = discounts([483; 4]);
    assert_eq!(kind(roas(spend, [4.83; 4])), ErrorKind::NotIdentified);
    let more = roas(spend, discounts([484; 4])).unwrap();
    assert!((more.iroas - 125.).abs() < 1e-9);

    // 1.10 more in every period, from 0.70, 100.10 and 8.45.
    let store = |cents: i32| -> [f64; 5] {
        std::array::from_fn(|t| f64::from(cents + 110 * t as i32) / 100.)
    };
    let stores = [store(70), store(10_010), store(845)];
    for controls in [&stores[..1], &stores[1..], &stores[..]] {
        let r = synthetic_did(&SdidInput {
            control_outcomes: &controls.iter().map(|s| &s[..]).collect::<Vec<_>>(),
            treated_outcomes: &[&[3., 5., 4., 9., 12.]],
            pre_periods: 4,
        });
        assert_eq!(kind(r), ErrorKind::NotIdentified);
    }

    let waves = |scores: [f64; 4]| {
        let successes = [10., 14., 13., 19.];
        let wave = |i: usize| TrendWave {
            score: scores[i],
            successes: successes[i],
            total: 40.,
        };
        cochran_armitage_trend(&[wave(0), wave(1), wave(2), wave(3)])
    };
    assert_eq!(kind(waves(spend)), ErrorKind::NotIdentified);
    let [cent, typed] = [discounts([483, 484, 484, 485]), [4.83, 4.84, 4.84, 4.85]]
        .map(|scores| waves(scores).unwrap());
    assert!((cent.linear_slope / typed.linear_slope - 1.).abs() < 1e-11);
    assert!((cent.z_statistic / typed.z_statistic - 1.).abs() < 1e-11);
}
