// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Checks chart, curve and diagnostic outputs added in `0.5.0` against values worked out by
//! hand, identities between fields and separate calls, each within the stated tolerance. The
//! first test also checks refusals of the sensitivity functions.

use marketing::{
    ErrorKind, assortment, changepoint, conformal, costing, discrete_choice, experiment,
    forecast_accuracy, funnel, geo_experiment, pricing, recommend, reconciliation, risk,
    sensitivity, stockout, tracking,
};

#[test]
fn sensitivity_confounding_bias_factor_and_contour() {
    // Clear the decimal denominators in Ding & VanderWeele (2016) eq. (1)
    // for equal and unequal strengths, then exchange the two inputs.
    let b1 = sensitivity::confounding_bias_factor(3.7313, 3.7313).unwrap();
    assert!((b1 - 1_392_259_969.0 / 646_260_000.0).abs() < 1e-14);
    let b2 = sensitivity::confounding_bias_factor(2.761, 4.133).unwrap();
    assert!((b2 - 11_411_213.0 / 5_894_000.0).abs() < 1e-14);
    let b_sym = sensitivity::confounding_bias_factor(4.133, 2.761).unwrap();
    assert!((b_sym - b2).abs() < 1e-15);
    // The product would overflow if evaluated directly.
    let b_huge = sensitivity::confounding_bias_factor(1.0e200, 1.0e200).unwrap();
    assert!(b_huge.is_finite() && (b_huge / 5.0e199 - 1.0).abs() < 1e-12);

    // Solve the same equation for the other strength on both sides of the E-value.
    let c_harm = sensitivity::e_value_contour(1.937, &[2.749, 4.631]).unwrap();
    assert!(!c_harm.is_protective);
    assert!((c_harm.asymptote - 1.937).abs() < 1e-15);
    assert!((c_harm.points[0].rr_eu - 3_387_813.0 / 812_000.0).abs() < 1e-13);
    assert!((c_harm.points[0].bias_factor - 1.937).abs() < 1e-13);
    assert!((c_harm.points[1].rr_eu - 7_033_247.0 / 2_694_000.0).abs() < 1e-13);
    assert!((c_harm.points[1].bias_factor - 1.937).abs() < 1e-13);

    // Both (8, 8) and (16, 60/11) give a bias factor of 64/15.
    let c_prot = sensitivity::e_value_contour(15.0 / 64.0, &[8.0, 16.0]).unwrap();
    assert!(c_prot.is_protective);
    assert!((c_prot.effective_risk_ratio - 64.0 / 15.0).abs() < 1e-15);
    assert!((c_prot.points[0].rr_eu - 8.0).abs() < 1e-12);
    assert!((c_prot.points[1].rr_eu - 60.0 / 11.0).abs() < 1e-13);
    assert!((c_prot.points[1].bias_factor - 64.0 / 15.0).abs() < 1e-13);

    // Smooth curve clipping and null contour:
    let curve = sensitivity::e_value_contour_curve(&sensitivity::EValueContourCurveInput {
        risk_ratio: 2.0,
        max_rr_ud: 10.0,
        n_points: 25,
    })
    .unwrap();
    assert_eq!(curve.points.len(), 25);
    assert!((curve.points[0].rr_ud - 2.25).abs() < 1e-12);
    assert!((curve.points[0].rr_eu - 10.0).abs() < 1e-11);
    assert!((curve.points[24].rr_ud - 10.0).abs() < 1e-12);
    assert!((curve.points[24].rr_eu - 2.25).abs() < 1e-12);
    for w in curve.points.windows(2) {
        assert!(w[1].rr_ud > w[0].rr_ud);
        assert!(w[1].rr_eu < w[0].rr_eu);
        assert!((w[0].bias_factor - 2.0).abs() < 1e-11);
    }

    let null_curve = sensitivity::e_value_contour_curve(&sensitivity::EValueContourCurveInput {
        risk_ratio: 1.0,
        max_rr_ud: 5.0,
        n_points: 5,
    })
    .unwrap();
    assert_eq!(null_curve.points.len(), 5);
    assert!(
        null_curve
            .points
            .iter()
            .all(|p| (p.rr_eu - 1.0).abs() < 1e-15)
    );

    // Refusals:
    assert_eq!(
        sensitivity::confounding_bias_factor(0.99, 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sensitivity::e_value_contour(2.0, &[2.0])
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sensitivity::e_value_contour_curve(&sensitivity::EValueContourCurveInput {
            risk_ratio: 2.0,
            max_rr_ud: 10.0,
            n_points: 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        sensitivity::e_value_contour_curve(&sensitivity::EValueContourCurveInput {
            risk_ratio: 2.0,
            max_rr_ud: 10.0,
            n_points: sensitivity::MAX_CONTOUR_POINTS + 1,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
}

#[test]
fn stockout_regime_predictions_single_stockout_impacts_and_latent_demand() {
    let regimes = vec![
        stockout::AvailabilityRegime {
            available: vec![true, true, true],
            sales: vec![40.0, 25.0, 15.0],
            outside_sales: 20.0,
        },
        stockout::AvailabilityRegime {
            available: vec![false, true, true],
            sales: vec![0.0, 42.0, 25.0],
            outside_sales: 33.0,
        },
        stockout::AvailabilityRegime {
            available: vec![true, false, true],
            sales: vec![52.0, 0.0, 21.0],
            outside_sales: 27.0,
        },
    ];
    let fit = stockout::fit_availability_mnl(&regimes).unwrap();
    assert!((fit.full_capture_rate - fit.full_assortment_shares.iter().sum::<f64>()).abs() < 1e-14);
    assert!((fit.full_capture_rate + fit.full_outside_share - 1.0).abs() < 1e-14);

    let reg_shares = fit.predict_regime_shares(&regimes).unwrap();
    assert_eq!(reg_shares.len(), 3);
    assert_eq!(reg_shares[1].product_shares[0], 0.0);
    assert_eq!(reg_shares[2].product_shares[1], 0.0);
    for rs in &reg_shares {
        let sum_in: f64 = rs.product_shares.iter().sum();
        assert!((sum_in - rs.capture_rate).abs() < 1e-14);
        assert!((sum_in + rs.outside_share - 1.0).abs() < 1e-14);
    }

    // single_stockout_impacts agrees with the MNL diversion matrix and the outside-share shifts:
    let impacts = fit.single_stockout_impacts().unwrap();
    assert_eq!(impacts.len(), 3);
    for (i, imp) in impacts.iter().enumerate() {
        assert_eq!(imp.product_index, i);
        assert_eq!(imp.outage_shares[i], 0.0);
        assert!((imp.full_share - fit.full_assortment_shares[i]).abs() < 1e-14);
        assert!(
            (imp.lost_share - (imp.outage_outside_share - fit.full_outside_share)).abs() < 1e-14
        );
        let div_sum: f64 = (0..3)
            .filter(|&k| k != i)
            .map(|k| fit.diversion_matrix[i * 3 + k])
            .sum();
        assert!((imp.inside_diversion_ratio - div_sum).abs() < 1e-13);
        assert!((imp.inside_diversion_ratio + imp.outside_diversion_ratio - 1.0).abs() < 1e-14);
    }

    // Latent stockout arrival totals and what they leave of the expected focal demand after the sales:
    let periods = [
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
    let lfit = stockout::fit_latent_stockout(&periods).unwrap();
    assert!(
        (lfit.substitute_share_lift - (lfit.substitute_outage_share - lfit.substitute_full_share))
            .abs()
            < 1e-14
    );
    assert!((lfit.expected_pre_arrivals + lfit.expected_post_arrivals - 30.0).abs() < 1e-11);
    assert!((lfit.post_stockout_traffic_share - lfit.expected_post_arrivals / 30.0).abs() < 1e-12);
    let demands = lfit.predict_period_demand(&periods).unwrap();
    assert_eq!(demands.len(), 3);
    for (t, d) in demands.iter().enumerate() {
        assert_eq!(d.period_index, t);
        let exp_u = (periods[t].arrivals as f64) * lfit.focal_full_share;
        assert!((d.unconstrained_focal_demand - exp_u).abs() < 1e-14);
        assert!((d.expected_minus_sold - (exp_u - periods[t].focal_sales as f64)).abs() < 1e-14);
    }
}

#[test]
fn tbr_pointwise_and_cumulative_trajectory_match_single_and_prefix_calls() {
    let pre_x = [100.0, 112.0, 105.0, 128.0, 118.0, 134.0, 125.0];
    let pre_y = [208.0, 229.0, 217.0, 261.0, 241.0, 271.0, 255.0];
    let post_x = [115.0, 122.0, 130.0, 126.0];
    let post_y = [245.0, 262.0, 281.0, 270.0];

    let full = geo_experiment::time_based_regression(&geo_experiment::TimeBasedRegressionInput {
        pre_control: &pre_x,
        pre_treated: &pre_y,
        post_control: &post_x,
        post_treated: &post_y,
        confidence_level: 0.95,
        incremental_cost: Some(50.0),
    })
    .unwrap();
    assert_eq!(full.pre_fitted.len(), pre_x.len());
    assert_eq!(full.pre_residuals.len(), pre_x.len());
    assert_eq!(full.pointwise_predictions.len(), post_x.len());
    assert_eq!(full.cumulative_trajectory.len(), post_x.len());

    // Pre-period residuals sum to 0 and match y - fitted:
    let sum_res: f64 = full.pre_residuals.iter().sum();
    assert!(sum_res.abs() < 1e-11);
    for (i, &py) in pre_y.iter().enumerate() {
        assert!((full.pre_fitted[i] + full.pre_residuals[i] - py).abs() < 1e-12);
    }

    // Every pointwise prediction agrees with a single-period TBR within rounding:
    for k in 0..post_x.len() {
        let single =
            geo_experiment::time_based_regression(&geo_experiment::TimeBasedRegressionInput {
                pre_control: &pre_x,
                pre_treated: &pre_y,
                post_control: &post_x[k..=k],
                post_treated: &post_y[k..=k],
                confidence_level: 0.95,
                incremental_cost: None,
            })
            .unwrap();
        let pt = full.pointwise_predictions[k];
        assert!((pt.counterfactual - single.post_counterfactual[0]).abs() < 1e-12);
        assert!((pt.effect - single.pointwise_effects[0]).abs() < 1e-12);
        assert!((pt.prediction_scale.unwrap() - single.cumulative_scale.unwrap()).abs() < 1e-12);
        assert!((pt.effect_ci_lower.unwrap() - single.ci_lower.unwrap()).abs() < 1e-12);
        assert!((pt.effect_ci_upper.unwrap() - single.ci_upper.unwrap()).abs() < 1e-12);
        assert!(
            (pt.counterfactual_ci_lower.unwrap() - (post_y[k] - single.ci_upper.unwrap())).abs()
                < 1e-11
        );
        assert!(
            (pt.counterfactual_ci_upper.unwrap() - (post_y[k] - single.ci_lower.unwrap())).abs()
                < 1e-11
        );
        assert!((pt.relative_effect.unwrap() - pt.effect / pt.counterfactual).abs() < 1e-14);
    }

    // Every cumulative prefix step agrees with a TBR on that prefix within rounding:
    for m in 1..=post_x.len() {
        let pref =
            geo_experiment::time_based_regression(&geo_experiment::TimeBasedRegressionInput {
                pre_control: &pre_x,
                pre_treated: &pre_y,
                post_control: &post_x[..m],
                post_treated: &post_y[..m],
                confidence_level: 0.95,
                incremental_cost: None,
            })
            .unwrap();
        let step = full.cumulative_trajectory[m - 1];
        assert_eq!(step.post_periods, m);
        assert!((step.cumulative_effect - pref.cumulative_effect).abs() < 1e-11);
        assert!((step.cumulative_scale.unwrap() - pref.cumulative_scale.unwrap()).abs() < 1e-11);
        assert!((step.ci_lower.unwrap() - pref.ci_lower.unwrap()).abs() < 1e-11);
        assert!((step.ci_upper.unwrap() - pref.ci_upper.unwrap()).abs() < 1e-11);
        assert!((step.prob_positive.unwrap() - pref.prob_positive.unwrap()).abs() < 1e-12);
    }
}

#[test]
fn scm_ascm_and_sdid_chart_fields() {
    // SCM + ASCM diagnostics:
    let y1_pre = [35.0, 38.0, 42.0, 45.0];
    let d_pre: [&[f64]; 3] = [
        &[10.0, 11.0, 13.0, 14.0],
        &[20.0, 22.0, 25.0, 28.0],
        &[25.0, 27.0, 29.0, 30.0],
    ];
    let y1_post = [55.0, 62.0];
    let d_post: [&[f64]; 3] = [&[15.0, 16.0], &[30.0, 33.0], &[31.0, 32.0]];

    let sc = geo_experiment::synthetic_control(&geo_experiment::SyntheticControlInput {
        treated_pre: &y1_pre,
        donors_pre: &d_pre,
        predictor_weights: None,
        treated_post: &y1_post,
        donors_post: &d_post,
    })
    .unwrap();
    assert!((sc.weight_hhi - sc.weights.iter().map(|w| w * w).sum::<f64>()).abs() < 1e-14);
    for (m, &y_val) in y1_pre.iter().enumerate() {
        assert!((sc.pre_gaps[m] - (y_val - sc.pre_fitted[m])).abs() < 1e-12);
    }
    assert!((sc.cumulative_post_effects[0] - sc.post_effects[0]).abs() < 1e-12);
    assert!((sc.cumulative_post_effects[1] - sc.cumulative_effect).abs() < 1e-12);
    let exp_post_rmse = ((sc.post_effects[0].powi(2) + sc.post_effects[1].powi(2)) / 2.0).sqrt();
    assert!((sc.post_rmse - exp_post_rmse).abs() < 1e-12);
    assert!((sc.post_pre_rmse_ratio.unwrap() - exp_post_rmse / sc.pre_rmse).abs() < 1e-12);

    let ascm = geo_experiment::augmented_synthetic_control(&geo_experiment::AugmentedScmInput {
        treated_pre: &y1_pre,
        donors_pre: &d_pre,
        treated_post: &y1_post,
        donors_post: &d_post,
        ridge_lambda: 2.0,
    })
    .unwrap();
    assert!((ascm.pre_rmse_scm - ascm.pre_l2_scm / 2.0).abs() < 1e-13);
    assert!((ascm.pre_rmse_augmented - ascm.pre_l2_augmented / 2.0).abs() < 1e-13);
    for (t, &y_val) in y1_pre.iter().enumerate() {
        assert!((ascm.pre_fitted_scm[t] + ascm.pre_imbalance_scm[t] - y_val).abs() < 1e-11);
        assert!(
            (ascm.pre_fitted_augmented[t] + ascm.pre_imbalance_augmented[t] - y_val).abs() < 1e-11
        );
    }
    for s in 0..y1_post.len() {
        assert!(
            (ascm.ridge_post_adjustments[s] - (ascm.post_effects[s] - ascm.scm_post_effects[s]))
                .abs()
                < 1e-12
        );
    }
    let exp_l2 = ascm
        .augmented_weights
        .iter()
        .map(|w| w * w)
        .sum::<f64>()
        .sqrt();
    assert!((ascm.weight_l2_norm - exp_l2).abs() < 1e-13);

    // SDID trajectories, dynamic post effects, and unweighted DiD parity:
    let co: [&[f64]; 3] = [
        &[10.0, 12.0, 13.5, 16.0, 17.5, 19.5, 21.0],
        &[20.0, 21.0, 23.0, 24.5, 27.0, 28.0, 30.0],
        &[15.0, 18.0, 19.0, 22.0, 24.0, 26.5, 29.0],
    ];
    let tr: [&[f64]; 1] = [&[14.0, 16.5, 18.0, 21.0, 23.0, 29.5, 33.0]];
    let sdid = geo_experiment::synthetic_did(&geo_experiment::SdidInput {
        control_outcomes: &co,
        treated_outcomes: &tr,
        pre_periods: 5,
    })
    .unwrap();
    assert_eq!(sdid.treated_mean_trajectory.len(), 7);
    assert_eq!(sdid.synthetic_control_trajectory.len(), 7);
    assert_eq!(sdid.shifted_control_trajectory.len(), 7);
    assert_eq!(sdid.dynamic_post_effects.len(), 2);
    for t in 0..7 {
        assert!(
            (sdid.shifted_control_trajectory[t]
                - (sdid.synthetic_control_trajectory[t] + sdid.unit_intercept))
                .abs()
                < 1e-12
        );
    }
    // Mean of dynamic post effects equals overall SDID estimate:
    let mean_dyn =
        sdid.dynamic_post_effects.iter().sum::<f64>() / (sdid.dynamic_post_effects.len() as f64);
    assert!((mean_dyn - sdid.estimate).abs() < 1e-12);
    // The unweighted DiD agrees with sdid_weighted_contrast at equal weights:
    let u_co = [1.0 / 3.0; 3];
    let u_t = [0.2; 5];
    let direct_did = geo_experiment::sdid_weighted_contrast(&geo_experiment::SdidContrastInput {
        control_outcomes: &co,
        treated_outcomes: &tr,
        pre_periods: 5,
        unit_weights: &u_co,
        time_weights: &u_t,
    })
    .unwrap();
    assert!((sdid.unweighted_did - direct_did).abs() < 1e-12);
}

#[test]
fn ips_ranking_reconciliation_tdabc_and_pelt_chart_fields() {
    // 1. IPS ranking evaluation: query SE and naive loss worked out by hand.
    let obs = [
        recommend::LoggedRankingObservation {
            query_id: 20,
            clicked: true,
            loss: 2.0,
            propensity: 1.0,
        },
        recommend::LoggedRankingObservation {
            query_id: 10,
            clicked: true,
            loss: 1.0,
            propensity: 0.5,
        },
        recommend::LoggedRankingObservation {
            query_id: 10,
            clicked: true,
            loss: 0.5,
            propensity: 0.25,
        },
        recommend::LoggedRankingObservation {
            query_id: 30,
            clicked: false,
            loss: 5.0,
            propensity: 0.5,
        },
    ];
    let eval = recommend::ips_ranking_evaluation(&recommend::IpsRankingInput {
        observations: &obs,
        propensity_clip_floor: None,
    })
    .unwrap();
    assert_eq!(eval.query_count, 3);
    assert_eq!(eval.clipped_count, 0);
    assert!((eval.ips_loss - 2.0).abs() < 1e-14);
    assert!((eval.total_naive_loss - 3.5).abs() < 1e-14);
    assert!((eval.naive_loss - 3.5 / 3.0).abs() < 1e-14);
    assert!((eval.position_bias_gap - (2.0 - 3.5 / 3.0)).abs() < 1e-14);
    assert!((eval.query_standard_error.unwrap() - 1.154_700_538_379_251_5).abs() < 1e-13);
    assert_eq!(eval.per_query_losses.len(), 3);
    assert_eq!(eval.per_query_losses[0].query_id, 10);
    assert!((eval.per_query_losses[0].ips_loss - 4.0).abs() < 1e-14);
    assert!((eval.per_query_losses[0].naive_loss - 1.5).abs() < 1e-14);
    assert_eq!(eval.per_query_losses[1].query_id, 20);
    assert_eq!(eval.per_query_losses[2].query_id, 30);
    assert_eq!(eval.per_query_losses[2].ips_loss, 0.0);

    let clipped = recommend::ips_ranking_evaluation(&recommend::IpsRankingInput {
        observations: &obs,
        propensity_clip_floor: Some(0.6),
    })
    .unwrap();
    assert_eq!(clipped.clipped_count, 3);
    assert_eq!(clipped.clipped_clicked_count, 2);

    // 2. Reconciliation adjustments and before/after coherence:
    let s = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0];
    let base = [100.0, 40.0, 45.0];
    let rec = reconciliation::reconcile_forecasts(&reconciliation::ReconciliationInput {
        summing_matrix: &s,
        total_series: 3,
        bottom_series: 2,
        base_forecasts: &base,
        method: reconciliation::ReconciliationMethod::Ols,
    })
    .unwrap();
    for (i, &b_val) in base.iter().enumerate() {
        assert!((rec.adjustments[i] - (rec.reconciled_all[i] - b_val)).abs() < 1e-14);
    }
    let before = rec.coherence_residuals_before.as_ref().unwrap();
    assert!((before[0] - 15.0).abs() < 1e-13);
    assert!(before[1].abs() < 1e-14 && before[2].abs() < 1e-14);
    assert!((rec.coherence_l2_before.unwrap() - 15.0).abs() < 1e-13);
    assert!(rec.coherence_l2_after < 1e-13);

    // 3. TDABC time and cost totals per driver:
    let cases = [
        costing::TdabcCase {
            base_time: 5.0,
            driver_counts: &[2.0, 1.0],
        },
        costing::TdabcCase {
            base_time: 3.0,
            driver_counts: &[4.0, 2.0],
        },
    ];
    let td = costing::tdabc_pool(&costing::TdabcPoolInput {
        supplied_cost: 1800.0,
        practical_capacity: 120.0,
        driver_unit_times: &[3.0, 8.0],
        cases: &cases,
    })
    .unwrap();
    assert!((td.base_time_total - 8.0).abs() < 1e-14);
    assert!((td.base_cost_total - 120.0).abs() < 1e-13);
    assert!((td.driver_time_totals[0] - 18.0).abs() < 1e-14);
    assert!((td.driver_time_totals[1] - 24.0).abs() < 1e-14);
    assert!((td.driver_cost_totals[0] - 270.0).abs() < 1e-13);
    assert!((td.driver_cost_totals[1] - 360.0).abs() < 1e-13);
    assert!(
        (td.base_time_total + td.driver_time_totals.iter().sum::<f64>() - td.used_capacity).abs()
            < 1e-13
    );

    // 4. PELT std_dev, fitted_means, residuals, rms_residual, mean_jumps:
    let y = [1.0, 1.0, 1.0, 10.0, 12.0, 14.0];
    let pelt = changepoint::pelt_segment(&changepoint::PeltInput {
        series: &y,
        cost: changepoint::PeltCost::QuadraticMean,
        penalty: 10.0,
        min_segment_len: 1,
    })
    .unwrap();
    assert_eq!(pelt.series_len(), 6);
    assert_eq!(pelt.segments[0].std_dev, 0.0);
    assert!((pelt.segments[1].std_dev - (8.0_f64 / 3.0).sqrt()).abs() < 1e-13);
    let fitted = pelt.fitted_means().unwrap();
    assert_eq!(fitted, vec![1.0, 1.0, 1.0, 12.0, 12.0, 12.0]);
    let res = pelt.residuals(&y).unwrap();
    assert_eq!(res, vec![0.0, 0.0, 0.0, -2.0, 0.0, 2.0]);
    let rms = pelt.rms_residual(&y).unwrap();
    assert!((rms - (8.0_f64 / 6.0).sqrt()).abs() < 1e-13);
    let jumps = pelt.mean_jumps();
    assert_eq!(jumps.len(), 1);
    assert_eq!(jumps[0].changepoint, 3);
    assert!((jumps[0].delta - 11.0).abs() < 1e-13);
    assert!((jumps[0].abs_delta - 11.0).abs() < 1e-13);
}

#[test]
fn pricing_choice_assortment_experiment_conformal_risk_funnel_ppi_forecast_fields() {
    // Bid response unit_margin and batch predict_win_probabilities:
    let bp = [8.0, 9.0, 10.0, 10.5, 11.0, 12.0, 13.0, 14.0];
    let bw = [true, true, true, false, true, false, false, false];
    let bf = pricing::fit_bid_response(&pricing::BidResponseFitInput {
        prices: &bp,
        covariates: &[],
        won: &bw,
    })
    .unwrap();
    let probs = bf.predict_win_probabilities(&bp, &[]).unwrap();
    assert_eq!(probs.len(), bp.len());
    for (&p, &pr) in bp.iter().zip(&probs) {
        assert!((pr - bf.win_probability(p, &[]).unwrap()).abs() < 1e-15);
    }
    let opt = bf
        .optimal_bid(&pricing::BidDeal {
            unit_cost: 6.0,
            quantity: 10.0,
            covariates: &[],
        })
        .unwrap();
    assert!((opt.unit_margin - (opt.price - 6.0)).abs() < 1e-12);
    let grid = pricing::evaluate_bid_grid(&pricing::BidGridInput {
        base_logit: bf.intercept,
        price_slope: bf.price_slope,
        unit_cost: 6.0,
        quantity: 10.0,
        candidate_prices: &[8.0, 12.0],
    })
    .unwrap();
    assert!((grid[0].unit_margin - 2.0).abs() < 1e-14);
    assert!((grid[1].unit_margin - 6.0).abs() < 1e-14);

    // Bertrand equilibrium revenues/Lerner and implied costs/intercepts consistency:
    let a = [100.0, 100.0];
    let b = [-2.0, 0.5, 0.5, -2.0];
    let c = [10.0, 10.0];
    let h = [1.0, 0.0, 0.0, 1.0];
    let eq = pricing::bertrand_linear_equilibrium(&pricing::BertrandEquilibriumInput {
        intercepts: &a,
        slopes: &b,
        marginal_costs: &c,
        ownership: &h,
    })
    .unwrap();
    assert!((eq.revenues[0] - eq.prices[0] * eq.quantities[0]).abs() < 1e-12);
    assert!((eq.total_revenue - (eq.revenues[0] + eq.revenues[1])).abs() < 1e-12);
    assert!((eq.lerner_indices[0].unwrap() - eq.markups[0] / eq.prices[0]).abs() < 1e-14);
    let imp = pricing::bertrand_implied_marginal_costs(&pricing::BertrandImpliedCostsInput {
        prices: &eq.prices,
        quantities: &eq.quantities,
        slopes: &b,
        ownership: &h,
    })
    .unwrap();
    assert!((imp.implied_intercepts[0] - 100.0).abs() < 1e-10);
    assert!((imp.implied_intercepts[1] - 100.0).abs() < 1e-10);
    assert!((imp.total_implied_profit - eq.total_profit).abs() < 1e-10);
    assert!((imp.implied_lerner_indices[0].unwrap() - eq.lerner_indices[0].unwrap()).abs() < 1e-12);

    // Discrete choice LR test, predict_task_probabilities, and price tier revenue/capture:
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
    let cl = discrete_choice::fit_conditional_logit(&tasks).unwrap();
    assert!((cl.lr_statistic - 2.0 * (cl.log_likelihood - cl.null_log_likelihood)).abs() < 1e-12);
    // With df = 2 the survival function is P(chi2_2 >= x) = exp(-x / 2).
    assert!((cl.lr_p_value - (-0.5 * cl.lr_statistic).exp()).abs() < 1e-12);
    let tp = cl.predict_task_probabilities(&tasks[0]).unwrap();
    assert!((tp[0] + tp[1] - 1.0).abs() < 1e-14);

    let tiers = [
        discrete_choice::TierSpec {
            utility: 0.0,
            price: 5.0,
            unit_cost: 3.0,
        },
        discrete_choice::TierSpec {
            utility: 2.0_f64.ln(),
            price: 8.0,
            unit_cost: 5.0,
        },
    ];
    let menu = discrete_choice::evaluate_price_tiers(&discrete_choice::PriceTiersInput {
        tiers: &tiers,
        outside_utility: Some(0.0),
    })
    .unwrap();
    assert!((menu.capture_rate - 0.75).abs() < 1e-14);
    assert!((menu.tier_margins[0] - 2.0).abs() < 1e-14);
    assert!((menu.tier_margins[1] - 3.0).abs() < 1e-14);
    assert!((menu.expected_revenue - (5.0 * 0.25 + 8.0 * 0.5)).abs() < 1e-14);

    // Assortment capture_rate and product_expected_profits:
    let assort = assortment::optimize_mnl_assortment(&assortment::AssortmentOptimizeInput {
        preference_weights: &[1.0, 3.0],
        unit_margins: &[6.0, 5.0],
        outside_weight: 1.0,
        capacity: 2,
    })
    .unwrap();
    assert!((assort.capture_rate + assort.outside_share - 1.0).abs() < 1e-14);
    let sum_prof: f64 = assort.product_expected_profits.iter().sum();
    assert!((sum_prof - assort.expected_profit).abs() < 1e-13);

    // iROAS break_even_margin and Lee bounds cutoffs / naive stats:
    let ir = experiment::incremental_roas(&experiment::IncrementalRoasInput {
        control_outcomes: &[80.0],
        control_spend: &[10.0],
        treatment_outcomes: &[120.0],
        treatment_spend: &[30.0],
        contribution_margin: Some(experiment::OutcomeMargin::GrossMarginFraction(0.4)),
    })
    .unwrap();
    assert!((ir.break_even_margin.unwrap() - 0.5).abs() < 1e-14);
    let lee = experiment::lee_bounds(&experiment::LeeBoundsInput {
        control_invited: 5,
        control_outcomes: &[2.0, 4.0, 6.0],
        treatment_invited: 5,
        treatment_outcomes: &[2.0, 4.0, 6.0, 8.0],
    })
    .unwrap();
    assert!((lee.naive_control_mean - 4.0).abs() < 1e-14);
    assert!((lee.naive_treatment_mean - 5.0).abs() < 1e-14);
    assert!((lee.naive_difference - 1.0).abs() < 1e-14);
    assert!((lee.width - 2.0).abs() < 1e-14);
    assert!((lee.trimmed_share_cutoff.unwrap() - 4.0).abs() < 1e-14);
    assert!((lee.retained_share_cutoff.unwrap() - 6.0).abs() < 1e-14);

    // Conformal AciRegime::from_alpha and trajectory regime counts:
    assert_eq!(
        conformal::AciRegime::from_alpha(0.0).unwrap(),
        conformal::AciRegime::CoverAll
    );
    assert_eq!(
        conformal::AciRegime::from_alpha(1.0).unwrap(),
        conformal::AciRegime::EmptySet
    );
    let traj = conformal::aci_trajectory(&conformal::AciTrajectoryInput {
        initial_alpha: 0.05,
        target_alpha: 0.1,
        gamma: 0.1,
        missed_history: &[true, false, false],
    })
    .unwrap();
    assert_eq!(traj.missed_count, 1);
    assert_eq!(traj.interior_steps, 1);
    assert_eq!(traj.cover_all_steps, 2);
    assert_eq!(traj.empty_set_steps, 0);

    // Risk tail_excess, tail_severity_ratio, flat_minimizer_width, and weighted_exceedance_curve:
    let cv = risk::cvar(&risk::CvarInput {
        losses: &[1.0, 3.0, 9.0, 15.0],
        confidence_level: 0.5,
    })
    .unwrap();
    assert!((cv.tail_excess - 9.0).abs() < 1e-14);
    assert!((cv.tail_severity_ratio.unwrap() - 4.0).abs() < 1e-14);
    assert!((cv.flat_minimizer_width - 6.0).abs() < 1e-14);
    let exc = risk::weighted_exceedance_curve(&risk::WeightedExceedanceInput {
        losses: &[0.0, 10.0, 30.0],
        weights: Some(&[0.3, 0.5, 0.2]),
        quantiles: &[0.2, 0.5, 0.9],
    })
    .unwrap();
    assert!((exc[0].loss - 0.0).abs() < 1e-14);
    assert!((exc[0].exceedance_probability - 0.7).abs() < 1e-14);
    assert!((exc[1].loss - 10.0).abs() < 1e-14);
    assert!((exc[1].exceedance_probability - 0.2).abs() < 1e-14);
    assert!((exc[2].loss - 30.0).abs() < 1e-14);
    assert!((exc[2].exceedance_probability - 0.0).abs() < 1e-14);

    // Competing risks total_hazard and total_cif:
    let cr_obs = [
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
        funnel::CompetingRiskObs {
            time: 3.0,
            cause: None,
        },
    ];
    let cr = funnel::competing_risks_cif(&funnel::CompetingRisksInput {
        observations: &cr_obs,
        n_causes: 2,
    })
    .unwrap();
    for step in &cr.steps {
        assert!((step.total_cif + step.overall_survival - 1.0).abs() < 1e-14);
        assert!((step.total_hazard - step.cause_hazards.iter().sum::<f64>()).abs() < 1e-14);
    }

    // PPI variance shares:
    let ppi = tracking::ppi_mean(&tracking::PpiMeanInput {
        labeled_predictions: &[1.0, 0.0, 0.0, 0.0],
        labeled_outcomes: &[1.0, 1.0, 0.0, 0.0],
        unlabeled_predictions: &[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        confidence_level: 0.95,
    })
    .unwrap();
    assert!(
        (ppi.rectifier_variance_share.unwrap() + ppi.imputed_variance_share.unwrap() - 1.0).abs()
            < 1e-14
    );

    // Forecast accuracy rolling origins & seasonal naive forecasts:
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
    assert_eq!(cmp.step_origins, vec![7, 8]);
    assert_eq!(cmp.seasonal_naive_forecasts, vec![12.0, 22.0]);
}
