// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The smallest data with a spread: whole numbers of which one is one step off. They get an error, and it is the one of
//! the formula on paper. `spread_05.rs` asks the same of drawn data in ten units, without the values.

use marketing::experiment::*;
use marketing::geo_experiment::*;
use marketing::panel::{PanelData, PanelObservation, fixed_effects};
use marketing::pricing::{CrossDemandInput, linear_cross_demand_fit, linear_demand_fit};
use marketing::recommend::{IpsRankingInput, LoggedRankingObservation, ips_ranking_evaluation};
use marketing::targeting::{OpeObservation, PolicyOpeInput, evaluate_policy_ope};
use marketing::tracking::*;

#[track_caller]
fn is(found: f64, paper: f64) {
    assert!(
        (found - paper).abs() <= 1e-12 * paper.abs().max(1.0),
        "{found}, not {paper}"
    );
}

/// The square root of a fraction.
fn root(numerator: f64, denominator: f64) -> f64 {
    (numerator / denominator).sqrt()
}

/// Two values one apart have a variance of 1/2, and their mean an error of 1/2.
#[test]
fn a_mean_a_score_and_two_waves() {
    let mean = |w| weighted_mean(&[4.0, 5.0], w, 0.95).unwrap().standard_error;
    is(mean(None), 0.5);
    // The deviations are 2/3 and 1/3 with weights of 1/3 and 2/3.
    is(mean(Some(&[1.0, 2.0])), 4.0 / 9.0);
    let score = |up: f64, n: f64| nps_from_counts(up, n - up, 0.0, 0.95).unwrap();
    is(score(1.0, 2.0).standard_error, root(1.0, 8.0));
    is(
        nps_from_scores(&[8, 9], None, 0.95).unwrap().standard_error,
        root(1.0, 8.0),
    );
    // Shares of 1/3 and 2/3 have a variance of 2/27 each. A correlation of 1/2 takes away as much.
    let waves = compare_nps_waves(&score(1.0, 3.0), &score(2.0, 3.0), 1.0, 0.5, 0.95).unwrap();
    is(waves.standard_error, root(2.0, 27.0));
    let shares = compare_waves_proportion(1.0 / 3.0, 3.0, 2.0 / 3.0, 3.0, 1.0, 0.5, 0.95).unwrap();
    is(shares.standard_error, root(2.0, 27.0));
    let means = compare_waves_mean(4.0, 0.0, 2.0, 4.5, root(1.0, 2.0), 2.0, 0.0, 0.0, 0.95);
    is(means.unwrap().standard_error, 0.5);
    let checked = ppi_mean(&PpiMeanInput {
        labeled_predictions: &[4.0, 4.0],
        labeled_outcomes: &[4.0, 5.0],
        unlabeled_predictions: &[4.0, 4.0],
        confidence_level: 0.95,
    });
    is(checked.unwrap().standard_error.unwrap(), root(1.0, 8.0));
}

#[test]
fn two_arms() {
    let even = [4.0, 4.0];
    let odd = [4.0, 5.0];
    is(welch_t_test(&even, &odd, 0.95).unwrap().standard_error, 0.5);
    is(anova_one_way(&[&even, &odd]).unwrap().ms_within, 0.25);
    let before = [1.0, 2.0];
    let cuped = cuped_test(&before, &before, &[1.0, 3.0], &before, 0.95).unwrap();
    is(cuped.standard_error, root(1.0, 8.0));
    // The residuals of 1, 3 and 3 on 1, 2 and 3 are -1/3, 2/3 and -1/3, with leverages of 5/6, 1/3 and 5/6.
    let x = [1.0, 2.0, 3.0];
    let y = [1.0, 3.0, 3.0];
    for (method, paper) in [(RobustSe::Hc2, root(2.0, 9.0)), (RobustSe::Hc3, 1.0)] {
        let r = lin_ancova_test(&x, &x, &y, &x, 0.95, method).unwrap();
        is(r.standard_error, paper);
    }
}

/// Two stores in each arm. One treated store has one more after the start.
#[test]
fn four_stores() {
    let (mut rows, mut staggered) = (Vec::new(), Vec::new());
    for store in 0..4 {
        for post in [false, true] {
            let outcome = if store == 3 && post { 5.0 } else { 4.0 };
            rows.push(DidObservation {
                cluster_id: Some(store),
                treated: store >= 2,
                post,
                outcome,
            });
            staggered.push(StaggeredObservation {
                unit_id: store,
                period: if post { 2 } else { 1 },
                cohort: (store >= 2).then_some(2),
                outcome,
            });
        }
    }
    for (method, paper) in [
        (DidSeMethod::Hc2, 0.5),
        (DidSeMethod::Hc3, root(1.0, 2.0)),
        (DidSeMethod::ClusterCr1, root(7.0, 24.0)),
    ] {
        let r = difference_in_differences(&rows, method, 0.95).unwrap();
        is(r.standard_error, paper);
    }
    let r = callaway_santanna_att(&staggered, StaggeredControlGroup::NeverTreated).unwrap();
    is(r.group_time_effects[0].standard_error.unwrap(), 0.5);
}

#[test]
fn regions() {
    let r = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &[1.0, 2.0, 3.0],
        pre_treated: &[1.0, 3.0, 3.0],
        post_control: &[2.0],
        post_treated: &[3.0],
        confidence_level: 0.95,
        incremental_cost: None,
    })
    .unwrap();
    // The residual variance is 2/3, and a period at the mean adds a third to 1. The lift is 2/3, and Student's t with
    // one degree of freedom is the Cauchy law.
    is(r.cumulative_scale.unwrap(), root(8.0, 9.0));
    let cauchy = 0.5 + root(1.0, 2.0).atan() / std::f64::consts::PI;
    is(r.prob_positive.unwrap(), cauchy);
}

#[test]
fn logged_losses_and_outcomes() {
    let losses = [4.0, 5.0].map(|loss| LoggedRankingObservation {
        query_id: loss as u64,
        clicked: true,
        loss,
        propensity: 1.0,
    });
    let r = ips_ranking_evaluation(&IpsRankingInput {
        observations: &losses,
        propensity_clip_floor: None,
    });
    is(r.unwrap().query_standard_error.unwrap(), 0.5);
    let outcomes = [4.0, 5.0].map(|outcome| OpeObservation {
        logged_action: 0,
        policy_action: 0,
        propensity: 1.0,
        outcome,
        predicted_logged_outcome: Some(0.0),
        predicted_policy_outcome: Some(0.0),
    });
    let r = evaluate_policy_ope(&PolicyOpeInput {
        observations: &outcomes,
        confidence_level: Some(0.95),
    })
    .unwrap();
    is(r.ips_standard_error.unwrap(), 0.5);
    is(r.dr_standard_error.unwrap(), 0.5);
}

/// Sales of 3, 3 and 1 at prices of 1, 2 and 3 have a slope of -1 and a residual variance of 2/3.
#[test]
fn a_demand_line_and_a_panel() {
    let prices = [1.0, 2.0, 3.0];
    let sales = [3.0, 3.0, 1.0];
    let r = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&prices],
        quantities: &[&sales],
    })
    .unwrap();
    is(r.slope_standard_errors[0].unwrap(), root(1.0, 3.0));
    // `t = -sqrt(3)` with one degree of freedom.
    is(r.p_values[0].unwrap(), 1.0 / 3.0);
    is(
        linear_demand_fit(&prices, &sales).unwrap().slope_se,
        root(1.0, 3.0),
    );

    // Three stores at 1 and 3 above their own level, one of which sells one more at first.
    let mut rows = Vec::new();
    for store in 0..3 {
        for later in 0..2 {
            let x = f64::from(1_u32 + store + 2 * later);
            let more = f64::from(u8::from(store == 0 && later == 0));
            rows.push(PanelObservation::new(store as usize, x + more, vec![x]));
        }
    }
    let r = fixed_effects(&PanelData::new(rows).unwrap()).unwrap();
    is(r.standard_errors[0], 1.0 / 6.0);
    is(r.clustered_standard_errors[0], root(1.0, 54.0));
}
