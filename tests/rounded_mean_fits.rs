// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Spreads and slopes of values that differ by one rounding step. Their mean is not a binary64
//! number, so the deviations must be centred again.

use marketing::experiment::{StaggeredControlGroup, StaggeredObservation, callaway_santanna_att};
use marketing::geo_experiment::{
    AugmentedScmInput, SdidInput, TimeBasedRegressionInput, augmented_synthetic_control,
    synthetic_did, time_based_regression,
};
use marketing::pricing::{CrossDemandInput, linear_cross_demand_fit};

/// The numbers `LOW + 1` to `LOW + 6` are neighbours in binary64.
const LOW: f64 = 9_007_199_254_740_985.0;

fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 1e-12 * y.abs().max(1.0), "{x:?} != {y:?}");
}

/// The changes are `LOW` and `LOW + 1`: variance 1/2, standard error 1/2.
#[test]
fn staggered_standard_error() {
    let row = |unit_id, period, outcome, cohort| StaggeredObservation {
        unit_id,
        period,
        outcome,
        cohort,
    };
    let rows = [
        row(1, 1, 0.0, Some(2)),
        row(1, 2, LOW, Some(2)),
        row(2, 1, 0.0, Some(2)),
        row(2, 2, LOW + 1.0, Some(2)),
        row(3, 1, 0.0, None),
        row(3, 2, 0.0, None),
        row(4, 1, 0.0, None),
        row(4, 2, 0.0, None),
    ];
    let r = callaway_santanna_att(&rows, StaggeredControlGroup::NeverTreated).unwrap();
    assert_eq!(r.group_time_effects[0].standard_error, Some(0.5));
}

/// The treated series follows the control series exactly, so the slope is one.
#[test]
fn regression_slope() {
    let r = time_based_regression(&TimeBasedRegressionInput {
        pre_control: &[LOW, LOW + 1.0, LOW + 1.0],
        pre_treated: &[0.0, 1.0, 1.0],
        post_control: &[LOW + 3.0],
        post_treated: &[5.0],
        confidence_level: 0.95,
        incremental_cost: None,
    })
    .unwrap();
    close(r.slope, 1.0);
    close(r.pre_r_squared, 1.0);
    close(r.residual_std, 0.0);
    close(r.cumulative_effect, 2.0);
}

#[test]
fn cross_demand_slope() {
    let r = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&[LOW, LOW + 1.0, LOW + 1.0, LOW + 1.0]],
        quantities: &[&[0.0, 1.0, 1.0, 1.0]],
    })
    .unwrap();
    close(r.slopes[0], 1.0);
    close(r.r_squared[0], 1.0);
}

/// The centred donors are -2/3, 1/3 and 1/3, so the ridge step moves the weights by -4/3, 2/3 and
/// 2/3, and they still add up to one.
#[test]
fn augmented_weights() {
    let r = augmented_synthetic_control(&AugmentedScmInput {
        treated_pre: &[LOW + 3.0],
        donors_pre: &[&[LOW], &[LOW + 1.0], &[LOW + 1.0]],
        treated_post: &[0.0],
        donors_post: &[&[0.0], &[0.0], &[0.0]],
        ridge_lambda: 1.0 / 3.0,
    })
    .unwrap();
    close(r.augmented_weights.iter().sum(), 1.0);
    for (i, step) in [-4.0, 2.0, 2.0].iter().enumerate() {
        close(r.augmented_weights[i] - r.scm_weights[i], step / 3.0);
    }
}

/// The first differences of the control markets are `LOW` and `LOW + 1`: standard deviation 1/2.
#[test]
fn synthetic_did_noise() {
    let r = synthetic_did(&SdidInput {
        control_outcomes: &[&[0.0, LOW, LOW], &[0.0, LOW + 1.0, LOW]],
        treated_outcomes: &[&[0.0, LOW, LOW]],
        pre_periods: 2,
    })
    .unwrap();
    close(r.sigma_hat, 0.5);
}
