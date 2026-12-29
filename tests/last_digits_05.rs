// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Answers that rounding used to decide or to spoil: one value far larger than the rest, a small spread at a high
//! level, and numbers that differ by one last digit.
//!
//! Expected answers are whole numbers and fractions worked out by hand, or come from a separate program with exact
//! fractions or 75 digits.

use marketing::ErrorKind;
use marketing::bgnbd_complaints::{
    MbgNbdHistory, MbgNbdParams, mbgnbd_discounted_expected_purchases, mbgnbd_expected_purchases,
    mbgnbd_probability_active,
};
use marketing::changepoint::{MAX_CHANGEPOINT_LEN, PeltCost, PeltInput, pelt_segment};
use marketing::clustering::{profile_clusters, standardize};
use marketing::conjoint::ConjointFit;
use marketing::costing::{TdabcCase, TdabcPoolInput, tdabc_pool};
use marketing::experiment::{
    MsprtNormalTrajectoryInput, MsprtTwoSampleInput, SwitchbackArm, SwitchbackInput,
    msprt_normal_trajectory, msprt_two_sample_trajectory, switchback_zero_carryover,
};
use marketing::geo_experiment::{SdidInput, synthetic_did};
use marketing::markov::TransitionMatrix;
use marketing::measure::scale_reliability;
use marketing::recommend::{ItemSimilarityMatrix, SimilarityMetric};
use marketing::risk::{WeightedExceedanceInput, weighted_exceedance_curve};
use marketing::targeting::{FractionalUpliftInput, fractional_uplift_allocation};

#[track_caller]
fn near(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-15 * want.abs().max(1.0),
        "{got:?} instead of {want:?}"
    );
}

#[test]
fn one_very_large_control_value_costs_synthetic_did_no_digits() {
    let r = synthetic_did(&SdidInput {
        control_outcomes: &[
            &[12e12, 14.0, 13.0, 17.0, 18.0],
            &[20.0, 23.0, 22.0, 24.0, 29.0],
            &[15.0, 13.0, 18.0, 19.0, 23.0],
        ],
        treated_outcomes: &[&[16.0, 17.0, 19.0, 25.0, 27.0]],
        pre_periods: 3,
    })
    .unwrap();
    near(r.estimate, 3.962_556_346_844_398_8);
    near(r.dynamic_post_effects[0], 4.880_030_051_649_794);
    near(r.dynamic_post_effects[1], 3.045_082_642_039_003_6);
    near(r.unweighted_did, 1_333_333_333_335.666_7);
}

#[test]
fn a_small_spread_at_a_high_level_keeps_the_digits_of_a_running_test() {
    // The observations less the null value are 1/8, 2/8, 3/8, ... in every version of the level.
    let steps: Vec<f64> = (0..40).map(|t| f64::from((t * 7) % 5 - 1) / 8.0).collect();
    let run = |level: f64| {
        let observations: Vec<f64> = steps.iter().map(|s| level + s).collect();
        msprt_normal_trajectory(&MsprtNormalTrajectoryInput {
            observations: &observations,
            null_mean: level,
            variance: 0.01,
            mixing_variance: 0.005,
            alpha: 0.05,
        })
        .unwrap()
    };
    let (plain, high) = (run(0.0), run(1_048_576.0));
    assert_eq!(plain.first_rejection_step, high.first_rejection_step);
    assert_eq!(plain.final_p_value, high.final_p_value);
    for (a, b) in plain.steps.iter().zip(&high.steps) {
        assert_eq!(a.log_likelihood_ratio, b.log_likelihood_ratio);
    }
    // The same differences between two arms, against a null difference as large as the level.
    let control = vec![0.0; steps.len()];
    let treatment: Vec<f64> = steps.iter().map(|s| 1_048_576.0 + s).collect();
    let two = msprt_two_sample_trajectory(&MsprtTwoSampleInput {
        control: &control,
        treatment: &treatment,
        null_diff: 1_048_576.0,
        variance: 0.005,
        mixing_variance: 0.005,
        alpha: 0.05,
    })
    .unwrap();
    assert_eq!(two.final_p_value, plain.final_p_value);
}

#[test]
fn ratings_that_share_out_a_fixed_total_have_no_alpha() {
    // Every row adds up to 10 on paper. As stored, some sums differ in the last digit.
    let shares = [[4.3, 5.7], [4.6, 5.4], [8.05, 1.95], [3.82, 6.18]];
    assert_eq!(
        scale_reliability(&shares).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    // Three items, of which the first two share out 10: the rest score of the third is constant.
    let rest = shares.map(|[a, b]| [a, b, a]);
    assert_eq!(
        scale_reliability(&rest).unwrap_err().kind(),
        ErrorKind::NotIdentified
    );
    // Whole numbers are stored exactly, so a real difference of one counts at every size.
    let big = 4_503_599_627_370_496.0;
    let r = scale_reliability(&[[big, 0.0], [0.0, big], [big, 1.0], [0.0, big]]).unwrap();
    // The totals differ by 1 in one row of four: a variance of 1/4.
    near(r.total_variance, 0.25);
}

#[test]
fn nearly_opposite_items_keep_the_digits_of_the_standardized_alpha() {
    // From 60 digits. One plus the correlation is 5.8e-19.
    let r = scale_reliability(&[
        [8.05, 1.95],
        [3.82, 6.18],
        [0.3, 9.700_000_01],
        [0.87, 9.13],
        [5.25, 4.75],
        [6.73, 3.27],
        [1.99, 8.01],
    ])
    .unwrap();
    assert!((r.standardized_alpha / -3.422_800_033_614_424_8e18 - 1.0).abs() < 1e-10);
}

#[test]
fn values_that_differ_by_a_few_parts_in_a_trillion_have_their_spread() {
    // Two values one step apart, the higher one in one row of four. The step is above the 1e-12 of
    // the value that rounding explains, and the mean lies between two binary64 numbers.
    let step = 2.0_f64.powi(-39) + 2.0_f64.powi(-52);
    let rows = [[1.0], [1.0 + step], [1.0], [1.0]];
    let r = standardize(&rows).unwrap();
    // The standard deviation of 0, 1, 0, 0 is sqrt(3) / 4.
    near(r.std_devs[0] / step, 3.0_f64.sqrt() / 4.0);
    near(r.data[0][0], -1.0 / 3.0_f64.sqrt());
    near(r.data[1][0], 3.0_f64.sqrt());
    let p = profile_clusters(&rows, &[0, 1, 0, 0], 2).unwrap();
    near(p.overall_std_devs[0] / step, 3.0_f64.sqrt() / 4.0);
    near(p.clusters[0].standardized_diffs[0], -1.0 / 3.0_f64.sqrt());
    near(p.clusters[1].standardized_diffs[0], 3.0_f64.sqrt());
}

#[test]
fn a_damaged_matrix_has_no_entries() {
    let mut similar = ItemSimilarityMatrix {
        n_items: 3,
        metric: SimilarityMetric::Cosine,
        shrinkage: 0.0,
        values: vec![1.0; 9],
        common_counts: vec![2; 9],
    };
    assert_eq!(similar.get(1, 2), Some(1.0));
    assert_eq!(similar.common_count(1, 2), Some(2));
    assert_eq!(similar.row(2), Some(&[1.0; 3][..]));
    assert_eq!((similar.get(3, 0), similar.get(0, 3)), (None, None));
    similar.n_items = 2;
    assert_eq!(similar.get(1, 1), None);
    assert_eq!(similar.common_count(1, 1), None);
    assert_eq!(similar.row(0), None);

    let whole = TransitionMatrix::from_rows(&[[0.5, 0.5], [0.25, 0.75]]).unwrap();
    assert_eq!(whole.get(1, 0), Some(0.25));
    assert_eq!(whole.row(1), Some(&[0.25, 0.75][..]));
}

#[cfg(feature = "serde")]
#[test]
fn a_damaged_saved_transition_matrix_has_no_entries() {
    let text = serde_json::json!({"states": 1, "entries": [0.5, 0.5, 0.25, 0.75]});
    let saved: TransitionMatrix = serde_json::from_value(text).unwrap();
    assert_eq!(saved.get(0, 0), None);
    assert_eq!(saved.row(0), None);
}

#[test]
fn a_lost_part_worth_does_not_pass_for_the_next_level() {
    let mut fit = ConjointFit {
        attribute_levels: vec![3, 2],
        ridge: 0.0,
        respondents: Vec::new(),
        pooled_intercept: 1.0,
        pooled_part_worths: vec![vec![0.5, 0.25, -0.75], vec![1.0, -1.0]],
        mean_importances: vec![0.5, 0.5],
        pooled_r_squared: 1.0,
    };
    assert_eq!(fit.pooled_utility(&[0, 1]).unwrap(), 0.5);
    fit.pooled_part_worths[0].remove(0);
    assert_eq!(
        fit.pooled_utility(&[0, 1]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn a_customer_who_almost_never_leaves_stays_active() {
    // With such a `u_p` a customer never leaves: the chance of being active does not fall with the
    // horizon, and the expected purchases are those of the purchase rate alone.
    for u_p in [5e-324, 1e-300, 1e-43, 1e-22] {
        let params = MbgNbdParams {
            r: 1.0,
            alpha: 1.0,
            u_p,
            v_p: 1.0,
        };
        let history = MbgNbdHistory {
            repeat_purchases: 100,
            last_repeat_age: 29.0,
            observed_age: 30.0,
            weight: 1.0,
        };
        let active = mbgnbd_probability_active(&params, &history, 1e4).unwrap();
        assert_eq!(active, 1.0, "u_p = {u_p:e}");
        let purchases = mbgnbd_expected_purchases(&params, &history, 1e4).unwrap();
        near(purchases, 101.0 / 31.0 * 1e4);
        let discounted =
            mbgnbd_discounted_expected_purchases(&params, &history, None, 0.01).unwrap();
        assert!((discounted / (101.0 / 31.0 * 100.0) - 1.0).abs() < 1e-12);
    }
}

#[test]
fn a_result_below_the_normal_numbers_is_refused() {
    // The base time of 1e-200 costs 1e-200 * 1e-200.
    let pool = tdabc_pool(&TdabcPoolInput {
        supplied_cost: 1e-200,
        practical_capacity: 1.0,
        driver_unit_times: &[0.5],
        cases: &[TdabcCase {
            base_time: 1e-200,
            driver_counts: &[1.0],
        }],
    });
    assert_eq!(pool.unwrap_err().kind(), ErrorKind::BelowNormal);

    let curve = weighted_exceedance_curve(&WeightedExceedanceInput {
        losses: &[1.0, 2.0],
        weights: Some(&[1.0, 3e-320]),
        quantiles: &[0.5],
    });
    assert_eq!(curve.unwrap_err().kind(), ErrorKind::BelowNormal);

    let switchback = switchback_zero_carryover(&SwitchbackInput {
        assignments: &[SwitchbackArm::Treatment, SwitchbackArm::Control],
        outcomes: &[1e-160, 1e-160],
        carryover_order: 0,
        assignment_probability: 0.5,
    });
    assert_eq!(switchback.unwrap_err().kind(), ErrorKind::BelowNormal);
}

#[test]
fn a_budget_is_never_overspent_by_a_last_digit() {
    let spent = |uplifts: &[f64], costs: &[f64], budget: f64| {
        let input = FractionalUpliftInput {
            uplifts,
            costs,
            budget,
        };
        fractional_uplift_allocation(&input).unwrap().expected_cost
    };
    assert_eq!(spent(&[4.35], &[1.2], 0.7), 0.7);
    // 0.1 + 0.2 is one digit above 0.3.
    assert_eq!(spent(&[3.0, 2.0], &[0.1, 0.2], 0.3), 0.3);
    assert_eq!(spent(&[3.0], &[0.25], 0.3), 0.25);
}

#[test]
fn a_flat_series_of_the_greatest_length_is_one_segment() {
    for (penalty, min_segment_len) in [(0.0, 1), (10.0, 1), (10.0, 30)] {
        let r = pelt_segment(&PeltInput {
            series: &[0.1; MAX_CHANGEPOINT_LEN],
            cost: PeltCost::QuadraticMean,
            penalty,
            min_segment_len,
        })
        .unwrap();
        assert!(r.changepoints.is_empty());
        assert_eq!((r.total_cost, r.penalized_cost), (0.0, 0.0));
        assert_eq!((r.segments.len(), r.segments[0].mean), (1, 0.1));
    }
}
