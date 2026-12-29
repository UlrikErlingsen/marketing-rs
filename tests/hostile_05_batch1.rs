// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Tests with extreme and invalid inputs, reordered rows, changed units and work limits.
//! The numbers 1 to 10 only order the methods:
//! - 1 `experiment::incremental_roas`
//! - 2 `sensitivity::{e_value_risk_ratio, e_value_risk_ratio_ci}`
//! - 3 `costing::tdabc_pool`
//! - 4 `experiment::switchback_zero_carryover`
//! - 5 `tracking::ppi_mean`
//! - 6 `price_index::bilateral_indexes`
//! - 7 `conformal::{aci_step, aci_trajectory}`
//! - 8 `conformal::{split_conformal_interval, cqr_interval}`
//! - 9 `experiment::lee_bounds`
//! - 10 `recommend::ips_ranking_evaluation`

use marketing::ErrorKind;
use marketing::conformal::{
    AciRegime, AciStepInput, AciTrajectoryInput, CqrInput, SplitConformalInput, aci_step,
    aci_trajectory, cqr_interval, split_conformal_interval,
};
use marketing::costing::{TdabcCase, TdabcPoolInput, tdabc_pool};
use marketing::experiment::{
    IncrementalRoasInput, LeeBoundsInput, OutcomeMargin, SwitchbackArm, SwitchbackInput,
    TrimmedArm, incremental_roas, lee_bounds, switchback_zero_carryover,
};
use marketing::price_index::{MatchedProduct, PeriodObservation, bilateral_indexes};
use marketing::recommend::{IpsRankingInput, LoggedRankingObservation, ips_ranking_evaluation};
use marketing::sensitivity::{EValueCiInput, e_value_risk_ratio, e_value_risk_ratio_ci};
use marketing::tracking::{PpiMeanInput, ppi_mean};

fn assert_no_neg_zero(x: f64, label: &str) {
    assert!(x.is_finite(), "{label}: expected finite, got {x}");
    assert!(
        !(x == 0.0 && x.is_sign_negative()),
        "{label}: unexpected -0.0"
    );
}

fn assert_close(got: f64, exp: f64, tol: f64, label: &str) {
    let diff = (got - exp).abs();
    let limit = tol * (1.0 + exp.abs());
    assert!(
        diff <= limit,
        "{label}: got {got:.16e}, expected {exp:.16e}, diff {diff:.3e} > limit {limit:.3e}"
    );
}

// ===========================================================================
// 1: experiment::incremental_roas
// ===========================================================================

#[test]
fn hostile_01_incremental_roas() {
    // Empty, mismatched, non-finite, negative spend, non-positive margin
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[],
            control_spend: &[],
            treatment_outcomes: &[1.0],
            treatment_spend: &[0.0],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[1.0],
            control_spend: &[1.0],
            treatment_outcomes: &[],
            treatment_spend: &[],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[1.0],
            control_spend: &[-1e-12],
            treatment_outcomes: &[0.0],
            treatment_spend: &[0.0],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[f64::NAN],
            control_spend: &[1.0],
            treatment_outcomes: &[0.0],
            treatment_spend: &[0.0],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[1.0],
            control_spend: &[1.0],
            treatment_outcomes: &[0.0],
            treatment_spend: &[0.0],
            contribution_margin: Some(OutcomeMargin::GrossMarginFraction(0.0)),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    // Zero incremental spend (tied arms)
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[10.0, 20.0],
            control_spend: &[5.0, 5.0],
            treatment_outcomes: &[8.0, 12.0],
            treatment_spend: &[5.0, 5.0],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );

    // Single-row arms with -0.0 spend and zero outcome lift
    let single = incremental_roas(&IncrementalRoasInput {
        control_outcomes: &[-0.0],
        control_spend: &[-0.0],
        treatment_outcomes: &[-0.0],
        treatment_spend: &[10.0],
        contribution_margin: Some(OutcomeMargin::GrossMarginFraction(0.5)),
    })
    .unwrap();
    assert_no_neg_zero(single.incremental_outcome, "single.inc_out");
    assert_no_neg_zero(single.iroas, "single.iroas");
    assert_no_neg_zero(single.contribution_iroas.unwrap(), "single.c_iroas");

    // Shuffled cancelling giants: the same bits in any order, and 1/3 within rounding
    let a = incremental_roas(&IncrementalRoasInput {
        control_outcomes: &[0.0, 0.0, 0.0],
        control_spend: &[1.0, 1.0, 1.0],
        treatment_outcomes: &[1e16, 1.0, -1e16],
        treatment_spend: &[2.0, 2.0, 2.0],
        contribution_margin: None,
    })
    .unwrap();
    let b = incremental_roas(&IncrementalRoasInput {
        control_outcomes: &[0.0, 0.0, 0.0],
        control_spend: &[1.0, 1.0, 1.0],
        treatment_outcomes: &[1e16, -1e16, 1.0],
        treatment_spend: &[2.0, 2.0, 2.0],
        contribution_margin: None,
    })
    .unwrap();
    assert_close(
        a.treatment_mean_outcome,
        1.0 / 3.0,
        1e-14,
        "iroas cancelling giants mean",
    );
    assert_close(a.iroas, 1.0 / 3.0, 1e-14, "iroas cancelling giants ratio");
    assert_close(
        a.iroas,
        b.iroas,
        1e-14,
        "iroas cancelling giants permutation",
    );

    // Huge non-overflowing arm mean: [1e308, 1e308, -1e308] has mean 1e308/3
    let huge_mean = incremental_roas(&IncrementalRoasInput {
        control_outcomes: &[0.0, 0.0, 0.0],
        control_spend: &[0.0, 0.0, 0.0],
        treatment_outcomes: &[1e308, 1e308, -1e308],
        treatment_spend: &[1e300, 1e300, 1e300],
        contribution_margin: None,
    })
    .unwrap();
    assert_close(
        huge_mean.treatment_mean_outcome,
        1e308 / 3.0,
        1e-14,
        "iroas huge non-overflowing mean",
    );
    assert_close(
        huge_mean.iroas,
        1e8 / 3.0,
        1e-14,
        "iroas huge non-overflowing ratio",
    );

    // Large common outcome offset (+1e15) keeps the lift
    let shifted = incremental_roas(&IncrementalRoasInput {
        control_outcomes: &[1e15 + 0.0, 1e15 + 2.0],
        control_spend: &[10.0, 10.0],
        treatment_outcomes: &[1e15 + 1.0, 1e15 + 3.0],
        treatment_spend: &[20.0, 30.0],
        contribution_margin: Some(OutcomeMargin::GrossMarginFraction(0.5)),
    })
    .unwrap();
    assert_close(
        shifted.incremental_outcome,
        1.0,
        1e-12,
        "iroas large offset outcome lift",
    );
    assert_close(shifted.iroas, 1.0 / 15.0, 1e-12, "iroas large offset ratio");

    // Joint unit scaling of outcomes and spend leaves iROAS invariant
    for scale in [1e-6, 1e6, 1e100] {
        let base = incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[80.0],
            control_spend: &[10.0],
            treatment_outcomes: &[120.0, 100.0],
            treatment_spend: &[30.0, 20.0],
            contribution_margin: None,
        })
        .unwrap();
        let sc = incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[80.0 * scale],
            control_spend: &[10.0 * scale],
            treatment_outcomes: &[120.0 * scale, 100.0 * scale],
            treatment_spend: &[30.0 * scale, 20.0 * scale],
            contribution_margin: None,
        })
        .unwrap();
        assert_close(sc.iroas, base.iroas, 1e-13, "iroas joint unit scaling");
    }

    // Overflow & subnormal refusals
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[-1e308],
            control_spend: &[0.0],
            treatment_outcomes: &[1e308],
            treatment_spend: &[1e-10],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        incremental_roas(&IncrementalRoasInput {
            control_outcomes: &[0.0],
            control_spend: &[0.0],
            treatment_outcomes: &[1e-200],
            treatment_spend: &[1e200],
            contribution_margin: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );
}

// ===========================================================================
// 2: sensitivity::{e_value_risk_ratio, e_value_risk_ratio_ci}
// ===========================================================================

#[test]
fn hostile_02_sensitivity_e_value() {
    // Non-positive, zero, -0.0, NaN, Inf
    for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            e_value_risk_ratio(bad).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    // Misordered CI bounds
    assert_eq!(
        e_value_risk_ratio_ci(&EValueCiInput {
            risk_ratio: 1.5,
            ci_lower: 1.6,
            ci_upper: 2.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        e_value_risk_ratio_ci(&EValueCiInput {
            risk_ratio: 1.5,
            ci_lower: 1.0,
            ci_upper: 1.4,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Exact null tie
    let null_pt = e_value_risk_ratio(1.0).unwrap();
    assert_eq!(null_pt.e_value, 1.0);
    assert!(!null_pt.is_protective);
    let null_ci = e_value_risk_ratio_ci(&EValueCiInput {
        risk_ratio: 1.0,
        ci_lower: 1.0,
        ci_upper: 1.0,
    })
    .unwrap();
    assert!(null_ci.ci_includes_null);
    assert_eq!(null_ci.point_e_value, 1.0);
    assert_eq!(null_ci.ci_e_value, 1.0);

    // Protective risk ratio 1 ULP below 1.0: rr = 1 - 2^-53
    // True E = (1 + sqrt(1 - rr)) / rr = 1 + 2^(-53/2) + O(2^-53) = 1.00000001053671212772...
    // Naive 1/rr rounds up to 1 + 2^-52, inflating sqrt(R*(R*-1)) by sqrt(2) (~4.36e-9 error).
    let rr_just_below_one = f64::from_bits(1.0_f64.to_bits() - 1);
    let expected_e = 1.000_000_010_536_712_1_f64;
    let pt = e_value_risk_ratio(rr_just_below_one).unwrap();
    assert!(pt.is_protective);
    assert_close(
        pt.e_value,
        expected_e,
        1e-13,
        "protective e_value 1 ULP below 1.0",
    );
    let ci = e_value_risk_ratio_ci(&EValueCiInput {
        risk_ratio: 0.5,
        ci_lower: 0.25,
        ci_upper: rr_just_below_one,
    })
    .unwrap();
    assert!(!ci.ci_includes_null);
    assert_close(
        ci.ci_e_value,
        expected_e,
        1e-13,
        "protective ci_e_value 1 ULP below 1.0",
    );

    // Huge finite values near f64::MAX and tiny subnormal values
    let big_ok = e_value_risk_ratio(f64::MAX / 4.0).unwrap();
    assert!(big_ok.e_value.is_finite());
    assert_close(big_ok.e_value, f64::MAX / 2.0, 1e-12, "huge finite e_value");
    assert_eq!(
        e_value_risk_ratio(f64::MAX).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );
    let min_pos = e_value_risk_ratio(f64::MIN_POSITIVE).unwrap();
    assert_close(
        min_pos.e_value,
        2.0 / f64::MIN_POSITIVE,
        1e-14,
        "e_value at f64::MIN_POSITIVE",
    );
    assert_eq!(
        e_value_risk_ratio(f64::MIN_POSITIVE / 2.0)
            .unwrap_err()
            .kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        e_value_risk_ratio(5e-324).unwrap_err().kind(),
        ErrorKind::OutOfRange
    );

    // Reciprocity symmetry for normal ratios
    for r in [1.0001, 2.5, 1e10, 1e100] {
        let a = e_value_risk_ratio(r).unwrap();
        let b = e_value_risk_ratio(1.0 / r).unwrap();
        assert_close(a.e_value, b.e_value, 1e-13, "e_value reciprocity");
    }
}

// ===========================================================================
// 3: costing::tdabc_pool
// ===========================================================================

#[test]
fn hostile_03_costing_tdabc() {
    // Invalid pool/case arguments
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: -1.0,
            practical_capacity: 100.0,
            driver_unit_times: &[],
            cases: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 100.0,
            practical_capacity: 0.0,
            driver_unit_times: &[],
            cases: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 100.0,
            practical_capacity: 10.0,
            driver_unit_times: &[1.0],
            cases: &[TdabcCase {
                base_time: 0.0,
                driver_counts: &[],
            }],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Empty cases + -0.0 supplied_cost must normalize -0.0 everywhere
    let empty = tdabc_pool(&TdabcPoolInput {
        supplied_cost: -0.0,
        practical_capacity: 100.0,
        driver_unit_times: &[2.0],
        cases: &[],
    })
    .unwrap();
    assert_no_neg_zero(empty.supplied_cost, "tdabc.supplied_cost");
    assert_no_neg_zero(empty.capacity_cost_rate, "tdabc.capacity_cost_rate");
    assert_no_neg_zero(empty.used_capacity, "tdabc.used_capacity");
    assert_no_neg_zero(empty.assigned_cost_total, "tdabc.assigned_cost_total");
    assert_no_neg_zero(empty.unused_capacity_cost, "tdabc.unused_capacity_cost");
    assert!(!empty.over_capacity);

    // Capacity used exactly, and over capacity
    let exact = tdabc_pool(&TdabcPoolInput {
        supplied_cost: 500.0,
        practical_capacity: 50.0,
        driver_unit_times: &[5.0],
        cases: &[TdabcCase {
            base_time: 10.0,
            driver_counts: &[8.0],
        }],
    })
    .unwrap();
    assert!(!exact.over_capacity);
    assert_no_neg_zero(exact.unused_capacity, "tdabc.exact_unused");
    assert_no_neg_zero(exact.unused_capacity_cost, "tdabc.exact_unused_cost");

    // Multi-scale shuffled cases: exact order invariance on totals
    let c_big = TdabcCase {
        base_time: 1e20,
        driver_counts: &[],
    };
    let c_mid = TdabcCase {
        base_time: 1e5,
        driver_counts: &[],
    };
    let c_sm = TdabcCase {
        base_time: 1.0,
        driver_counts: &[],
    };
    let r1 = tdabc_pool(&TdabcPoolInput {
        supplied_cost: 1e20,
        practical_capacity: 1e20,
        driver_unit_times: &[],
        cases: &[c_big, c_mid, c_sm],
    })
    .unwrap();
    let r2 = tdabc_pool(&TdabcPoolInput {
        supplied_cost: 1e20,
        practical_capacity: 1e20,
        driver_unit_times: &[],
        cases: &[c_sm, c_mid, c_big],
    })
    .unwrap();
    assert_eq!(r1.used_capacity, r2.used_capacity);
    assert_eq!(r1.assigned_cost_total, r2.assigned_cost_total);

    // Time-unit scaling invariance of assigned cost and utilization
    let base = tdabc_pool(&TdabcPoolInput {
        supplied_cost: 1800.0,
        practical_capacity: 120.0,
        driver_unit_times: &[3.0, 8.0],
        cases: &[TdabcCase {
            base_time: 5.0,
            driver_counts: &[2.0, 1.0],
        }],
    })
    .unwrap();
    for t_scale in [1e-6, 1e6] {
        let sc = tdabc_pool(&TdabcPoolInput {
            supplied_cost: 1800.0,
            practical_capacity: 120.0 * t_scale,
            driver_unit_times: &[3.0 * t_scale, 8.0 * t_scale],
            cases: &[TdabcCase {
                base_time: 5.0 * t_scale,
                driver_counts: &[2.0, 1.0],
            }],
        })
        .unwrap();
        assert_close(
            sc.cases[0].assigned_cost,
            base.cases[0].assigned_cost,
            1e-13,
            "tdabc time-unit scaling cost",
        );
        assert_close(
            sc.utilization_ratio,
            base.utilization_ratio,
            1e-13,
            "tdabc time-unit scaling utilization",
        );
    }

    // Overflow & underflow
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 1e308,
            practical_capacity: 1e-10,
            driver_unit_times: &[],
            cases: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 1e-200,
            practical_capacity: 1e200,
            driver_unit_times: &[],
            cases: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );

    // Work limit: a huge product of cases and drivers is refused with WorkLimit
    let many_drivers = vec![1.0_f64; 10_000];
    let many_cases: Vec<TdabcCase<'_>> = (0..1_001)
        .map(|_| TdabcCase {
            base_time: 0.0,
            driver_counts: &many_drivers,
        })
        .collect();
    assert_eq!(
        tdabc_pool(&TdabcPoolInput {
            supplied_cost: 1000.0,
            practical_capacity: 1000.0,
            driver_unit_times: &many_drivers,
            cases: &many_cases,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::WorkLimit
    );
}

// ===========================================================================
// 4: experiment::switchback_zero_carryover
// ===========================================================================

#[test]
fn hostile_04_switchback() {
    // Empty, single block, single arm, non-zero carryover, p out of (0,1), non-finite
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[],
            outcomes: &[],
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[SwitchbackArm::Treatment],
            outcomes: &[1.0],
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[SwitchbackArm::Treatment, SwitchbackArm::Treatment],
            outcomes: &[1.0, 2.0],
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[SwitchbackArm::Treatment, SwitchbackArm::Control],
            outcomes: &[1.0, 2.0],
            carryover_order: 1,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[SwitchbackArm::Treatment, SwitchbackArm::Control],
            outcomes: &[1.0, 2.0],
            carryover_order: 0,
            assignment_probability: 1.0,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Shuffled cancelling giants in the treatment arm: mean 1/3
    let arms = [
        SwitchbackArm::Treatment,
        SwitchbackArm::Control,
        SwitchbackArm::Treatment,
        SwitchbackArm::Control,
        SwitchbackArm::Treatment,
        SwitchbackArm::Control,
    ];
    let r1 = switchback_zero_carryover(&SwitchbackInput {
        assignments: &arms,
        outcomes: &[1e16, 0.0, 1.0, 0.0, -1e16, 0.0],
        carryover_order: 0,
        assignment_probability: 0.5,
    })
    .unwrap();
    let r2 = switchback_zero_carryover(&SwitchbackInput {
        assignments: &arms,
        outcomes: &[1e16, 0.0, -1e16, 0.0, 1.0, 0.0],
        carryover_order: 0,
        assignment_probability: 0.5,
    })
    .unwrap();
    assert_close(r1.effect, 1.0 / 3.0, 1e-14, "switchback cancelling giants");
    assert_close(r1.effect, r2.effect, 1e-14, "switchback shuffle invariance");
    assert_close(
        r1.variance.unwrap(),
        r2.variance.unwrap(),
        1e-14,
        "switchback variance shuffle",
    );

    // Huge non-overflowing arm mean & variance: [1e150, 1e150, -1e150]
    let huge = switchback_zero_carryover(&SwitchbackInput {
        assignments: &arms,
        outcomes: &[1e150, 0.0, 1e150, 0.0, -1e150, 0.0],
        carryover_order: 0,
        assignment_probability: 0.5,
    })
    .unwrap();
    assert_close(
        huge.effect,
        1e150 / 3.0,
        1e-14,
        "switchback huge non-overflowing mean",
    );
    assert_close(
        huge.variance.unwrap(),
        (4.0 / 36.0) * 3.0 * 1e300,
        1e-13,
        "switchback huge non-overflowing variance",
    );

    // Large common offset (+1e15) keeps the treatment contrast
    let off = switchback_zero_carryover(&SwitchbackInput {
        assignments: &[
            SwitchbackArm::Treatment,
            SwitchbackArm::Control,
            SwitchbackArm::Treatment,
            SwitchbackArm::Control,
        ],
        outcomes: &[1e15 + 0.25, 1e15 + 0.0, 1e15 + 0.75, 1e15 + 0.5],
        carryover_order: 0,
        assignment_probability: 0.5,
    })
    .unwrap();
    assert_close(
        off.effect,
        0.25,
        1e-12,
        "switchback large offset invariance",
    );

    // Effect or variance above f64::MAX
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[SwitchbackArm::Treatment, SwitchbackArm::Control],
            outcomes: &[1e308, -1e308],
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );
    // Variance below the normal range for tiny outcomes that are not zero -> BelowNormal
    assert_eq!(
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &[SwitchbackArm::Treatment, SwitchbackArm::Control],
            outcomes: &[1e-200, 0.0],
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );
}

// ===========================================================================
// 5: tracking::ppi_mean
// ===========================================================================

#[test]
fn hostile_05_tracking_ppi_mean() {
    // Empty, single-row, mismatched lengths, invalid confidence
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0],
            labeled_outcomes: &[1.0],
            unlabeled_predictions: &[1.0, 2.0],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0, 2.0],
            labeled_outcomes: &[1.0, 2.0],
            unlabeled_predictions: &[1.0],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0, 2.0],
            labeled_outcomes: &[1.0],
            unlabeled_predictions: &[1.0, 2.0],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0, 2.0],
            labeled_outcomes: &[1.0, 2.0],
            unlabeled_predictions: &[1.0, 2.0],
            confidence_level: 1.0 - 1e-16,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );

    // Multi-scale cancelling giants in unlabeled predictions:
    // [1e40, 1e20, 1.0, -1e40, -1e20] has exact mean 0.2; naive Neumaier drops 1.0 and gives 0.0
    let gi_u = [1e40, 1e20, 1.0, -1e40, -1e20];
    let gi_u_shuf = [1.0, -1e20, 1e40, -1e40, 1e20];
    let r1 = ppi_mean(&PpiMeanInput {
        labeled_predictions: &[0.0, 0.0],
        labeled_outcomes: &[0.0, 0.0],
        unlabeled_predictions: &gi_u,
        confidence_level: 0.95,
    })
    .unwrap();
    let r2 = ppi_mean(&PpiMeanInput {
        labeled_predictions: &[0.0, 0.0],
        labeled_outcomes: &[0.0, 0.0],
        unlabeled_predictions: &gi_u_shuf,
        confidence_level: 0.95,
    })
    .unwrap();
    assert_close(r1.imputed_mean, 0.2, 1e-14, "ppi multi-scale mean");
    assert_close(r1.estimate, 0.2, 1e-14, "ppi multi-scale estimate");
    assert_close(r1.estimate, r2.estimate, 1e-14, "ppi shuffle invariance");

    // Non-constant tiny values whose variance underflows normal binary64:
    // refused with BelowNormal, because a zero-width interval would be wrong
    assert_eq!(
        ppi_mean(&PpiMeanInput {
            labeled_predictions: &[0.0, 1e-200],
            labeled_outcomes: &[0.0, 0.0],
            unlabeled_predictions: &[0.0, 1e-200],
            confidence_level: 0.95,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );

    // Constant samples keep the estimate and have no error
    let zero_var = ppi_mean(&PpiMeanInput {
        labeled_predictions: &[-0.0, -0.0],
        labeled_outcomes: &[-0.0, -0.0],
        unlabeled_predictions: &[-0.0, -0.0],
        confidence_level: 0.95,
    })
    .unwrap();
    assert_eq!(zero_var.standard_error, None);
    assert_no_neg_zero(zero_var.estimate, "ppi zero_var.estimate");
    assert_eq!((zero_var.ci_lower, zero_var.ci_upper), (None, None));

    // Large offset in the predictions only (+1e15) cancels in imputed_mean - rectifier
    let biased = ppi_mean(&PpiMeanInput {
        labeled_predictions: &[1e15 + 1.0, 1e15 + 3.0],
        labeled_outcomes: &[0.5, 2.5],
        unlabeled_predictions: &[1e15 + 1.0, 1e15 + 3.0],
        confidence_level: 0.95,
    })
    .unwrap();
    assert_close(biased.estimate, 1.5, 1e-12, "ppi biased predictor offset");

    // Unit scaling equivariance
    let base = ppi_mean(&PpiMeanInput {
        labeled_predictions: &[1.0, 2.0, 3.0],
        labeled_outcomes: &[1.5, 1.5, 3.5],
        unlabeled_predictions: &[1.0, 4.0, 2.0],
        confidence_level: 0.95,
    })
    .unwrap();
    for s in [1e-6, 1e6] {
        let sc = ppi_mean(&PpiMeanInput {
            labeled_predictions: &[1.0 * s, 2.0 * s, 3.0 * s],
            labeled_outcomes: &[1.5 * s, 1.5 * s, 3.5 * s],
            unlabeled_predictions: &[1.0 * s, 4.0 * s, 2.0 * s],
            confidence_level: 0.95,
        })
        .unwrap();
        assert_close(sc.estimate, base.estimate * s, 1e-12, "ppi scale estimate");
        assert_close(
            sc.standard_error.unwrap(),
            base.standard_error.unwrap() * s,
            1e-12,
            "ppi scale se",
        );
    }
}

// ===========================================================================
// 6: price_index::bilateral_indexes
// ===========================================================================

#[test]
fn hostile_06_price_index() {
    // Empty, (None, None), non-positive price, negative qty, zero matched products, zero matched values
    assert_eq!(
        bilateral_indexes(&[]).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: None,
            current: None
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: Some(PeriodObservation {
                price: 0.0,
                quantity: 1.0
            }),
            current: Some(PeriodObservation {
                price: 1.0,
                quantity: 1.0
            }),
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: None,
            current: Some(PeriodObservation {
                price: 5.0,
                quantity: 2.0
            }),
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: Some(PeriodObservation {
                price: 5.0,
                quantity: 0.0
            }),
            current: Some(PeriodObservation {
                price: 6.0,
                quantity: 0.0
            }),
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );

    // Multi-scale shuffled rows: v00, v11 and the Fisher indexes do not depend on the order
    let p_big = MatchedProduct {
        base: Some(PeriodObservation {
            price: 1e10,
            quantity: 1e10,
        }),
        current: Some(PeriodObservation {
            price: 1.1e10,
            quantity: 1e10,
        }),
    };
    let p_mid = MatchedProduct {
        base: Some(PeriodObservation {
            price: 1e3,
            quantity: 1e2,
        }),
        current: Some(PeriodObservation {
            price: 1.2e3,
            quantity: 1.5e2,
        }),
    };
    let p_sm = MatchedProduct {
        base: Some(PeriodObservation {
            price: 1.0,
            quantity: 1.0,
        }),
        current: Some(PeriodObservation {
            price: 2.0,
            quantity: 3.0,
        }),
    };
    let fwd = bilateral_indexes(&[p_big, p_mid, p_sm]).unwrap();
    let rev = bilateral_indexes(&[p_sm, p_mid, p_big]).unwrap();
    assert_eq!(fwd.v00, rev.v00);
    assert_eq!(fwd.v11, rev.v11);
    assert_eq!(fwd.fisher_price, rev.fisher_price);
    assert_eq!(fwd.fisher_volume, rev.fisher_volume);

    // Extreme geometric mean without intermediate overflow/underflow
    let hi = bilateral_indexes(&[MatchedProduct {
        base: Some(PeriodObservation {
            price: 1.0,
            quantity: 1.0,
        }),
        current: Some(PeriodObservation {
            price: 1e200,
            quantity: 1.0,
        }),
    }])
    .unwrap();
    assert_close(hi.fisher_price, 1e200, 1e-13, "price_index huge Fisher");
    let lo = bilateral_indexes(&[MatchedProduct {
        base: Some(PeriodObservation {
            price: 1e200,
            quantity: 1.0,
        }),
        current: Some(PeriodObservation {
            price: 1.0,
            quantity: 1.0,
        }),
    }])
    .unwrap();
    assert_close(lo.fisher_price, 1e-200, 1e-13, "price_index tiny Fisher");

    // Overflow and underflow refusals
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: Some(PeriodObservation {
                price: 1e200,
                quantity: 1e200
            }),
            current: Some(PeriodObservation {
                price: 1e200,
                quantity: 1e200
            }),
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );
    assert_eq!(
        bilateral_indexes(&[MatchedProduct {
            base: Some(PeriodObservation {
                price: 1e-200,
                quantity: 1e-200
            }),
            current: Some(PeriodObservation {
                price: 1e-200,
                quantity: 1e-200
            }),
        }])
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );
}

// ===========================================================================
// 7: conformal::{aci_step, aci_trajectory}
// ===========================================================================

#[test]
fn hostile_07_conformal_aci() {
    // Empty history, bad target_alpha, bad gamma, non-finite alpha_t
    assert_eq!(
        aci_trajectory(&AciTrajectoryInput {
            initial_alpha: 0.1,
            target_alpha: 0.1,
            gamma: 0.05,
            missed_history: &[],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        aci_step(&AciStepInput {
            alpha_t: 0.1,
            target_alpha: 0.0,
            gamma: 0.05,
            missed: false,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        aci_step(&AciStepInput {
            alpha_t: 0.1,
            target_alpha: 1.0,
            gamma: 0.05,
            missed: false,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        aci_step(&AciStepInput {
            alpha_t: 0.1,
            target_alpha: 0.1,
            gamma: 0.0,
            missed: false,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        aci_step(&AciStepInput {
            alpha_t: f64::NAN,
            target_alpha: 0.1,
            gamma: 0.05,
            missed: false,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Huge gamma: den = T * gamma overflows to +Inf, so the plain (m + gamma)/(T * gamma)
    // would give 0.0 where the bound of Proposition 4.1 is 1/T = 0.5.
    let huge_gamma = aci_trajectory(&AciTrajectoryInput {
        initial_alpha: 0.1,
        target_alpha: 0.1,
        gamma: 1e308,
        missed_history: &[false, true],
    })
    .unwrap();
    assert_close(
        huge_gamma.long_run_bound.unwrap(),
        0.5,
        1e-13,
        "aci huge gamma long_run_bound",
    );

    // Tiny delta underflow at CoverAll boundary (alpha_t = 0.0):
    // true next_alpha = 1e-400 > 0 (Interior), so an underflow to 0.0 would give the wrong regime.
    assert_eq!(
        aci_step(&AciStepInput {
            alpha_t: 0.0,
            target_alpha: 1e-200,
            gamma: 1e-200,
            missed: false,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::BelowNormal
    );

    // -0.0 normalization and initial_alpha outside [0, 1] => long_run_bound is None
    let s = aci_step(&AciStepInput {
        alpha_t: -0.0,
        target_alpha: 0.5,
        gamma: 0.1,
        missed: false,
    })
    .unwrap();
    assert_no_neg_zero(s.previous_alpha, "aci.previous_alpha");
    assert_eq!(s.next_regime, AciRegime::Interior);
    let outside = aci_trajectory(&AciTrajectoryInput {
        initial_alpha: -0.2,
        target_alpha: 0.1,
        gamma: 0.05,
        missed_history: &[false],
    })
    .unwrap();
    assert!(outside.long_run_bound.is_none());
}

// ===========================================================================
// 8: conformal::{split_conformal_interval, cqr_interval}
// ===========================================================================

#[test]
fn hostile_08_conformal_split_and_cqr() {
    // Single-row edge cases: n=1, alpha=0.5 => ceil(2*0.5)=1 OK; alpha=0.49 => k=2 > 1 NotIdentified
    let one = split_conformal_interval(&SplitConformalInput {
        calibration_residuals: &[3.5],
        prediction: 10.0,
        alpha: 0.5,
    })
    .unwrap();
    assert_eq!(one.order_index, 1);
    assert_eq!(one.radius, 3.5);
    assert_eq!(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[3.5],
            prediction: 10.0,
            alpha: 0.49,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    // Extreme alpha near 0 (subnormal) and near 1 (1 - 2^-53)
    assert_eq!(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[1.0, 2.0, 3.0],
            prediction: 0.0,
            alpha: 1e-320,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    let near_one = split_conformal_interval(&SplitConformalInput {
        calibration_residuals: &[2.0],
        prediction: 5.0,
        alpha: f64::from_bits(1.0_f64.to_bits() - 1),
    })
    .unwrap();
    assert_eq!(near_one.order_index, 1);

    // All-tied residuals + -0.0 + shuffled order
    let tied_a = split_conformal_interval(&SplitConformalInput {
        calibration_residuals: &[-0.0, 0.0, 0.0, 0.0],
        prediction: -0.0,
        alpha: 0.25,
    })
    .unwrap();
    assert_no_neg_zero(tied_a.radius, "split.radius");
    assert_no_neg_zero(tied_a.lower, "split.lower");
    assert_no_neg_zero(tied_a.upper, "split.upper");

    let shuf_a = split_conformal_interval(&SplitConformalInput {
        calibration_residuals: &[9.0, 1.0, 5.0, 2.0, 7.0],
        prediction: 10.0,
        alpha: 0.2,
    })
    .unwrap();
    let shuf_b = split_conformal_interval(&SplitConformalInput {
        calibration_residuals: &[2.0, 7.0, 9.0, 5.0, 1.0],
        prediction: 10.0,
        alpha: 0.2,
    })
    .unwrap();
    assert_eq!(shuf_a, shuf_b);

    // Endpoint overflow
    assert_eq!(
        split_conformal_interval(&SplitConformalInput {
            calibration_residuals: &[1e308, 1e308],
            prediction: 1e308,
            alpha: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );

    // CQR score overflow, large offset invariance, and over-covering negative adjustment (empty set)
    assert_eq!(
        cqr_interval(&CqrInput {
            cal_lower: &[-1e308, 0.0],
            cal_upper: &[0.0, 1.0],
            cal_y: &[1e308, 0.5],
            pred_lower: 0.0,
            pred_upper: 1.0,
            alpha: 0.5,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );
    let over = cqr_interval(&CqrInput {
        cal_lower: &[0.0, 0.0, 0.0, 0.0],
        cal_upper: &[100.0, 100.0, 100.0, 100.0],
        cal_y: &[50.0, 50.0, 50.0, 50.0],
        pred_lower: 45.0,
        pred_upper: 55.0,
        alpha: 0.25,
    })
    .unwrap();
    assert_eq!(over.adjustment, -50.0);
    assert!(over.lower.is_finite() && over.upper.is_finite());
    assert!(over.lower > over.upper);

    // Large offset translation equivariance for CQR
    let base = cqr_interval(&CqrInput {
        cal_lower: &[10.0, 12.0, 14.0, 16.0],
        cal_upper: &[15.0, 17.0, 19.0, 21.0],
        cal_y: &[11.0, 18.0, 12.5, 20.0],
        pred_lower: 20.0,
        pred_upper: 25.0,
        alpha: 0.25,
    })
    .unwrap();
    let shift = 1e12;
    let shifted = cqr_interval(&CqrInput {
        cal_lower: &[10.0 + shift, 12.0 + shift, 14.0 + shift, 16.0 + shift],
        cal_upper: &[15.0 + shift, 17.0 + shift, 19.0 + shift, 21.0 + shift],
        cal_y: &[11.0 + shift, 18.0 + shift, 12.5 + shift, 20.0 + shift],
        pred_lower: 20.0 + shift,
        pred_upper: 25.0 + shift,
        alpha: 0.25,
    })
    .unwrap();
    assert_close(shifted.adjustment, base.adjustment, 1e-10, "cqr offset adj");
    assert_close(shifted.lower - shift, base.lower, 1e-10, "cqr offset lower");
    assert_close(shifted.upper - shift, base.upper, 1e-10, "cqr offset upper");
}

// ===========================================================================
// 9: experiment::lee_bounds
// ===========================================================================

#[test]
fn hostile_09_lee_bounds() {
    // Empty respondents, zero invited, respondents > invited, non-finite
    assert_eq!(
        lee_bounds(&LeeBoundsInput {
            control_invited: 0,
            control_outcomes: &[],
            treatment_invited: 5,
            treatment_outcomes: &[1.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lee_bounds(&LeeBoundsInput {
            control_invited: 5,
            control_outcomes: &[],
            treatment_invited: 5,
            treatment_outcomes: &[1.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        lee_bounds(&LeeBoundsInput {
            control_invited: 1,
            control_outcomes: &[1.0, 2.0],
            treatment_invited: 5,
            treatment_outcomes: &[1.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        lee_bounds(&LeeBoundsInput {
            control_invited: 5,
            control_outcomes: &[f64::NAN],
            treatment_invited: 5,
            treatment_outcomes: &[1.0],
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Single respondent per arm, equal rates
    let eq_single = lee_bounds(&LeeBoundsInput {
        control_invited: 5,
        control_outcomes: &[4.0],
        treatment_invited: 5,
        treatment_outcomes: &[10.0],
    })
    .unwrap();
    assert_eq!(eq_single.trimmed_arm, TrimmedArm::None);
    assert_eq!(eq_single.lower_bound, 6.0);
    assert_eq!(eq_single.upper_bound, 6.0);

    // Shuffled cancelling giants in an untrimmed arm and with equal rates: mean 1/3
    let gi_a = lee_bounds(&LeeBoundsInput {
        control_invited: 10,
        control_outcomes: &[1e16, 1.0, -1e16],
        treatment_invited: 10,
        treatment_outcomes: &[5.0, 6.0, 7.0, 8.0],
    })
    .unwrap();
    let gi_b = lee_bounds(&LeeBoundsInput {
        control_invited: 10,
        control_outcomes: &[1e16, -1e16, 1.0],
        treatment_invited: 10,
        treatment_outcomes: &[8.0, 5.0, 7.0, 6.0],
    })
    .unwrap();
    assert_close(
        gi_a.untrimmed_arm_mean,
        1.0 / 3.0,
        1e-14,
        "lee cancelling giants untrimmed mean",
    );
    assert_close(gi_a.lower_bound, gi_b.lower_bound, 1e-14, "lee shuffle lb");
    assert_close(gi_a.upper_bound, gi_b.upper_bound, 1e-14, "lee shuffle ub");

    // Huge non-overflowing untrimmed arm mean [1e308, 1e308, -1e308]
    let huge_u = lee_bounds(&LeeBoundsInput {
        control_invited: 10,
        control_outcomes: &[1e308, 1e308, -1e308],
        treatment_invited: 10,
        treatment_outcomes: &[0.0, 0.0, 0.0, 0.0],
    })
    .unwrap();
    assert_close(
        huge_u.untrimmed_arm_mean,
        1e308 / 3.0,
        1e-14,
        "lee huge non-overflowing untrimmed mean",
    );

    // Huge invited counts near usize::MAX
    let huge_inv = lee_bounds(&LeeBoundsInput {
        control_invited: usize::MAX - 1,
        control_outcomes: &[2.0, 4.0],
        treatment_invited: usize::MAX,
        treatment_outcomes: &[1.0, 5.0],
    })
    .unwrap();
    assert!(huge_inv.lower_bound.is_finite() && huge_inv.upper_bound.is_finite());
    assert!(huge_inv.lower_bound <= huge_inv.upper_bound);

    // Large common offset (+1e12) shift invariance
    let base = lee_bounds(&LeeBoundsInput {
        control_invited: 5,
        control_outcomes: &[2.0, 4.0, 6.0],
        treatment_invited: 5,
        treatment_outcomes: &[2.0, 4.0, 6.0, 8.0],
    })
    .unwrap();
    let s = 1e12;
    let off = lee_bounds(&LeeBoundsInput {
        control_invited: 5,
        control_outcomes: &[2.0 + s, 4.0 + s, 6.0 + s],
        treatment_invited: 5,
        treatment_outcomes: &[2.0 + s, 4.0 + s, 6.0 + s, 8.0 + s],
    })
    .unwrap();
    assert_close(off.lower_bound, base.lower_bound, 1e-10, "lee offset lb");
    assert_close(off.upper_bound, base.upper_bound, 1e-10, "lee offset ub");
}

// ===========================================================================
// 10: recommend::ips_ranking_evaluation
// ===========================================================================

#[test]
fn hostile_10_recommend_ips_ranking() {
    // Empty, zero propensity (even unclicked and with clip_tau), bad clip_tau
    assert_eq!(
        ips_ranking_evaluation(&IpsRankingInput {
            observations: &[],
            propensity_clip_floor: None,
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        ips_ranking_evaluation(&IpsRankingInput {
            observations: &[LoggedRankingObservation {
                query_id: 1,
                clicked: false,
                loss: 1.0,
                propensity: 0.0,
            }],
            propensity_clip_floor: Some(0.5),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::NotIdentified
    );
    assert_eq!(
        ips_ranking_evaluation(&IpsRankingInput {
            observations: &[LoggedRankingObservation {
                query_id: 1,
                clicked: true,
                loss: 1.0,
                propensity: 0.5,
            }],
            propensity_clip_floor: Some(1e-320),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::OutOfRange
    );

    // -0.0 loss on clicked row must not leak -0.0
    let neg_zero = ips_ranking_evaluation(&IpsRankingInput {
        observations: &[LoggedRankingObservation {
            query_id: 7,
            clicked: true,
            loss: -0.0,
            propensity: 0.5,
        }],
        propensity_clip_floor: None,
    })
    .unwrap();
    assert_no_neg_zero(neg_zero.weighted_contributions[0], "ips.contrib[0]");
    assert_no_neg_zero(neg_zero.total_weighted_loss, "ips.total");
    assert_no_neg_zero(neg_zero.ips_loss, "ips.ips_loss");

    // Cancelling giants: [1e308, 1e308, -1e308] must sum to 1e308, not overflow/NaN
    let giants = [
        LoggedRankingObservation {
            query_id: 1,
            clicked: true,
            loss: 1e308,
            propensity: 1.0,
        },
        LoggedRankingObservation {
            query_id: 2,
            clicked: true,
            loss: 1e308,
            propensity: 1.0,
        },
        LoggedRankingObservation {
            query_id: 3,
            clicked: true,
            loss: -1e308,
            propensity: 1.0,
        },
    ];
    let g_res = ips_ranking_evaluation(&IpsRankingInput {
        observations: &giants,
        propensity_clip_floor: None,
    })
    .unwrap();
    assert_close(
        g_res.total_weighted_loss,
        1e308,
        1e-14,
        "ips cancelling 1e308 total",
    );
    assert_close(
        g_res.ips_loss,
        1e308 / 3.0,
        1e-14,
        "ips cancelling 1e308 mean",
    );

    // Multi-scale cancelling losses [1e40, 1e20, 1.0, -1e40, -1e20] must preserve 1.0 regardless of shuffle
    let ms_a = [
        LoggedRankingObservation {
            query_id: 1,
            clicked: true,
            loss: 1e40,
            propensity: 1.0,
        },
        LoggedRankingObservation {
            query_id: 1,
            clicked: true,
            loss: 1e20,
            propensity: 1.0,
        },
        LoggedRankingObservation {
            query_id: 1,
            clicked: true,
            loss: 1.0,
            propensity: 1.0,
        },
        LoggedRankingObservation {
            query_id: 1,
            clicked: true,
            loss: -1e40,
            propensity: 1.0,
        },
        LoggedRankingObservation {
            query_id: 1,
            clicked: true,
            loss: -1e20,
            propensity: 1.0,
        },
    ];
    let ms_b = [ms_a[2], ms_a[4], ms_a[0], ms_a[3], ms_a[1]];
    let ra = ips_ranking_evaluation(&IpsRankingInput {
        observations: &ms_a,
        propensity_clip_floor: None,
    })
    .unwrap();
    let rb = ips_ranking_evaluation(&IpsRankingInput {
        observations: &ms_b,
        propensity_clip_floor: None,
    })
    .unwrap();
    assert_close(ra.total_weighted_loss, 1.0, 1e-14, "ips multi-scale total");
    assert_close(
        ra.ips_loss,
        rb.ips_loss,
        1e-14,
        "ips multi-scale shuffle invariance",
    );
}
