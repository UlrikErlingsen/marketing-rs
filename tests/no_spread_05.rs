// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Data without spread do not show how large an error can be. There is then no standard error of zero, no interval
//! without width, and no p-value or probability from it.

use marketing::experiment::{
    StaggeredControlGroup, StaggeredObservation, SwitchbackArm, SwitchbackInput,
    callaway_santanna_att, switchback_zero_carryover,
};
use marketing::geo_experiment::{
    TimeBasedRegressionInput, TimeBasedRegressionResult, time_based_regression,
};
use marketing::tracking::{
    PpiMeanInput, WaveComparison, compare_nps_waves, compare_waves_mean, compare_waves_proportion,
    nps_from_counts, nps_from_scores, ppi_mean, weighted_mean, weighted_proportion,
};
use marketing::{Error, ErrorKind};

/// The value that a refusal for want of spread carries.
fn refused<T: std::fmt::Debug>(answer: Result<T, Error>) -> Option<f64> {
    let e = answer.unwrap_err();
    assert_eq!(e.kind(), ErrorKind::NotIdentified, "{e}");
    e.value()
}

fn answered(answer: Result<WaveComparison, Error>) {
    let c = answer.unwrap();
    assert!(c.standard_error > 0.0 && c.ci_lower < c.ci_upper, "{c:?}");
}

#[test]
fn a_mean_of_equal_values_is_refused_and_named() {
    for value in [5.0, 0.0, -3.0, 0.1, 19.99, 1e9 / 3.0] {
        for n in [2, 3, 30, 100] {
            let values = vec![value; n];
            assert_eq!(refused(weighted_mean(&values, None, 0.95)), Some(value));
            let weights: Vec<f64> = (1..=n).map(|i| 0.1 * i as f64).collect();
            assert_eq!(
                refused(weighted_mean(&values, Some(&weights), 0.95)),
                Some(value)
            );
            // A respondent without weight does not count.
            let mut values = values;
            let mut weights = weights;
            values.push(value + 1.0);
            weights.push(0.0);
            assert_eq!(
                refused(weighted_mean(&values, Some(&weights), 0.95)),
                Some(value)
            );
            // One that counts does.
            weights[n] = 1.0;
            let r = weighted_mean(&values, Some(&weights), 0.95).unwrap();
            assert!(r.standard_error > 0.0 && r.ci_lower < r.ci_upper);
        }
    }
    // One respondent, or one with all the weight.
    assert_eq!(refused(weighted_mean(&[4.0], None, 0.95)), Some(4.0));
    for (values, weights) in [([4.0, 5.0], [1.0, 0.0]), ([4.0, 5.0], [1.0, 1e-300])] {
        let answer = weighted_mean(&values, Some(&weights), 0.95);
        assert_eq!(refused(answer), Some(4.0));
    }
    // Calculated values that differ by rounding alone.
    let sums = [0.1 + 0.2, 0.3, 0.3];
    let mean = refused(weighted_mean(&sums, None, 0.95)).unwrap();
    assert!((mean - 0.3).abs() < 1e-15);
}

#[test]
fn a_net_promoter_score_of_one_group_is_refused_and_named() {
    for n in [1.0, 3.0, 100.0, 1e6] {
        assert_eq!(refused(nps_from_counts(n, 0.0, 0.0, 0.95)), Some(1.0));
        assert_eq!(refused(nps_from_counts(0.0, n, 0.0, 0.95)), Some(0.0));
        assert_eq!(refused(nps_from_counts(0.0, 0.0, n, 0.95)), Some(-1.0));
        assert!(nps_from_counts(n, 1.0, 0.0, 0.95).unwrap().standard_error > 0.0);
    }
    for (ratings, score) in [([9, 10, 10], 1.0), ([7, 8, 7], 0.0), ([0, 6, 3], -1.0)] {
        for weights in [None, Some(&[0.1, 0.7, 0.3][..])] {
            assert_eq!(
                refused(nps_from_scores(&ratings, weights, 0.95)),
                Some(score)
            );
        }
    }
    assert!(
        nps_from_scores(&[10, 10, 8], None, 0.95)
            .unwrap()
            .standard_error
            > 0.0
    );
}

#[test]
fn a_share_of_none_or_all_is_refused_in_either_wave() {
    let compare = |p1, p2, n2| compare_waves_proportion(p1, 1_000.0, p2, n2, 0.0, 0.0, 0.95);
    for sure in [0.0, 1.0, 1.0 - f64::EPSILON] {
        for other in [0.0, 0.02, 0.5, 1.0] {
            for n in [3.0, 100.0, 1e6] {
                assert_eq!(refused(compare(sure, other, n)), None);
                assert_eq!(refused(compare(other, sure, n)), None);
            }
        }
    }
    // One buyer in a million is not none.
    answered(compare(1e-6, 0.02, 1e6));
    let message = compare(0.0, 0.02, 100.0).unwrap_err().to_string();
    assert!(message.contains("two_proportion_test"), "{message}");
}

#[test]
fn two_waves_without_spread_are_refused() {
    let compare = |m1, s1, m2, s2| compare_waves_mean(m1, s1, 30.0, m2, s2, 40.0, 0.0, 0.0, 0.95);
    for mean in [5.0, 0.0, 1e9] {
        for other in [mean, mean + 1.0] {
            assert_eq!(refused(compare(mean, 0.0, other, 0.0)), None);
        }
    }
    // A constant wave adds nothing to the error of the other.
    answered(compare(5.0, 0.0, 5.3, 1.0));
    answered(compare(5.0, 1.0, 5.3, 0.0));
    // The same people whose answers all moved by the same amount, or not at all.
    for rho in [1.0, 1.0 - f64::EPSILON] {
        for mean in [5.0, 5.5] {
            let same = compare_waves_mean(5.0, 1.0, 30.0, mean, 1.0, 30.0, 1.0, rho, 0.95);
            assert_eq!(refused(same), None);
            let same = compare_waves_proportion(0.4, 30.0, 0.4, 30.0, 1.0, rho, 0.95);
            assert_eq!(refused(same), None);
        }
    }
}

#[test]
fn errors_that_are_one_but_for_rounding_are_refused_in_a_full_panel() {
    let last_digit_more = |v: f64| f64::from_bits(v.to_bits() + 1);
    for other in [0.3, 0.1 + 0.2, last_digit_more(0.3)] {
        for mean in [5.0, 5.5] {
            let same = compare_waves_mean(5.0, 0.3, 30.0, mean, other, 30.0, 1.0, 1.0, 0.95);
            assert_eq!(refused(same), None);
        }
    }
    // Shares of 0.4 and 0.6 have one error on paper.
    let mirrored = compare_waves_proportion(0.4, 30.0, 0.6, 30.0, 1.0, 1.0, 0.95);
    assert_eq!(refused(mirrored), None);
    answered(compare_waves_mean(
        5.0, 0.3, 30.0, 5.5, 0.301, 30.0, 1.0, 1.0, 0.95,
    ));
    let usual = nps_from_counts(50.0, 30.0, 20.0, 0.95).unwrap();
    let mirrored = nps_from_counts(20.0, 30.0, 50.0, 0.95).unwrap();
    for (a, b) in [(usual, usual), (usual, mirrored)] {
        assert_eq!(refused(compare_nps_waves(&a, &b, 1.0, 1.0, 0.95)), None);
    }
}

/// Calculates the summary of a panel as a caller does it, with plain running sums.
fn panel(x: &[f64], y: &[f64]) -> Result<WaveComparison, marketing::Error> {
    let n = x.len() as f64;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n;
    let (a, b) = (mean(x), mean(y));
    let cross = |v: &[f64], m: f64, w: &[f64], k: f64| {
        let sum: f64 = v.iter().zip(w).map(|(v, w)| (v - m) * (w - k)).sum();
        sum / (n - 1.0)
    };
    let (sx, sy) = (cross(x, a, x, a).sqrt(), cross(y, b, y, b).sqrt());
    let rho = (cross(x, a, y, b) / (sx * sy)).min(1.0);
    compare_waves_mean(a, sx, n, b, sy, n, 1.0, rho, 0.95)
}

/// The error of the change is that of the differences per person, or the comparison is refused.
#[test]
fn a_panel_has_the_error_of_its_differences_or_none() {
    // Everybody moved by the same amount, in tenths, cents and with a level.
    let answers = [1.0, 2.0, 2.0, 3.0, 5.0, 4.0, 4.0, 2.0, 5.0, 1.0];
    for (unit, step) in [(1.0, 1.0), (0.1, 0.1), (0.1, 1.0), (0.01, 0.07), (1.1, 0.7)] {
        let x = answers.map(|v| v * unit);
        for y in [x.map(|v| v + step), x] {
            let r = panel(&x, &y);
            assert_eq!(refused(r), None, "{unit} {step}");
        }
    }
    // One person of ten moved by one step more, whose changes have a standard error of a tenth of a step.
    for unit in [1.0, 0.1, 0.07, 0.01, 1.1] {
        let x = answers.map(|v| v * unit);
        for person in 0..answers.len() {
            let mut y = answers;
            y[person] += 1.0;
            let r = panel(&x, &y.map(|v| v * unit)).unwrap();
            let off = r.standard_error / (0.1 * unit) - 1.0;
            assert!(off.abs() < 1e-9, "{unit} {person}: {off}");
        }
    }
    // Three amounts, the middle one of which moves by 1. The changes 0, 1 and 0 have a standard error of 1 / 3.
    for a in [4.0, 400_000.0, 410_000.0, 1_000_000.0] {
        let r = panel(&[0.0, a, 2.0 * a], &[0.0, a + 1.0, 2.0 * a]).unwrap();
        assert!((r.standard_error * 3.0 - 1.0).abs() < 0.01, "{a} {r:?}");
    }
    // At ten million the last digits of the correlation hide it.
    let a = 1e7;
    let r = panel(&[0.0, a, 2.0 * a], &[0.0, a + 1.0, 2.0 * a]);
    assert_eq!(refused(r), None);
    // Incomes, one of which moves by a crown.
    let x = [412_000.0, 530_500.0, 298_250.0, 650_000.0, 471_300.0];
    let mut y = x;
    y[2] += 1.0;
    let r = panel(&x, &y).unwrap();
    assert!((r.standard_error / 0.2 - 1.0).abs() < 0.06, "{r:?}");
}

#[test]
fn a_correlation_of_one_needs_errors_that_are_apart() {
    let compare = |more: f64| {
        compare_waves_mean(
            5.0,
            0.5,
            100.0,
            5.5,
            0.5 * (1.0 + more),
            100.0,
            1.0,
            1.0,
            0.95,
        )
    };
    // What the last digit of the larger error leaves of the difference.
    for more in [1e-12, 1e-9, 1e-7, 1e-6, 1e-5, 1e-3] {
        let r = compare(more).unwrap();
        assert!(
            (r.standard_error / (0.05 * more) - 1.0).abs() < 1e-15 / more + 1e-8,
            "{r:?}"
        );
    }
    for more in [0.0, 1e-15, 1e-14] {
        assert_eq!(refused(compare(more)), None, "{more}");
    }
    // The last digit of a correlation is worth an error of 15 billionths, which hides a smaller one.
    let rho = 1.0_f64.next_down();
    let r = compare_waves_mean(5.0, 0.5, 100.0, 5.5, 0.5 + 5e-10, 100.0, 1.0, rho, 0.95).unwrap();
    assert!(
        (r.standard_error / 0.05 / 1.5e-8 - 1.0).abs() < 0.02,
        "{r:?}"
    );
    // Usual correlations are far from the limit.
    for rho in [0.9, 0.99, 0.999, 0.999_999] {
        let r = compare_waves_mean(5.0, 0.5, 100.0, 5.5, 0.5, 100.0, 1.0, rho, 0.95).unwrap();
        let paper = 0.05 * (2.0 * (1.0 - rho)).sqrt();
        assert!((r.standard_error / paper - 1.0).abs() < 1e-9, "{r:?}");
    }
}

#[test]
fn a_saved_score_needs_its_number_of_answers() {
    let usual = nps_from_counts(50.0, 30.0, 20.0, 0.95).unwrap();
    for answers in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -100.0, 0.0] {
        let mut odd = usual;
        odd.effective_sample_size = answers;
        for (a, b) in [(odd, usual), (usual, odd)] {
            let error = compare_nps_waves(&a, &b, 0.0, 0.0, 0.95).unwrap_err();
            assert_eq!(
                error.kind(),
                marketing::ErrorKind::InvalidInput,
                "{answers}"
            );
        }
    }
}

/// Every wave of up to 50 answers, one step up for everybody: detractors become passives, and passives promoters.
#[test]
fn a_step_up_of_everybody_has_no_error() {
    for n in 2..=50_u32 {
        for up in 1..n {
            let (few, rest) = (f64::from(up), f64::from(n - up));
            let before = nps_from_counts(0.0, few, rest, 0.95).unwrap();
            let after = nps_from_counts(few, rest, 0.0, 0.95).unwrap();
            assert_eq!(
                refused(compare_nps_waves(&before, &after, 1.0, 1.0, 0.95)),
                None,
                "{few} {rest}"
            );
        }
    }
}

#[test]
fn a_saved_score_without_spread_is_refused_in_a_comparison() {
    let usual = nps_from_counts(50.0, 30.0, 20.0, 0.95).unwrap();
    answered(compare_nps_waves(&usual, &usual, 0.0, 0.0, 0.95));
    // Version 0.4.1 wrote such summaries, also with an error of 7e-9.
    for error in [0.0, 7e-9] {
        let mut sure = usual;
        (sure.nps, sure.standard_error) = (1.0, error);
        for (a, b) in [(sure, sure), (sure, usual), (usual, sure)] {
            assert_eq!(refused(compare_nps_waves(&a, &b, 0.0, 0.0, 0.95)), None);
        }
    }
}

#[test]
fn checked_rows_without_an_error_give_an_estimate_and_no_interval() {
    let ppi = |predictions: &[f64], outcomes: &[f64], rest: &[f64]| {
        ppi_mean(&PpiMeanInput {
            labeled_predictions: predictions,
            labeled_outcomes: outcomes,
            unlabeled_predictions: rest,
            confidence_level: 0.95,
        })
        .unwrap()
    };
    let rest = [1.0, 0.0, 0.0, 1.0, 1.0];
    for n in [2, 10, 100] {
        let predictions: Vec<f64> = (0..n).map(|i| f64::from(i % 2)).collect();
        for shift in [0.0, 1.0] {
            let outcomes: Vec<f64> = predictions.iter().map(|p| p + shift).collect();
            for rest in [&rest[..], &[0.0; 5]] {
                let r = ppi(&predictions, &outcomes, rest);
                let wanted = rest.iter().sum::<f64>() / 5.0 + shift;
                assert!((r.estimate - wanted).abs() < 1e-15);
                assert_eq!((r.standard_error, r.half_width), (None, None));
                assert_eq!((r.ci_lower, r.ci_upper), (None, None));
            }
        }
        // One checked row with an error is enough, also when all other predictions are equal.
        let mut outcomes = predictions.clone();
        outcomes[0] += 1.0;
        for rest in [&rest[..], &[0.0; 5]] {
            let r = ppi(&predictions, &outcomes, rest);
            assert!(r.standard_error.unwrap() > 0.0 && r.ci_lower.unwrap() < r.ci_upper.unwrap());
        }
    }
}

/// The Wilson interval does not use the standard error, so an error of zero beside it does no harm.
#[test]
fn a_wilson_interval_has_width_without_spread() {
    let r = weighted_proportion(&[false; 10], None, 0.95).unwrap();
    assert_eq!((r.proportion, r.se_kish, r.ci_lower), (0.0, 0.0, 0.0));
    assert!(r.ci_upper > 0.2);
}

fn tbr(before: [&[f64]; 2], after: [&[f64]; 2]) -> TimeBasedRegressionResult {
    time_based_regression(&TimeBasedRegressionInput {
        pre_control: before[0],
        pre_treated: before[1],
        post_control: after[0],
        post_treated: after[1],
        confidence_level: 0.95,
        incremental_cost: Some(10.0),
    })
    .unwrap()
}

#[test]
fn a_perfect_line_before_the_campaign_gives_effects_without_an_interval() {
    let x: Vec<f64> = (0..12)
        .map(|i| f64::from([10, 13, 11, 17, 12][i % 5]))
        .collect();
    for n in [3, 4, 8, 12] {
        for (unit, slope, start) in [(1.0, 2.0, 5.0), (0.01, 0.7, 0.35), (0.001, 1.1, 0.0)] {
            for lift in [0.0, 4.0, -4.0] {
                let control: Vec<f64> = x[..n]
                    .iter()
                    .map(|v| (v * unit * 1e3).round() / 1e3)
                    .collect();
                // Rounded to the decimals that somebody would type.
                let line = |v: &f64| ((slope * v + start) * unit * 1e5).round() / 1e5;
                let treated: Vec<f64> = x[..n].iter().map(line).collect();
                let after = [10.0 * unit, 20.0 * unit];
                let sold = [line(&10.0) + lift, line(&20.0)];
                let r = tbr([&control, &treated], [&after, &sold]);
                assert!((r.cumulative_effect - lift).abs() < 1e-12);
                assert!((r.iroas.unwrap() - lift / 10.0).abs() < 1e-12);
                assert_eq!((r.cumulative_scale, r.prob_positive), (None, None));
                assert_eq!((r.ci_lower, r.ci_upper), (None, None));
                assert_eq!(
                    (r.iroas_scale, r.iroas_ci_lower, r.iroas_ci_upper),
                    (None, None, None)
                );
                for step in &r.cumulative_trajectory {
                    assert_eq!((step.cumulative_scale, step.prob_positive), (None, None));
                    assert_eq!((step.ci_lower, step.ci_upper), (None, None));
                }
                for p in &r.pointwise_predictions {
                    assert_eq!(p.prediction_scale, None);
                    assert_eq!((p.effect_ci_lower, p.effect_ci_upper), (None, None));
                    assert_eq!(
                        (p.counterfactual_ci_lower, p.counterfactual_ci_upper),
                        (None, None)
                    );
                }

                // One cent off the line in one period is a spread.
                let mut treated = treated;
                treated[1] += 0.01;
                let r = tbr([&control, &treated], [&after, &sold]);
                assert!(r.cumulative_scale.unwrap() > 0.0 && r.iroas_scale.unwrap() > 0.0);
                assert!(r.ci_lower.unwrap() < r.ci_upper.unwrap());
                let p = r.prob_positive.unwrap();
                assert!((0.0..=1.0).contains(&p), "{p}");
            }
        }
    }
    // Whole numbers have no rounding, so one unit on a thousand billion is a spread.
    let r = tbr(
        [&[1e12, 2e12, 3e12], &[1e12, 2e12, 3e12 + 1.0]],
        [&[1e12], &[1e12]],
    );
    assert!(r.cumulative_scale.unwrap() > 0.0);
}

#[test]
fn outcomes_of_zero_give_no_error_of_a_switchback_effect() {
    let run = |outcomes: &[f64]| {
        let arms = [SwitchbackArm::Treatment, SwitchbackArm::Control];
        let assignments: Vec<_> = (0..outcomes.len()).map(|i| arms[i % 2]).collect();
        switchback_zero_carryover(&SwitchbackInput {
            assignments: &assignments,
            outcomes,
            carryover_order: 0,
            assignment_probability: 0.5,
        })
        .unwrap()
    };
    for n in [2, 3, 30] {
        let mut outcomes = vec![0.0; n];
        let r = run(&outcomes);
        assert_eq!((r.effect, r.variance, r.standard_error), (0.0, None, None));
        outcomes[0] = 1.0;
        let r = run(&outcomes);
        assert!(r.variance.unwrap() > 0.0 && r.standard_error.unwrap() > 0.0);
    }
}

#[test]
fn equal_changes_in_both_groups_give_no_error_of_a_staggered_effect() {
    let run = |n: usize, extra: f64| {
        let mut rows = Vec::new();
        for unit in 0..2 * n as u64 {
            let treated = unit % 2 == 0;
            for period in 1..=3_i64 {
                let own = 0.1 * unit as f64 + 0.3 * period as f64;
                let effect = if treated && period >= 2 { 0.7 } else { 0.0 };
                let odd = if unit == 0 && period == 3 { extra } else { 0.0 };
                rows.push(StaggeredObservation {
                    unit_id: unit,
                    period,
                    cohort: treated.then_some(2),
                    outcome: own + effect + odd,
                });
            }
        }
        callaway_santanna_att(&rows, StaggeredControlGroup::NeverTreated).unwrap()
    };
    for n in [2, 3, 20] {
        for cell in &run(n, 0.0).group_time_effects {
            assert!((cell.att - 0.7).abs() < 1e-12);
            assert_eq!(cell.standard_error, None);
        }
        // One shop with another change is a spread in its period.
        let cells = run(n, 0.5).group_time_effects;
        assert_eq!((cells[0].period, cells[0].standard_error), (2, None));
        assert!(cells[1].standard_error.unwrap() > 0.0);
    }
}
