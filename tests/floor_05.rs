// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Numbers whose range is a billionth of their size or less have no spread on paper. That is decided on the numbers as
//! they came, so no order of the rows and no unit brings an error back that rounding made.

use marketing::ErrorKind;
use marketing::clustering::{KMeansConfig, kmeans};
use marketing::pricing::{CrossDemandInput, LinearCrossDemandFit, linear_cross_demand_fit};
use marketing::tracking::{
    PpiMeanInput, PpiMeanResult, compare_waves_mean, compare_waves_proportion, nps_from_counts,
    nps_from_scores, ppi_mean, weighted_mean,
};

const UNITS: [f64; 4] = [1.0, 0.01, 100.0, 1_000.0];

fn times(values: &[f64], unit: f64) -> Vec<f64> {
    values.iter().map(|v| v * unit).collect()
}

fn reversed(values: &[f64]) -> Vec<f64> {
    values.iter().rev().copied().collect()
}

fn demand(prices: &[&[f64]], quantities: &[&[f64]]) -> LinearCrossDemandFit {
    linear_cross_demand_fit(&CrossDemandInput { prices, quantities }).unwrap()
}

/// Every step of the price costs one sale, so the slope is minus one over the step.
#[test]
fn a_line_through_prices_that_hardly_vary_has_no_error() {
    let lines = [
        ([1_000_000.0, 1_000_000.000_01, 1_000_000.000_02], 0.000_01),
        ([1_000_000_000.05, 1_000_000_000.06, 1_000_000_000.07], 0.01),
        ([2_000_000_000.11, 2_000_000_000.12, 2_000_000_000.13], 0.01),
        ([4_000_000_000.0, 4_000_000_000.01, 4_000_000_000.02], 0.01),
        (
            [10_000_000_000.03, 10_000_000_000.04, 10_000_000_000.05],
            0.01,
        ),
    ];
    let sold = [3.0, 2.0, 1.0];
    for (prices, step) in lines {
        for unit in UNITS {
            let prices = times(&prices, unit);
            for (prices, sold) in [
                (prices.clone(), sold.to_vec()),
                (reversed(&prices), reversed(&sold)),
            ] {
                let fit = demand(&[&prices], &[&sold]);
                assert!((fit.slopes[0] * step * unit + 1.0).abs() < 1e-3, "{fit:?}");
                assert_eq!(fit.slope_standard_errors, [None], "{prices:?}");
                assert_eq!((fit.t_statistics, fit.p_values), (vec![None], vec![None]));
            }
        }
    }
}

/// A price that hardly varies takes the errors of all products, and quantities that hardly vary take their own.
#[test]
fn one_flat_column_takes_the_errors_that_need_it() {
    let own = [12.0, 14.0, 13.0, 17.0, 19.0, 15.0];
    let other = [21.0, 20.0, 23.0, 22.0, 26.0, 21.0];
    let sold = [50.0, 47.0, 45.0, 41.0, 30.0, 44.0];
    let steady = [5.0, 9.0, 6.0, 7.0, 8.0, 5.0].map(|v| 1e10 + v);
    let flat = [5.0, 9.0, 6.0, 7.0, 8.0, 5.0].map(|v| 1e6 + v * 1e-5);
    let fit = demand(&[&own, &other], &[&sold, &steady]);
    assert!(fit.p_values[..2].iter().all(Option::is_some));
    assert_eq!(fit.p_values[2..], [None, None]);
    assert_eq!(fit.slope_standard_errors[2..], [None, None]);
    let fit = demand(&[&own, &flat], &[&sold, &steady]);
    assert_eq!(fit.p_values, [None; 4]);
    assert!(fit.predict_quantities(&[15.0, 1e6]).is_ok());
}

/// The floor is a cent on ten million. Twice as much is a spread, in every unit.
#[test]
fn a_range_above_the_floor_keeps_its_error() {
    for (cents, known) in [(1.0, false), (2.0, true)] {
        for unit in UNITS {
            let prices = [0.0, 0.5, 1.0, 0.5].map(|v| (1e7 + v * cents * 0.01) * unit);
            let fit = demand(&[&prices], &[&[9.0, 7.0, 6.0, 8.0]]);
            assert_eq!(fit.p_values[0].is_some(), known, "{cents} {unit}");
        }
    }
}

fn audit(predictions: &[f64], outcomes: &[f64], rest: &[f64]) -> PpiMeanResult {
    ppi_mean(&PpiMeanInput {
        labeled_predictions: predictions,
        labeled_outcomes: outcomes,
        unlabeled_predictions: rest,
        confidence_level: 0.95,
    })
    .unwrap()
}

#[test]
fn checked_rows_with_one_error_give_no_interval() {
    let pairs: [([f64; 2], [f64; 2]); 13] = [
        (
            [1000499.9999995, 1000500.0000005],
            [999499.9999995, 999500.0000005],
        ),
        (
            [1099999.9999995, 1100000.0000005],
            [799999.9999995, 800000.0000005],
        ),
        (
            [1499999.9999995, 1500000.0000005],
            [699999.9999995, 700000.0000005],
        ),
        (
            [10099999999.995, 10100000000.005],
            [9899999999.995, 9900000000.005],
        ),
        (
            [1099999999.9995, 1100000000.0005],
            [299999999.9995, 300000000.0005],
        ),
        (
            [10999999.999995, 11000000.000005],
            [2999999.999995, 3000000.000005],
        ),
        ([11000000.0, 11000000.00001], [3000000.0, 3000000.00001]),
        ([1100000.0, 1100000.000001], [1000.0, 1000.000001]),
        ([1100000.0, 1100000.000001], [1000000.0, 1000000.000001]),
        ([500000.0, 500000.0000001], [250000.0, 250000.0000001]),
        ([1200000.0, 1200000.000001], [800000.0, 800000.000001]),
        ([1999999.0, 1999999.000001], [1.0, 1.000001]),
        ([1000001.0, 1000001.000001], [999999.0, 999999.000001]),
    ];
    for (predictions, outcomes) in pairs {
        for unit in UNITS {
            let level = predictions[0].round();
            let rest = times(&[level, level], unit);
            let (p, y) = (times(&predictions, unit), times(&outcomes, unit));
            let missed = (predictions[0] - outcomes[0]).round();
            for (p, y) in [(p.clone(), y.clone()), (reversed(&p), reversed(&y))] {
                let r = audit(&p, &y, &rest);
                let paper = (level - missed) * unit;
                assert!((r.estimate - paper).abs() < 1e-9 * rest[0], "{p:?} {r:?}");
                assert_eq!(
                    (r.standard_error, r.half_width),
                    (None, None),
                    "{p:?} {y:?}"
                );
                assert_eq!((r.ci_lower, r.ci_upper), (None, None));
                assert_eq!(r.rectifier_variance, 0.0);
            }
        }
    }
    // One cent on 100,000 is an error that varies, also beside outcomes that do not.
    let r = audit(&[1e5, 1e5 + 0.01], &[1e5, 1e5], &[1e5, 1e5]);
    assert!((r.standard_error.unwrap() / (0.005 / 2f64.sqrt()) - 1.0).abs() < 1e-6);
}

/// All orders of three rows.
fn orders(rows: [f64; 3]) -> [[f64; 3]; 6] {
    let [a, b, c] = rows;
    [
        [a, b, c],
        [a, c, b],
        [b, a, c],
        [b, c, a],
        [c, a, b],
        [c, b, a],
    ]
}

/// The two neighbours in the middle join the ends to one row. In thousandths of the unit the numbers have four decimals,
/// which count as typed, and then all three differ.
#[test]
fn the_order_of_the_rows_does_not_decide_how_many_differ() {
    let answers = |rows: [f64; 3], k: usize| -> Vec<bool> {
        let run = |row: [f64; 3]| match kmeans(&row.map(|v| [v]), &KMeansConfig::new(k)) {
            Ok(_) => true,
            Err(e) => {
                assert_eq!(e.kind(), ErrorKind::NotIdentified);
                false
            }
        };
        orders(rows).map(run).to_vec()
    };
    for rows in [
        [1_000_000.000_000_7, 1_000_000.0, 1_000_000.000_001_6],
        [1_000_000.000_000_8, 1_000_000.0, 1_000_000.000_001_6],
        [1_000_000.000_000_6, 1_000_000.0, 1_000_000.000_001_5],
    ] {
        assert_eq!(answers(rows, 2), [false; 6], "{rows:?}");
        for unit in UNITS {
            let all = answers(rows.map(|v| v * unit), 2);
            assert!(all.iter().all(|&a| a == all[0]), "{rows:?} {unit} {all:?}");
        }
    }
    for unit in UNITS {
        let rows = [0.3, 0.1 + 0.2, 1.0].map(|v| v * unit);
        assert_eq!(answers(rows, 3), [false; 6]);
        assert_eq!(answers(rows, 2), [true; 6]);
    }
    // Typed cents differ, however large the amounts are.
    for level in [12e9, 15e9] {
        let cents = [0.05, 0.03, 0.04].map(|v| ((level + v) * 100.0_f64).round() / 100.0);
        assert_eq!(answers(cents, 3), [true; 6]);
    }
    // Whole numbers do too, also with a calculated one between them, in a feature that varies.
    for [a, b, c] in orders([4e12, 4e12 + 1.0, 4e12 + 1.0 / 3.0]) {
        let rows = [[a], [9e12], [b], [c]];
        assert!(kmeans(&rows, &KMeansConfig::new(3)).is_ok(), "{rows:?}");
        let refused = kmeans(&rows, &KMeansConfig::new(4)).unwrap_err();
        assert_eq!(refused.kind(), ErrorKind::NotIdentified);
    }
}

/// Two features, in which rows are one only when both values are.
#[test]
fn rows_are_equal_when_all_their_values_are() {
    let mut rows = [
        [1_000_000.000_000_7, 0.3],
        [1_000_000.0, 0.1 + 0.2],
        [1_000_000.000_001_6, 0.3],
        [1_000_000.0, 7.0],
    ];
    for _ in 0..rows.len() {
        rows.rotate_left(1);
        let groups = kmeans(&rows, &KMeansConfig::new(2)).unwrap().labels;
        for (row, label) in rows.iter().zip(&groups) {
            let with_the_seven = rows.iter().position(|r| r[1] == 7.0).unwrap();
            assert_eq!(*label == groups[with_the_seven], row[1] == 7.0);
        }
        let refused = kmeans(&rows, &KMeansConfig::new(3)).unwrap_err();
        assert_eq!(refused.kind(), ErrorKind::NotIdentified);
    }
}

/// Two shops, of which the second sells one step more. The changes are nothing and one step, with a mean and a standard
/// error of half a step. The correlation of two growing pairs is 1.
#[test]
fn a_full_panel_of_two_has_the_error_of_its_changes() {
    for (before, step) in [
        ([0.0, 3_000_000.0], 1.0),
        ([0.0, 30_000.0], 0.01),
        ([1_500_000.0, 4_500_000.0], 1.0),
        ([0.0, 3e8], 1.0),
    ] {
        for unit in UNITS {
            for flip in [false, true] {
                let mut x = before.map(|v| v * unit);
                let mut y = [x[0], (before[1] + step) * unit];
                if flip {
                    x.reverse();
                    y.reverse();
                }
                let [a, b] = [x, y].map(|v| weighted_mean(&v, None, 0.95).unwrap());
                let (m, s, u, t) = (a.mean, a.std_dev, b.mean, b.std_dev);
                let half = 0.5 * step * unit;
                for (first, second, sign) in [((m, s), (u, t), 1.0), ((u, t), (m, s), -1.0)] {
                    let r = compare_waves_mean(
                        first.0, first.1, 2.0, second.0, second.1, 2.0, 1.0, 1.0, 0.95,
                    )
                    .unwrap();
                    assert!((r.difference / half - sign).abs() < 1e-6, "{r:?}");
                    assert!((r.standard_error / half - 1.0).abs() < 1e-6, "{r:?}");
                    assert!((r.p_value - 0.317_310_507_9).abs() < 1e-6, "{r:?}");
                }
            }
        }
    }
    let given = compare_waves_mean(
        1500000.0,
        2121320.343559643,
        2.0,
        1500000.5,
        2121321.050666424,
        2.0,
        1.0,
        1.0,
        0.95,
    )
    .unwrap();
    assert_eq!((given.difference, given.standard_error), (0.5, 0.5));
}

/// One answer in a million million is an answer: the share is not none, and the score has two groups.
#[test]
fn a_rare_answer_is_an_answer() {
    let r = compare_waves_proportion(1e-12, 1e12, 0.25, 4.0, 0.0, 0.0, 0.95).unwrap();
    // `sqrt(0.25 * 0.75 / 4)`, beside which the error of the rare share is nothing.
    assert!((r.standard_error - 0.216_506_350_946_109_65).abs() < 1e-15);
    for (one, many) in [(1.0, 1e12), (1e12, 1.0)] {
        let from_counts = nps_from_counts(one, many, 0.0, 0.95).unwrap();
        let from_scores = nps_from_scores(&[9, 7], Some(&[one, many]), 0.95).unwrap();
        let share = one / 1_000_000_000_001.0;
        let spread = 1e6 / 1_000_000_000_001.0;
        for r in [from_counts, from_scores] {
            assert!((r.nps / share - 1.0).abs() < 1e-12, "{r:?}");
            let error = spread / r.effective_sample_size.sqrt();
            assert!((r.standard_error / error - 1.0).abs() < 1e-3, "{r:?}");
        }
    }
    let r = nps_from_counts(1.0, 1e12, 0.0, 0.95).unwrap();
    assert!((r.standard_error / 9.999_999_999_985e-13 - 1.0).abs() < 1e-12);
}
