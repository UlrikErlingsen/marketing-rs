// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Typed decimals that lie on one line or plane on paper are a perfect fit in the functions that give no error then, as
//! the same numbers in whole cents are. The rounding of 0.1 is no spread, so no error and no p-value comes from it.

use marketing::geo_experiment::{TimeBasedRegressionInput, time_based_regression};
use marketing::pricing::{CrossDemandInput, linear_cross_demand_fit};

/// Prices and quantities in tenths.
const LINES: [(&[f64], &[f64]); 4] = [
    (&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]),
    (&[1.0, 2.0, 3.0, 7.0, 11.0], &[97.0, 94.0, 91.0, 79.0, 67.0]),
    (&[199.0, 249.0, 299.0, 349.0], &[801.0, 751.0, 701.0, 651.0]),
    (
        &[3.0, 1.0, 4.0, 1.0, 5.0, 9.0],
        &[11.0, 7.0, 13.0, 7.0, 15.0, 23.0],
    ),
];

fn tenths(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| x / 10.0).collect()
}

#[test]
fn a_typed_line_is_a_perfect_fit() {
    for (x, y) in LINES {
        for (prices, quantities) in [
            (x.to_vec(), y.to_vec()),
            (tenths(x), tenths(y)),
            (tenths(x), y.to_vec()),
        ] {
            let input = [&prices[..]];
            let cross = linear_cross_demand_fit(&CrossDemandInput {
                prices: &input,
                quantities: &[&quantities],
            })
            .unwrap();
            assert_eq!(cross.residual_stds, [0.0], "{prices:?} {quantities:?}");
            assert_eq!(cross.slope_standard_errors, [None]);
            assert_eq!(cross.p_values, [None]);
        }
    }
}

/// A line with one tenth more in one row.
#[test]
fn one_step_beside_the_line_is_a_spread() {
    for (x, y) in LINES {
        let mut beside = y.to_vec();
        beside[1] += 1.0;
        let (prices, quantities) = (tenths(x), tenths(&beside));
        let cross = linear_cross_demand_fit(&CrossDemandInput {
            prices: &[&prices],
            quantities: &[&quantities],
        })
        .unwrap();
        assert!(cross.slope_standard_errors[0].unwrap() > 1e-4);
    }
}

#[test]
fn a_typed_plane_is_a_perfect_fit_of_two_prices() {
    let (own, other) = (
        [12.0, 14.0, 13.0, 17.0, 19.0],
        [21.0, 20.0, 23.0, 22.0, 26.0],
    );
    let sold: Vec<f64> = own
        .iter()
        .zip(&other)
        .map(|(a, b)| 90.0 - 3.0 * a + b)
        .collect();
    let flat = [15.0, 16.0, 15.0, 18.0, 14.0];
    let decimals = [&own[..], &other, &sold, &flat].map(tenths);
    let fit = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&decimals[0], &decimals[1]],
        quantities: &[&decimals[2], &decimals[3]],
    })
    .unwrap();
    assert_eq!(fit.residual_stds[0], 0.0);
    assert_eq!(fit.p_values[..2], [None, None]);
    assert!(fit.residual_stds[1] > 0.0 && fit.p_values[2].is_some());
}

/// `10 - 0.7 p` and `10 - 0.7 p + 0.3 r`, typed with two decimals.
#[test]
fn prices_and_quantities_in_cents_give_no_p_value() {
    let one = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[&[0.1, 0.2, 0.3, 0.4, 0.5]],
        quantities: &[&[9.93, 9.86, 9.79, 9.72, 9.65]],
    })
    .unwrap();
    assert!((one.slopes[0] + 0.7).abs() < 1e-12, "{one:?}");
    assert_eq!(one.slope_standard_errors, [None]);
    assert_eq!((one.t_statistics, one.p_values), (vec![None], vec![None]));

    let two = linear_cross_demand_fit(&CrossDemandInput {
        prices: &[
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[0.1, 0.3, 0.2, 0.5, 0.4, 0.6],
        ],
        quantities: &[
            &[9.33, 8.69, 7.96, 7.35, 6.62, 5.98],
            &[4.0, 6.0, 5.0, 9.0, 7.0, 8.0],
        ],
    })
    .unwrap();
    assert!((two.slopes[0] + 0.7).abs() < 1e-12, "{two:?}");
    assert!((two.slopes[1] - 0.3).abs() < 1e-12, "{two:?}");
    assert_eq!(two.slope_standard_errors[..2], [None, None]);
    assert_eq!(two.p_values[..2], [None, None]);
    assert!(two.p_values[2].is_some());
}

/// The treated stores sell a tenth of the control stores before the start: 0.1, 0.2 and 0.3 against 1, 2 and 3. The line
/// goes through zero, so it predicts nothing for a period in which the control stores sell nothing.
#[test]
fn a_typed_line_predicts_on_paper() {
    let line = [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        ([1.0, 2.0, 7.0], [3.0, 6.0, 21.0]),
        ([19.0, 29.0, 49.0], [19.0, 29.0, 49.0]),
        ([3.0, 6.0, 7.0], [9.0, 18.0, 21.0]),
    ];
    for (control, treated) in line {
        for unit in [1.0, 10.0, 100.0, 1_000.0] {
            let in_unit = |v: &[f64]| v.iter().map(|x| x / unit).collect::<Vec<f64>>();
            let r = time_based_regression(&TimeBasedRegressionInput {
                pre_control: &control,
                pre_treated: &in_unit(&treated),
                post_control: &[0.0, 0.0],
                post_treated: &in_unit(&[10.0, 0.0]),
                confidence_level: 0.95,
                incremental_cost: None,
            })
            .unwrap();
            let what = format!("{control:?} {treated:?} {unit}");
            assert_eq!(r.intercept, 0.0, "{what}");
            assert_eq!(r.cumulative_counterfactual, 0.0, "{what}");
            assert_eq!(r.cumulative_effect, 10.0 / unit, "{what}");
            for period in &r.pointwise_predictions {
                assert_eq!(period.counterfactual, 0.0, "{what}");
                assert_eq!(period.relative_effect, None, "{what}");
            }
            assert_eq!(r.prob_positive, None, "{what}");
        }
    }
}
