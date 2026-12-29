// SPDX-License-Identifier: MIT OR Apache-2.0
//! A discount of 1.50 on every row, calculated as list price less sale price, is no number that varies.
//! Every function here gives it the answer or the refusal of 1.50 typed in every row, and keeps the
//! answers of small differences that are real.

use marketing::allocation::*;
use marketing::bass;
use marketing::changepoint::*;
use marketing::clustering::*;
use marketing::conjoint::fit_conjoint;
use marketing::customer_equity::CeilingCurve;
use marketing::driver::{
    IpaQuadrant, IpaThresholds, driver_regression, importance_performance,
    johnson_relative_weights, shapley_r_squared,
};
use marketing::ets::{FitOptions, Model, State, Trend, fit_smoothing};
use marketing::experiment::*;
use marketing::forecast_accuracy::*;
use marketing::funnel::*;
use marketing::geo_experiment::*;
use marketing::measure::*;
use marketing::panel::*;
use marketing::positioning::*;
use marketing::pricing::*;
use marketing::reach::*;
use marketing::recommend::*;
use marketing::rfm::{Scoring, scores};
use marketing::targeting::*;
use marketing::tracking::*;
use marketing::{Error, ErrorKind};

/// List price and sale price, 1.50 apart.
const PRICES: [[f64; 2]; 12] = [
    [9.95, 8.45],
    [2.20, 0.70],
    [128.02, 126.52],
    [32.95, 31.45],
    [7.10, 5.60],
    [64.35, 62.85],
    [16.40, 14.90],
    [33.10, 31.60],
    [257.30, 255.80],
    [4.10, 2.60],
    [99.45, 97.95],
    [65.10, 63.60],
];
/// A rating in every row that does vary.
const OTHER: [f64; 12] = [3., 1., 4., 1., 5., 9., 2., 6., 5., 3., 5., 8.];
const MORE: [f64; 12] = [2., 7., 1., 8., 2., 8., 1., 8., 2., 8., 4., 5.];

/// The discount of each row, in the order of the rows and turned round.
fn discounts() -> [Vec<f64>; 2] {
    let rows: Vec<f64> = PRICES.iter().map(|[list, sale]| list - sale).collect();
    assert!(rows.iter().all(|v| (v - 1.5).abs() < 1e-13));
    assert!(rows.iter().filter(|&&v| v != 1.5).count() > 3);
    let turned = rows.iter().rev().copied().collect();
    [rows, turned]
}

/// The calculated discount is refused like the typed one, with the same text.
fn refused_alike<T: std::fmt::Debug>(kind: ErrorKind, f: impl Fn(&[f64]) -> Result<T, Error>) {
    let typed = f(&[1.5; 12]).unwrap_err();
    assert_eq!(typed.kind(), kind);
    for discount in discounts() {
        assert_eq!(f(&discount).unwrap_err(), typed);
    }
}

fn answered_alike<T: std::fmt::Debug + PartialEq>(f: impl Fn(&[f64]) -> T) {
    for discount in discounts() {
        assert_eq!(f(&discount), f(&[1.5; 12]));
    }
}

fn beside(column: &[f64]) -> Vec<[f64; 3]> {
    (0..12).map(|i| [OTHER[i], MORE[i], column[i]]).collect()
}

/// Two levels that differ by a real step, such as two amounts a cent apart on a level of a million.
const REAL: [[f64; 2]; 4] = [
    [1_000_000., 1_000_000.01],
    [1.77e9, 1.77e9 + 0.01],
    [9_007_199_254_740_991., 9_007_199_254_740_992.],
    [1.5, 1.501],
];

#[test]
fn an_item_that_never_changes_has_no_loading() {
    let one = EfaConfig::new(1, ExtractionMethod::PrincipalComponents, Rotation::None);
    refused_alike(ErrorKind::InvalidInput, |c| scale_reliability(&beside(c)));
    refused_alike(ErrorKind::InvalidInput, |c| factor_adequacy(&beside(c)));
    refused_alike(ErrorKind::InvalidInput, |c| {
        exploratory_factor_analysis(&beside(c), &one)
    });
    for [low, high] in REAL {
        let column: Vec<f64> = (0..12).map(|i| [low, high][i % 2]).collect();
        assert!(scale_reliability(&beside(&column)).is_ok(), "{low} {high}");
        let fit = exploratory_factor_analysis(&beside(&column), &one).unwrap();
        assert!(fit.item_std_devs[2] > 0.);
    }
}

#[test]
fn items_that_share_out_a_calculated_total_have_no_alpha() {
    // Each row holds a discount of 0.50 to 6.00 and what is left of 10. The items vary, their total does not.
    let shares = |typed: bool| -> Vec<[f64; 2]> {
        let rows = (1..).map(f64::from).zip(PRICES);
        rows.map(|(i, [list, _])| {
            let discount = i / 2.;
            if typed {
                [discount, 10. - discount]
            } else {
                // The sale price in whole cents, as a shop stores it.
                let sale = |off: f64| ((list + 100. - off) * 100.).round() / 100.;
                let high = ((list + 100.) * 100.).round() / 100.;
                [high - sale(discount), high - sale(10. - discount)]
            }
        })
        .collect()
    };
    let calculated = shares(false);
    let totals: Vec<_> = calculated.iter().map(|[a, b]| a + b).collect();
    assert!(totals.iter().any(|t| (t - 10.).abs() > 1e-14));
    assert!(totals.iter().all(|t| (t - 10.).abs() < 1e-12));
    let refusal = |rows: &[Vec<f64>]| {
        let error = scale_reliability(rows).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotIdentified);
        error
    };
    let both = |f: &dyn Fn(usize, [f64; 2]) -> Vec<f64>| {
        [true, false].map(|typed| -> Vec<Vec<f64>> {
            let rows = shares(typed).into_iter().enumerate();
            rows.map(|(i, row)| f(i, row)).collect()
        })
    };
    // The total, the total without the third item, and the total of the standardized items.
    let kinds: [&dyn Fn(usize, [f64; 2]) -> Vec<f64>; 3] = [
        &|_, [a, b]| vec![a, b],
        &|i, [a, b]| vec![a, b, OTHER[i]],
        &|_, [a, b]| vec![a, 3. * b],
    ];
    for f in kinds {
        let [typed, calculated] = both(f);
        assert_eq!(refusal(&calculated), refusal(&typed));
    }
    // A total that moves by a cent still has an alpha.
    let mut real = calculated;
    real[3][1] += 0.01;
    assert!(scale_reliability(&real).is_ok());
}

#[test]
fn an_attribute_that_never_changes_has_no_place_on_a_map() {
    let map = |c: &[f64], standardize| {
        let config = PerceptualMapConfig {
            n_components: 2,
            standardize,
        };
        perceptual_map(&beside(c), &config)
    };
    refused_alike(ErrorKind::InvalidInput, |c| map(c, true));
    answered_alike(|c| map(c, false).unwrap());
    refused_alike(ErrorKind::InvalidInput, |c| {
        let rows: Vec<_> = c.chunks(2).collect();
        perceptual_map(
            &rows,
            &PerceptualMapConfig {
                n_components: 1,
                standardize: false,
            },
        )
    });
    refused_alike(ErrorKind::NotIdentified, |c| {
        fit_preference_vectors(&beside(c), &[MORE])
    });
    for discount in discounts() {
        let rows: Vec<_> = OTHER.iter().zip(MORE).map(|(&a, b)| [a, b]).collect();
        let fit = fit_preference_vectors(&rows, &[discount]).unwrap();
        let flat = &fit.vectors[0];
        assert!((flat.intercept - 1.5).abs() < 1e-14);
        assert_eq!(flat.coefficients, [0., 0.]);
        assert_eq!(flat.direction, [0., 0.]);
        assert_eq!(flat.r_squared, 0.);
    }
    for [low, high] in REAL {
        // One coordinate explains the preference that follows it.
        let rows: Vec<_> = (0..4).map(|i| [[low, high][i % 2]]).collect();
        let liked = [1., 3., 1., 3.];
        let fit = fit_preference_vectors(&rows, &[liked]).unwrap();
        // The step on paper, in thousandths.
        let slope = 2. / (((high - low) * 1_000.).round() / 1_000.);
        assert_eq!(fit.vectors[0].coefficients, [slope]);
    }
}

#[test]
fn a_user_with_one_rating_for_everything_makes_no_items_alike() {
    answered_alike(|c| {
        let users: Vec<Vec<_>> = c
            .chunks(3)
            .map(|r| r.iter().copied().enumerate().collect())
            .collect();
        item_similarity_matrix(&users, 3, SimilarityMetric::AdjustedCosine, 0.).unwrap()
    });
}

#[test]
fn an_item_that_is_always_rated_at_the_mean_is_like_no_other() {
    // The first item stands in the middle of every user's ratings.
    let rows = [[42, 41, 43], [37, 32, 42], [29, 33, 25], [46, 47, 45]];
    let users = |rating: &dyn Fn(i32) -> f64| -> Vec<Vec<(usize, f64)>> {
        rows.iter()
            .map(|r| r.iter().map(|&v| rating(v)).enumerate().collect())
            .collect()
    };
    let map = |users: &[Vec<(usize, f64)>], n| {
        item_similarity_matrix(users, n, SimilarityMetric::AdjustedCosine, 0.).unwrap()
    };
    // Whole numbers, tenths, and the same ratings on other scales.
    for rating in [
        &(|v| f64::from(v)) as &dyn Fn(i32) -> f64,
        &|v| f64::from(v) / 10.,
        &|v| f64::from(v) * 1e-6,
        &|v| f64::from(v) / 10. - 7.3,
        &|v| f64::from(v) / 10. * 2f64.powi(1021),
    ] {
        let mut users = users(rating);
        let m = map(&users, 3);
        for (i, j, want) in [(0, 0, 0.), (0, 1, 0.), (0, 2, 0.), (1, 1, 1.), (1, 2, -1.)] {
            let got = m.get(i, j).unwrap();
            assert!((got - want).abs() < 1e-12, "{i} {j}: {got}");
            assert!(want != 0. || got == 0.);
        }
        // A fifth user rates the first item above their mean and has not seen the two others. For the
        // users that the items share it still has no direction.
        users.push(vec![(0, rating(45)), (3, rating(31))]);
        let m = map(&users, 4);
        assert_eq!([m.get(0, 1).unwrap(), m.get(0, 2).unwrap()], [0., 0.]);
        assert_eq!(m.get(0, 0).unwrap(), 1.);
        assert!((m.get(0, 3).unwrap() + 1.).abs() < 1e-12);
    }
    // A third above the mean is real at every level of whole numbers.
    for level in [0., 1e14] {
        let above = [[1., 0., 0.], [2., 1., 1.], [5., 4., 4.]];
        let users: Vec<Vec<_>> = above
            .iter()
            .map(|r| r.iter().map(|v| level + v).enumerate().collect())
            .collect();
        let m = map(&users, 3);
        assert!((m.get(0, 1).unwrap() + 1.).abs() < 1e-12);
        assert!((m.get(1, 2).unwrap() - 1.).abs() < 1e-12);
    }
    // So is a cent on a level of a million.
    let cent = [
        vec![(0, 1e6 + 0.01), (1, 1e6)],
        vec![(0, 1e6 + 0.03), (1, 1e6)],
    ];
    assert!((map(&cent, 2).get(0, 1).unwrap() + 1.).abs() < 1e-9);
}

#[test]
fn a_respondent_with_one_rating_for_everything_has_no_important_attribute() {
    let profiles: Vec<_> = (0..12).map(|i| [i % 2, i / 2 % 3]).collect();
    for discount in discounts() {
        let fit = fit_conjoint(&[2, 3], &profiles, &[&discount], 0.).unwrap();
        let rater = &fit.respondents[0];
        assert!((rater.intercept - 1.5).abs() < 1e-14);
        assert_eq!(rater.part_worths, [vec![0.; 2], vec![0.; 3]]);
        assert_eq!(rater.importances, [0., 0.]);
        assert_eq!((rater.r_squared, fit.pooled_r_squared), (0., 0.));
    }
    for [low, high] in REAL {
        let ratings: Vec<f64> = (0..12).map(|i| [low, high][i % 2]).collect();
        let fit = fit_conjoint(&[2, 3], &profiles, &[ratings], 0.).unwrap();
        assert!(fit.respondents[0].importances[0] > 0.99);
    }
}

/// The shares, the direction and the importances of two factors with two levels each: Johnson,
/// Shapley, preference vector and conjoint, with the R squared of each.
fn two_factors(profiles: &[[usize; 2]], coords: &[[f64; 2]], y: &[f64]) -> [([f64; 2], f64); 4] {
    let johnson = johnson_relative_weights(coords, y).unwrap();
    let shapley = shapley_r_squared(coords, y).unwrap();
    let map = fit_preference_vectors(coords, &[y]).unwrap();
    let conjoint = fit_conjoint(&[2, 2], profiles, &[y], 0.).unwrap();
    let (liked, rater) = (&map.vectors[0], &conjoint.respondents[0]);
    let two = |v: &[f64]| [v[0], v[1]];
    [
        (two(&johnson.normalized_weights), johnson.r_squared),
        (two(&shapley.normalized_weights), shapley.r_squared),
        (two(&liked.direction), liked.r_squared),
        (two(&rater.importances), rater.r_squared),
    ]
}

/// Ratings of a 2 by 2 design, two for each cell. Every level has the same mean of 34.
const BALANCED: [([usize; 2], i32); 8] = [
    ([0, 0], 43),
    ([0, 0], 31),
    ([0, 1], 35),
    ([0, 1], 27),
    ([1, 0], 26),
    ([1, 0], 36),
    ([1, 1], 22),
    ([1, 1], 52),
];

#[test]
fn an_outcome_unrelated_to_everything_has_no_shares_and_no_direction() {
    // Whole numbers, tenths, a small unit, and ratings and coordinates that were calculated first.
    let calculated = |v: i32| (f64::from(v) / 10. + 128.02) - 128.02;
    for number in [
        &(|v| f64::from(v)) as &dyn Fn(i32) -> f64,
        &|v| f64::from(v) / 10.,
        &|v| f64::from(v) * 1e-6,
        &calculated,
    ] {
        for turned in [false, true] {
            let mut rows = BALANCED.to_vec();
            if turned {
                rows.reverse();
                rows.swap(1, 5);
            }
            let profiles: Vec<_> = rows.iter().map(|r| r.0).collect();
            let coords: Vec<_> = profiles
                .iter()
                .map(|&[a, b]| [number([1, 4][a]), number([2, 7][b])])
                .collect();
            let y: Vec<_> = rows.iter().map(|r| number(r.1)).collect();
            let answers = two_factors(&profiles, &coords, &y);
            // The conjoint fit takes ratings as typed, without an allowance for a calculation.
            let n = if number(43) == calculated(43) { 3 } else { 4 };
            assert_eq!(answers[..n], [([0.; 2], 0.); 4][..n]);
            let fit = &fit_preference_vectors(&coords, &[&y]).unwrap().vectors[0];
            assert_eq!(fit.coefficients, [0., 0.]);
            assert!((fit.intercept / number(34) - 1.).abs() < 1e-12);
        }
    }
}

#[test]
fn one_rating_a_step_higher_has_its_real_shares() {
    // One rating of the first cell moves by one step, so both factors matter equally.
    let same = [0.5, 0.5];
    let line = [-(0.5_f64.sqrt()); 2];
    for (copies, level, unit) in [
        (1, 0., 1.),
        (2_500, 0., 0.1),
        (2_500, 999., 0.1),
        (25, 1e14, 1.),
    ] {
        let rows = || (0..copies).flat_map(|_| BALANCED);
        let profiles: Vec<_> = rows().map(|r| r.0).collect();
        let coords: Vec<_> = (profiles.iter())
            .map(|&[a, b]| [[0.1, 0.4][a], [0.2, 0.5][b]])
            .collect();
        let rating = |v: i32| {
            if unit == 1. {
                level + f64::from(v)
            } else {
                level + f64::from(v) / 10.
            }
        };
        let mut y: Vec<_> = rows().map(|r| rating(r.1)).collect();
        y[0] = rating(BALANCED[0].1 + 1);
        let answers = two_factors(&profiles, &coords, &y);
        for ((got, r_squared), want) in answers.into_iter().zip([same, same, line, same]) {
            // At the highest level the conjoint predictions are too coarse for an R squared.
            assert!(r_squared > 0. || level == 1e14, "{copies} {level}");
            for (g, w) in got.into_iter().zip(want) {
                assert!((g - w).abs() < 1e-5, "{copies} {level}: {g} instead of {w}");
            }
        }
    }
}

#[test]
fn one_level_of_spend_fits_no_response_curve() {
    let spend = |c: &[f64]| -> Vec<_> { c.iter().copied().zip(OTHER).collect() };
    let some_without = |c: &[f64]| -> Vec<_> {
        (0..12)
            .map(|i| {
                if i % 3 == 0 {
                    (0., 1.)
                } else {
                    (c[i], OTHER[i])
                }
            })
            .collect()
    };
    let sales = |c: &[f64]| -> Vec<_> { (1..).map(f64::from).zip(c.to_vec()).collect() };
    // One spend with different last digits is refused as one spend, or as too close on the log scale.
    for discount in discounts() {
        for points in [spend(&discount), some_without(&discount)] {
            for fit in [calibrate_adbudg_least_squares, calibrate_hill_least_squares] {
                let kind = fit(&points).unwrap_err().kind();
                assert!([ErrorKind::InvalidInput, ErrorKind::NotIdentified].contains(&kind));
            }
        }
    }
    // Two amounts a cent apart are two amounts.
    let near: Vec<_> = (0..12)
        .map(|i| (1000. + f64::from(i as u32) / 100., OTHER[i]))
        .collect();
    for fit in [calibrate_adbudg_least_squares, calibrate_hill_least_squares] {
        let kind = fit(&near).err().map(|error| error.kind());
        assert_ne!(kind, Some(ErrorKind::InvalidInput));
    }
    refused_alike(ErrorKind::NotIdentified, |c| {
        calibrate_adbudg_least_squares(&sales(c))
    });
}

#[test]
fn anchors_that_differ_by_rounding_are_one_anchor() {
    // 9.95 - 8.45 and 128.02 - 126.52.
    let [low, high] = [PRICES[0], PRICES[2]].map(|[list, sale]| list - sale);
    assert!(low < high);
    let refused = |answer: Result<ResponseCurve, Error>| {
        assert_eq!(answer.unwrap_err().kind(), ErrorKind::InvalidInput);
    };
    refused(calibrate_adbudg(0., low, 1., high, 2., 3.));
    refused(calibrate_adbudg(1., 1., low, 2., high, 3.));
    refused(calibrate_adbudg(0., 1., 1., 2., low, high));
    refused(calibrate_hill(low, 1., high, 2., 3.));
    refused(calibrate_hill(1., low, 2., high, 3.));
    refused(calibrate_exponential(low, 1., high, 3.));
    refused(calibrate_exponential(1., 1., low, high));
    // 0.1 + 0.2 is stored just above 0.3.
    for (floor, ceiling, observed) in [(0.3, 0.9, 0.1 + 0.2), (0.1, 0.1 + 0.2, 0.3)] {
        let curve = CeilingCurve::calibrate_with_floor(floor, ceiling, 10., observed);
        assert_eq!(curve.unwrap_err().kind(), ErrorKind::InvalidInput);
    }
    let ladder = |prices: [f64; 3]| gabor_granger(&prices, &[0.9, 0.6, 0.5], None);
    assert_eq!(
        ladder([1., low, high]).unwrap_err(),
        ladder([1., 1.5, 1.5]).unwrap_err()
    );
    for [low, high] in [REAL[0], REAL[3]] {
        assert!(calibrate_adbudg(0., 1., low, 2., high, 2. * high).is_ok());
        assert!(calibrate_hill(1., low, 2., high, 2. * high).is_ok());
    }
    for [low, high] in REAL {
        let arcs = ladder([1., low, high]).unwrap().arc_elasticities;
        assert!(arcs[1].elasticity.unwrap() < -100.);
    }
}

#[test]
fn a_flat_series_has_no_launch_and_no_smoothing() {
    for discount in discounts() {
        let fit = bass::fit(&discount).unwrap();
        assert!(!fit.converged);
        assert_eq!(fit.r_squared, bass::fit(&[1.5; 12]).unwrap().r_squared);
    }
    // One of the flat histories that got a smoothing coefficient of 0.04 and a forecast.
    let flat = |discount: f64| -> Vec<f64> {
        (0..30)
            .map(|i| {
                let list = f64::from(700 + 977 * i) / 100.;
                list - ((list - discount) * 100.).round() / 100.
            })
            .collect()
    };
    for (trend, seasonal_period) in [
        (Trend::None, None),
        (Trend::Additive, None),
        (Trend::DampedAdditive, None),
        (Trend::None, Some(4)),
    ] {
        let model = Model {
            trend,
            seasonal_period,
        };
        let start = |level| State {
            level,
            trend: (trend != Trend::None).then_some(0.),
            seasons: vec![0.; seasonal_period.unwrap_or(0)],
            phase: 0,
        };
        for level in [1.3, 0.9, 0.7] {
            let fit = |y: &[f64]| fit_smoothing(y, model, &start(level), FitOptions::default());
            let calculated = flat(level);
            assert!(calculated.iter().any(|&v| v != level));
            assert_eq!(
                fit(&calculated).unwrap_err(),
                fit(&[level; 30]).unwrap_err()
            );
        }
        // Sales that move by a cent are still smoothed.
        let real: Vec<_> = (0..30)
            .map(|i| 1_000_000. + f64::from(i * i % 7) / 100.)
            .collect();
        assert!(fit_smoothing(&real, model, &start(1_000_000.), FitOptions::default()).is_ok());
    }
}

#[test]
fn a_flat_stretch_has_no_change() {
    let segments = |series: &[f64], cost, penalty| {
        pelt_segment(&PeltInput {
            series,
            cost,
            penalty,
            min_segment_len: 2,
        })
    };
    for penalty in [0., 1e-30, 5.] {
        answered_alike(|c| {
            let fit = segments(c, PeltCost::QuadraticMean, penalty).unwrap();
            fit.changepoints
        });
    }
    // The flat stretch may stand before other values. Its variance is zero.
    let then = |c: &[f64]| [c, &OTHER[..]].concat();
    for penalty in [0., 5.] {
        for series in [|c: &[f64]| c.to_vec(), then] {
            refused_alike(ErrorKind::NotIdentified, |c| {
                segments(&series(c), PeltCost::GaussianMeanVar, penalty)
            });
        }
    }
    for [low, high] in REAL {
        let series: Vec<_> = (0..12).map(|i| if i < 6 { low } else { high }).collect();
        let fit = segments(&series, PeltCost::QuadraticMean, 1e-9).unwrap();
        assert_eq!(fit.changepoints, [6]);
    }
}

#[test]
fn a_flat_history_is_no_scale_for_forecast_errors() {
    let accuracy = |history: &[f64], seasonal_period| {
        forecast_accuracy(&ForecastAccuracyInput {
            actual: &[2., 3.],
            forecast: &[2.5, 2.5],
            in_sample: Some(history),
            seasonal_period,
        })
    };
    refused_alike(ErrorKind::NotIdentified, |c| accuracy(c, 1));
    // The same season every year.
    refused_alike(ErrorKind::NotIdentified, |c| {
        let seasons: Vec<_> = (0..12).map(|i| c[i] * [1., 3., 7.][i % 3]).collect();
        accuracy(&seasons, 3)
    });
    // The naive forecasts of the test periods are right.
    let rolling = |c: &[f64]| {
        let series = [&OTHER[..6], c].concat();
        rolling_seasonal_naive_comparison(&RollingComparisonInput {
            series: &series,
            model_forecasts: &[1.6; 11],
            initial_window: 7,
            horizon: 1,
            seasonal_period: 1,
        })
        .unwrap()
    };
    answered_alike(|c| (rolling(c).rel_mae, rolling(c).rel_rmse));
    assert_eq!(rolling(&[1.5; 12]).rel_mae, None);
    for [low, high] in REAL {
        let history: Vec<_> = (0..12).map(|i| [low, high][i % 2]).collect();
        let mase = accuracy(&history, 1).unwrap().mase.unwrap();
        assert!((mase * (high - low) / 0.5 - 1.).abs() < 1e-9);
    }
}

#[test]
fn amounts_a_step_apart_are_in_two_bands() {
    for [low, high] in REAL {
        let amounts: Vec<_> = (0..12).map(|i| [low, high][i % 2]).collect();
        let bands = scores(&OTHER, &MORE, &amounts, 2, Scoring::Independent).unwrap();
        for (band, amount) in bands.iter().zip(&amounts) {
            assert_eq!(band.m, Some(if *amount == high { 1 } else { 2 }));
        }
    }
    // An amount without a limit leaves the order of the others alone.
    let bands = scores(
        &[1., 2., 3.],
        &[1., 2., 3.],
        &[1.5, 2.5, f64::INFINITY],
        3,
        Scoring::Independent,
    );
    let bands: Vec<_> = bands.unwrap().iter().map(|b| b.m).collect();
    assert_eq!(bands, [Some(3), Some(2), Some(1)]);
}

#[test]
fn equal_points_form_no_clusters() {
    let points = |c: &[f64]| -> Vec<_> { c.iter().map(|&v| [v]).collect() };
    // Two clusters need two different points.
    answered_alike(|c| {
        let refused = kmeans(&points(c), &KMeansConfig::new(2)).unwrap_err();
        assert_eq!(refused.kind(), ErrorKind::NotIdentified);
        refused
    });
    let twice = [[1., 2.], [1., 2.], [5., 2.], [5., 2.], [5., 2.]];
    assert_eq!(
        kmeans(&twice, &KMeansConfig::new(2)).unwrap().labels,
        [0, 0, 1, 1, 1]
    );
    let refused = kmeans(&twice, &KMeansConfig::new(3)).unwrap_err();
    assert_eq!(refused.kind(), ErrorKind::NotIdentified);
    // Rows that are equal on paper are one row, in each feature and in every order.
    let mut calculated = [
        [0.3, 7.],
        [0.1 + 0.2, 7.],
        [0.3, 0.7],
        [0.3, 0.1 * 7.],
        [0.3, 7.],
    ];
    for _ in 0..calculated.len() {
        calculated.rotate_left(1);
        for seed in 0..5 {
            let config = |k| {
                let mut config = KMeansConfig::new(k);
                config.seed = seed;
                config
            };
            let groups = kmeans(&calculated, &config(2)).unwrap().labels;
            for (row, label) in calculated.iter().zip(&groups) {
                assert_eq!(*label, usize::from(row[1] == 7.));
            }
            let refused = kmeans(&calculated, &config(3)).unwrap_err();
            assert_eq!(refused.kind(), ErrorKind::NotIdentified);
        }
    }
    // Typed numbers are different however close they are.
    let close = [[2.5e5], [5e5], [500_000.000_000_1]];
    assert_eq!(
        kmeans(&close, &KMeansConfig::new(3)).unwrap().labels,
        [0, 1, 2]
    );
    let [discount, _] = discounts();
    let above: Vec<_> = discount.iter().map(|&v| usize::from(v > 1.5)).collect();
    let samples = |c: &[f64]| silhouette_samples(&points(c), &above).unwrap();
    assert_eq!(samples(&discount), [0.; 12]);
    answered_alike(|c| ward_linkage(&points(c)).unwrap());
    // Two clusters at the same place and a third far away, at price differences that vary.
    let far = |typed: bool| -> Vec<[f64; 2]> {
        let place = |i: usize| if i < 8 { [1.3, 2.7] } else { [9.9, 4.2] };
        let price = |i: usize, off: f64| {
            let list = PRICES[i][0] + 20.;
            if typed {
                off
            } else {
                list - ((list - off) * 100.).round() / 100.
            }
        };
        (0..12).map(|i| place(i).map(|off| price(i, off))).collect()
    };
    let three: Vec<_> = (0..12)
        .map(|i| [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2][i])
        .collect();
    let [typed, calculated] = [true, false].map(|t| silhouette_samples(&far(t), &three).unwrap());
    assert!(far(false)[..8].iter().any(|p| p[0] != 1.3));
    assert_eq!(
        (&typed[..8], &calculated[..8]),
        (&[0.; 8][..], &[0.; 8][..])
    );
    assert!(calculated[8..].iter().all(|v| (v - 1.).abs() < 1e-12));
    // Twins in every other column stay twins.
    let twins =
        |c: &[f64]| -> Vec<_> { (0..12).map(|i| [f64::from(i as u32 / 6), c[i]]).collect() };
    let mixed: Vec<_> = (0..12).map(|i| i % 2).collect();
    answered_alike(|c| silhouette_samples(&twins(c), &mixed).unwrap());
    for [low, high] in REAL {
        let column: Vec<_> = (0..12).map(|i| [low, high][i % 2]).collect();
        assert_eq!(
            silhouette_samples(&points(&column), &mixed).unwrap(),
            [1.; 12]
        );
    }
}

#[test]
fn drivers_a_step_apart_stand_apart() {
    let quadrants = |importance: &[f64], performance: &[f64]| -> Vec<_> {
        let map = importance_performance(importance, performance, &IpaThresholds::default());
        map.unwrap().drivers.iter().map(|d| d.quadrant).collect()
    };
    assert_eq!(
        quadrants(&[1.5; 12], &[1.5; 12]),
        [IpaQuadrant::KeepUpGoodWork; 12]
    );
    for [low, high] in REAL {
        assert_eq!(
            quadrants(&[low, high], &[1., 1.]),
            [IpaQuadrant::PossibleOverkill, IpaQuadrant::KeepUpGoodWork]
        );
    }
}

#[test]
fn customers_who_leave_a_step_apart_do_differ() {
    for [low, high] in REAL {
        let at = |t| vec![SurvivalObs::new(t, true); 12];
        let test = log_rank_test(&at(low), &at(high)).unwrap();
        assert!(test.p_value < 0.001);
    }
}

/// Two items whose ratings are unrelated on paper are no neighbors, so neither is suggested because of the other.
/// A sum in whole numbers says which pairs those are.
#[test]
fn a_similarity_of_rounding_suggests_nothing() {
    use SimilarityMetric::{AdjustedCosine, Cosine};
    let mut state = 7_u64;
    let mut below = |n: u64| {
        state = state.wrapping_mul(6_364_136_223_846_793_005) + 1;
        ((state >> 33) % n) as i64
    };
    // Stars, tenths, and tenths calculated as a difference of two scores.
    let stars = |v: i64, _: i64| v as f64;
    let tenths = |v: i64, _: i64| v as f64 / 10.;
    let calculated = |v: i64, base: i64| (v + base) as f64 / 10. - base as f64 / 10.;
    let ratings: [&dyn Fn(i64, i64) -> f64; 3] = [&stars, &tenths, &calculated];
    for metric in [Cosine, AdjustedCosine] {
        let mut unrelated = 0;
        for case in 0..6_000 {
            let lowest = if metric == Cosine { -4 } else { 1 };
            let users: Vec<Vec<(usize, i64)>> = (0..5)
                .map(|_| {
                    let seen = (0..4).filter(|_| below(5) > 0).collect::<Vec<_>>();
                    seen.iter()
                        .map(|&i| (i, lowest + below(5 + 4 * i64::from(lowest < 0) as u64)))
                        .collect()
                })
                .collect();
            let bases: Vec<i64> = (0..20).map(|_| below(90)).collect();
            // The dot product times 12 squared: a user has rated at most four items.
            let paper = |i: usize, j: usize| -> i64 {
                (users.iter())
                    .map(|user| {
                        let rating = |k| user.iter().find(|r| r.0 == k).map(|r| 12 * r.1);
                        let sum: i64 = user.iter().map(|r| 12 * r.1).sum();
                        let mean = if metric == Cosine || user.is_empty() {
                            0
                        } else {
                            sum / user.len() as i64
                        };
                        match (rating(i), rating(j)) {
                            (Some(a), Some(b)) => (a - mean) * (b - mean),
                            _ => 0,
                        }
                    })
                    .sum()
            };
            let stored: Vec<Vec<(usize, f64)>> = (users.iter().enumerate())
                .map(|(u, user)| {
                    user.iter()
                        .map(|&(i, v)| (i, ratings[case % 3](v, bases[4 * u + i])))
                        .collect()
                })
                .collect();
            let matrix = item_similarity_matrix(&stored, 4, metric, 0.).unwrap();
            let score = |rated: &[(usize, f64)]| {
                let scores = score_items_for_user(rated, &matrix, 2, true).unwrap();
                scores.iter().find(|r| r.item == 0).map(|r| r.score)
            };
            let similarity = matrix.get(0, 1).unwrap();
            if paper(0, 1) == 0 {
                unrelated += 1;
                assert_eq!(similarity, 0., "{metric:?} {stored:?}");
                assert_eq!(score(&[(1, 4.)]), None);
                assert_eq!(score(&[(1, 4.), (2, 2.)]), score(&[(2, 2.)]));
            } else {
                assert_eq!(similarity.signum(), paper(0, 1).signum() as f64);
                assert!(similarity.abs() > 1e-4 && score(&[(1, 4.)]).is_some());
            }
        }
        assert!(unrelated > 100, "{metric:?}: {unrelated}");
    }

    // Small similarities that are real: a sum of 1 between ratings in the millions, and two users
    // whose ratings are small next to those of others.
    let sum_of_one: [&[_]; 2] = [&[(0, 3_000_001.), (1, 3.)], &[(0, 9_000_002.), (1, -1.)]];
    let small: [&[_]; 3] = [&[(0, 1e9)], &[(1, 1e9)], &[(0, 1.1), (1, 1.3)]];
    for (users, expected) in [(&sum_of_one[..], 1. / 3e7), (&small[..], 1.43e-18)] {
        let matrix = item_similarity_matrix(users, 2, Cosine, 0.).unwrap();
        let similarity = matrix.get(0, 1).unwrap();
        assert!((similarity / expected - 1.).abs() < 0.01, "{similarity}");
        assert_eq!(
            score_items_for_user(&[(1, 4.)], &matrix, 1, true).unwrap()[0].score,
            4.
        );
    }
}

/// The discount as an outcome: all prices rounded to the cent, two values that alternate with the predictor.
const PREDICTOR: [f64; 8] = [10., 20., 20., 10., 20., 10., 10., 20.];
const SECOND: [f64; 8] = [2., 4., 5., 1., 7., 6., 8., 3.];

/// One value for each of the two levels of [`PREDICTOR`].
fn outcome(low: f64, high: f64) -> [f64; 8] {
    PREDICTOR.map(|x| if x == 10. { low } else { high })
}

fn two_discounts() -> [f64; 8] {
    let [low, high] = [PRICES[0], PRICES[2]].map(|[list, sale]| list - sale);
    assert!(low < high && high - low < 1e-13);
    outcome(low, high)
}

#[test]
fn an_outcome_that_never_changes_has_no_drivers() {
    let rows = PREDICTOR.map(|x| [x]);
    for turn in 0..8 {
        let mut calculated = two_discounts();
        calculated.rotate_left(turn);
        let refusals = |y: &[f64]| {
            [
                driver_regression(&rows, y).unwrap_err(),
                johnson_relative_weights(&rows, y).unwrap_err(),
                shapley_r_squared(&rows, y).unwrap_err(),
            ]
        };
        assert_eq!(refusals(&calculated), refusals(&[1.5; 8]));
        assert_eq!(refusals(&calculated)[0].kind(), ErrorKind::InvalidInput);
    }
    let real = driver_regression(&rows, &outcome(1.5, 1.51)).unwrap();
    assert!((real.coefficients[0] - 0.001).abs() < 1e-14);
}

fn panel_of(y: &[f64]) -> PanelData {
    let rows = PREDICTOR.iter().zip(y).enumerate();
    PanelData::new(
        rows.map(|(i, (&x, &y))| PanelObservation::new(i / 2, y, vec![x]))
            .collect(),
    )
    .unwrap()
}

#[test]
fn an_outcome_that_never_changes_has_no_panel_slope() {
    let near = |a: f64, b: f64| (a - b).abs() < 1e-13;
    let level = |calculated: &[f64], typed: &[f64], slope: usize| {
        assert_eq!(calculated[slope], 0.);
        assert!(calculated.iter().zip(typed).all(|(&a, &b)| near(a, b)));
    };
    for turn in 0..8 {
        let mut calculated = two_discounts();
        calculated.rotate_left(turn);
        let [flat, typed] = [&calculated, &[1.5; 8]].map(|y| panel_of(y));
        let (a, b) = (pooled_ols(&flat).unwrap(), pooled_ols(&typed).unwrap());
        level(&a.coefficients, &b.coefficients, 1);
        assert_eq!((a.r_squared, a.t_stats[1]), (0., 0.));
        let (a, b) = (
            fixed_effects(&flat).unwrap(),
            fixed_effects(&typed).unwrap(),
        );
        level(&a.coefficients, &b.coefficients, 0);
        assert_eq!((a.r_squared, a.t_stats[0]), (0., 0.));
        let (a, b) = (
            random_effects(&flat).unwrap(),
            random_effects(&typed).unwrap(),
        );
        level(&a.coefficients, &b.coefficients, 1);
        assert_eq!((a.r_squared, a.t_stats[1]), (0., 0.));
    }
    // Each entity has a level of its own and never leaves it.
    let own = |typed: bool| -> Vec<f64> {
        let discounts = two_discounts();
        let step = |i: usize| f64::from(i as u32 / 2);
        (0..8)
            .map(|i| if typed { 1.5 } else { discounts[i] } + step(i))
            .collect()
    };
    let [flat, typed] = [false, true].map(|t| fixed_effects(&panel_of(&own(t))).unwrap());
    assert!(own(false) != own(true));
    assert_eq!(flat.coefficients, typed.coefficients);
    assert_eq!((flat.r_squared, flat.t_stats[0]), (0., 0.));
    for (high, slope) in [(1.51, 0.001), (2.5, 0.1)] {
        let data = panel_of(&outcome(1.5, high));
        for found in [
            pooled_ols(&data).unwrap().coefficients[1],
            fixed_effects(&data).unwrap().coefficients[0],
            random_effects(&data).unwrap().coefficients[1],
        ] {
            assert!((found - slope).abs() < 1e-14);
        }
    }
}

#[test]
fn sales_that_never_change_follow_no_price() {
    for turn in 0..8 {
        let mut calculated = two_discounts();
        calculated.rotate_left(turn);
        let fit = linear_demand_fit(&PREDICTOR, &calculated).unwrap();
        assert_eq!((fit.slope, fit.r_squared, fit.slope_p_value), (0., 0., 1.));
        let fit = constant_elasticity_fit(&PREDICTOR, &calculated).unwrap();
        assert_eq!(
            (fit.elasticity, fit.r_squared, fit.elasticity_p_value),
            (0., 0., 1.)
        );
        let cross = |y: &[f64; 8]| {
            let prices: Vec<_> = (0..8).map(|i| [PREDICTOR[i], SECOND[i]]).collect();
            let sales: Vec<_> = (0..8).map(|i| [y[i], SECOND[i]]).collect();
            let logs = cross_price_elasticity(&prices, &sales).unwrap();
            let linear = linear_cross_demand_fit(&CrossDemandInput {
                prices: &[&PREDICTOR, &SECOND],
                quantities: &[y, &SECOND],
            })
            .unwrap();
            (
                (logs.elasticities[0].clone(), logs.p_values[0].clone()),
                logs.r_squared[0],
                (linear.slopes[..2].to_vec(), linear.p_values[..2].to_vec()),
                linear.r_squared[0],
            )
        };
        let flat = cross(&calculated);
        assert_eq!(flat, cross(&[1.5; 8]));
        assert_eq!((flat.0.0, flat.0.1), (vec![0.; 2], vec![1.; 2]));
    }
    for (high, slope) in [(1.51, 0.001), (2.5, 0.1)] {
        let fit = linear_demand_fit(&PREDICTOR, &outcome(1.5, high)).unwrap();
        assert!((fit.slope - slope).abs() < 1e-14 && fit.slope_p_value < 1e-9);
    }
}

#[test]
fn equal_shares_show_no_pull() {
    // Four stores with a quarter each, calculated from three sales figures that add up to it.
    let quarter = [0.1 + 0.15, 0.25, 0.05 + 0.2, 0.7 - 0.45];
    assert!(quarter.iter().any(|&s| s != 0.25));
    let size = [1., 2., 3., 5.];
    let distances = [[4., 1., 3., 2.], [2., 5., 1., 7.], [3., 2., 6., 1.]];
    let turned = |by: usize| {
        let mut row = quarter;
        row.rotate_left(by);
        row
    };
    let fit = fit_huff(&size, &distances, &[turned(0), turned(1), turned(2)]).unwrap();
    assert_eq!(fit, fit_huff(&size, &distances, &[[0.25; 4]; 3]).unwrap());
    assert_eq!((fit.alpha, fit.beta), (0., 0.));
    // The same shares in every period, not equal between the brands.
    let period = |t: usize, typed: bool| {
        let off = if typed { 0. } else { quarter[t] - 0.25 };
        let price = |i: usize| vec![distances[t % 3][i] + f64::from(t as u32)];
        MciPeriod::new(
            vec![0.25 + off, 0.35 - off, 0.4],
            (0..3).map(price).collect(),
        )
    };
    let [flat, typed] =
        [false, true].map(|typed| fit_mci(&[0, 1, 2, 3].map(|t| period(t, typed))).unwrap());
    assert_eq!(
        (flat.beta.clone(), flat.r_squared),
        (vec![0.], typed.r_squared)
    );
    assert_eq!(typed.beta, [0.]);
}

#[test]
fn a_coordinate_that_does_not_differ_hides_no_cluster() {
    let labels = [0, 0, 1, 1];
    for (time, [low, high]) in [
        (1_700_000_000_000.25, [20., 21.]),
        (1_700_000_000_000., [20., 21.]),
        (1_700_000_000.25, [0.020, 0.021]),
    ] {
        let rows = [[time, low], [time, low], [time, high], [time, high]];
        assert_eq!(silhouette_samples(&rows, &labels).unwrap(), [1.; 4]);
        assert_eq!(mean_silhouette(&rows, &labels).unwrap(), 1.);
        let fit = kmeans(&rows, &KMeansConfig::new(2)).unwrap();
        assert_eq!((fit.labels, fit.silhouette), (labels.to_vec(), Some(1.)));
        // A feature that varies elsewhere is no constant column, and still the same at these points.
        let far = [&rows[..], &[[time + 9e9, low], [time + 9e9, high]]].concat();
        let samples = silhouette_samples(&far, &[0, 0, 1, 1, 2, 2]).unwrap();
        assert_eq!(samples[..4], [1.; 4]);
    }
}

#[test]
fn a_rating_that_does_not_differ_hides_no_real_difference() {
    // Two items around a time stamp and two small ones. The totals differ by whole units.
    let time = 1_700_000_000_000.25;
    let rows = [[0., 3.], [0., 4.], [2., 4.], [2., 3.], [0., 3.], [2., 4.]];
    let stamped = rows.map(|[a, b]| [time + a, b]);
    let typed = scale_reliability(&rows).unwrap();
    let found = scale_reliability(&stamped).unwrap();
    assert!((found.total_variance / typed.total_variance - 1.).abs() < 1e-9);
    // The two large ratings of a user cancel, and the two small ones lie on either side of the mean.
    let big = 1e12;
    let users = [[big, -big, 1.5, -1.5], [big, -big, -1.5, 1.5]];
    let users: Vec<Vec<_>> = users
        .iter()
        .map(|r| r.iter().copied().enumerate().collect())
        .collect();
    let m = item_similarity_matrix(&users, 4, SimilarityMetric::AdjustedCosine, 0.).unwrap();
    assert!((m.get(2, 2), m.get(3, 3)) == (Some(1.), Some(1.)));
    assert!((m.get(2, 3).unwrap() + 1.).abs() < 1e-12);
}

#[test]
fn arms_that_never_change_have_no_error() {
    // Twelve calculated discounts of 1.50 and twelve amounts of 2.50, calculated the same way.
    let refused = |f: &dyn Fn(&[f64], &[f64]) -> Error| {
        for discount in discounts() {
            let higher: Vec<f64> = PRICES.iter().map(|[l, s]| (l + 1.) - s).collect();
            assert!(higher.iter().any(|&v| v != 2.5));
            let typed = f(&[1.5; 12], &[2.5; 12]);
            assert_eq!(f(&discount, &higher), typed);
            assert_eq!(typed.kind(), ErrorKind::NotIdentified);
            assert_eq!(f(&discount, &discount), f(&[1.5; 12], &[1.5; 12]));
        }
    };
    refused(&|a, b| welch_t_test(a, b, 0.95).unwrap_err());
    refused(&|a, b| anova_one_way(&[a, b, b]).unwrap_err());
    refused(&|a, b| welch_anova(&[&OTHER, a, b]).unwrap_err());
    refused(&|a, b| cuped_test(a, &[1.; 12], b, &[1.; 12], 0.95).unwrap_err());
    for se in [RobustSe::Hc2, RobustSe::Hc3] {
        refused(&|a, b| lin_ancova_test(a, &OTHER, b, &MORE, 0.95, se).unwrap_err());
    }
    for method in [DidSeMethod::Hc2, DidSeMethod::Hc3, DidSeMethod::ClusterCr1] {
        refused(&|a, b| {
            let rows: Vec<_> = (0..12)
                .flat_map(|i| {
                    [
                        (false, false, a),
                        (false, true, b),
                        (true, false, b),
                        (true, true, a),
                    ]
                    .map(|(treated, post, y)| DidObservation {
                        outcome: y[i],
                        treated,
                        post,
                        cluster_id: Some(i as u64 / 2 + if treated { 100 } else { 0 }),
                    })
                })
                .collect();
            difference_in_differences(&rows, method, 0.95).unwrap_err()
        });
    }
    // A covariate that varies moves the adjusted values, by the pooled slope of equal numbers.
    for discount in discounts() {
        let run = |a: &[f64]| cuped_test(a, &OTHER, &MORE, &OTHER, 0.95).unwrap();
        let (found, typed) = (run(&discount), run(&[1.5; 12]));
        assert!((found.theta / typed.theta - 1.).abs() < 1e-12);
        assert!((found.standard_error / typed.standard_error - 1.).abs() < 1e-12);
    }
    // One arm that varies is enough, and the other then has no variance at all.
    for discount in discounts() {
        let found = welch_t_test(&discount, &OTHER, 0.95).unwrap();
        let typed = welch_t_test(&[1.5; 12], &OTHER, 0.95).unwrap();
        assert_eq!((found.control_variance, found.df), (0., 11.));
        assert!((found.t_statistic / typed.t_statistic - 1.).abs() < 1e-13);
        let found = anova_one_way(&[&discount, &OTHER, &MORE]).unwrap();
        assert_eq!(found.groups[0].variance, 0.);
    }
    // A cent and the last of six decimals are real differences.
    for step in [0.01, 0.000_001] {
        let arm = |level: f64| [level, level + step, level, level + step];
        let found = welch_t_test(&arm(1.5), &arm(2.5), 0.95).unwrap();
        assert!((found.control_variance / (step * step / 3.) - 1.).abs() < 1e-8);
    }
    // So is a typed one below 1e-12 of the level.
    let typed = [70_000_000_000.01, 70_000_000_000.02];
    assert!(
        welch_t_test(&typed, &[1., 2.], 0.95)
            .unwrap()
            .control_variance
            > 0.
    );
}

#[test]
fn a_change_that_is_the_same_everywhere_shows_no_error() {
    let att = |change: &dyn Fn(usize) -> f64| {
        let mut rows = Vec::new();
        for (unit, before) in OTHER.into_iter().enumerate() {
            let cohort = (unit < 6).then_some(2);
            for (period, outcome) in [(1, before), (2, before + change(unit))] {
                rows.push(StaggeredObservation {
                    unit_id: unit as u64,
                    period,
                    outcome,
                    cohort,
                });
            }
        }
        let r = callaway_santanna_att(&rows, StaggeredControlGroup::NeverTreated).unwrap();
        (r.simple_overall_att, r.group_time_effects[0].standard_error)
    };
    let [discount, _] = discounts();
    let (effect, error) = att(&|unit| discount[unit]);
    assert!(effect.abs() < 1e-13);
    // The estimate stays, and both answers say that the error is unknown.
    assert_eq!((att(&|_| 1.5), error), ((0., None), None));
}

#[test]
fn survey_means_of_one_value_have_no_spread() {
    for discount in discounts() {
        let refused = weighted_mean(&discount, Some(&MORE), 0.95).unwrap_err();
        assert_eq!(refused.kind(), ErrorKind::NotIdentified);
        assert!((refused.value().unwrap() - discount[0]).abs() < 1e-12 * discount[0].abs());
        let equal = kish_summary(&discount).unwrap();
        assert_eq!((equal.weight_cv, equal.design_effect), (0., 1.));
        let share = weighted_proportion(&[true; 12], Some(&discount), 0.95).unwrap();
        assert_eq!((share.proportion, share.se_linearized), (1., 0.));
        let ppi = |c: &[f64]| {
            let r = ppi_mean(&PpiMeanInput {
                labeled_predictions: c,
                labeled_outcomes: &c.iter().rev().copied().collect::<Vec<_>>(),
                unlabeled_predictions: c,
                confidence_level: 0.95,
            });
            r.unwrap().standard_error
        };
        assert_eq!(ppi(&discount), None);
    }
    // A value without weight takes no part.
    let mut values = discounts()[0].clone();
    let mut weights = vec![1.; 12];
    (values[3], weights[3]) = (99., 0.);
    let refused = weighted_mean(&values, Some(&weights), 0.95).unwrap_err();
    assert!((refused.value().unwrap() - values[0]).abs() < 1e-12 * values[0]);
}

#[test]
fn outcomes_and_losses_of_one_value_have_no_error() {
    let share = |c: &[f64]| -> Vec<f64> { c.iter().map(|v| v / 3.).collect() };
    for discount in discounts() {
        let policy: Vec<_> = share(&discount)
            .iter()
            .map(|&outcome| OpeObservation {
                logged_action: 1,
                policy_action: 1,
                propensity: 0.3,
                outcome,
                predicted_logged_outcome: None,
                predicted_policy_outcome: None,
            })
            .collect();
        let r = evaluate_policy_ope(&PolicyOpeInput {
            observations: &policy,
            confidence_level: Some(0.95),
        });
        assert_eq!(r.unwrap().ips_standard_error, None);
        let log: Vec<_> = (0..12)
            .map(|i| LoggedRankingObservation {
                query_id: i as u64,
                clicked: true,
                loss: discount[i],
                propensity: 0.3,
            })
            .collect();
        let r = ips_ranking_evaluation(&IpsRankingInput {
            observations: &log,
            propensity_clip_floor: None,
        });
        assert_eq!(r.unwrap().query_standard_error, None);
    }
}

#[test]
fn a_market_that_never_changes_follows_no_other() {
    for discount in discounts() {
        let fit = |c: &[f64]| {
            time_based_regression(&TimeBasedRegressionInput {
                pre_control: &OTHER[..8],
                pre_treated: &c[..8],
                post_control: &OTHER[8..],
                post_treated: &MORE[8..],
                confidence_level: 0.9,
                incremental_cost: None,
            })
            .unwrap()
        };
        let (found, typed) = (fit(&discount), fit(&[1.5; 12]));
        assert_eq!((found.slope, found.residual_std), (0., 0.));
        assert_eq!((typed.slope, typed.residual_std), (0., 0.));
    }
}
