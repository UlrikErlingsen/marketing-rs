// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Two predictors that say the same on paper have no slopes of their own. Typed with decimals they are only nearly
//! collinear as stored, the more so the higher their level is beside their spread. Every fit has to refuse them at
//! every level. Two predictors at the same levels that do differ get an answer. One predictor that is the sum of two
//! others is refused beside them, although every pair differs, until one row breaks the sum.

use marketing::discrete_choice::{ChoiceAlternative, ChoiceTask, fit_conditional_logit};
use marketing::driver::{driver_regression, johnson_relative_weights, shapley_r_squared};
use marketing::logistic::{self, Column, Data};
use marketing::panel::{PanelData, PanelObservation, fixed_effects, pooled_ols, random_effects};
use marketing::positioning::fit_preference_vectors;
use marketing::pricing::{CrossDemandInput, cross_price_elasticity, linear_cross_demand_fit};
use marketing::reach::{MciPeriod, fit_huff, fit_mci};
use marketing::{Error, measure};
use std::collections::BTreeMap;

struct Draw(u64);
impl Draw {
    fn below(&mut self, n: u64) -> i64 {
        self.0 = (self.0.wrapping_mul(6_364_136_223_846_793_005))
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % n) as i64
    }
}

type Outcome = (&'static str, Result<(), Error>);

/// Each fit with the two or three predictors `x`. The factor analysis searches long, so one turn in four asks it.
fn fits(
    turn: usize,
    x: &[Vec<f64>],
    y: &[f64],
    yes: &[Option<bool>],
    counts: &[f64],
) -> Vec<Outcome> {
    let column = |j: usize| -> Vec<f64> { x.iter().map(|row| row[j]).collect() };
    let columns: Vec<Vec<f64>> = (0..x[0].len()).map(column).collect();
    let row = |(i, (x, &y)): (usize, (&Vec<f64>, &f64))| PanelObservation {
        entity_id: i % 5,
        y,
        x: x.clone(),
    };
    let data = PanelData::new(x.iter().zip(y).enumerate().map(row).collect()).unwrap();
    let demand = CrossDemandInput {
        prices: &columns.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        quantities: &vec![y; columns.len()],
    };
    let given: Vec<Vec<_>> = (columns.iter())
        .map(|c| c.iter().copied().map(Some).collect())
        .collect();
    let named: Vec<_> = (["a", "b", "c"].iter().zip(&given))
        .map(|(name, given)| Column {
            name,
            data: Data::Numeric(given),
        })
        .collect();
    let design = logistic::prepare(&named, yes);
    let alternative = |(x, &chosen_count): (&Vec<f64>, &f64)| ChoiceAlternative {
        features: x.clone(),
        chosen_count,
    };
    let rows: Vec<_> = x.iter().zip(counts).map(alternative).collect();
    let tasks: Vec<_> = (rows.as_chunks::<2>().0.iter())
        .map(|pair| ChoiceTask {
            alternatives: pair.to_vec(),
        })
        .collect();
    let items: Vec<_> = (x.iter().zip(y))
        .map(|(x, &y)| [&x[..], &[y]].concat())
        .collect();
    let mut outcomes = vec![
        (
            "fit_preference_vectors",
            fit_preference_vectors(x, &[y]).map(drop),
        ),
        ("pooled_ols", pooled_ols(&data).map(drop)),
        ("fixed_effects", fixed_effects(&data).map(drop)),
        ("random_effects", random_effects(&data).map(drop)),
        ("driver_regression", driver_regression(x, y).map(drop)),
        (
            "johnson_relative_weights",
            johnson_relative_weights(x, y).map(drop),
        ),
        ("shapley_r_squared", shapley_r_squared(x, y).map(drop)),
        (
            "linear_cross_demand_fit",
            linear_cross_demand_fit(&demand).map(drop),
        ),
        (
            "logistic::fit",
            design
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|d| logistic::fit(d).map(drop)),
        ),
        (
            "fit_firth",
            design
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|d| logistic::fit_firth(d).map(drop)),
        ),
        (
            "fit_conditional_logit",
            fit_conditional_logit(&tasks).map(drop),
        ),
        (
            "factor_adequacy",
            measure::factor_adequacy(&items).map(drop),
        ),
    ];
    if turn.is_multiple_of(4) {
        let config = measure::EfaConfig::default();
        let factors = measure::exploratory_factor_analysis(&items, &config);
        outcomes.push(("exploratory_factor_analysis", factors.map(drop)));
    }
    outcomes
}

/// The fits on logarithms: there one predictor is a multiple of the other.
fn log_fits(x: &[Vec<f64>], y: &[f64]) -> Vec<Outcome> {
    let shares = |y: &[f64]| -> Vec<f64> { y.iter().map(|v| v / y.iter().sum::<f64>()).collect() };
    let periods: Vec<_> = (x.as_chunks::<3>().0.iter())
        .zip(y.as_chunks::<3>().0)
        .map(|(x, y)| MciPeriod::new(shares(y), x.to_vec()))
        .collect();
    let quantities: Vec<_> = y.iter().map(|&v| [v, v]).collect();
    // Four stores. The second predictor holds the distances from the first origin.
    let sizes: Vec<f64> = x[..4].iter().map(|row| row[0]).collect();
    let distances: Vec<Vec<f64>> = (1..4)
        .map(|i| x[..4].iter().map(|row| f64::from(i) * row[1]).collect())
        .collect();
    let visits: Vec<_> = (y.as_chunks::<4>().0[..3].iter())
        .map(|y| shares(y))
        .collect();
    vec![
        (
            "cross_price_elasticity",
            cross_price_elasticity(x, &quantities).map(drop),
        ),
        ("fit_mci", fit_mci(&periods).map(drop)),
        ("fit_huff", fit_huff(&sizes, &distances, &visits).map(drop)),
    ]
}

/// Fails when a fit answers predictors that say the same at this level, and counts the answers to others.
fn at_level(level: i64) -> BTreeMap<&'static str, i32> {
    let mut g = Draw(11 + level as u64);
    let mut answers = BTreeMap::new();
    for turn in 0..200 {
        let n = 12 + g.below(8) as usize;
        // In cents, and at least one millionth of the level apart.
        let step = [1, 7, 25, 100][g.below(4) as usize].max(level / 10_000);
        let slope = 1 + g.below(3);
        let mut first: Vec<i64> = (0..n).map(|_| g.below(9) * step).collect();
        (first[0], first[1]) = (0, step);
        let money = |cents: i64| (100 * level + cents) as f64 / 100.;
        let y: Vec<f64> = (0..n).map(|_| 20. + g.below(100) as f64 / 10.).collect();
        let yes: Vec<_> = (0..n).map(|_| Some(g.below(2) == 0)).collect();
        let counts: Vec<f64> = (0..n).map(|_| 1. + g.below(9) as f64).collect();
        let same: Vec<_> = (first.iter())
            .map(|&v| vec![money(v), money(slope * v + 35)])
            .collect();
        for (name, result) in fits(turn, &same, &y, &yes, &counts) {
            assert!(result.is_err(), "{name} answered at {level}: {same:?}");
        }
        let other: Vec<_> = (first.iter())
            .map(|&v| vec![money(v), money(g.below(9) * step)])
            .collect();
        // Every number above zero.
        let price = |cents: i64| (100 * level + step + cents) as f64 / 100.;
        let multiple = |&v: &i64| vec![price(v), (slope * (100 * level + step + v)) as f64 / 100.];
        let same: Vec<_> = first.iter().map(multiple).collect();
        for (name, result) in log_fits(&same, &y) {
            assert!(result.is_err(), "{name} answered at {level}: {same:?}");
        }
        let mut free = |&v: &i64| vec![price(v), price(g.below(9) * step)];
        let free: Vec<_> = first.iter().map(&mut free).collect();
        let answered = fits(turn, &other, &y, &yes, &counts);
        for (name, result) in answered.into_iter().chain(log_fits(&free, &y)) {
            *answers.entry(name).or_insert(0) += i32::from(result.is_ok());
        }
    }
    answers
}

#[test]
fn predictors_that_say_the_same_are_refused_at_every_level() {
    let levels = [0, 1, 100, 1_000, 10_000, 100_000, 1_000_000, 100_000_000];
    let mut answers = BTreeMap::new();
    // The levels at the same time, because the factor analysis searches long.
    std::thread::scope(|scope| {
        let each = levels.map(|level| scope.spawn(move || at_level(level)));
        for (name, count) in each.into_iter().flat_map(|level| level.join().unwrap()) {
            *answers.entry(name).or_insert(0) += count;
        }
    });
    println!("{answers:?}");
    // The preference vectors of coordinates that differ are never refused.
    assert_eq!(answers["fit_preference_vectors"], 1_600);
}

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

fn in_order(rows: &[Vec<f64>], order: [usize; 3]) -> Vec<Vec<f64>> {
    (rows.iter())
        .map(|row| order.iter().map(|&j| row[j]).collect())
        .collect()
}

#[test]
fn a_sum_of_two_predictors_is_refused_beside_them() {
    let mut g = Draw(12);
    let mut answers = BTreeMap::new();
    for turn in 0..300 {
        let n = 12 + g.below(8) as usize;
        // The first two are nearly the same, and the third is what they differ by.
        let step = [10, 1_000, 100_000][turn % 3];
        let base = [0, 5, 1_000_000][g.below(3) as usize];
        let whole: Vec<[i64; 2]> = (0..n as i64)
            .map(|i| [base + i * step, g.below(2)])
            .collect();
        let y: Vec<f64> = (0..n).map(|_| 20. + g.below(100) as f64 / 10.).collect();
        let yes: Vec<_> = (0..n).map(|_| Some(g.below(2) == 0)).collect();
        let counts: Vec<f64> = (0..n).map(|_| 1. + g.below(9) as f64).collect();
        let rows = |with: i64| -> Vec<Vec<f64>> {
            (whole.iter().enumerate())
                .map(|(i, &[a, b])| {
                    // With a part of its own in one row, the sum is no sum any more.
                    let sum = a + b + if i == 3 { with } else { 0 };
                    [a, sum, b].iter().map(|&v| v as f64).collect()
                })
                .collect()
        };
        let sum = rows(0);
        for order in ORDERS {
            let x = in_order(&sum, order);
            for (name, result) in fits(turn, &x, &y, &yes, &counts) {
                assert!(result.is_err(), "{name} answered in order {order:?}: {x:?}");
            }
        }
        for (name, result) in fits(turn, &rows(1), &y, &yes, &counts) {
            *answers.entry(name).or_insert(0) += i32::from(result.is_ok());
        }
    }
    println!("{answers:?}");
    assert!(answers["fit_preference_vectors"] >= 290);
}

#[test]
fn preference_vectors_see_a_sum_in_every_order_and_over_many_rows() {
    let brands = [
        ([5., 5., 0.], 1.),
        ([1_005., 1_006., 1.], 4.),
        ([2_005., 2_006., 1.], 5.),
        ([3_005., 3_005., 0.], 4.),
        ([4_005., 4_006., 1.], 3.),
        ([5_005., 5_006., 1.], 6.),
    ];
    // Every order of the six rows.
    for code in 0..720_usize {
        let mut left: Vec<usize> = (0..6).collect();
        let mut code = code;
        let mut rows = Vec::new();
        while !left.is_empty() {
            rows.push(left.remove(code % left.len()));
            code /= left.len() + 1;
        }
        let x: Vec<Vec<f64>> = rows.iter().map(|&i| brands[i].0.to_vec()).collect();
        let y: Vec<f64> = rows.iter().map(|&i| brands[i].1).collect();
        for order in ORDERS {
            let result = fit_preference_vectors(&in_order(&x, order), &[&y]);
            assert!(result.is_err(), "{rows:?}, {order:?}");
        }
    }
    for n in [5_000, 16_384, 100_000] {
        let y: Vec<f64> = (0..n).map(|i| f64::from(1 + i % 5)).collect();
        let two = |i: i32| vec![f64::from(i % 2), f64::from(7 + 3 * (i % 2))];
        assert!(fit_preference_vectors(&(0..n).map(two).collect::<Vec<_>>(), &[&y]).is_err());
        let three = |i: i32| [i % 7, 1_000 + i % 11, 3 * (i % 7) - 2 * (i % 11)];
        let x: Vec<Vec<f64>> = (0..n).map(|i| three(i).map(f64::from).to_vec()).collect();
        for order in ORDERS {
            let result = fit_preference_vectors(&in_order(&x, order), &[&y]);
            assert!(result.is_err(), "{n}, {order:?}");
        }
    }
}

#[test]
fn preference_vectors_keep_a_real_cent_beside_a_billion() {
    let cents: [[i64; 2]; 8] = [
        [100_000_000_000, 500],
        [100_000_000_000, 501],
        [100_000_100_001, 1_000_510],
        [100_000_200_001, 2_000_510],
        [100_000_300_001, 3_000_510],
        [100_000_400_001, 4_000_510],
        [100_000_500_001, 5_000_510],
        [100_000_600_001, 6_000_510],
    ];
    let y = [1., 4., 2., 3., 4., 5., 6., 7.];
    let slopes = |unit: f64, less: i64, swap: bool| {
        let x: Vec<[f64; 2]> = (cents.iter())
            .map(|&[a, b]| [(a - less) as f64 / unit, b as f64 / unit])
            .map(|[a, b]| if swap { [b, a] } else { [a, b] })
            .collect();
        let fit = fit_preference_vectors(&x, &[&y]).unwrap();
        let b = &fit.vectors[0].coefficients;
        if swap { [b[1], b[0]] } else { [b[0], b[1]] }.map(|b| b / unit)
    };
    // From the whole cents, in exact fractions.
    let expected = [-30.000_043_571_324_49, 3.000_005_357_131_377_6];
    for (unit, less) in [
        (1., 0),
        (1., 100_000_000_000),
        (100., 100_000_000_000),
        (100., 0),
    ] {
        for swap in [false, true] {
            let got = slopes(unit, less, swap);
            for (got, expected) in got.iter().zip(expected) {
                // Typed dollars count as they are on paper, so the unit changes nothing.
                assert!(
                    (got / expected - 1.).abs() < 1e-13,
                    "{unit} {less} {swap}: {got} {expected}"
                );
            }
        }
    }
}

/// 1, 1 and many rows of three predictors of which the third is the sum of the others. A running mean of the many equal
/// rows collects the rounding of each. With `more`, other points on the same plane stand between them.
fn long_run(n: usize, more: bool) -> Vec<Vec<f64>> {
    let mut rows = vec![vec![90., 100., 190.]; n];
    rows[0] = vec![0., 0., 0.];
    rows[1] = vec![100., 100., 200.];
    if more {
        rows[2..].iter_mut().step_by(200).for_each(|row| {
            *row = vec![90., 99., 189.];
        });
    }
    rows
}

#[test]
fn a_sum_is_refused_beside_long_runs_of_one_row() {
    let n = 4_000;
    let y: Vec<f64> = (0..n).map(|i| f64::from(1 + i % 7)).collect();
    let yes: Vec<_> = (0..n).map(|i| Some(i % 3 == 0)).collect();
    for more in [false, true] {
        let mut x = long_run(n as usize, more);
        for _ in 0..2 {
            for (name, result) in fits(0, &x, &y, &yes, &y) {
                assert!(result.is_err(), "{name} answered, {more}");
            }
            x.reverse();
        }
    }
    let n = 200_000;
    let y: Vec<f64> = (0..n).map(|i| f64::from(1 + i % 7)).collect();
    let mut x = long_run(n as usize, true);
    for order in ORDERS {
        assert!(fit_preference_vectors(&in_order(&x, order), &[&y]).is_err());
        x.reverse();
    }
}

/// The slopes for predictors given in an order, back in the order of the columns, and the intercept.
fn preference(x: &[Vec<f64>], y: &[f64], order: [usize; 3]) -> ([f64; 3], f64) {
    let fit = fit_preference_vectors(&in_order(x, order), &[y]).unwrap();
    let vector = &fit.vectors[0];
    let mut slopes = [0.; 3];
    (order.iter().zip(&vector.coefficients)).for_each(|(&j, &slope)| slopes[j] = slope);
    (slopes, vector.intercept)
}

#[test]
fn rounding_in_one_predictor_says_nothing_about_the_others() {
    let n = 4_096;
    let is = |i: i32, at: i32| f64::from(i32::from(i == at));
    let y: Vec<f64> = (0..n)
        .map(|i| f64::from(1 + i % 2) + 3. * is(i, 3) + is(i, 2))
        .collect();
    // The third predictor has a level of 9,000 and a step of a cent, in dollars, in cents, and worked out with a
    // factor, so that it carries rounding of its own.
    type Third = (fn(f64) -> f64, f64);
    let third: [Third; 3] = [
        (|cents| cents / 100., 100.),
        (|cents| cents, 1.),
        (|cents| cents / 100. * 1.1, 100. / 1.1),
    ];
    for (third, slope) in third {
        let row = |i: i32| {
            let x = f64::from(900_000 * (i % 2));
            vec![x, x + is(i, 3), third(899_999. + is(i, 2))]
        };
        let x: Vec<Vec<f64>> = (0..n).map(row).collect();
        for order in ORDERS {
            let (got, _) = preference(&x, &y, order);
            // From the whole numbers, in exact fractions.
            for (got, expected) in got.iter().zip([1. / 900_000. - 3., 3., slope]) {
                assert!((got / expected - 1.).abs() < 1e-9, "{order:?}: {got}");
            }
        }
    }
    let x = [
        [0., 0., 1_000_000_000.],
        [100_000., 100_000., 1_000_000_000.],
        [0., 1., 1_000_000_000.],
        [0., 0., 1_000_000_000.01],
    ];
    for order in ORDERS {
        let (slopes, _) = preference(&x.map(Vec::from), &[1., 2., 3., 4.], order);
        assert_eq!(slopes, [0.000_01 - 2., 2., 300.]);
    }
}

#[test]
fn preference_vectors_are_exact_over_many_rows() {
    // One row beside two long runs: the line through (0, 0; 2) and (1800, 1800; 6), and 1 at (1, 0).
    let mut rows = vec![([1., 0.], 1.)];
    rows.extend(vec![([0., 0.], 2.); 225_000]);
    rows.extend(vec![([1_800., 1_800.], 6.); 224_999]);
    for _ in 0..2 {
        let (x, y): (Vec<_>, Vec<_>) = rows.iter().copied().unzip();
        let fit = fit_preference_vectors(&x, &[y]).unwrap();
        assert_eq!(fit.vectors[0].coefficients, [-1., 1. + 4. / 1_800.]);
        assert_eq!(fit.vectors[0].intercept, 2.);
        assert_eq!(fit.predict_positions(&[[1., 0.]]).unwrap(), [[1.]]);
        rows.reverse();
    }
}
