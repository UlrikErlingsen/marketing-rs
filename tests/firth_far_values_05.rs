// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! One value far from the others gives the penalized likelihood of `fit_firth` several maxima. The reported one is held
//! against a search over a grid that knows nothing of the crate's search and uses its own objective.
use marketing::logistic::{Prepared, firth_profile_lr, fit_firth};

/// `ell(beta) + 0.5 ln det(X' W X)`, straight from the definition.
fn objective(design: &[Vec<f64>], y: &[bool], beta: &[f64]) -> f64 {
    let k = beta.len();
    let mut value = 0.0;
    let mut information = vec![vec![0.0; k]; k];
    for (row, &y) in design.iter().zip(y) {
        let eta: f64 = row.iter().zip(beta).map(|(x, b)| x * b).sum();
        let against = if y { -eta } else { eta };
        value -= against.max(0.0) + (-against.abs()).exp().ln_1p();
        let tail = (-eta.abs()).exp();
        let weight = tail / ((1.0 + tail) * (1.0 + tail));
        for i in 0..k {
            for j in 0..k {
                information[i][j] += weight * row[i] * row[j];
            }
        }
    }
    // Elimination without exchanges: the matrix is positive definite.
    for i in 0..k {
        let pivot = information[i][i];
        if pivot <= 0.0 || pivot.is_nan() {
            return f64::NEG_INFINITY;
        }
        value += 0.5 * pivot.ln();
        for r in i + 1..k {
            let share = information[r][i] / pivot;
            for c in i..k {
                information[r][c] -= share * information[i][c];
            }
        }
    }
    value
}

/// The best value over a level at `centre` and a slope: a grid, then steps that halve around its ten best points.
fn searched(centre: f64, value: &dyn Fn(f64, f64) -> f64) -> f64 {
    let at = |level: f64, slope: f64| value(level - slope * centre, slope);
    let mut points = Vec::new();
    for l in -20..=20 {
        for s in -40..=40_i32 {
            let slope = f64::from(s.signum()) * 10f64.powf(f64::from(s.abs()) / 10.0 - 3.0);
            let level = f64::from(l) / 3.0;
            points.push((at(level, slope), level, slope));
        }
    }
    points.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut best = f64::NEG_INFINITY;
    for &(mut value, mut level, mut slope) in &points[..10] {
        let mut step = 0.3;
        while step > 1e-6 {
            let size = step * (slope.abs() + 1e-4);
            let next = [
                (level + step, slope),
                (level - step, slope),
                (level, slope + size),
                (level, slope - size),
            ]
            .map(|(l, s)| (at(l, s), l, s));
            let better = next.into_iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
            if better.0 > value {
                (value, level, slope) = better;
            } else {
                step *= 0.5;
            }
        }
        best = best.max(value);
    }
    best
}

fn prepared(design: &[Vec<f64>], y: &[bool]) -> Prepared {
    let terms = (0..design[0].len()).map(|j| format!("x{j}")).collect();
    Prepared::from_design(design.to_vec(), terms, y.to_vec()).unwrap()
}

/// Forty visitors with none or two visits, and one who bought and came 51, 71 or 101 times.
#[test]
fn one_frequent_visitor_does_not_hide_the_others() {
    for far in [50.0, 70.0, 100.0] {
        let mut design = Vec::new();
        let mut y = Vec::new();
        for (x, visitors, buyers) in [(-1.0, 20, 2), (1.0, 20, 18), (far, 1, 1)] {
            for i in 0..visitors {
                design.push(vec![1.0, x]);
                y.push(i < buyers);
            }
        }
        let data = prepared(&design, &y);
        let fit = fit_firth(&data).unwrap();
        // The slope of the forty alone, `ln(18.5 / 2.5)`, is better than what a search from zero stops at.
        let forty = objective(&design, &y, &[0.0, (18.5_f64 / 2.5).ln()]);
        assert!(
            fit.penalized_log_likelihood >= forty,
            "{far}: {}",
            fit.penalized_log_likelihood
        );
        let test = firth_profile_lr(&data, &fit, 1).unwrap();
        let share = (21.0_f64 + 1.0) / (41.0 + 2.0);
        let null = objective(&design, &y, &[(share / (1.0 - share)).ln(), 0.0]);
        assert!((test.constrained_penalized_log_likelihood - null).abs() < 1e-9);
        assert!(test.statistic >= 2.0 * (forty - null) - 1e-9);
        assert!(test.p_value < 1e-5);
    }
}

#[test]
fn the_best_maximum_is_found_next_to_a_far_value() {
    let mut state = 20_261_226_u64;
    let mut rate = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut hidden = 0;
    for case in 0..60 {
        let n = 20 + (rate() * 40.0) as usize;
        let slope = [0.4, 1.5, 3.0][case % 3];
        let mut design = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let x = if case % 2 == 0 {
                (rate() * 3.0).floor()
            } else {
                3.0 * rate()
            };
            y.push(rate() < 1.0 / (1.0 + (slope * (1.5 - x)).exp()));
            design.push(vec![1.0, x]);
        }
        design[0][1] = 10f64.powf(1.0 + 1.3 * rate()) * if rate() < 0.3 { -1.0 } else { 1.0 };
        // Half of the far values say what the others say.
        if case % 4 < 2 {
            y[0] = design[0][1] > 0.0;
        }
        if y.iter().all(|&v| v == y[0]) {
            continue;
        }
        let data = prepared(&design, &y);
        let fit = fit_firth(&data).unwrap();
        let own: Vec<f64> = fit.coefficients.iter().map(|c| c.coefficient).collect();
        let reported = fit.penalized_log_likelihood;
        assert!((reported - objective(&design, &y, &own)).abs() < 1e-7 * (1.0 + reported.abs()));
        let best = searched(1.5, &|a, b| objective(&design, &y, &[a, b]));
        assert!(
            reported >= best - 1e-6,
            "case {case}: {reported} and {best}"
        );

        // The slope left out has a closed form, and the level left out one free number.
        let tests = [0, 1].map(|term| firth_profile_lr(&data, &fit, term).unwrap());
        for test in &tests {
            assert!(test.constrained_penalized_log_likelihood <= reported + 1e-7);
        }
        let ones = y.iter().filter(|&&v| v).count() as f64;
        let share = (ones + 1.0) / (n as f64 + 2.0);
        let null = objective(&design, &y, &[(share / (1.0 - share)).ln(), 0.0]);
        assert!((tests[1].constrained_penalized_log_likelihood - null).abs() < 1e-7);
        let through_zero = searched(0.0, &|a, b| objective(&design, &y, &[a * 1e-300, b]));
        assert!(tests[0].constrained_penalized_log_likelihood >= through_zero - 1e-6);

        // A second predictor, left out again: the penalty keeps it.
        let wide: Vec<Vec<f64>> = (design.iter())
            .map(|r| vec![1.0, r[1], rate() - 0.5])
            .collect();
        if case % 5 == 0 {
            let data = prepared(&wide, &y);
            let fit = fit_firth(&data).unwrap();
            let test = firth_profile_lr(&data, &fit, 2).unwrap();
            let best = searched(1.5, &|a, b| objective(&wide, &y, &[a, b, 0.0]));
            assert!(
                test.constrained_penalized_log_likelihood >= best - 1e-6,
                "case {case}"
            );
            assert!(
                test.constrained_penalized_log_likelihood <= fit.penalized_log_likelihood + 1e-7
            );
        }
        // How often the far value makes a second maximum near a slope of zero.
        let near = design[0][1].abs().recip();
        let flat = objective(&design, &y, &[own[0] + own[1] * 1.5, 0.0]);
        hidden += usize::from(own[1].abs() > 10.0 * near && reported > flat + 2.0);
    }
    assert!(
        hidden >= 10,
        "{hidden} cases with the best maximum away from zero"
    );
}

/// Two or three predictors, some of them related, with one far value in one of them or in all. The search that the fit is
/// held against walks from twenty places and only knows the objective.
#[test]
fn the_best_maximum_is_found_with_several_predictors() {
    let mut state = 4_051_226_u64;
    let mut rate = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut away = 0;
    for case in 0..CASES {
        let k = 3 + case % 2;
        let n = 25 + (rate() * 35.0) as usize;
        let slopes: Vec<f64> = (1..k).map(|_| 5.0 * rate() - 2.5).collect();
        let mut design = Vec::new();
        let mut y = Vec::new();
        for _ in 0..n {
            let shared = rate() - 0.5;
            let mut row = vec![1.0];
            row.extend((1..k).map(|_| 2.0 * (rate() - 0.5) + shared));
            let eta: f64 = row[1..].iter().zip(&slopes).map(|(x, b)| x * b).sum();
            y.push(rate() < 1.0 / (1.0 + (-eta).exp()));
            design.push(row);
        }
        let far = 10f64.powf(1.0 + rate());
        for (j, value) in design[0].iter_mut().enumerate().skip(1) {
            if j == 1 || case % 3 == 0 {
                *value = far * (rate() + 0.5) * if rate() < 0.5 { -1.0 } else { 1.0 };
            }
        }
        if y.iter().all(|&v| v == y[0]) {
            continue;
        }
        let fit = fit_firth(&prepared(&design, &y)).unwrap();
        let mut best = f64::NEG_INFINITY;
        let mut place = Vec::new();
        for start in 0..20 {
            let mut at: Vec<f64> = (0..k).map(|_| 8.0 * (rate() - 0.5)).collect();
            if start % 2 == 0 {
                // Beside the plane on which the far row has a chance of one half.
                let rest: f64 = (2..k).map(|j| design[0][j] * at[j]).sum();
                at[1] = -(at[0] + rest) / design[0][1];
            }
            let mut value = objective(&design, &y, &at);
            let mut step = 1.0;
            while step > 1e-3 {
                let mut moved = false;
                for j in 0..k {
                    for size in [step, -step] {
                        let mut next = at.clone();
                        next[j] += size;
                        let found = objective(&design, &y, &next);
                        if found > value {
                            (value, at, moved) = (found, next, true);
                        }
                    }
                }
                if !moved {
                    step *= 0.5;
                }
            }
            if value > best {
                (best, place) = (value, at);
            }
        }
        let reported = fit.penalized_log_likelihood;
        assert!(
            reported >= best - 1e-6,
            "case {case}: {reported} and {best} at {place:?}"
        );
        let own: Vec<f64> = fit.coefficients.iter().map(|c| c.coefficient).collect();
        let eta: f64 = design[0].iter().zip(&own).map(|(x, b)| x * b).sum();
        away += usize::from(eta.abs() > 5.0);
    }
    assert!(away >= CASES / 10, "{away} fits beyond the far row's ridge");
}

const CASES: usize = 40;

/// `failures` visitors without a visit who did not buy, `buyers` with one visit to each of two places, and one buyer who
/// came `far` times to the one place and one who came as often to the other.
fn two_far_buyers(failures: usize, buyers: usize, far: f64) -> (Vec<Vec<f64>>, Vec<bool>) {
    let mut design = vec![vec![1.0, 0.0, 0.0]; failures];
    design.extend(vec![vec![1.0, 1.0, 1.0]; buyers]);
    design.extend([vec![1.0, far, 0.0], vec![1.0, 0.0, far]]);
    let y = (0..design.len()).map(|i| i >= failures).collect();
    (design, y)
}

/// Two equal far values leave a point without slope where the two places count alike. It is no maximum: one place more
/// and the other less is better.
#[test]
fn two_equal_far_values_do_not_end_the_search_between_two_maxima() {
    // Each bound is the value at a point given with the case, or below it.
    for (failures, buyers, far, at_least) in [
        (1, 5, 3.0, -2.053_535),
        (1, 4, 4.0, -1.799_370_937),
        (2, 5, 6.0, -1.254_318),
    ] {
        let (design, y) = two_far_buyers(failures, buyers, far);
        let data = prepared(&design, &y);
        let fit = fit_firth(&data).unwrap();
        let own: Vec<f64> = fit.coefficients.iter().map(|c| c.coefficient).collect();
        assert!(
            fit.penalized_log_likelihood >= at_least,
            "{failures} {buyers} {far}: {}",
            fit.penalized_log_likelihood
        );
        assert!(
            (fit.penalized_log_likelihood - objective(&design, &y, &own)).abs() < 1e-9
                && (own[1] - own[2]).abs() > 0.1,
            "{own:?}"
        );
        // A small step in any direction goes down.
        for axis in 0..13 {
            let step: Vec<f64> = (0..3)
                .map(|j| f64::from((axis / 3_i32.pow(j)) % 3 - 1))
                .collect();
            for side in [1e-3, -1e-3] {
                let at: Vec<f64> = own.iter().zip(&step).map(|(b, s)| b + side * s).collect();
                assert!(objective(&design, &y, &at) < fit.penalized_log_likelihood);
            }
        }
        for term in 0..3 {
            firth_profile_lr(&data, &fit, term).unwrap();
        }
    }
}

/// The best value was bracketed with rational arithmetic: the determinant is a sum of products of the chances, each
/// bounded on 32 by 32 intervals of the chances at (0, 0) and (1, 1).
#[test]
fn tests_next_to_two_far_values_lie_in_their_proven_intervals() {
    let (design, y) = two_far_buyers(4, 4, 6.0);
    let fit = fit_firth(&prepared(&design, &y)).unwrap();
    let p = fit.penalized_lr_p_value.unwrap();
    assert!(p > 0.04364 && p < 0.04386, "{p}");

    // A flag on one of three who did not buy tells next to nothing.
    let mut design = vec![vec![1.0, 0.0, 0.0, 0.0]; 3];
    design[0][3] = 1.0;
    design.extend(vec![vec![1.0, 1.0, 1.0, 0.0]; 8]);
    design.extend([vec![1.0, 8.0, 0.0, 0.0], vec![1.0, 0.0, 8.0, 0.0]]);
    let mut y: Vec<bool> = (0..13).map(|i| i >= 3).collect();
    for _ in 0..2 {
        let data = prepared(&design, &y);
        let test = firth_profile_lr(&data, &fit_firth(&data).unwrap(), 3).unwrap();
        assert!(test.p_value > 0.8202 && test.p_value < 0.8211, "{test:?}");
        design.reverse();
        y.reverse();
    }
}

#[test]
fn far_values_give_the_same_test_in_every_unit_and_order() {
    let (design, y) = two_far_buyers(4, 5, 8.0);
    let expected = fit_firth(&prepared(&design, &y)).unwrap();
    let expected = expected.penalized_lr_p_value.unwrap();
    assert!(expected < 0.05, "{expected}");
    for unit in [1.0, 0.01, 100.0, 1000.0] {
        let mut design: Vec<Vec<f64>> = (design.iter())
            .map(|r| vec![1.0, unit * r[1], unit * r[2]])
            .collect();
        let mut y = y.clone();
        for _ in 0..2 {
            let p = fit_firth(&prepared(&design, &y))
                .unwrap()
                .penalized_lr_p_value;
            assert!((p.unwrap() - expected).abs() < 1e-9, "{unit}: {p:?}");
            design.reverse();
            y.reverse();
        }
    }
}

/// A dummy that is 1 in a few rows leaves one of them undecided, and which one it is can make a maximum of its own.
/// Each row reads `count x predictors`, then `+` for a buyer or `-`. The points come from another search, for the fit or for the
/// test of one term.
#[test]
fn the_undecided_row_of_a_rare_dummy_is_the_best_one() {
    type Points = Vec<(Option<usize>, Vec<f64>)>;
    let sets: [(&str, Points); 3] = [
        (
            "9x0,0,0,0,0+ 0,0,0,0,1+ 2x0,0,0,1,0+ 0,0,1,0,0+ 10x1,0,0,0,0+ 1,0,1,0,0+ 2x1,1,0,0,0- 1,1,0,1,0- 9x2,0,0,0,0- 5x3,0,0,0,0- 2x3,0,0,0,1- 3,1,0,0,0- 2x4,0,0,0,0- 3x4,0,0,1,0- 2x5,0,0,0,0-",
            vec![(
                Some(5),
                vec![6.0062, -3.9059, -3.6884, -1.0196, -4.3606, 0.0000],
            )],
        ),
        (
            "0,0,0,1- 3x0,0,1,0- 2x0,0,1,1- 2x1,0,0,0- 2x1,0,0,1- 3x1,0,1,1- 2x2,0,0,0+ 4x2,0,0,1+ 2,0,1,0- 3,0,0,1+ 3,1,1,0+ 4,0,0,0+ 4,0,0,1+ 4,0,1,0+ 4,0,1,1+ 30,0,0,0+ 80,0,1,0+",
            vec![
                (None, vec![-5.9777, 4.0294, 3.7481, -8.7601, 0.1864]),
                (Some(4), vec![-5.9044, 4.0562, 3.6887, -8.8543, 0.0000]),
            ],
        ),
        (
            "10x0,0,0,0- 0,0,0,1- 0,0,1,0+ 13x1,0,0,0- 1,0,0,1- 1,1,0,0- 12x2,0,0,0+ 3x2,0,0,1- 3x2,0,1,0+ 2,0,1,1+ 3x3,0,0,0+ 3,1,0,1+ 2x4,0,0,0+ 5,0,1,0+ 30,0,0,0+",
            vec![(None, vec![-9.7320, 6.4658, 2.4084, 10.5691, -11.2158])],
        ),
    ];
    for (rows, points) in sets {
        let mut design = Vec::new();
        let mut y = Vec::new();
        for row in rows.split_whitespace() {
            let (count, row) = row.split_once('x').unwrap_or(("1", row));
            let (x, bought) = row.split_at(row.len() - 1);
            for _ in 0..count.parse().unwrap() {
                let x = x.split(',').map(|v| v.parse::<f64>().unwrap());
                design.push(std::iter::once(1.0).chain(x).collect());
                y.push(bought == "+");
            }
        }
        for _ in 0..2 {
            let data = prepared(&design, &y);
            let fit = fit_firth(&data).unwrap();
            for (term, point) in &points {
                let found = match *term {
                    None => fit.penalized_log_likelihood,
                    Some(term) => {
                        let test = firth_profile_lr(&data, &fit, term).unwrap();
                        test.constrained_penalized_log_likelihood
                    }
                };
                let known = objective(&design, &y, point);
                assert!(
                    found >= known - 1e-6,
                    "{rows} {term:?}: {found} and {known}"
                );
            }
            design.reverse();
            y.reverse();
        }
    }
}
