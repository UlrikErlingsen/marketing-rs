// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the quadrature rule of a beta law over its log odds (`src/bgnbd_complaints/log_odds_rule.rs`). They
//! use what is known of every beta law: its weights add to one and its mean is `p / (p + q)`. The crate's repository
//! includes this file into the module only when `tests/support` exists, so the published package builds without it.
use super::*;

const SHAPES: [f64; 20] = [
    1e-90, 1e-18, 1e-10, 1e-4, 0.01, 0.05, 0.5, 1.0, 2.2, 5.0, 20.0, 50.0, 100.0, 300.0, 1e3, 1e5,
    1e8, 1e12, 1e60, 1e200,
];

fn steepness(left: f64, right: f64, z: f64) -> Steepness {
    let fall = left.max(right) * z.ln_1p();
    Steepness {
        left,
        right,
        z,
        fall,
    }
}

/// The largest relative error of the two means, which no step of the rule uses.
fn error_of_means(p: f64, q: f64, rule: &Rule) -> f64 {
    let mean =
        |points: &[f64]| -> f64 { points.iter().zip(&rule.weights).map(|(x, w)| x * w).sum() };
    let low = mean(&rule.x) * (1.0 + q / p) - 1.0;
    let high = mean(&rule.rest) * (1.0 + p / q) - 1.0;
    low.abs().max(high.abs())
}

#[test]
fn every_law_keeps_its_weight_and_both_means() {
    let functions = [
        (steepness(3.5, 3.5, 28.0), 43.0),
        (steepness(3.5, 3.5, 1e6), 55.0),
        (steepness(250.0, 250.0, 100.0), 48.0),
        (steepness(300.0, 0.0, 3.0), 783.0),
        (steepness(3.5, 3.5, 1e4), 783.0),
    ];
    for p in SHAPES {
        for q in SHAPES {
            for (f, least) in functions {
                let rule = log_odds_rule(p, q, f, least).unwrap();
                let whole: f64 = rule.weights.iter().sum();
                assert!((whole - 1.0).abs() < 2e-14, "Beta({p}, {q}): {whole}");
                let error = error_of_means(p, q, &rule);
                assert!(error < 2e-14, "Beta({p}, {q}), z = {}: {error:e}", f.z);
                for (x, rest) in rule.x.iter().zip(&rule.rest) {
                    assert!((x + rest - 1.0).abs() < 1e-15 && *x >= 0.0 && *rest >= 0.0);
                }
            }
        }
    }
}

/// `E[(1 + z X)^(-(p + q))] = (1 + z)^(-p)`, by the substitution `y = (1 + z) x / (1 + z x)`, and the same with `1 - X`
/// and `q`. The function moves the law by `ln(1 + z)` in the log odds.
#[test]
fn steep_functions_with_an_exact_answer_are_integrated() {
    let shapes = [0.05, 0.5, 1.2, 5.0, 50.0, 250.0, 1e3, 1e4];
    for p in shapes {
        for q in shapes {
            for z in [0.5, 7.0, 1e3, 1e6] {
                let m = p + q;
                let sum = |points: &[f64], weights: &[f64]| -> f64 {
                    let terms = points.iter().zip(weights);
                    terms.map(|(x, w)| w * (-m * (z * x).ln_1p()).exp()).sum()
                };
                let left = log_odds_rule(p, q, steepness(m, 0.0, z), 783.0).unwrap();
                let right = log_odds_rule(p, q, steepness(0.0, m, z), 783.0).unwrap();
                for (got, shape) in [
                    (sum(&left.x, &left.weights), p),
                    (sum(&right.rest, &right.weights), q),
                ] {
                    // Every term carries the rounding of a logarithm of this size.
                    let ln = -shape * z.ln_1p();
                    if ln < -600.0 {
                        continue;
                    }
                    let bar = 2e-14 + 1e-15 * ln.abs();
                    let error = (got / ln.exp() - 1.0).abs();
                    assert!(
                        error < bar,
                        "Beta({p}, {q}), z = {z}: {error:e}, bar {bar:e}"
                    );
                }
            }
        }
    }
}

/// The same identity where a large exponent goes with a small `z`. The exponent alone would ask for a step of `1e-10`, and
/// the law `Beta(1e20, 2)` is spread over dozens of units of log odds.
#[test]
fn a_large_exponent_of_a_small_slope_needs_few_points() {
    for large in [1e6, 1e12, 1e20, 1e40] {
        for small in [0.3, 2.0, 30.0] {
            let m = large + small;
            let z = 10.0 / m;
            let left = log_odds_rule(large, small, steepness(m, 0.0, z), 783.0).unwrap();
            let right = log_odds_rule(small, large, steepness(0.0, m, z), 783.0).unwrap();
            for (points, rule) in [(&left.x, &left), (&right.rest, &right)] {
                assert!(points.len() < 2_000, "{large} {small}: {}", points.len());
                let terms = points.iter().zip(&rule.weights);
                let got: f64 = terms.map(|(x, w)| w * (-m * (z * x).ln_1p()).exp()).sum();
                let want = (-large * z.ln_1p()).exp();
                let error = (got / want - 1.0).abs();
                assert!(error < 1e-13, "{large} {small}: {error:e}");
            }
        }
    }
}

/// With the same substitution, `E[(1 + z X)^(-(p + q + k))]` is `(1 + z)^(-p)` times the expectation of
/// `(1 - y + y / (1 + z))^k` for `y ~ Beta(p, q)`: for a whole `k` a sum of `k + 1` positive terms of beta moments. A
/// large `k` makes the law far narrower than `Beta(p, q)` when `q` is small.
#[test]
fn functions_that_make_the_law_narrower_are_integrated() {
    for p in [5.0, 50.0, 250.0] {
        for q in [0.2, 1.2, 3.0] {
            for k in [10, 60, 300] {
                for z in [7.0, 1e3] {
                    let count = f64::from(k);
                    // The moment of `(1 - y)^k`, then each next term from the one before.
                    let mut term: f64 = (0..k)
                        .map(|i| (q + f64::from(i)) / (p + q + f64::from(i)))
                        .product();
                    let mut want = term;
                    for j in (0..k).map(f64::from) {
                        let left = count - j;
                        term *= left / (j + 1.0) * (p + j) / (q + left - 1.0) / (1.0 + z);
                        want += term;
                    }
                    want *= (1.0 + z).powf(-p);
                    if want < 1e-280 {
                        continue;
                    }
                    let m = p + q + count;
                    let rule = log_odds_rule(p, q, steepness(m, 0.0, z), 783.0).unwrap();
                    let terms = rule.x.iter().zip(&rule.weights);
                    let got: f64 = terms.map(|(x, w)| w * (-m * (z * x).ln_1p()).exp()).sum();
                    let error = (got / want - 1.0).abs();
                    assert!(error < 1e-12, "Beta({p}, {q}), k = {k}, z = {z}: {error:e}");
                }
            }
        }
    }
}

#[test]
fn the_smaller_share_keeps_its_digits_at_both_ends() {
    // Near one, `1 - x` from `x` alone has no digits left; the rule gives it on its own.
    let rule = log_odds_rule(2.0, 0.5, steepness(3.0, 3.0, 1e6), 60.0).unwrap();
    let least = rule.rest.iter().copied().fold(1.0, f64::min);
    assert!(least > 0.0 && least < 1e-20, "{least:e}");
    let mirrored = log_odds_rule(0.5, 2.0, steepness(3.0, 3.0, 1e6), 60.0).unwrap();
    let same = mirrored.x.iter().copied().fold(1.0, f64::min);
    assert!((least / same).ln().abs() < 1.0, "{least:e} {same:e}");
}

#[test]
fn a_step_that_is_too_large_is_halved_and_a_hopeless_one_is_refused() {
    let f = steepness(3.5, 3.5, 28.0);
    for (p, q) in [(1.2, 14.0), (50.0, 500.0), (1e3, 1e3), (0.05, 1e3)] {
        for factor in [2.0, 4.0, 8.0] {
            let rule = rule_with_step(p, q, f, 43.0, |c| factor * largest_step(c)).unwrap();
            let error = error_of_means(p, q, &rule);
            assert!(
                error < 1e-12,
                "Beta({p}, {q}), step times {factor}: {error:e}"
            );
        }
        let refused = rule_with_step(p, q, f, 43.0, |c| 200.0 * largest_step(c));
        let kind = refused.map(|_| ()).unwrap_err().kind();
        assert_eq!(
            kind,
            crate::ErrorKind::InsufficientPrecision,
            "Beta({p}, {q})"
        );
    }
}

/// The points are counted before any is formed: this rule would need `1e12` of them.
#[test]
fn a_rule_with_too_many_points_is_refused() {
    let f = steepness(1e20, 1e20, 100.0);
    for (p, q) in [(1e20, 2.0), (2.0, 1e20)] {
        let refused = log_odds_rule(p, q, f, 783.0).map(|_| ());
        let kind = refused.unwrap_err().kind();
        assert_eq!(kind, crate::ErrorKind::WorkLimit, "Beta({p}, {q})");
    }
}

/// `ln |Gamma(1 + i w)|^2 = ln(pi w / sinh(pi w))` and `ln |Gamma(1/2 + i w) / Gamma(1/2)|^2 = -ln cosh(pi w)`: the step
/// meets its target for these two exact cases.
#[test]
fn the_step_is_small_enough_for_the_exact_characteristic_functions() {
    let pi = std::f64::consts::PI;
    let w = |p: f64| 2.0 * pi / largest_step(p);
    let one = 0.5 * ((2.0 * pi * w(1.0)).ln() - pi * w(1.0));
    let half = 0.5 * (2.0_f64.ln() - pi * w(0.5));
    assert!(one < -36.0 && half < -37.0, "{one} {half}");
    // A narrow law is normal, with the characteristic function `e^(-w^2 / (2 p))`.
    assert!((w(1e8).powi(2) / 2e8 - CUT).abs() < 0.01);
}

#[test]
fn point_masses_go_to_the_polynomial_rule() {
    let f = steepness(3.5, 3.5, 1e4);
    for (p, q) in [(1e-300, 5.0), (3.0, 1e-300), (1e-30, 1e3)] {
        let rule = super::super::steep_rule(p, q, f, 60.0).unwrap();
        let whole: f64 = rule.weights.iter().sum();
        assert!((whole - 1.0).abs() < 1e-14, "Beta({p}, {q}): {whole}");
        let mean: f64 = rule.x.iter().zip(&rule.weights).map(|(x, w)| x * w).sum();
        assert!(
            (mean - 1.0 / (1.0 + q / p)).abs() < 1e-15,
            "Beta({p}, {q}): {mean}"
        );
    }
    // `f` can be `1e300` times larger away from the point mass, so the rule would leave out what counts.
    let steep = steepness(75.0, 0.0, 1e4);
    let refused = super::super::steep_rule(3.0, 1e-295, steep, 783.0);
    let kind = refused.map(|_| ()).unwrap_err().kind();
    assert_eq!(kind, crate::ErrorKind::InsufficientPrecision);
    // That rule refuses shapes whose products overflow, as it always has.
    let refused = super::super::steep_rule(1e300, 1e-18, f, 60.0);
    let kind = refused.map(|_| ()).unwrap_err().kind();
    assert_eq!(kind, crate::ErrorKind::InsufficientPrecision);
}
