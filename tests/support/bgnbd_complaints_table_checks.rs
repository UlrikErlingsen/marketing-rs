// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the table of one expectation of the complaints forecasts (`src/bgnbd_complaints/power_table.rs`)
//! against the answer key in tests/fixtures/bgnbd_complaints_forecasts, of its error bound and of the places where it
//! has no polynomial. The crate's repository includes this file into the module only when `tests/support` exists, so
//! the published package builds without it. The key's README states the routes and the tolerances.
use super::super::log_odds_rule::{Rule, Steepness, log_odds_rule};
use super::super::{eval_complaint_inner_integral, polynomial_rule, power_table};
use super::*;
use serde_json::Value;

const KEY: &str = "tests/fixtures/bgnbd_complaints_forecasts";
/// As many direct integrals as a long forecast needs.
const MANY: usize = 1_000_000;

fn read(name: &str) -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(KEY)
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn table(
    law: (f64, f64, f64),
    rule: &Rule,
    range: (f64, f64),
    calls: usize,
) -> Result<PowerTable<'_>, Error> {
    PowerTable::new(law, (&rule.x, &rule.weights), range, calls)
}

impl PowerTable<'_> {
    /// Whether a polynomial gives `E(z)`.
    fn holds(&self, z: f64) -> bool {
        let panel = self.panels.get(split(z).0.wrapping_sub(self.low));
        panel.is_some_and(|panel| !panel.pieces.is_empty())
    }
}

/// The values at the points of a table, for any `z`.
fn values(law: (f64, f64, f64), rule: &Rule) -> Values<'_> {
    Values::new(law, (&rule.x, &rule.weights), 1e60).unwrap()
}

/// The rounding of a value `E(z)`: the logarithms of `E` and, for a small shape, of the second term `E(z) / z` carry as
/// many units in the last place as they are large.
fn rounding(e: f64, z: f64) -> f64 {
    5e-16 * (4.0 + e.ln().abs() + z.ln_1p())
}

#[test]
fn the_table_and_its_points_match_the_answer_key() {
    let (inputs, expected) = (read("inputs.json"), read("expected.json"));
    let rows = inputs["powers"].as_array().unwrap();
    let mut held = 0;
    for (row, want) in rows.iter().zip(expected["powers"].as_array().unwrap()) {
        let get = |name: &str| row[name].as_f64().unwrap();
        let (law, z) = ((get("p"), get("q"), get("m")), get("z"));
        let want: f64 = want.as_str().unwrap().parse().unwrap();
        let rule = polynomial_rule(law.0, law.1).unwrap();
        let point = values(law, &rule).at(z);
        assert!(
            (point / want - 1.0).abs() < rounding(want, z),
            "{row}: {point:e} {want:e}"
        );
        let table = table(law, &rule, (0.3 * z, 3.0 * z), MANY).unwrap();
        held += usize::from(table.holds(z));
        let value = table.at(z, || 0.0);
        assert!(
            (value / want - 1.0).abs() < rounding(want, z),
            "{row}: {value:e} {want:e}"
        );
    }
    assert!(held >= rows.len() - 3, "{held} of {}", rows.len());
}

#[test]
fn the_polynomials_keep_the_bound_between_their_points() {
    // Off the points, against the integral itself, across every width of piece.
    for law in [
        (0.8, 5.2, 3.5),
        (1e-3, 4.0, 1.01),
        (5.0, 1.5, 12.0),
        (1e3, 1e3, 3.5),
        (20.0, 1.5, 300.0),
        (0.9, 215.0, 254.0),
    ] {
        let rule = polynomial_rule(law.0, law.1).unwrap();
        let values = values(law, &rule);
        let table = table(law, &rule, (1e-9, 1e9), MANY).unwrap();
        for i in 0..4000 {
            let z = 10f64.powf(-9.0 + 18.0 * (f64::from(i) + 0.37) / 4000.0);
            if !table.holds(z) {
                continue;
            }
            let value = table.at(z, || 0.0);
            let want = values.at(z);
            assert!(
                (value / want - 1.0).abs() < 2.0 * rounding(want, z),
                "{law:?} at {z:e}: {value:e} {want:e}"
            );
        }
    }
}

#[test]
fn the_bound_refuses_a_piece_that_is_too_wide_and_a_table_then_halves_it() {
    let rule = polynomial_rule(20.0, 1.5).unwrap();
    let values = values((20.0, 1.5, 300.0), &rule);
    let e = |z: f64| values.at(z);
    // `E` falls by far more than a factor of two from 1 to 2.
    assert!(!holds(1.5, 0.5, &e));
    assert!(holds(1.5, 0.5 / 256.0, &e));
    // Smooth, and still too wide for the 20 points: only the bound can tell.
    let slow = |z: f64| 1.0 / (1.0 + z).sqrt();
    assert!(!holds(1.5, 0.5, &slow));
    assert!(holds(1.5, 0.125, &slow));
    // Smooth enough for a far larger piece, but it falls by a factor of four, so rounding would grow.
    let falling = |z: f64| (-0.7 * (z - 100.0)).exp();
    assert!(!holds(100.0, 1.0, &falling));
    assert!(holds(100.0, 0.4, &falling));
    let table = table((20.0, 1.5, 300.0), &rule, (0.01, 100.0), MANY).unwrap();
    let pieces = |z: f64| table.panels[split(z).0 - table.low].pieces.len();
    assert!(
        pieces(0.011) >= 2 && pieces(1.5) > pieces(0.011),
        "{} {}",
        pieces(0.011),
        pieces(1.5)
    );
}

/// `E[(1 + z X)^(-(p + q + k))]` is `(1 + z)^(-p)` times the expectation of `(1 - y + y / (1 + z))^k` for
/// `y ~ Beta(p, q)`, by the substitution `y = (1 + z) x / (1 + z x)`: for a whole `k` a sum of `k + 1` positive terms of
/// beta moments, and one for `k = 0`. ln of the whole.
fn ln_exact(p: f64, q: f64, k: u32, z: f64) -> f64 {
    let count = f64::from(k);
    // The moment of `(1 - y)^k`, then each next term from the one before.
    let mut term: f64 = (0..k)
        .map(|i| (q + f64::from(i)) / (p + q + f64::from(i)))
        .product();
    let mut sum = term;
    for j in (0..k).map(f64::from) {
        let left = count - j;
        term *= left / (j + 1.0) * (p + j) / (q + (left - 1.0)) / (1.0 + z);
        sum += term;
    }
    sum.ln() - p * z.ln_1p()
}

/// The table, its polynomials and its points against closed forms, from second shapes of `1e-100` to 200. With a tiny
/// second shape most of `E` can come from a tail of the law that is `1 / q` units of log odds long.
#[test]
fn closed_forms_are_met_for_every_second_shape() {
    let mut polynomials = 0;
    for p in [0.01, 2.0, 300.0] {
        for q in [1e-100, 1e-25, 1e-6, 0.3, 200.0] {
            for k in [0, 19] {
                let law = (p, q, p + q + f64::from(k));
                let rule = polynomial_rule(p, q).unwrap();
                let table = table(law, &rule, (1.0, 30.0), MANY).unwrap();
                for z in [0.02, 1.3, 14.9, 700.0, 4e4, 9e7] {
                    let ln = ln_exact(p, q, k, z);
                    // The direct values carry the rounding of `m ln(1 + z)` and of the logarithm itself.
                    let bar = 1e-14 + 1e-15 * (ln.abs() + z.ln_1p());
                    polynomials += u32::from(table.holds(z));
                    if ln < -680.0 {
                        continue;
                    }
                    for value in [table.at(z, || 0.0), values(law, &rule).at(z)] {
                        let error = (value.ln() - ln).abs();
                        assert!(error < bar, "{law:?} at {z}: {error:e}, bar {bar:e}");
                    }
                }
            }
        }
    }
    assert!(polynomials > 45, "{polynomials}");
}

#[test]
fn values_near_underflow_have_no_polynomial_and_are_not_lost() {
    // `E` falls through 1e-280 inside the range.
    let steep = polynomial_rule(1e3, 1e3).unwrap();
    let falling = table((1e3, 1e3, 1e3), &steep, (1e-3, 1e6), MANY).unwrap();
    assert!(falling.holds(0.1));
    assert!(!falling.holds(1e5));
    assert!(!falling.holds(1e-5) && !falling.holds(1e7));
    assert!(!falling.holds(f64::NAN));
    assert_eq!(falling.at(0.0, || 0.0), 1.0);
    // From 256 to 512, `E` falls from 1e-262 to 1e-292.
    let rule = polynomial_rule(100.0, 1.0).unwrap();
    let law = (100.0, 1.0, 120.0);
    let small = table(law, &rule, (0.1, 1e3), MANY).unwrap();
    assert!(small.holds(200.0) && !small.holds(300.0));
    // A sum of the values that no polynomial holds is not lost.
    let one = |x: f64| Rule {
        x: vec![x],
        rest: vec![1.0 - x],
        weights: vec![1.0],
    };
    let (mu, qc) = (one(0.0), one(0.5));
    let sum = eval_complaint_inner_integral(law.2, 1.0, (1e-20, 1.0), 400.0, &mu, &qc, &small);
    let ln = ln_exact(100.0, 1.0, 19, 400.0);
    assert!((sum.ln() - ln).abs() < 1e-12, "{sum:e} {}", ln.exp());
    // It is left out only where it cannot count: its interval starts at `E(256)`, about 1e-262.
    assert_eq!(small.at(400.0, || 1e-261), 0.0);
    assert_eq!(small.at(400.0, || 1e-263), small.at(400.0, || 0.0));
    assert_eq!(small.at(200.0, || 1.0), small.at(200.0, || 0.0));
    // Below the smallest normal number a value keeps what binary64 has left.
    let tiny = small.at(520.0, || 0.0);
    let ln = ln_exact(100.0, 1.0, 19, 520.0);
    assert!(
        tiny > 0.0 && (tiny.ln() - ln).abs() < 1e-3,
        "{tiny:e} {}",
        ln.exp()
    );
}

#[test]
fn laws_that_could_overflow_are_refused_only_where_they_are_needed() {
    let rule = polynomial_rule(1.0, 2.0).unwrap();
    let kind = |law, last| {
        table(law, &rule, (0.01 * last, last), MANY)
            .map(|_| ())
            .map_err(|e| e.kind())
    };
    let refused = Err(crate::ErrorKind::InsufficientPrecision);
    assert_eq!(kind((1.0, 2.0, 1e80), 10.0), refused);
    assert_eq!(kind((1e80, 2.0, 3.0), 10.0), refused);
    assert_eq!(kind((2.0, 1e-300, 3.0), 10.0), refused);
    assert_eq!(kind((1.0, 2.0, 3.0), 1e160), refused);
    assert_eq!(kind((1.0, 2.0, 3.0), f64::INFINITY), refused);
    // The 32-point rule holds these for a short horizon.
    assert_eq!(kind((1.0, 2.0, 1e80), 1e-80), Ok(()));
    assert_eq!(kind((2.0, 1e-300, 3.0), 1.0), Ok(()));
    assert_eq!(kind((1e-300, 2.0, 1e-300), 1e100), Ok(()));
}

/// With fewer values needed, the table first leaves out the small `z`, then every polynomial. The values stay the same to
/// rounding.
#[test]
fn a_table_that_does_not_pay_gives_way_to_single_values() {
    let law = (30.0, 6.0, 20.0);
    let rule = polynomial_rule(law.0, law.1).unwrap();
    let range = (1e-12, 1e4);
    let [all, far, none] = [MANY, 20_000, 100].map(|n| table(law, &rule, range, n).unwrap());
    assert!(all.panels.len() > far.panels.len() && !far.panels.is_empty());
    assert!(none.panels.is_empty());
    for i in 0..60 {
        let z = 10f64.powf(-11.0 + 0.25 * f64::from(i));
        let want = all.at(z, || 0.0);
        for some in [&far, &none] {
            let value = some.at(z, || 0.0);
            let error = (value / want - 1.0).abs();
            assert!(error < 2.0 * rounding(want, z), "{z:e}: {value:e} {want:e}");
        }
    }
}

#[test]
fn a_forecast_without_polynomials_gives_the_same_integral() {
    let f = |m: f64, z: f64, right: f64| Steepness {
        left: m,
        right,
        z,
        fall: m * z.ln_1p(),
    };
    // The last two need values below 1e-280, for which there is no polynomial.
    for (law, t) in [
        ((0.8, 5.2, 4.5), 13.0),
        ((0.8, 5.2, 4.5), 1e4),
        ((0.9, 215.0, 254.0), 7.0),
        ((1e3, 1e3, 1e3), 2.0),
        ((20.0, 1.5, 2e3), 1e6),
    ] {
        let qp = polynomial_rule(law.0, law.1).unwrap();
        let mu = log_odds_rule(1.25, 14.0, f(law.2, t, law.2), 43.0).unwrap();
        let qc = log_odds_rule(1.12, 26.0, f(law.2 + 5.0, t, 0.0), 43.0).unwrap();
        let [with, without] = [MANY, 0].map(|calls| {
            let table = power_table(law, &qp, &[&mu], (t, t), calls).unwrap();
            assert_eq!(table.panels.is_empty(), calls == 0);
            eval_complaint_inner_integral(law.2, 75.0, (5.0, 60.0), 75.0 * t, &mu, &qc, &table)
        });
        // The logarithms of a small value carry its rounding: the last one is `e^(-382)`.
        assert!(
            with > 0.0 && (with / without - 1.0).abs() < rounding(without, 0.0),
            "{law:?} {t}: {with:e} {without:e}"
        );
    }
}

/// The values left out of a sum do not change it, also where every value of it is below `1e-280` and none has a polynomial.
#[test]
fn what_is_left_out_of_a_sum_does_not_count() {
    let law = (20.0, 1.5, 2e3);
    let age = 1.6e13;
    let qp = polynomial_rule(law.0, law.1).unwrap();
    // From the largest place to the smallest, so that the largest values of `E` come first.
    let even = |points: usize, largest: f64| {
        let x = (1..=points)
            .rev()
            .map(|i| largest * i as f64 / points as f64);
        let x: Vec<f64> = x.collect();
        Rule {
            rest: x.iter().map(|x| 1.0 - x).collect(),
            weights: vec![1.0 / points as f64; points],
            x,
        }
    };
    let (mu, qc) = (even(400, 0.95), even(5, 1e-5 / age));
    let table = table(law, &qp, (1e11, 1e14), MANY).unwrap();
    let sum = eval_complaint_inner_integral(law.2, 1.0, (5.0, 1.0), age, &mu, &qc, &table);
    let mut all = 0.0;
    for (&qc, &wc) in qc.x.iter().zip(&qc.weights) {
        for ((&mu, &rest), &w) in mu.x.iter().zip(&mu.rest).zip(&mu.weights) {
            let base = 1.0 + mu * qc * age;
            let e = table.at(rest * age / base, || 0.0);
            all += wc * (1.0 + qc * age).powi(-5) * w * base.powf(-law.2) * e;
        }
    }
    assert!(all > 1e-300 && all < 1e-280, "{all:e}");
    assert!((sum / all - 1.0).abs() < 1e-12, "{sum:e} {all:e}");
}
