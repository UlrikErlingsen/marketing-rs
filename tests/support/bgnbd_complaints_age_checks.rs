// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Unit tests of the rules over the age of a complaints forecast (`src/bgnbd_complaints.rs`). They use exact integrals and
//! the fact that the panels of a finite horizon and the rule of an endless one share no age. The crate's repository
//! includes this file into the module only when `tests/support` exists, so the published package builds without it.
use super::*;

/// The sum of `f` over the ages, and the sum over the even ages less the one over the odd ages.
fn sum(ages: &[(f64, f64)], f: impl Fn(f64) -> f64) -> (f64, f64) {
    let terms = ages.iter().map(|&(tau, weight)| weight * f(tau));
    terms.enumerate().fold((0.0, 0.0), |(all, swing), (i, v)| {
        (all + v, if i % 2 == 0 { swing + v } else { swing - v })
    })
}

/// `integral_0^infinity e^(-d t) (1 + g t)^(-m) dt` by both rules, for exponents from one to a million and turns from the
/// age `1 / d` to `1e25` times earlier.
#[test]
fn the_endless_rule_matches_the_panels_for_every_exponent() {
    for m in [1.0_f64, 1.5, 4.5, 30.0, 250.0, 1e4, 1e6] {
        for discount in [3.0, 1e-3, 1e-8, 1e-14, 1e-25] {
            for g in [1.0_f64, 1e-4] {
                let turn = f64::min(1.0 / discount, 1.0 / (g * m));
                let f = |tau: f64| (-m * (g * tau).ln_1p()).exp();
                let rule = EndlessAges::new(turn, discount, m);
                let (got, swing) = sum(&rule.ages(), f);
                let (want, _) = sum(
                    &finite_ages(80.0 / discount, turn, discount, 20).unwrap(),
                    f,
                );
                let error = (got / want - 1.0).abs();
                assert!(error < 1e-14, "{m} {discount} {g}: {error:e}");
                assert!(swing.abs() <= HALVES * got, "{m} {discount} {g}: {swing:e}");
            }
        }
    }
}

/// With steps that are too large, the difference of the halves tells: where it passes, the rule is still right to `1e-12`.
#[test]
fn halves_that_agree_mean_a_rule_that_is_right() {
    let mut refused = 0;
    for m in [1.5_f64, 4.5, 250.0, 1e5] {
        for discount in [3.0, 1e-4, 1e-10, 1e-20] {
            let turn = f64::min(1.0 / discount, 1.0 / m);
            let f = |tau: f64| (-m * tau.ln_1p()).exp();
            let (want, _) = sum(
                &finite_ages(80.0 / discount, turn, discount, 20).unwrap(),
                f,
            );
            for factor in [1.5, 2.0, 3.0, 4.0, 6.0, 8.0] {
                let mut rule = EndlessAges::new(turn, discount, m);
                rule.step *= factor;
                let (got, swing) = sum(&rule.ages(), f);
                if swing.abs() > HALVES * got {
                    refused += 1;
                    continue;
                }
                let error = (got / want - 1.0).abs();
                assert!(error < 1e-12, "{m} {discount} {factor}: {error:e}");
            }
        }
    }
    assert!(refused > 40, "{refused}");
}

/// The discount alone: the integral is `1 / d`.
#[test]
fn the_weights_of_the_endless_rule_add_to_the_whole_discounted_time() {
    for discount in [1e-200, 1e-6, 1.0, 1e200] {
        let ages = EndlessAges::new(1.0 / discount, discount, 1.0).ages();
        let error = (sum(&ages, |_| 1.0).0 * discount - 1.0).abs();
        assert!(error < 1e-14, "{discount}: {error:e}");
    }
}

/// The panels follow the unit of time, whatever it is.
#[test]
fn the_panels_scale_with_the_unit_of_time() {
    let unit = 2.0_f64.powi(-200);
    let (weeks, small) = (
        finite_ages(1000.0, 0.3, 0.01, 20).unwrap(),
        finite_ages(1000.0 * unit, 0.3 * unit, 0.01 / unit, 20).unwrap(),
    );
    assert_eq!(weeks.len(), small.len());
    for ((tau, weight), (t, w)) in weeks.into_iter().zip(small) {
        assert_eq!((tau * unit, weight * unit), (t, w));
    }
    // The first panel is at most 1.5 times the first turn.
    let last = |end: f64| finite_ages(end, 1.0, 0.0, 20).unwrap().len();
    assert_eq!((last(1.5), last(1.5001)), (20, 40));
    for turn in [0.0, 1e-310] {
        let refused = finite_ages(1.0, turn, 0.0, 20).map(|_| ());
        let kind = refused.unwrap_err().kind();
        assert_eq!(kind, crate::ErrorKind::OutOfRange);
    }
}

/// The pairs of all ages are counted together, and `2^30` of them are the most.
#[test]
fn a_forecast_with_too_many_pairs_is_refused() {
    let rule = |points: usize| Rule {
        x: vec![0.5; points],
        ..Rule::default()
    };
    let (wide, half, one) = (rule(1 << 15), rule(1 << 14), rule(1));
    let most = [(&wide, &half), (&half, &wide)];
    assert_eq!(count_pairs(most.into_iter()).unwrap(), 1 << 30);
    let more = most.into_iter().chain([(&one, &one)]);
    let kind = count_pairs(more).unwrap_err().kind();
    assert_eq!(kind, crate::ErrorKind::WorkLimit);
}

/// The product of the probability, the rate and the integral, with powers of two that have an exact answer: a factor or a
/// product on the way can underflow or overflow while the result is a number.
#[test]
fn a_product_of_purchases_is_lost_only_with_its_result() {
    let two = |k: i32| 2.0_f64.powi(k / 2) * 2.0_f64.powi(k - k / 2);
    let mut numbers = 0;
    // At even odds the probability is one half.
    for a in (-1070..=1020).step_by(95) {
        for b in (-1070..=1020).step_by(95) {
            for c in (-1070..=1020).step_by(95) {
                let k = a - b + c - 1;
                let got = active_purchases(0.0, (two(a), two(b)), two(c));
                let want = match k {
                    ..-1080 => 0.0,
                    1024.. => f64::INFINITY,
                    _ => two(k),
                };
                assert_eq!(got, want, "2^{a} / 2^{b} 2^{c}");
                numbers += usize::from(got > 0.0 && got.is_finite());
            }
        }
    }
    assert!(numbers > 5000, "{numbers}");
    // A probability of `2^-1500`, which is no number.
    let left = 1500.0 * std::f64::consts::LN_2;
    for (a, b, c) in [
        (900, -300, 200),
        (-600, -800, 900),
        (1000, 100, 900),
        (0, -1000, 1000),
    ] {
        let got = active_purchases(left, (two(a), two(b)), two(c));
        let want = two(a - b + c - 1500);
        assert!((got / want - 1.0).abs() < 1e-12, "{got:e} {want:e}");
    }
    // An ordinary customer keeps the plain product, bit for bit.
    for (left, rate, length) in [(-0.3, (2.5, 71.0), 13.7), (9.1, (40.0, 0.3), 1e6)] {
        let want = active(left) * (rate.0 / rate.1) * length;
        assert_eq!(active_purchases(left, rate, length), want);
    }
    for length in [0.0, f64::INFINITY] {
        assert_eq!(active_purchases(1.0, (1e-200, 1e200), length), length);
    }
}
