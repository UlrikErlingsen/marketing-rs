// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Refusals and small-discount bounds: a Pareto/NBD fit with no repeat purchase,
//! an infinite-horizon CLV whose discount is lost to rounding, and the small-discount
//! behavior of discounted BG/BB (which now answers via the Euler Beta integral down to
//! binary64 discount resolution). The CLV checks compare with the exact rational
//! value of `r / (1 + d - r)` for the binary64 inputs.
use marketing::clv::{
    Discount, DiscountConvention, constant_margin_value, finite_multiple, infinite_multiple,
    per_period_discount, per_period_retention,
};
use marketing::{bgbb, pareto_nbd};
use num_rational::BigRational as Q;
use num_traits::{Signed, Zero};

const NO_REPEAT: &str = "Pareto/NBD fit needs at least one customer with a repeat purchase: \
     with no repeat purchase the data cannot separate the purchase rate from dropout. \
     Wait until some customers have bought again.";
const TOO_SMALL: &str = "The discount rate is too close to the retention less one for the infinite-horizon \
     CLV: rounding one plus the discount would move the value by more than 1e-9 \
     relative. Use clv::finite_multiple over a stated horizon, or try longer periods.";
const DIVERGES: &str =
    "The infinite-horizon retention multiple does not converge for these inputs.";
/// One binary64 step below one.
const BELOW_ONE: f64 = 1. - f64::EPSILON / 2.;

fn ph(x: u32, tx: f64, t: f64, weight: f64) -> pareto_nbd::History {
    pareto_nbd::History {
        repeat_purchases: x,
        last_repeat_age: tx,
        observed_age: t,
        weight,
    }
}
fn pareto_message(rows: &[pareto_nbd::History]) -> Option<String> {
    pareto_nbd::fit(rows).err().map(|e| e.to_string())
}

#[test]
fn pareto_nbd_refuses_a_base_with_no_repeat_purchase() {
    let one = [ph(0, 0., 12., 1.)];
    let two_ages = [ph(0, 0., 12., 1.), ph(0, 0., 30., 1.)];
    let zero_weight_repeat = [ph(0, 0., 12., 1.), ph(1, 2., 12., 0.)];
    let three = [ph(0, 0., 5., 2.), ph(0, 0., 52., 0.5), ph(0, 0., 26., 1e6)];
    for rows in [&one[..], &two_ages, &zero_weight_repeat, &three] {
        assert_eq!(pareto_message(rows).as_deref(), Some(NO_REPEAT), "{rows:?}");
    }
    // 400 customers at weekly ages from 10 to 52 weeks.
    let base: Vec<_> = (0..400)
        .map(|i| ph(0, 0., 10. + f64::from(i % 43), 1.))
        .collect();
    assert_eq!(pareto_message(&base).as_deref(), Some(NO_REPEAT));
}

#[test]
fn pareto_nbd_keeps_its_earlier_refusals_and_searches_with_one_repeat_purchase() {
    // The input checks come first and keep their own messages.
    let earlier = [
        (vec![], "fit requires customers"),
        (
            vec![ph(0, 0., 1., 0.)],
            "fit weights require finite positive total",
        ),
        (vec![ph(0, 0., 12., 1.), ph(0, 0., -1., 0.)], ""),
        (vec![ph(0, 0., 1e300, 1.), ph(0, 0., 1e-300, 1.)], ""),
        (
            vec![ph(0, 0., 1., 1.); 20_001],
            "fit customer resource limit exceeded",
        ),
    ];
    for (rows, want) in earlier {
        let got = pareto_message(&rows).expect("an earlier refusal");
        assert_ne!(got, NO_REPEAT, "{rows:?}");
        if !want.is_empty() {
            assert_eq!(got, want);
        }
    }
    // Repeat purchases whose last one is at age zero still count: only `x` decides.
    let at_zero = [ph(2, 0., 12., 1.), ph(0, 0., 30., 1.)];
    assert_ne!(pareto_message(&at_zero).as_deref(), Some(NO_REPEAT));
    // One repeat purchase with a positive weight, first, in the middle or last, is enough.
    for at in 0..3 {
        let mut rows = vec![ph(0, 0., 12., 1.), ph(0, 0., 20., 1.), ph(0, 0., 30., 1.)];
        rows[at] = ph(1, 4., rows[at].observed_age, 1.);
        // Such a small base may still refuse inside the search, but never with the new refusal.
        if let Some(message) = pareto_message(&rows) {
            assert_ne!(message, NO_REPEAT, "{rows:?}");
        }
    }
}

fn q(v: f64) -> Q {
    Q::from_float(v).unwrap()
}
/// The exact denominator `1 + d - r` and the relative error of `value` against `r / (1 + d - r)`: none where
/// the sum diverges or `value` is not finite.
fn exact(r: f64, d: f64, value: f64) -> (Q, Option<Q>) {
    let denominator = Q::from_integer(1.into()) + q(d) - q(r);
    if denominator <= Q::zero() {
        return (denominator, None);
    }
    if !value.is_finite() {
        return (denominator, None);
    }
    let multiple = q(r) / &denominator;
    if multiple.is_zero() {
        return (denominator, Some(q(value)));
    }
    let error = ((q(value) - &multiple) / multiple).abs();
    (denominator, Some(error))
}

#[test]
fn infinite_clv_refuses_a_discount_lost_to_rounding() {
    for (r, d) in [
        (BELOW_ONE, 1e-17),
        (BELOW_ONE, 1e-16),
        (1., 1e-17),
        (1., 1e-16),
        (1., 2e-16),
        (BELOW_ONE, -1e-17),
        (1., 1e-8),
        // `1 + 1e-16` rounds to one; the lost part is just above 1e-9 of the computed denominator.
        (1. - 1e-7, 1e-16),
    ] {
        assert_eq!(
            infinite_multiple(r, d).unwrap_err().to_string(),
            TOO_SMALL,
            "{r} {d}"
        );
        assert_eq!(
            constant_margin_value(1., r, d).unwrap_err().to_string(),
            TOO_SMALL
        );
        // The way out: a finite horizon keeps the discount.
        assert!(finite_multiple(r, d, 1_000).is_ok());
    }
    // A tiny negative discount with full retention diverges: the divergence error, not the new one.
    for d in [-1e-17, -6e-17, -1.5e-16] {
        assert_eq!(infinite_multiple(1., d).unwrap_err().to_string(), DIVERGES);
    }
    // Representable sums answer: zero, and powers of two that 1 + d holds exactly.
    for (r, d, want) in [
        (BELOW_ONE, 0., 9007199254740991.),
        (BELOW_ONE, 2f64.powi(-40), 1099377426430.0001),
        (1., 2f64.powi(-23), 8388608.),
        (0.81, 0.08, 3.),
    ] {
        let got = infinite_multiple(r, d).unwrap();
        let (_, error) = exact(r, d, got);
        assert!(error.unwrap() <= q(1e-12), "{r} {d} {got}");
        assert!((got - want).abs() <= 1e-12 * want, "{r} {d} {got}");
    }
    // At the limit itself the call answers: `1 + 2^-60` rounds to one, so the lost part is `2^-60`, and the
    // computed denominator `x = 7812500 * 2^-53` gives `1e-9 * x`, rounded, equal to `2^-60`.
    let x = 7_812_500. * f64::EPSILON / 2.;
    let (r, d) = (1. - x, 2f64.powi(-60));
    assert_eq!(1e-9 * x, d);
    let got = infinite_multiple(r, d).unwrap();
    let (_, error) = exact(r, d, got);
    let error = error.unwrap();
    // The lost part is exactly 1e-9 of the computed denominator; the division adds one rounding.
    assert!(
        error > q(1e-9) * q(0.999) && error <= q(1e-9) + q(4. * f64::EPSILON),
        "{got} {error}"
    );
}

/// The refusal fires exactly where the unchecked formula would be off by about 1e-9 or more, and every answer
/// is within 1e-9 plus two roundings of the exact value.
#[test]
fn infinite_clv_answers_and_refusals_against_the_exact_value() {
    let mut retentions = vec![1., BELOW_ONE, 1. - f64::EPSILON, 0.5, 0.25, 0.];
    for k in 1..=17 {
        let gap = 10f64.powi(-k);
        retentions.extend([1. - gap, 1. - 3. * gap, 1. - 7.3 * gap]);
    }
    let mut discounts = vec![0., 1., 3.5, 1e6, -0.5, -0.999];
    for k in 1..=20 {
        let size = 10f64.powi(-k);
        for m in [1., 1.5, 2., 3., 7.3] {
            discounts.extend([m * size, -m * size]);
        }
        discounts.push(2f64.powi(-3 * k));
    }
    let (bound_answer, bound_refusal) = (q(1e-9) + q(4. * f64::EPSILON), q(1e-9) * q(0.999));
    let (mut answers, mut small, mut diverging) = (0, 0, 0);
    for &r in &retentions {
        for &d in &discounts {
            if d <= -1. {
                continue;
            }
            let unchecked = r / (1. + d - r);
            match infinite_multiple(r, d) {
                Ok(value) => {
                    answers += 1;
                    let (_, error) = exact(r, d, value);
                    let error =
                        error.unwrap_or_else(|| panic!("answer where the sum diverges: {r} {d}"));
                    assert!(error <= bound_answer, "{r} {d} {value}");
                }
                Err(e) if e.to_string() == TOO_SMALL => {
                    small += 1;
                    let (denominator, error) = exact(r, d, unchecked);
                    assert!(denominator > Q::zero(), "{r} {d}");
                    // An infinite unchecked value counts as an error above the bound.
                    if let Some(error) = error {
                        assert!(
                            error > bound_refusal,
                            "{r} {d} refused with an unchecked error {error}"
                        );
                    }
                }
                Err(e) if e.to_string() == DIVERGES => {
                    diverging += 1;
                    let (denominator, _) = exact(r, d, 0.);
                    assert!(denominator <= Q::zero(), "{r} {d}");
                }
                Err(e) => panic!("{r} {d}: {e}"),
            }
        }
    }
    // Every class must occur, or the sweep checks nothing.
    assert!(
        answers > 3_000 && small > 200 && diverging > 200,
        "{answers} {small} {diverging}"
    );
}

/// Realistic units: periods from one a year to hourly, yearly discounts from 0.5% to 30% and yearly retention
/// from 50% to 100% all answer.
#[test]
fn infinite_clv_answers_realistic_units() {
    for periods in [1, 4, 12, 52, 365, 8_760] {
        for annual_discount in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3] {
            for convention in [DiscountConvention::Effective, DiscountConvention::Nominal] {
                let d = per_period_discount(Discount {
                    annual_rate: annual_discount,
                    periods_per_year: periods,
                    convention,
                })
                .unwrap();
                for annual_retention in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999, 0.9999, 1.] {
                    let r = per_period_retention(annual_retention, periods).unwrap();
                    assert!(
                        infinite_multiple(r, d).is_ok(),
                        "{periods} {annual_discount} {annual_retention}"
                    );
                }
            }
        }
    }
}

#[test]
fn discounted_bgbb_small_discounts_answer_via_beta_integral() {
    let fixed = bgbb::Parameters {
        alpha: 1.8,
        beta: 2.4,
        gamma: 1.2,
        delta: 4.1,
    };
    let history = bgbb::History {
        opportunities: 8,
        last_repeat_opportunity: 5,
        repeat_purchases: 3,
        weight: 1.,
    };
    let at_24e5 = bgbb::discounted_expected_purchases(fixed, history, 2.4e-5).unwrap();
    let at_25e5 = bgbb::discounted_expected_purchases(fixed, history, 2.5e-5).unwrap();
    assert!(at_24e5.value > at_25e5.value && at_24e5.value.is_finite());
    assert_eq!(at_24e5.series_terms, 0);
    assert!(at_24e5.remaining_upper_bound <= 2e-14 * at_24e5.value);
    // Daily opportunities at 1% and 3% a year with low dropout now both answer cleanly.
    let low_dropout = bgbb::Parameters {
        alpha: 1.2,
        beta: 4.,
        gamma: 0.5,
        delta: 3.,
    };
    let year = bgbb::History {
        opportunities: 365,
        last_repeat_opportunity: 180,
        repeat_purchases: 25,
        weight: 1.,
    };
    // `(1 + a)^(1/365) - 1` at a = 1% and 3%, written out so that no platform function forms them.
    let (one_percent, three_percent) = (2.7261552008994167e-5, 8.098629905311848e-5);
    let d1 = bgbb::discounted_expected_purchases(low_dropout, year, one_percent).unwrap();
    let d3 = bgbb::discounted_expected_purchases(low_dropout, year, three_percent).unwrap();
    assert!(d1.value > d3.value && d1.value.is_finite());
    assert!(d1.remaining_upper_bound <= 2e-14 * d1.value);
    // A discount so small that 1 / (1 + d) rounds to 1 still refuses.
    assert_eq!(
        bgbb::discounted_expected_purchases(fixed, history, 1e-17)
            .unwrap_err()
            .to_string(),
        "The per-period discount is below floating-point precision."
    );
}

/// With retention one the multiple is `1 / d`. Every discount from `1.12e-7` up answers, since the rounding error
/// of `1 + d` is at most `2^-53`, below `1e-9 * 1.12e-7`. Below that, whether a discount refuses depends on how
/// `1 + d` rounds; the counts are for 90 decimals `m * 10^-k`, `m` from 1.0 to 9.9, in each decade.
#[test]
fn infinite_clv_refusal_line_with_full_retention() {
    let decade = |k: i32| -> usize {
        (10..100)
            .filter(|m| {
                let d: f64 = format!("{}.{}e-{k}", m / 10, m % 10).parse().unwrap();
                infinite_multiple(1., d).is_err()
            })
            .count()
    };
    let counts: Vec<usize> = (5..=18).map(decade).collect();
    assert_eq!(
        counts,
        [0, 0, 0, 45, 86, 90, 90, 90, 90, 90, 90, 90, 90, 90],
        "{counts:?}"
    );
    let mut d = 1.12e-7;
    for _ in 0..100_000 {
        assert!(infinite_multiple(1., d).is_ok(), "{d:e}");
        d = d.next_up();
    }
}
