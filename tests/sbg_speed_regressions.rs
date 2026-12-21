// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Precision checks with independently calculated values.

use marketing::sbg::{Parameters, discounted_lifetime};

/// Expected value derived by hand from the definition (no tool of the crate):
/// with `alpha = 1e-300` every survival `S(t) = prod (beta + k)/(alpha + beta + k)` equals one up to a
/// relative 1e-296, so the case (i) sum is the geometric series `1 / (1 - z) = (1 + d) / d`,
/// 3847.1538461538464907... at the binary64 value of `d = 2.6e-4` (mpmath, 50 digits). The series converges in about 1.3e5 terms, inside the cap of 1,000,000.
/// Previously returned `Err(WorkLimit)` after the full term cap (about 0.1 s). An independent sum gives the value as
/// (1 + d) / d = 3847.1538461538464908 (mpmath, 40 digits) and the needed terms as 121,335.
#[test]
fn tiny_alpha_discounted_lifetime_answers_the_geometric_value() {
    let r = discounted_lifetime(
        Parameters {
            alpha: 1e-300,
            beta: 2.0,
        },
        2.6e-4,
    )
    .expect("a convergent series inside the term cap");
    let expected = 3_847.153_846_153_846_5_f64;
    assert!(
        (r.value - expected).abs() <= 2e-14 * expected,
        "value {}",
        r.value
    );
}

/// Expected value derived by hand: with `alpha = beta = 5e-324`, `S(1) = 1/2` and
/// `S(t) / S(1) = 1` up to a relative 1e-323, so case (i) is `1 + (1/2) z / (1 - z) = 1 + 0.5 / d`,
/// 5.99999999999999972... at the binary64 value of `d = 0.1` (mpmath, 50 digits), which rounds to 6.0.
/// The series converges in about 330 terms. Previously returned `Err(WorkLimit)` after 1,000,000 terms (0.5 s).
#[test]
fn subnormal_shapes_discounted_lifetime_answers_the_geometric_value() {
    let r = discounted_lifetime(
        Parameters {
            alpha: 5e-324,
            beta: 5e-324,
        },
        0.1,
    )
    .expect("a convergent series inside the term cap");
    assert!((r.value - 6.0).abs() <= 2e-14 * 6.0, "value {}", r.value);
}

/// The Regular segment estimates come from Fader and Hardie (2007),
/// "How to Project Customer Retention", Journal of Interactive Marketing 21(1),
/// 76–90, doi:10.1002/dir.20074.
/// Daily periods at a 1 % yearly rate, `d = 1.01^(1/365) - 1`, here the binary64 value
/// `2.7261552008939205e-5` that `1.01_f64.powf(1.0 / 365.0) - 1.0` gives, with the published shapes
/// `alpha = 0.704, beta = 1.182` that the `discounted_series` documentation uses. Expected value
/// 67.602457352482556746 from two routes (direct
/// summation at 60 digits with the geometric tail bound, and the Beta-mixture integral by `mp.quad`;
/// they agree to 2.3e-27). Previously returned `Err(WorkLimit)` at the term cap of 1,000,000.
#[test]
fn daily_one_percent_discounted_lifetime_answers() {
    let r = discounted_lifetime(
        Parameters {
            alpha: 0.704,
            beta: 1.182,
        },
        2.726_155_200_893_920_5e-5,
    )
    .expect("a convergent series with a representable value");
    let expected = 67.602_457_352_482_56_f64;
    assert!(
        (r.value - expected).abs() <= 2e-14 * expected,
        "value {}",
        r.value
    );
}

/// With both shapes below 1e-200, the first retention is beta/(alpha+beta).
/// All subsequent retentions are within 1e-200 of one. At d=1/8 the
/// undiscounted renewal plus later payments is 9 times that first retention.
/// The dates of the initial payment differ between the three timings.
#[test]
fn tiny_shapes_respect_renewal_timing_and_the_term_budget() {
    use marketing::sbg::discounted_series;
    for (alpha, beta, retention) in [
        (5e-324, 5e-324, 0.5),
        (1e-250, 3e-250, 0.75),
        (2e-250, 1e-250, 1. / 3.),
    ] {
        let p = Parameters { alpha, beta };
        for (n, value) in [
            (None, 1. + 8. * retention),
            (Some(1), 9. * retention),
            (Some(2), 9.),
            (Some(u32::MAX), 9.),
        ] {
            assert!(discounted_series(p, 0.125, n, 2e-14, 1).is_err());
            let r = discounted_series(p, 0.125, n, 2e-14, 2).unwrap();
            assert_eq!(r.series_terms, 2);
            assert!((r.value - value).abs() <= value * 2e-14);
            assert!(r.remaining_upper_bound > 0. && r.remaining_upper_bound <= r.value * 2e-14);
        }
    }
}
