// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Survival, retention, likelihood and expected lifetime at tiny shapes, where
//! adding and then subtracting a renewal index lost the shape, and where a
//! probability quotient underflows while its logarithm is representable.
use marketing::sbg::{self, Parameters};

#[test]
fn tiny_shapes_preserve_renewal_identities() {
    let p = Parameters {
        alpha: 1e-20,
        beta: 1e-20,
    };
    assert_eq!(sbg::survival(p, 1).unwrap(), 0.5);
    assert_eq!(sbg::retention(p, 1).unwrap(), 0.5);
    let ll = sbg::log_likelihood(p, &[41, 28, 15]).unwrap();
    assert!(ll.is_finite());
}

#[test]
fn near_one_shape_uses_the_positive_undiscounted_numerator() {
    let p = Parameters {
        alpha: f64::from_bits(1f64.to_bits() + 1),
        beta: 1e-20,
    };
    let expected = 1. + p.beta / (p.alpha - 1.);
    let got = sbg::expected_lifetime(p).unwrap().unwrap();
    assert!((got - expected).abs() <= 4. * f64::EPSILON * expected);
}

#[test]
fn underflowing_probabilities_keep_a_representable_likelihood() {
    let p = Parameters {
        alpha: 1e300,
        beta: 1e-300,
    };
    // The probabilities underflow, but their logarithms remain representable. With beta / alpha = 1e-600,
    // P(T = 2) is about 1e-600, P(T = 3) about 1e-900 and S(3) about 2e-1200, so for survivors [s0, s1, s2, s3] the
    // log likelihood is about -((s1 - s2) 600 + (s2 - s3) 900 + s3 1200) ln 10 + s3 ln 2. The cohort is
    // four_counts of tools/reference/sbg_edge_cohorts/generate.py.
    let likelihood = sbg::log_likelihood(p, &[40, 31, 27, 23]).unwrap();
    let expected = -(4. * 600. + 4. * 900. + 23. * 1200.) * 10_f64.ln() + 23. * 2_f64.ln();
    assert!((likelihood - expected).abs() <= 32. * f64::EPSILON * expected.abs());
    // A log1p likelihood retains the strictly negative loss when survival rounds to one.
    let tiny = sbg::log_likelihood(
        Parameters {
            alpha: 1e-20,
            beta: 1.,
        },
        &[29, 29, 29],
    )
    .unwrap();
    let expected = -4.35e-19_f64;
    assert!((tiny - expected).abs() <= 2e-12 * expected.abs());
    assert!(
        sbg::expected_lifetime(Parameters {
            alpha: f64::from_bits(1f64.to_bits() + 1),
            beta: 1e308
        })
        .is_err()
    );
}

#[test]
fn fit_refuses_more_than_10000_observed_periods_before_optimizing() {
    let at_limit = vec![37; 10001];
    let over = vec![37; 10002];
    let p = Parameters {
        alpha: 1.,
        beta: 1.,
    };
    assert!(sbg::log_likelihood(p, &at_limit).is_ok());
    assert_eq!(
        sbg::log_likelihood(p, &over).unwrap_err().to_string(),
        "sBG likelihood exceeds 10000 observed periods."
    );
    assert_eq!(
        sbg::fit(&over).unwrap_err().to_string(),
        "sBG likelihood exceeds 10000 observed periods."
    );
}
