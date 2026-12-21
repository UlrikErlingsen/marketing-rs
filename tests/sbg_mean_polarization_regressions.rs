// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Precision checks with independently calculated values.

use marketing::sbg::{MeanPolarization, mean_polarization_log_likelihood};

/// The rustdoc of `mean_polarization_log_likelihood` promises an
/// `InsufficientPrecision` refusal when the loss terms cannot be resolved within 2e-14 relative error.
/// With `mean_churn = 3e-308` (a normal number) and `polarization = 1 - 2^-53`, the churn numerator
/// `mean_churn * (1 - polarization)` is subnormal (the exact product is about 3.3307e-324 and rounds to
/// 4.94e-324). The value from definitions is -198232.58643083808731 (Fader and Hardie 2007 eq. B3 with
/// loggamma Beta functions and, separately, the product of conditional probabilities, both in mpmath at
/// 400 digits).
/// The right answer is that value within 2e-14, or the documented refusal.
#[test]
fn subnormal_churn_numerator_meets_documented_resolution() {
    let mp = MeanPolarization {
        mean_churn: 3e-308,
        polarization: 0.9999999999999999,
    };
    let expected = -198_232.586_430_838_1_f64;
    match mean_polarization_log_likelihood(mp, &[1000, 900, 810, 729]) {
        Err(e) => assert_eq!(e.kind(), marketing::ErrorKind::InsufficientPrecision),
        Ok(v) => assert!(
            ((v - expected) / expected).abs() <= 2e-14,
            "got {v:.16e}, expected {expected:.16e} or InsufficientPrecision"
        ),
    }
}

/// `mean_churn = 1e-300`, `polarization = 1 - 2^-53`: the value from definitions is
/// -193538.30587945605 (mpmath at 400 digits). The right answer is that value within the documented
/// 2e-14 resolution, or the documented refusal.
#[test]
fn tiny_mean_near_full_polarization_meets_documented_resolution() {
    let mp = MeanPolarization {
        mean_churn: 1e-300,
        polarization: 0.9999999999999999,
    };
    let expected = -193_538.305_879_456_05_f64;
    match mean_polarization_log_likelihood(mp, &[1000, 900, 810, 729]) {
        Err(e) => assert_eq!(e.kind(), marketing::ErrorKind::InsufficientPrecision),
        Ok(v) => assert!(
            ((v - expected) / expected).abs() <= 2e-14,
            "got {v:.16e}, expected {expected:.16e} or InsufficientPrecision"
        ),
    }
}
