// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Independent values of the BG/NBD likelihood (Fader, Hardie and Lee, 2005,
//! equations 3–4). The two densities are Gamma(r+x)/Gamma(r) times
//! alpha^r/(alpha+t)^(r+x), times B(a,b+x)/B(a,b) for t=T and
//! B(a+1,b+x-1)/B(a,b) for t=tx when x>0. Sum, then take the log.
//! Calculated with mpmath at 90 decimal digits for the exact binary64 inputs.
//! Each test allows 2e-12 relative to the larger of the value's size and 1.

use marketing::bgnbd::{History, Parameters, log_likelihood};

#[test]
fn concentrated_shapes_and_tiny_dropout_denominators() {
    let cases: [([f64; 4], u32, f64, f64, f64); 10] = [
        (
            [0.41, 3.8, 2710000.0, 8890000.0],
            0,
            0.0,
            33.0,
            -0.9309036791614435,
        ),
        (
            [0.41, 3.8, 2710000.0, 8890000.0],
            1,
            12.0,
            33.0,
            -4.998848583127341,
        ),
        (
            [0.41, 3.8, 2710000.0, 8890000.0],
            5,
            12.0,
            33.0,
            -13.827186810232805,
        ),
        (
            [0.41, 3.8, 2710000.0, 8890000.0],
            512,
            12.0,
            33.0,
            1130.4822992882043,
        ),
        (
            [0.41, 3.8, 2710000.0, 8890000.0],
            513,
            12.0,
            33.0,
            1133.695349727126,
        ),
        (
            [0.41, 3.8, 2710000.0, 8890000.0],
            100000,
            12.0,
            33.0,
            748811.6057092977,
        ),
        ([0.31, 1.7, 3.0, 1e-32], 1, 1.0, 2.0, -2.3078480463171434),
        (
            [1000000.0, 1000000.0, 0.1, 2.0],
            513,
            500.0,
            501.0,
            -501.5785473054609,
        ),
        ([1e+30, 1e+30, 1e-12, 1e+30], 512, 1.0, 2.0, -2.0),
        ([1e+30, 1e+30, 1e-12, 1e+30], 513, 1.0, 2.0, -2.0),
    ];
    for ([r, alpha, a, b], repeat_purchases, last_repeat_age, observed_age, expected) in cases {
        let p = Parameters { r, alpha, a, b };
        let h = History {
            repeat_purchases,
            last_repeat_age,
            observed_age,
            weight: 1.,
        };
        let value = log_likelihood(p, h).unwrap();
        assert!(
            (value - expected).abs() <= 2e-12 * expected.abs().max(1.),
            "{p:?} {h:?}: {value}, expected {expected}"
        );
    }
}

// Fader, Hardie and Lee (2005), equations 3–4, evaluated with mpmath
// at 440 decimal digits using the two beta functions and rising factorial
// directly. The first two cases exercise each lower gamma argument near
// zero. The third puts the large purchase ratio near e, with a small
// dropout adjustment after a billion repeats.
#[test]
fn long_histories_keep_small_shapes_and_small_differences() {
    let cases: [([f64; 4], u32, f64, f64, f64); 3] = [
        (
            [f64::from_bits(2), 8., 2500., 4.],
            720,
            1.,
            3.,
            0.25596174226422963,
        ),
        (
            [0.51, 3., 2000., f64::from_bits(1)],
            1025,
            7.,
            10.,
            1037.517878989927,
        ),
        (
            [0.125, 367879441.17144233, 0.125, 1e8],
            1_000_000_000,
            1.,
            2.,
            -14.608005086399071,
        ),
    ];
    for ([r, alpha, a, b], repeat_purchases, last_repeat_age, observed_age, expected) in cases {
        let p = Parameters { r, alpha, a, b };
        let h = History {
            repeat_purchases,
            last_repeat_age,
            observed_age,
            weight: 1.,
        };
        let value = log_likelihood(p, h).unwrap();
        assert!(
            (value - expected).abs() <= 2e-12 * expected.abs().max(1.),
            "{p:?} {h:?}: {value}, expected {expected}"
        );
    }
}
