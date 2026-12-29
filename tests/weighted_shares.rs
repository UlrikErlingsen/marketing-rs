// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Weighted quantiles where the share of the weights equals the confidence, and weights near both
//! ends of the binary64 range.

use marketing::ErrorKind;
use marketing::risk::{
    CvarInput, WeightedCvarInput, WeightedExceedanceInput, cvar, weighted_cvar,
    weighted_exceedance_curve,
};

const LOSSES: [f64; 3] = [1.0, 2.0, 3.0];

#[test]
fn a_share_equal_to_the_confidence_is_reached() {
    let confidence_level = 5.0 / 6.0;
    let repeated = cvar(&CvarInput {
        losses: &[1.0, 1.0, 1.0, 2.0, 2.0, 3.0],
        confidence_level,
    })
    .unwrap();
    assert_eq!((repeated.var, repeated.var_upper), (2.0, 3.0));
    // The last three factors put the weights at the ends of the range, still without rounding.
    for factor in [
        1.0,
        7.0,
        2f64.powi(-1022),
        f64::from_bits(1),
        2f64.powi(1021),
    ] {
        let weights = [3.0, 2.0, 1.0].map(|w| w * factor);
        let r = weighted_cvar(&WeightedCvarInput {
            losses: &LOSSES,
            weights: &weights,
            confidence_level,
        })
        .unwrap();
        assert_eq!((r.var, r.var_upper), (2.0, 3.0), "factor {factor:e}");
        assert!((r.cvar - 3.0).abs() < 1e-12);
        let curve = weighted_exceedance_curve(&WeightedExceedanceInput {
            losses: &LOSSES,
            weights: Some(&weights),
            quantiles: &[0.5, confidence_level],
        })
        .unwrap();
        assert_eq!((curve[0].loss, curve[1].loss), (1.0, 2.0));
        assert_eq!(curve[0].exceedance_probability, 0.5);
        assert_eq!(curve[1].exceedance_probability, 1.0 / 6.0);
    }
}

/// Equal weights that are rounded when stored, so that their sums round too.
#[test]
fn equal_weights_follow_the_count() {
    let losses: Vec<_> = (1..=12).map(f64::from).collect();
    for weight in [0.1, 0.3, 1.0 / 12.0] {
        let weights = [weight; 12];
        for count in 1..12 {
            let confidence_level = count as f64 / 12.0;
            let r = weighted_cvar(&WeightedCvarInput {
                losses: &losses,
                weights: &weights,
                confidence_level,
            })
            .unwrap();
            assert_eq!((r.var, r.var_upper), (count as f64, count as f64 + 1.0));
            let curve = weighted_exceedance_curve(&WeightedExceedanceInput {
                losses: &losses,
                weights: Some(&weights),
                quantiles: &[confidence_level],
            })
            .unwrap();
            assert_eq!(curve[0].loss, count as f64);
            assert_eq!(curve[0].exceedance_probability, (12 - count) as f64 / 12.0);
        }
    }
}

#[test]
fn a_weight_far_below_the_largest() {
    let run = |losses: [f64; 2], weights: [f64; 2]| {
        weighted_cvar(&WeightedCvarInput {
            losses: &losses,
            weights: &weights,
            confidence_level: 0.5,
        })
    };
    // The small weight has no exact scaled form. It carries the whole tail mean when the other
    // loss is zero, and none of its digits when the other loss is one.
    for (small, large) in [(1e-320, 1e300), (3e-20, 2e303), (1e-22, 7e300)] {
        let err = run([0.0, 1e300], [large, small]).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::BelowNormal);
        assert_eq!(run([1.0, 1e300], [large, small]).unwrap().cvar, 1.0);
    }
    // A power-of-two ratio stays exact, so the answer does too.
    let r = run([0.0, 2f64.powi(1000)], [2f64.powi(1000), 2f64.powi(-74)]);
    assert_eq!(r.unwrap().cvar, 2f64.powi(-73));
}
