// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Rounding and refusals of `changepoint::pelt_segment`: segments whose spread is a tiny fraction of
//! the range of the series, and constant values that no segment can hold alone.

use marketing::changepoint::{PeltCost, PeltInput, PeltResult, pelt_segment};

/// SplitMix64 values between -1 and 1. Both ends are reached.
fn shape(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed;
    let mut y: Vec<f64> = (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = state;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            (x >> 11) as f64 / 2f64.powi(52) - 1.0
        })
        .collect();
    y[n / 3] = 1.0;
    y[2 * n / 3] = -1.0;
    y
}

fn segment(series: &[f64], cost: PeltCost, penalty: f64) -> PeltResult {
    pelt_segment(&PeltInput {
        series,
        cost,
        penalty,
        min_segment_len: 10,
    })
    .unwrap()
}

/// Changepoints strictly inside the part that starts at `from`, counted from there.
fn inside(result: &PeltResult, from: usize) -> Vec<usize> {
    result
        .changepoints
        .iter()
        .filter(|&&c| c > from)
        .map(|c| c - from)
        .collect()
}

/// Forty series at the two factors where running totals in plain binary64 would lose the digits of
/// the quiet part, four at the others.
fn series_at(exponent: i32) -> u64 {
    if matches!(exponent, 7 | 8) { 40 } else { 4 }
}

/// The quiet part, around `level`, after a loud part of the same shape.
fn check_after_loud(level: f64, exponents: &[i32]) {
    let mut wrong = Vec::new();
    for &exponent in exponents {
        let factor = 10f64.powi(-exponent);
        for seed in 0..series_at(exponent) {
            let loud = shape(seed, 200);
            // Around a level the values are rounded. The part alone holds the same rounded values.
            let quiet: Vec<f64> = loud.iter().map(|v| level + v * factor).collect();
            let alone = segment(&quiet, PeltCost::GaussianMeanVar, 20.0);
            let all: Vec<f64> = loud.iter().chain(&quiet).copied().collect();
            let both = segment(&all, PeltCost::GaussianMeanVar, 20.0);
            if inside(&both, 200) != alone.changepoints {
                wrong.push((exponent, seed));
            }
        }
    }
    assert!(wrong.is_empty(), "{} series: {wrong:?}", wrong.len());
}

#[test]
fn a_quiet_part_around_zero_keeps_its_own_changepoints() {
    check_after_loud(0.0, &[3, 8, 9, 100]);
}

#[test]
fn a_less_quiet_part_around_zero_keeps_its_own_changepoints() {
    check_after_loud(0.0, &[5, 7, 12]);
}

#[test]
fn a_quiet_part_around_a_level_keeps_its_own_changepoints() {
    check_after_loud(0.375, &[3, 8, 9, 12]);
}

#[test]
fn a_less_quiet_part_around_a_level_keeps_its_own_changepoints() {
    check_after_loud(0.375, &[5, 7]);
}

#[test]
fn a_quiet_part_keeps_its_mean_shifts_after_large_exact_levels() {
    let mut wrong = Vec::new();
    for exponent in [3, 7, 8, 9, 12, 100] {
        let factor = 10f64.powi(-exponent);
        for seed in 0..series_at(exponent) {
            // The levels -1 and 1 have no spread and cost nothing. Only the quiet part costs.
            let mut all = vec![-1.0; 100];
            all.extend([1.0; 100]);
            let quiet: Vec<f64> = shape(seed, 200)
                .iter()
                .enumerate()
                .map(|(i, v)| (v + f64::from(u8::from(i >= 120))) * factor)
                .collect();
            all.extend(&quiet);
            let penalty = 6.0 * factor * factor;
            let alone = segment(&quiet, PeltCost::QuadraticMean, penalty);
            let both = segment(&all, PeltCost::QuadraticMean, penalty);
            if inside(&both, 200) != alone.changepoints {
                wrong.push((exponent, seed));
            }
        }
    }
    assert!(wrong.is_empty(), "{} series: {wrong:?}", wrong.len());
}

#[test]
fn a_spread_of_one_rounding_step_has_the_right_variance() {
    // The mean of c and c + 1 is not a binary64 number here. The variance is exactly 1/4.
    let c = 2f64.powi(53) - 2.0;
    for series in [vec![c, c + 1.0], vec![0.0, 0.5, c, c + 1.0]] {
        for cost in [PeltCost::QuadraticMean, PeltCost::GaussianMeanVar] {
            let r = pelt_segment(&PeltInput {
                series: &series,
                cost,
                penalty: 1e-3,
                min_segment_len: 2,
            })
            .unwrap();
            assert_eq!(r.segments.last().unwrap().variance, 0.25, "{series:?}");
        }
    }
}

#[test]
fn constant_values_are_refused_only_where_a_segment_can_end() {
    let run = |series: &[f64]| {
        pelt_segment(&PeltInput {
            series,
            cost: PeltCost::GaussianMeanVar,
            penalty: 1.0,
            min_segment_len: 2,
        })
    };
    // A part 2, 2 would leave the last value alone. Every possible segment has a spread.
    assert!(run(&[1.0, 3.0, 2.0, 2.0, 5.0]).is_ok());
    // Here the part 2, 2 can end the series.
    let refused = run(&[1.0, 3.0, 2.0, 2.0]).unwrap_err();
    assert_eq!(refused.kind(), marketing::ErrorKind::NotIdentified);
}
