// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// The Qini curve scales the control conversions of a prefix by the treated-to-control ratio of
// that prefix (Radcliffe 2007, Section 4.2, equation (6)), not by the ratio of the whole sample.
// With one observation per bin, each bin's cumulative value is that equation on the first rows.

use marketing::targeting::qini_curve;

/// Reads a cumulative value that is a plain number or an optional one, so that this check
/// builds against both forms of the field.
trait CumulativeValue {
    fn value(self) -> Option<f64>;
}

impl CumulativeValue for f64 {
    fn value(self) -> Option<f64> {
        Some(self)
    }
}

impl CumulativeValue for Option<f64> {
    fn value(self) -> Option<f64> {
        self
    }
}

#[test]
fn bin_cumulative_values_use_the_within_prefix_ratio() {
    // Ranked: T+ C- T+ T- C+ C-.
    let scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4];
    let treated = [true, false, true, true, false, false];
    let outcomes = [true, false, true, false, true, false];
    let curve = qini_curve(&scores, &treated, &outcomes, 6).unwrap();

    // Prefix of five: Y_T = 2, Y_C = 1, N_T = 3, N_C = 2, so 2 - 1 * 3 / 2 = 0.5.
    // The whole-sample ratio N_T / N_C = 1 would give 1.0 instead.
    assert_eq!(
        curve.bins[4].cumulative_incremental_conversions.value(),
        Some(0.5)
    );
    // Prefix of four: 2 - 0 * 3 / 1 = 2; prefix of two: 1 - 0 * 1 / 1 = 1.
    assert_eq!(
        curve.bins[3].cumulative_incremental_conversions.value(),
        Some(2.0)
    );
    assert_eq!(
        curve.bins[1].cumulative_incremental_conversions.value(),
        Some(1.0)
    );
    // Everyone: 2 - 1 * 3 / 3 = 1, the same under both ratios.
    assert_eq!(
        curve.bins[5].cumulative_incremental_conversions.value(),
        Some(1.0)
    );
    assert_eq!(curve.total_incremental_conversions, 1.0);
}
