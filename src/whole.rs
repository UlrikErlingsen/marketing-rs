// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The one way out for a list that is a whole: a distribution, the shares of a market, weights.

use crate::exact_sum::ExactSum;

/// Divides nonnegative parts by their exact total, rounded once, and returns that total.
///
/// The rounded total is at least as large as each part, so that no share is above 1. The shares add up to 1 but for
/// the rounding of each division. When the total is 1 to the last digit, every part keeps its bits. Without a finite
/// positive total the parts stay as they are, for the caller to refuse or to report.
pub(crate) fn shares_out(parts: &mut [f64]) -> f64 {
    let total = total(parts);
    if total > 0.0 && total.is_finite() {
        for part in parts {
            *part = if *part == 0.0 { 0.0 } else { *part / total };
        }
    }
    total
}

/// The exact total of nonnegative parts, rounded once. Not finite when a part or the total is not.
pub(crate) fn total(parts: &[f64]) -> f64 {
    let mut sum = ExactSum::new();
    for &part in parts {
        if !part.is_finite() {
            return f64::NAN;
        }
        sum.add(part);
    }
    sum.sum("").unwrap_or(f64::INFINITY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_stay_below_one_and_add_up() {
        // The plain sum of these is 0.9999999999999999, the exact one rounds to 1.
        let mut tenths = [0.1; 10];
        assert_eq!(shares_out(&mut tenths), 1.0);
        assert_eq!(tenths, [0.1; 10]);
        for scale in [5e-324, 1e-300, 1.0, 1e308] {
            let mut parts = [scale, 0.0, -0.0];
            shares_out(&mut parts);
            assert_eq!(
                parts.map(f64::to_bits),
                [1.0_f64, 0.0, 0.0].map(f64::to_bits)
            );
        }
        assert_eq!(shares_out(&mut [1e308; 3]), f64::INFINITY);
        assert!(shares_out(&mut [f64::NAN, 1.0]).is_nan());
        assert_eq!(shares_out(&mut [0.0; 2]), 0.0);
    }
}
