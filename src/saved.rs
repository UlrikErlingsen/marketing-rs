// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Comparisons between redundant fields of a saved result.

pub(crate) const ROUNDING: f64 = 1e-9;

pub(crate) fn probability(p: f64) -> bool {
    (0.0..=1.0).contains(&p)
}

// The fit can round a tiny numerator before dividing it by a small
// standard error. In conditional logit the standardized information
// per choice is at most the number of alternatives, so the division
// can magnify the rounding by up to sqrt(500_000). Using the smallest
// normal scale leaves over four million subnormal spacings.
pub(crate) fn agrees(a: f64, b: f64, scale: f64) -> bool {
    (a - b).abs() <= ROUNDING * scale.max(f64::MIN_POSITIVE)
}

/// Whether `ratio` can be `value / standard_error`, as a fit computed it before it was saved.
///
/// A fit returns finite numbers, and no value or standard error between zero and the smallest normal number, where digits
/// are lost. `f64::MAX` with either sign stands for a ratio that is too large to store. A value of zero has the ratio zero.
pub(crate) fn ratio_agrees(value: f64, standard_error: f64, ratio: f64) -> bool {
    let normal_or_zero = |v: f64| v == 0.0 || v.is_normal();
    if !normal_or_zero(value)
        || !normal_or_zero(standard_error)
        || standard_error < 0.0
        || !ratio.is_finite()
    {
        return false;
    }
    if value == 0.0 || ratio * value.signum() < 0.0 {
        return value == 0.0 && ratio == 0.0;
    }
    if standard_error == 0.0 {
        return ratio == f64::MAX.copysign(value);
    }
    // Rescaling can move a finite quotient across the overflow boundary.
    let expected = (value / standard_error).clamp(-f64::MAX, f64::MAX);
    agrees(ratio, expected, expected.abs())
}
