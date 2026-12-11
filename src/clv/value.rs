// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Customer value from a margin, the expected spend per transaction and the
//! discounted expected transactions. The item is re-exported from
//! [`crate::clv`], where its documentation renders.

use super::invalid;

/// Customer value as `margin * expected_spend * discounted_transactions`.
///
/// Stated in Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "RFM and
/// CLV: Using Iso-Value Curves for Customer Base Analysis", *Journal of
/// Marketing Research* 42(4), 415-430, equation (1), page 417,
/// <https://doi.org/10.1509/jmkr.2005.42.4.415>.
///
/// Symbols: the article writes `CLV = margin × revenue/transaction × DET`.
/// `margin_fraction` is its margin, `expected_spend` its revenue per transaction and
/// `discounted_transactions` its discounted expected transactions (DET).
///
/// The margin is a fraction of revenue, the contribution margin in the
/// article's text, so 35% is `0.35`. A fraction above 1 refuses, because a
/// margin above all of the revenue does not exist; this catches 35 entered for
/// 35%. A negative margin, for a customer served at a loss, is accepted with no
/// lower limit, as in
/// [`constant_margin_value`](crate::clv::constant_margin_value), whose margin
/// is an amount per period. The margin must be finite. The expected spend is the expected revenue per transaction, for
/// example from [`gamma_gamma::conditional_mean`](crate::gamma_gamma::conditional_mean).
/// The discounted transactions are, for example, from
/// [`pareto_nbd::discounted_expected_purchases`](crate::pareto_nbd::discounted_expected_purchases).
/// The function takes the three numbers, so any spend model combines with any
/// transaction model. The value is in the currency of the spend and has no
/// acquisition cost.
///
/// The result is the exact product of the three inputs rounded once to the
/// nearest binary64 number, ties to even. The product is formed exactly in
/// integers from the three significands, so no intermediate result overflows
/// or underflows, and the result does not depend on the order in which the
/// three numbers are multiplied. The positions of the arguments are not
/// interchangeable, because only the margin may be negative. If any input is
/// zero the result is positive zero.
///
/// Returns an error, checked in this order, when the margin is not finite,
/// when the margin is above 1, when the expected spend is not finite or is negative, when the discounted
/// transactions are not finite or are negative, when the rounded product is
/// infinite, and when no input is zero but the rounded product is below the
/// smallest normal number `f64::MIN_POSITIVE` in magnitude. The refusal
/// applies to the rounded product, so an exact product whose magnitude is at
/// least `2^-1022 - 2^-1075` and below `2^-1022` rounds to `f64::MIN_POSITIVE`
/// in magnitude and is returned.
///
/// ```
/// use marketing::{clv, gamma_gamma, pareto_nbd};
///
/// let spend = gamma_gamma::conditional_mean(
///     gamma_gamma::Parameters { p: 5.0, q: 4.0, v: 20.0 },
///     4,
///     40.0,
/// )?;
/// let transactions = pareto_nbd::discounted_expected_purchases(
///     pareto_nbd::Parameters { r: 0.5, alpha: 10.0, s: 0.75, beta: 12.0 },
///     pareto_nbd::History::new(4, 30.0, 40.0),
///     0.002,
/// )?;
/// let value = clv::discounted_transactions_value(0.3, spend, transactions)?;
/// assert!(value > 0.0);
///
/// assert_eq!(clv::discounted_transactions_value(0.25, 40.0, 6.0)?, 60.0);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn discounted_transactions_value(
    margin_fraction: f64,
    expected_spend: f64,
    discounted_transactions: f64,
) -> Result<f64, crate::Error> {
    let margin = margin_fraction;
    if !margin.is_finite() {
        return Err(invalid("Margin must be finite."));
    }
    if margin > 1. {
        return Err(invalid(
            "The margin is a fraction of revenue and must not exceed 1; enter 0.35 for 35%.",
        ));
    }
    if !expected_spend.is_finite() || expected_spend < 0. {
        return Err(invalid("Expected spend must be finite and not negative."));
    }
    if !discounted_transactions.is_finite() || discounted_transactions < 0. {
        return Err(invalid(
            "Discounted expected transactions must be finite and not negative.",
        ));
    }
    if margin == 0. || expected_spend == 0. || discounted_transactions == 0. {
        return Ok(0.);
    }
    let negative = margin < 0.;
    let (m1, e1) = significand(margin);
    let (m2, e2) = significand(expected_spend);
    let (m3, e3) = significand(discounted_transactions);
    // Exact product of three significands below 2^53: at most 159 bits, held
    // as `high * 2^64 + low`.
    let pair = u128::from(m1) * u128::from(m2);
    let low_part = (pair & u128::from(u64::MAX)) * u128::from(m3);
    let high = (pair >> 64) * u128::from(m3) + (low_part >> 64);
    let low = low_part as u64;
    let mut scale = e1 + e2 + e3;
    // Fold to 128 bits, keeping every dropped bit in `sticky`.
    let (mut product, mut sticky) = (u128::from(low), false);
    if high != 0 {
        let fold = 128 - high.leading_zeros() as i32;
        if fold > 64 {
            let s = fold - 64;
            product = (high << (64 - s)) | u128::from(low >> s);
            sticky = low & ((1u64 << s) - 1) != 0;
            scale += s;
        } else {
            product = (high << 64) | u128::from(low);
        }
    }
    let bits = 128 - product.leading_zeros() as i32;
    let top = bits - 1 + scale;
    if top >= 1024 {
        return Err(overflow());
    }
    if top < -1023 {
        return Err(underflow());
    }
    // Quantum of the binary64 grid at this magnitude: 53 significant bits for
    // normal numbers, the subnormal spacing 2^-1074 below 2^-1022.
    let quantum = (top - 52).max(-1074);
    let shift = quantum - scale;
    let mut kept = if shift <= 0 {
        product << -shift
    } else {
        let kept = product >> shift;
        let rest = product & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        if rest > half || (rest == half && (sticky || kept & 1 == 1)) {
            kept + 1
        } else {
            kept
        }
    } as u64;
    let mut exponent = quantum;
    if kept == 1 << 53 {
        kept = 1 << 52;
        exponent += 1;
    }
    if kept < 1 << 52 {
        return Err(underflow());
    }
    let biased = exponent + 1075;
    if biased > 2046 {
        return Err(overflow());
    }
    let magnitude = ((biased as u64) << 52) | (kept - (1 << 52));
    Ok(f64::from_bits(magnitude | (u64::from(negative) << 63)))
}

/// Integer significand and power of two of a nonzero finite number, ignoring sign.
fn significand(x: f64) -> (u64, i32) {
    let bits = x.to_bits();
    let fraction = bits & ((1 << 52) - 1);
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        (fraction, -1074)
    } else {
        (fraction | 1 << 52, biased - 1075)
    }
}
fn overflow() -> crate::Error {
    crate::Error::out_of_range("Customer value exceeds the finite numerical range.")
}
fn underflow() -> crate::Error {
    crate::Error::below_normal_unvalued("Customer value is below the smallest normal number.")
}
