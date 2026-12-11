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

//! Descriptive cost per result and attributed revenue per unit of spend.
//!
//! CPM is cost per 1,000 supplied comparable views. CPC is cost per click.
//! Cost per redemption divides the supplied cost by recorded redemptions.
//! ROAS divides attributed revenue by advertising spend. It does not measure profit
//! or establish that advertising caused revenue. Use the same currency, accounting
//! basis and period for related amounts. Compare counts only when their definitions
//! agree. These functions do not choose attribution rules or convert currencies.
//!
//! The calculation divides before multiplying by the scale. It returns an error
//! for nonfinite inputs, a nonpositive denominator, overflow, underflow of a nonzero
//! intermediate or result, or a nonzero subnormal intermediate or result. For an
//! admitted nonzero result the relative rounding error against the exact real
//! calculation on the supplied binary64 inputs is at most `2^-50`. Exact zero and
//! its IEEE 754 sign are preserved. Negative numerators can represent refunds.
//!
//! These are standard definitions, stated here without a published source:
//!
//! - CPM: `cost / views * 1000`, cost per 1,000 views, with the caller's count of
//!   comparable views as the exposure count.
//! - CPC: `cost / clicks`, cost per click.
//! - Cost per redemption: `cost / redemptions`, the same cost-per-result division
//!   with recorded redemptions.
//! - ROAS: `revenue / spend`, a plain ratio, not a percentage, so `4.0` means four
//!   units of attributed revenue for each unit of spend.

use crate::Error;

/// Divides `numerator` by `denominator`, then multiplies by `scale`.
///
/// All arguments must be finite and the denominator must be positive. The scale
/// may be zero or negative. A nonzero division intermediate and a nonzero result
/// must both be normal finite binary64 values. The function returns [`Error`]
/// when these conditions fail, including underflow to zero from nonzero operands.
/// Changing units cannot recover an underflowed intermediate within this function.
///
/// ```
/// use marketing::cost_metrics::safe_ratio;
/// assert_eq!(safe_ratio(12.0, 3.0, 1000.0).unwrap(), 4000.0);
/// assert!(safe_ratio(12.0, 0.0, 1.0).is_err());
/// ```
///
/// Error kinds: [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for an input that is
/// not finite or a denominator that is not positive;
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) for a quotient or a scaled ratio outside
/// the normal binary64 range. The four ratios below have the same kinds.
pub fn safe_ratio(numerator: f64, denominator: f64, scale: f64) -> Result<f64, Error> {
    if !numerator.is_finite() || !denominator.is_finite() || !scale.is_finite() {
        return Err(crate::Error::invalid("ratio inputs must be finite"));
    }
    if denominator <= 0.0 {
        return Err(crate::Error::invalid("ratio denominator must be positive"));
    }
    let quotient = numerator / denominator;
    if !quotient.is_finite() || (numerator != 0.0 && quotient == 0.0) || quotient.is_subnormal() {
        return Err(crate::Error::out_of_range(
            "ratio division is outside the supported numerical range",
        ));
    }
    let result = quotient * scale;
    if !result.is_finite()
        || (quotient != 0.0 && scale != 0.0 && result == 0.0)
        || result.is_subnormal()
    {
        return Err(crate::Error::out_of_range(
            "scaled ratio is outside the supported numerical range",
        ));
    }
    Ok(result)
}

/// Cost per 1,000 supplied comparable views, computed as `cost / views * 1000`.
///
/// The cost and count must cover the same period and scope. A view is the caller's
/// unit, and this function does not equate it with unique reach or a platform's
/// impression definition. See [`safe_ratio`] for numerical admission rules.
pub fn cpm(cost: f64, views: f64) -> Result<f64, Error> {
    safe_ratio(cost, views, 1000.0)
}

/// Cost per click, computed as `cost / clicks`.
///
/// Cost and clicks must have matching scope and period. See [`safe_ratio`] for
/// numerical admission rules.
pub fn cpc(cost: f64, clicks: f64) -> Result<f64, Error> {
    safe_ratio(cost, clicks, 1.0)
}

/// Cost per recorded redemption, computed as `cost / redemptions`.
///
/// Use the cost assigned to the same set of redemptions. A redemption need not be
/// an incremental purchase. See [`safe_ratio`] for numerical admission rules.
pub fn cost_per_redemption(cost: f64, redemptions: f64) -> Result<f64, Error> {
    safe_ratio(cost, redemptions, 1.0)
}

/// Attributed revenue per unit of advertising spend, computed as `revenue / spend`.
///
/// Both amounts must use the same currency, accounting basis and period. This is
/// a descriptive revenue ratio. It does not deduct product costs or establish
/// causal attribution. See [`safe_ratio`] for numerical admission rules.
pub fn roas(revenue: f64, spend: f64) -> Result<f64, Error> {
    safe_ratio(revenue, spend, 1.0)
}
