//! Constant-margin customer lifetime value with explicit payment periods.
//!
//! CLV = margin * r / (1 + d - r), the sum of margin * (r / (1 + d))^t
//! for t = 1..infinity. Retention r, discount d and margin use the same period.
//! Assumes constant margin and retention, with permanent churn. Requires
//! 0 <= r <= 1, d > -1 and r < 1 + d. No payment occurs at time zero.
//!
//! Margin means contribution after variable and retention costs, excluding VAT.
//! Revenue is not margin. Supply one currency and unit. Acquisition cost is
//! excluded. The result is an estimate under these assumptions, not observed profit.
//! No currency conversion or rounding to accounting units occurs here.
//! RFM's "1 = best" convention does not apply to monetary values.
//!
//! Source of the CLV formula: Sunil Gupta and Donald R. Lehmann (2003),
//! "Customers as Assets", Journal of Interactive Marketing 17(1), 9-24, equation 3,
//! page 13, <https://doi.org/10.1002/dir.10045>.
//!
//! Symbols: this crate writes `margin * r / (1 + d - r)`; Gupta and Lehmann
//! (2003), equation (3), write `m * r / (1 + i - r)`. The crate's `margin` is
//! their `m`, its discount rate `d` is their `i`, and `r` is the retention rate
//! in both.
//!
//! [`finite_multiple`] and [`window_multiple`] sum a finite number of the same
//! terms, which also exists where the infinite sum diverges. [`finite_multiple`]
//! is equation (2) of that paper, page 11, with unit margin `m_t = 1` and constant
//! retention `r_j = r`. A window may start at period zero, a payment now with no
//! survival or discount factor; that sum is derived here and is not stated in the
//! paper. [`per_period_discount`] converts an annual discount rate to equal periods.
//!
//! [`per_period_retention`] converts annual survival to survival per period.
//! Gupta and Lehmann (2003, page 21) apply constant-survival conversion in an
//! example without stating a formula; this function solves that same relation,
//! `p^k = a`, for per-period survival `p` from annual survival `a` over `k` equal periods.
//!
//! [`discounted_transactions_value`] is customer value as a margin times the
//! expected spend per transaction times the discounted expected transactions,
//! equation (1) of Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005),
//! "RFM and CLV: Using Iso-Value Curves for Customer Base Analysis", page 417.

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

use crate::close_fit::typed_factor_reaches_one;

fn invalid(message: &'static str) -> crate::Error {
    crate::Error::invalid(message)
}
fn rates(r: f64, d: f64) -> Result<(), crate::Error> {
    if !r.is_finite() || !(0. ..=1.).contains(&r) {
        return Err(invalid("Retention must be between 0 and 1."));
    }
    if !d.is_finite() || d <= -1. {
        return Err(invalid("Discount rate must be greater than -100%."));
    }
    Ok(())
}
/// The largest share of the denominator `1 + d - r` that the rounding of `1 + d` may remove before
/// [`infinite_multiple`] refuses.
const ROUNDING_LIMIT: f64 = 1e-9;
/// Expected future margin as a multiple of one period's margin.
/// `rate_per_period` is the discount rate per period, written `d` in the formulas here: a payment
/// one period later counts `1 / (1 + d)` as much.
///
/// Returns an error for invalid rates, a divergent sum, a discount too small
/// for the value to be computed accurately, or nonfinite output.
///
/// The multiple is `r / (1 + d - r)`, with `1 + d` formed first. When the
/// discount is tiny next to one, that sum is rounded, and the rounding error is
/// at most half a unit in the last place of `1 + d`, about `1.1e-16` for a
/// discount below one. That error is then a share of the denominator, and the
/// value moves by about the same share; it can be large: with `r` one step below
/// one, `0.9999999999999999`, and `d = 1e-17`, the formula without this check
/// returns `9007199254740991`, 9% above the exact value. The call computes the
/// rounding error of `1 + d` exactly with the two-sum algorithm and refuses
/// when it is more than `1e-9` of the computed denominator. Derived here: an answered value
/// that is a normal number is then within `1e-9` plus two roundings, about `2.2e-16`,
/// relative of the exact multiple. A value below the smallest normal number, from a
/// retention near zero or a very large discount, such as `infinite_multiple(0.5, 1e308)`,
/// has a final rounding that is absolute, at most half of `2^-1074`,
/// not relative, and it can round to zero: `infinite_multiple(f64::from_bits(1), 1.)`
/// returns zero although the exact multiple is positive. A discount that is exactly
/// representable in `1 + d`, such as zero or a power of two that is not too small, never
/// refuses this way.
///
/// When does it refuse? The rounding error is at most about `1.11e-16 * (1 + d)`, so
/// a refusal needs a multiple above about `9e6`: an expected discounted
/// lifetime of nine million periods, about 24,700 years with daily periods or
/// 1,030 years with hourly ones. With retention one the multiple is `1 / d`.
/// Every discount from `1.12e-7` per period up then answers (derived here: the
/// rounding error is at most `2^-53`, below `1e-9 * 1.12e-7`), which covers
/// hourly periods at 0.1% a year. Below that it depends on how `1 + d` rounds:
/// of 90 decimals `m * 10^-k` per decade, 45 refuse from `1e-8` to `1e-7`, 86
/// from `1e-9` to `1e-8`, and all of them below `1e-9`. These counts are the
/// test `infinite_clv_refusal_line_with_full_retention` in the crate's
/// repository. The way out is
/// [`finite_multiple`] over a stated horizon, which keeps the discount, or longer periods, whose
/// larger discount per period can answer. Where the exact denominator is zero or negative after the
/// rounding error is added back, the sum diverges and the call returns the divergence error as
/// before.
///
/// Numbers typed with few decimals are decided as they are typed. A retention of exactly one plus the rate, such as
/// 0.7 with a discount of -0.3, is always refused: with the divergence error or, where rounding one plus the rate
/// hides the divergence, with the refusal of a lost discount. Numbers that were worked out are decided
/// [as stored](crate#numbers-as-stored), and where retention nearly reaches one plus the rate, the answer can then
/// be very large.
///
/// ```
/// let multiple = marketing::clv::infinite_multiple(0.81, 0.08)?;
/// assert!((multiple - 3.0).abs() < 1e-12);
/// assert!(marketing::clv::infinite_multiple(0.9999999999999999, 1e-17).is_err());
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Error kinds: [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for a rate outside its
/// range; [`ErrorKind::NotConvergent`](crate::ErrorKind::NotConvergent) when retention is at least
/// one plus the rate, so the sum diverges, unless the next refusal comes first;
/// [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision) when rounding one
/// plus the rate would move the value by more than 1e-9 relative, or hides that nothing is left;
/// [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) when the multiple is not finite.
pub fn infinite_multiple(retention: f64, rate_per_period: f64) -> Result<f64, crate::Error> {
    rates(retention, rate_per_period)?;
    let one_plus_discount = 1. + rate_per_period;
    let denominator = one_plus_discount - retention;
    // Two-sum: the exact rounding error of `1 + discount`.
    let virtual_discount = one_plus_discount - 1.;
    let lost = (1. - (one_plus_discount - virtual_discount)) + (rate_per_period - virtual_discount);
    if lost.abs() > ROUNDING_LIMIT * denominator.abs() {
        // Here `retention` is within a relative 1.2e-7 of `1 + discount`, so the subtraction
        // was exact (Sterbenz) and the sign of the sum is that of the exact denominator.
        return Err(if denominator + lost > 0. {
            crate::Error::precision(
                "The discount rate is too close to the retention less one for the infinite-horizon \
                 CLV: rounding one plus the discount would move the value by more than 1e-9 \
                 relative. Use clv::finite_multiple over a stated horizon, or try longer periods.",
            )
        } else {
            crate::Error::not_convergent(
                "The infinite-horizon retention multiple does not converge for these inputs.",
            )
        });
    }
    if denominator <= 0. || typed_factor_reaches_one(retention, 0., rate_per_period) {
        return Err(crate::Error::not_convergent(
            "The infinite-horizon retention multiple does not converge for these inputs.",
        ));
    }
    let value = retention / denominator;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(crate::Error::out_of_range(
            "Insufficient precision for the infinite value multiple.",
        ))
    }
}

/// Expected discounted future margin, before acquisition cost.
/// `rate_per_period` is the discount rate per period, written `d` in the formulas here: a payment
/// one period later counts `1 / (1 + d)` as much.
/// `margin_per_period` is an amount of margin per period, in currency, not a fraction of revenue.
/// It may be negative.
///
/// Uses [`infinite_multiple`]. Margin may be negative but must be finite.
/// Returns an error for invalid rates, nonfinite margin, a divergent sum, a
/// discount too small for the value to be computed accurately (the refusal of
/// [`infinite_multiple`]; for example `constant_margin_value(1., 0.9999999999999999, 1e-17)`),
/// or overflow.
///
/// ```
/// let value = marketing::clv::constant_margin_value(64.0, 0.81, 0.08)?;
/// assert!((value - 192.0).abs() < 1e-9);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn constant_margin_value(
    margin_per_period: f64,
    retention: f64,
    rate_per_period: f64,
) -> Result<f64, crate::Error> {
    if !margin_per_period.is_finite() {
        return Err(invalid("Margin must be finite."));
    }
    let value = margin_per_period * infinite_multiple(retention, rate_per_period)?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(crate::Error::out_of_range(
            "Customer value exceeds the finite numerical range.",
        ))
    }
}

/// Convert annual survival to survival across each of the given equal periods.
///
/// Gupta and Lehmann (2003, page 21) apply constant-survival conversion in an
/// example without stating a formula. It assumes constant conditional survival across periods: in exact arithmetic,
/// the per-period survival multiplied by itself once for each of the periods
/// gives the annual survival. In floating-point arithmetic that product can
/// differ from the annual value by rounding. This is a time-unit conversion of
/// a supplied probability; it estimates no retention rate from observations.
/// Annual survival must be finite in `[0, 1]`, and the period count must be positive.
/// Values zero and one retain their exact endpoint meaning. This has no payment,
/// discount, revenue, amount, acquisition or currency convention.
///
/// ```
/// let per_period = marketing::clv::per_period_retention(0.244140625, 3)?;
/// assert!((per_period - 0.625).abs() < 1e-14);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn per_period_retention(annual: f64, periods_per_year: u32) -> Result<f64, crate::Error> {
    if !annual.is_finite() || !(0. ..=1.).contains(&annual) {
        return Err(invalid("Retention must be between 0 and 1."));
    }
    if periods_per_year == 0 {
        return Err(invalid("periods_per_year must be at least 1"));
    }
    Ok(annual.powf(1. / f64::from(periods_per_year)))
}

mod finite;
mod value;
pub use finite::{
    Discount, DiscountConvention, Window, finite_multiple, per_period_discount, window_multiple,
};
pub use value::discounted_transactions_value;
