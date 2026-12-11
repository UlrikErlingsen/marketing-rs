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

//! Finite and windowed constant-retention sums and annual discount conversion.
//! The items are re-exported from [`crate::clv`], where their documentation
//! renders.

use super::{invalid, rates};

/// Meaning of a supplied annual discount rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscountConvention {
    /// Compounding over equal periods reproduces the annual effective rate.
    Effective,
    /// The periodic rate is the nominal annual rate divided by periods per year.
    Nominal,
}
/// Declared annual discount rate and its equal-period convention.
#[derive(Debug, Clone, Copy)]
pub struct Discount {
    /// Finite annual rate, strictly greater than minus one.
    pub annual_rate: f64,
    /// Positive number of equal periods in one year.
    pub periods_per_year: u32,
    /// Effective compounding or nominal division.
    pub convention: DiscountConvention,
}
/// Convert the declared annual discount to one of its equal periods.
///
/// Effective: the periodic rate `d` solves `(1 + d)^k = 1 + a` for an annual rate
/// `a` over `k` periods, `d = (1 + a)^(1/k) - 1`. This conversion is stated in the
/// technical appendix to Fader and Hardie (2010), "Customer-Base Valuation in a
/// Contractual Setting: The Perils of Ignoring Heterogeneity", *Marketing
/// Science* 29(1), 85–93: the authors' note of November 2008, updated January
/// 2011, not peer reviewed, page 2, <https://www.brucehardie.com/notes/020/>.
/// Nominal: `d = a / k`. This is the standard definition of a nominal annual
/// rate, stated here without a published source.
///
/// Nonzero rates that cannot be resolved as normal binary64 values refuse.
/// Zero stays zero. The returned rate uses the same period as subsequent sums.
pub fn per_period_discount(discount: Discount) -> Result<f64, crate::Error> {
    if !discount.annual_rate.is_finite() || discount.annual_rate <= -1. {
        return Err(invalid("Discount rate must be greater than -100%."));
    }
    if discount.periods_per_year == 0 {
        return Err(invalid("periods_per_year must be at least 1"));
    }
    let n = f64::from(discount.periods_per_year);
    let value = match discount.convention {
        DiscountConvention::Nominal => discount.annual_rate / n,
        DiscountConvention::Effective => {
            let legacy = (1. + discount.annual_rate).powf(1. / n) - 1.;
            let stable = (discount.annual_rate.ln_1p() / n).exp_m1();
            preserve_or_stable(legacy, stable)
        }
    };
    if value.is_finite()
        && value > -1.
        && (discount.annual_rate == 0.
            || (value.signum() == discount.annual_rate.signum()
                && value.abs() >= f64::MIN_POSITIVE))
    {
        Ok(value)
    } else {
        Err(crate::Error::out_of_range(
            "The per-period discount is outside the supported numerical range.",
        ))
    }
}

// A stable finite geometric sum. Exact q=1 has its mathematical limit; no near-one shortcut.
fn geometric(q: f64, terms: u64) -> Result<f64, crate::Error> {
    if terms == 0 {
        return Ok(0.);
    }
    let value = if q == 1. {
        terms as f64
    } else if q == 0. {
        1.
    } else {
        let log_q = q.ln();
        (terms as f64 * log_q).exp_m1() / log_q.exp_m1()
    };
    if value.is_finite() && value >= 0. {
        Ok(value)
    } else {
        Err(crate::Error::out_of_range(
            "Insufficient precision for the finite geometric sum.",
        ))
    }
}
// Prefer the direct power formula when it agrees with the log1p/exp_m1 form within 1e-12 relative (one third of the 3e-12 relative test tolerance).
fn preserve_or_stable(legacy: f64, stable: f64) -> f64 {
    if legacy.is_finite()
        && (legacy == 0. || legacy.abs() >= f64::MIN_POSITIVE)
        && (legacy - stable).abs() <= 1e-12 * stable.abs()
    {
        legacy
    } else {
        stable
    }
}
// Recover the addition residual so a rounded 1+d cannot erase a tiny original rate.
fn log_ratio(retention: f64, discount: f64) -> f64 {
    let denominator = 1. + discount;
    let virtual_discount = denominator - 1.;
    let residual = (1. - (denominator - virtual_discount)) + (discount - virtual_discount);
    let relative_difference = ((retention - denominator) - residual) / denominator;
    // Comparable positive operands permit an exact subtraction (Sterbenz).
    // The two-sum residual retains the original discount before taking log1p.
    if (-0.5..=1.).contains(&relative_difference) {
        relative_difference.ln_1p()
    } else {
        let ratio = retention / denominator;
        if ratio > 0. && ratio.is_finite() {
            ratio.ln()
        } else {
            retention.ln() - discount.ln_1p()
        }
    }
}
fn log_expm1(value: f64) -> f64 {
    if value > 1. {
        value + (-(-value).exp()).ln_1p()
    } else {
        value.exp_m1().ln()
    }
}
// Original parameters, not a rounded ratio, determine long-horizon accumulation.
fn timed_geometric(
    retention: f64,
    discount: f64,
    first: u32,
    terms: u64,
) -> Result<f64, crate::Error> {
    if terms == 0 || retention == 0. {
        let q = retention / (1. + discount);
        return Ok(q.powf(f64::from(first)) * if terms == 0 { 0. } else { 1. });
    }
    let log_q = log_ratio(retention, discount);
    let log_sum = if log_q == 0. {
        (terms as f64).ln()
    } else if log_q < 0. {
        (-(terms as f64 * log_q).exp_m1()).ln() - (-log_q.exp_m1()).ln()
    } else {
        log_expm1(terms as f64 * log_q) - log_expm1(log_q)
    };
    let stable = (f64::from(first) * log_q + log_sum).exp();
    if !stable.is_finite() {
        return Err(crate::Error::out_of_range(
            "Insufficient precision for the timed finite geometric sum.",
        ));
    }
    if stable < f64::MIN_POSITIVE {
        return Err(crate::Error::below_normal(
            "Insufficient precision for the timed finite geometric sum.",
            stable,
        ));
    }
    let q = retention / (1. + discount);
    let legacy = geometric(q, terms)
        .map(|sum| q.powf(f64::from(first)) * sum)
        .unwrap_or(f64::NAN);
    Ok(preserve_or_stable(legacy, stable))
}
/// Discounted unit payments at ends of periods `1..=periods`:
/// `sum over t = 1..periods of (r / (1 + d))^t`.
/// `rate_per_period` is the discount rate per period, written `d` in the formulas here: a payment
/// one period later counts `1 / (1 + d)` as much.
///
/// This is equation (2) of Gupta and Lehmann (2003), page 11, with unit margin
/// and constant retention; see the [`clv`](crate::clv) module documentation.
/// Uses constant retention and discount across periods. Empty sums return zero.
/// Finite sums may exist when the infinite sum diverges. Unsupported positive
/// subnormal or overflowing results return an error.
///
/// ```
/// let value = marketing::clv::finite_multiple(0.5, 0., 3)?;
/// assert_eq!(value, 0.875);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Error kinds: [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for a rate outside its
/// range; [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) for a sum that overflows;
/// [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal) for a positive sum below the smallest
/// normal number, with the computed sum in [`Error::value`](crate::Error::value).
pub fn finite_multiple(
    retention: f64,
    rate_per_period: f64,
    periods: u32,
) -> Result<f64, crate::Error> {
    rates(retention, rate_per_period)?;
    timed_geometric(retention, rate_per_period, 1, u64::from(periods))
}
/// Inclusive payment-period window, with period zero denoting payment now.
#[derive(Debug, Clone, Copy)]
pub struct Window {
    /// First included period.
    pub first: u32,
    /// Last included period; must be at least `first`.
    pub last: u32,
}
/// Discounted unit payments across an inclusive period window:
/// `sum over t = first..=last of (r / (1 + d))^t`.
/// `rate_per_period` is the discount rate per period, written `d` in the formulas here: a payment
/// one period later counts `1 / (1 + d)` as much.
///
/// A unit payment at period zero has no survival or discount factor. The sum
/// is derived here from the terms of Gupta and Lehmann (2003), equation (2);
/// the paper does not state a window that starts at period zero.
/// Both rates use the window period; the last index must be at least the first.
///
/// Error kinds as for [`finite_multiple`], and
/// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) for a window whose last period is
/// before its first. The sum of `n` payments that starts now, at periods 0 to `n - 1`, is this
/// function with `Window { first: 0, last: n - 1 }`.
pub fn window_multiple(
    retention: f64,
    rate_per_period: f64,
    window: Window,
) -> Result<f64, crate::Error> {
    rates(retention, rate_per_period)?;
    if window.last < window.first {
        return Err(invalid("Require 0 <= first period <= last period."));
    }
    timed_geometric(
        retention,
        rate_per_period,
        window.first,
        u64::from(window.last) - u64::from(window.first) + 1,
    )
}
