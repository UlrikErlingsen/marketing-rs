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

//! Population mean churn, a separately fitted constant-churn baseline and a
//! discounted comparison at the mean churn. The items are re-exported from
//! [`crate::sbg`], where their documentation renders.

use super::Parameters;
use crate::Error;

pub(super) fn invalid(message: &'static str) -> Error {
    crate::Error::invalid(message)
}
pub(super) fn parameters(p: Parameters) -> Result<(), Error> {
    if !p.alpha.is_finite() || !p.beta.is_finite() || p.alpha <= 0. || p.beta <= 0. {
        return Err(invalid("sBG parameters must be positive and finite"));
    }
    if !(p.alpha + p.beta).is_finite() {
        return Err(invalid(
            "Insufficient precision for the sum of sBG parameters.",
        ));
    }
    Ok(())
}
/// Population mean of the individual churn probability, `alpha / (alpha + beta)`.
///
/// This is the mean of the beta distribution of churn probabilities, stated in
/// Fader and Hardie (2010), "Customer-Base Valuation in a Contractual Setting:
/// The Perils of Ignoring Heterogeneity", *Marketing Science* 29(1), 85–93,
/// page 89, <https://doi.org/10.1287/mksc.1080.0482>.
///
/// The result is refused when it is zero or a subnormal number that cannot be
/// resolved within a relative error of 2e-12, the same rule as [`survival`](super::survival).
///
/// ```
/// use marketing::sbg::{Parameters, mean_churn};
/// let p = Parameters { alpha: 2., beta: 3. };
/// assert_eq!(mean_churn(p)?, 0.4);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn mean_churn(p: Parameters) -> Result<f64, Error> {
    parameters(p)?;
    let value = p.alpha / (p.alpha + p.beta);
    if !super::precision::supports_positive(value, super::precision::PROBABILITY_TOLERANCE) {
        return Err(crate::Error::below_normal(
            "Insufficient precision for the sBG probability.",
            value,
        ));
    }
    Ok(value)
}
/// Interior constant-churn maximum-likelihood baseline for survivor counts.
///
/// Every customer has the same churn probability `p`, so duration is
/// shifted-geometric with survivor function `(1 - p)^t` (Fader and Hardie 2010,
/// page 87). Returned by [`geometric_baseline`].
#[derive(Debug, Clone, Copy)]
pub struct Geometric {
    /// Individual constant churn probability.
    pub p: f64,
    /// Total log likelihood, including final-period censoring.
    pub log_likelihood: f64,
}
/// Constant-churn log likelihood with final-period right censoring.
///
/// For survivor counts `s[0], ..., s[n]`, this is
/// `sum over t = 1..n of (s[t-1] - s[t]) * ln(p * (1 - p)^(t-1)) + s[n] * n * ln(1 - p)`.
/// Derived here from the survivor function `S(t) = (1 - p)^t` for a known churn
/// probability, stated in Fader and Hardie (2010), page 87: a customer lost in
/// period `t` contributes `ln(S(t-1) - S(t)) = ln(p * (1 - p)^(t-1))`, and a
/// customer still active after period `n` contributes `ln S(n)`.
///
/// Requires at least three nonincreasing counts and a positive initial count.
/// The supplied probability must lie strictly between zero and one.
pub fn geometric_log_likelihood(s: &[u64], p: f64) -> Result<f64, Error> {
    super::validate(s)?;
    if !p.is_finite() || p <= 0. || p >= 1. {
        return Err(invalid("p must be between 0 and 1"));
    }
    let last = s.len() - 1;
    let stay = (-p).ln_1p();
    let failures = s
        .windows(2)
        .enumerate()
        .map(|(i, w)| (w[0] - w[1]) as f64 * (p.ln() + i as f64 * stay))
        .sum::<f64>();
    Ok(failures + last as f64 * s[last] as f64 * stay)
}
/// Fit total departures divided by exact integer exposure.
///
/// The estimate is `p = (s[0] - s[n]) / (s[0] + ... + s[n-1])`. Derived here from
/// [`geometric_log_likelihood`]: its derivative in `p` is `D / p - E / (1 - p)`,
/// where `D = s[0] - s[n]` customers left and
/// `E = sum over t = 1..n of (t - 1) * (s[t-1] - s[t]) + n * s[n]` periods were
/// survived. Setting it to zero gives `p = D / (D + E)`, and summation by parts
/// gives `D + E = s[0] + ... + s[n-1]`. The second derivative is negative, so
/// this is the maximum when `0 < D < D + E`.
///
/// Requires at least three nonincreasing counts and a positive initial count.
/// Returns `None` for a boundary optimum with zero or complete churn. The
/// exposure sum is exact in `u128` arithmetic.
///
/// The departures and the exposure are then each rounded to binary64 before the
/// division. The call returns an error when the rounded ratio is not strictly
/// between zero and one although the exact one is, for example for
/// `[u64::MAX, 1, 0]`, where the exposure is exactly `2^64` and the departure
/// count `2^64 - 1` rounds to `2^64`; and when
/// [`geometric_log_likelihood`] returns an error at the estimate.
pub fn geometric_baseline(s: &[u64]) -> Result<Option<Geometric>, Error> {
    super::validate(s)?;
    // Each count remains exact until the dimensionless probability/log likelihood calculation.
    let exposure = s[..s.len() - 1]
        .iter()
        .try_fold(0u128, |a, &n| a.checked_add(u128::from(n)))
        .ok_or(crate::Error::out_of_range(
            "The geometric exposure count exceeds its supported integer range.",
        ))?;
    let churned = u128::from(s[0] - s[s.len() - 1]);
    if churned == 0 || exposure == 0 || churned >= exposure {
        return Ok(None);
    }
    let p = churned as f64 / exposure as f64;
    if p <= 0. || p >= 1. {
        return Err(crate::Error::precision(
            "Insufficient precision for the geometric churn probability.",
        ));
    }
    Ok(Some(Geometric {
        p,
        log_likelihood: geometric_log_likelihood(s, p)?,
    }))
}

/// Discounted expected lifetime of a new customer when every customer churns
/// with the population mean probability, `(1 + d) / (d + mean_churn(p))`.
/// `rate_per_period` is the discount rate per period, written `d` in the formulas here: a payment
/// one period later counts `1 / (1 + d)` as much.
///
/// This is not the sBG discounted lifetime, which averages `(1 + d) / (d + theta)`
/// over the beta distribution of churn probabilities `theta`; use
/// [`discounted_lifetime`](super::discounted_lifetime) for that. The value at the
/// mean churn never exceeds the model's value: that function of `theta` is
/// convex, so its average is at least its value at the average (Jensen's
/// inequality).
///
/// This is the comparison that ignores heterogeneity. Timing: case (i) of the
/// Technical Appendix to Fader and Hardie (2010) (the authors' note "Technical
/// Appendix", November 2008, updated January 2011, not peer reviewed,
/// <https://www.brucehardie.com/notes/020/>): the sum
/// `sum over t >= 0 of S(t) / (1 + d)^t` stands just before the first payment,
/// so the first payment counts in full and the payment at period `t` is
/// discounted by `(1 + d)^t`. For a known churn probability `theta` that
/// appendix states the sum as `(1 + d) / (d + theta)`, equation (B1). This
/// function sets `theta` to [`mean_churn`]. It does not use
/// [`geometric_baseline`].
///
/// `d` is the per-period discount rate, finite and nonnegative. An annual rate
/// `r` with `m` periods a year converts to `d = (1 + r)^(1/m) - 1`, as in that
/// appendix. A mean churn refused by [`mean_churn`] is refused here too.
///
/// ```
/// use marketing::sbg::{Parameters, mean_churn_discounted_lifetime};
/// let p = Parameters { alpha: 2., beta: 3. };
/// assert!((mean_churn_discounted_lifetime(p, 0.25)? - 1.25 / 0.65).abs() < 1e-14);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn mean_churn_discounted_lifetime(p: Parameters, rate_per_period: f64) -> Result<f64, Error> {
    parameters(p)?;
    if !rate_per_period.is_finite() || rate_per_period < 0. {
        return Err(invalid(
            "sBG infinite discounted value needs a nonnegative finite per-period discount.",
        ));
    }
    let value = (1. + rate_per_period) / (rate_per_period + mean_churn(p)?);
    if !value.is_finite() {
        return Err(crate::Error::precision(
            "Insufficient precision for the mean-churn comparison.",
        ));
    }
    Ok(value)
}
