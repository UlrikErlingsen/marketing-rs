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

//! The forecasts of the two limit models of the exponential-gamma fit, from the model's own rate in the caller's
//! time unit.
//!
//! "Forecasts at a model limit" in the module documentation of [`crate::exponential_gamma`] derives each formula and
//! states the accuracy and the refusals. With `lambda` the rate of the model (zero for no dropout), lifetimes are
//! exponential with rate `lambda`, so the remaining lifetime does not depend on the time served: survival
//! `exp(-lambda t)`, retention `exp(-lambda h)`, expected remaining lifetime `1 / lambda`, median `ln 2 / lambda` and
//! discounted remaining lifetime `1 / (lambda + delta)`; at `lambda = 0` survival and retention are one, the mean and
//! the median are unbounded and the discounted lifetime is `1 / delta`.

use super::{LimitModel, RANGE, time};

/// The refusal of a median remaining lifetime that is unbounded: no customer cancels.
pub(crate) const UNBOUNDED_MEDIAN: &str = "The exponential-gamma limit model gives an unbounded median remaining \
     lifetime: no customer cancels; no forecast is available.";
/// The refusal of a common-dropout rate that a fit cannot return.
pub(crate) const INVALID: &str = "The exponential-gamma limit model has a rate that is negative or not finite; no \
     forecast is available.";

/// The rate of the model: zero for no dropout, and the common rate, which must be finite and nonnegative.
fn rate(model: LimitModel) -> Result<f64, crate::Error> {
    match model {
        LimitModel::NoDropout => Ok(0.),
        LimitModel::CommonDropout { rate } if rate.is_finite() && rate >= 0. => Ok(rate),
        LimitModel::CommonDropout { .. } => Err(crate::Error::invalid(INVALID)),
    }
}

/// A value that is finite and at least the smallest normal number, or the range refusal.
fn normal(value: f64) -> Result<f64, crate::Error> {
    if value.is_finite() && value >= f64::MIN_POSITIVE {
        Ok(value)
    } else {
        Err(RANGE)
    }
}

/// `exp(-lambda x)` for a nonnegative `lambda` and `x`; exactly one at `lambda = 0`.
fn decay(lambda: f64, x: f64) -> Result<f64, crate::Error> {
    if lambda == 0. {
        return Ok(1.);
    }
    // A product of nonnegative numbers, never NaN: `lambda` is positive and finite and `x` finite. An overflow gives
    // `exp(-inf) = 0`, which refuses, as the exact value does.
    normal((-lambda * x).exp())
}

/// The probability that a new customer is still a customer at age `t`.
pub(crate) fn survival(model: LimitModel, t: f64) -> Result<f64, crate::Error> {
    let lambda = rate(model)?;
    decay(lambda, time(t)?)
}

/// The probability of still being a customer after a further `horizon`, given `t` served.
pub(crate) fn retention(model: LimitModel, t: f64, horizon: f64) -> Result<f64, crate::Error> {
    let lambda = rate(model)?;
    time(t)?;
    decay(lambda, time(horizon)?)
}

/// The expected remaining lifetime given `t` served; `None` when it is unbounded.
pub(crate) fn expected_lifetime(model: LimitModel, t: f64) -> Result<Option<f64>, crate::Error> {
    let lambda = rate(model)?;
    time(t)?;
    if lambda == 0. {
        return Ok(None);
    }
    normal(1. / lambda).map(Some)
}

/// The median remaining lifetime given `t` served; refused when it is unbounded.
pub(crate) fn median_lifetime(model: LimitModel, t: f64) -> Result<f64, crate::Error> {
    let lambda = rate(model)?;
    time(t)?;
    if lambda == 0. {
        return Err(crate::Error::not_convergent(UNBOUNDED_MEDIAN));
    }
    normal(std::f64::consts::LN_2 / lambda)
}

/// The discounted expected remaining lifetime given `t` served, at a continuous discount rate `delta`.
pub(crate) fn discounted_lifetime(
    model: LimitModel,
    t: f64,
    delta: f64,
) -> Result<f64, crate::Error> {
    let lambda = rate(model)?;
    time(t)?;
    if !delta.is_finite() || delta <= 0. {
        return Err(crate::Error::invalid(
            "the discount rate must be finite and positive",
        ));
    }
    // A sum of a nonnegative and a positive finite number: an overflow gives `1 / inf = 0`, which refuses, as the
    // exact value, below `1 / f64::MAX`, does.
    normal(1. / (lambda + delta))
}
