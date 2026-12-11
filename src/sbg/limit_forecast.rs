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

//! The forecasts of an sBG limit model from its own parameter.
//!
//! "Forecasts at a model limit" in the module documentation of [`crate::sbg`] derives each formula, says why each
//! refusal has no limit model answer, and states the accuracy.

use super::{DiscountedLifetime, LimitModel};
use crate::Error;

/// The refusal of a limit model whose probability or share is not strictly between 0 and 1.
pub(crate) const INVALID: &str =
    "The sBG limit model has a parameter outside its range; no forecast is available.";
/// The refusal of a forecast for a renewal after the first under churn at once.
pub(crate) const AFTER_IMMEDIATE: &str = "Under the sBG limit model of churn at once nobody is at risk after the \
     first renewal, and the beta laws close to it do not determine this forecast; no forecast is available.";
/// The refusal of an undiscounted lifetime under churn at once.
pub(crate) const UNDETERMINED: &str = "The sBG limit model of churn at once does not determine an undiscounted \
     lifetime: beta laws close to it give values up to infinity; no forecast is available.";
/// The refusal of an undiscounted value under no churn and polarized churn.
pub(crate) const UNBOUNDED: &str =
    "The undiscounted sBG lifetime of this limit model is unbounded; use a positive discount.";
/// The refusal of a relative tolerance below the error bound of the closed forms.
pub(crate) const TOLERANCE: &str =
    "The sBG limit forecast cannot be certified within a relative tolerance below 2^-50.";

/// `2^-50`, at least the relative error bound of every closed form of a discounted value at a limit (at most `6u`).
const CLOSED_FORM_TOLERANCE: f64 = 1. / 1_125_899_906_842_624.;

/// Whether the model's probability or share lies strictly between 0 and 1; a model without one is valid.
fn validate(model: LimitModel) -> Result<(), Error> {
    let inside = |v: f64| v > 0. && v < 1.;
    let valid = match model {
        LimitModel::Common { p } => inside(p),
        LimitModel::Polarized { share } => inside(share),
        LimitModel::Never | LimitModel::Immediate => true,
    };
    if valid {
        Ok(())
    } else {
        Err(Error::invalid(INVALID))
    }
}

/// `(1 - p)^t` as `exp(t ln_1p(-p))`, without the resolution check.
fn common_power(p: f64, t: u32) -> f64 {
    (f64::from(t) * (-p).ln_1p()).exp()
}

/// A probability formed in floating point: refused when it is zero or a subnormal number that cannot be resolved
/// within `2e-12`, the rule of [`super::survival`], with the given message.
fn resolved(value: f64, message: &'static str) -> Result<f64, Error> {
    if super::precision::supports_positive(value, super::precision::PROBABILITY_TOLERANCE) {
        Ok(value)
    } else {
        Err(Error::below_normal(message, value))
    }
}

/// The survivor function of the limit model at `period`; `1` at period 0.
pub(crate) fn survival(model: LimitModel, period: u32) -> Result<f64, Error> {
    validate(model)?;
    if period == 0 {
        return Ok(1.);
    }
    match model {
        LimitModel::Common { p } => resolved(
            common_power(p, period),
            "Insufficient precision for the sBG probability.",
        ),
        LimitModel::Never => Ok(1.),
        LimitModel::Polarized { share } => Ok(1. - share),
        LimitModel::Immediate => Ok(0.),
    }
}

/// The retention rate of the limit model at the renewal `period`, which starts at one.
pub(crate) fn retention(model: LimitModel, period: u32) -> Result<f64, Error> {
    validate(model)?;
    if period == 0 {
        return Err(Error::invalid("renewal period starts at one"));
    }
    match model {
        LimitModel::Common { p } => Ok(1. - p),
        LimitModel::Never => Ok(1.),
        LimitModel::Polarized { share } if period == 1 => Ok(1. - share),
        LimitModel::Polarized { .. } => Ok(1.),
        LimitModel::Immediate if period == 1 => Ok(0.),
        LimitModel::Immediate => Err(Error::not_identified(AFTER_IMMEDIATE)),
    }
}

/// The expected duration of the limit model, counting the initial period; `None` when it is unbounded.
pub(crate) fn expected_lifetime(model: LimitModel) -> Result<Option<f64>, Error> {
    validate(model)?;
    match model {
        LimitModel::Common { p } => super::finite(1. / p).map(Some),
        LimitModel::Never | LimitModel::Polarized { .. } => Ok(None),
        LimitModel::Immediate => Err(Error::not_identified(UNDETERMINED)),
    }
}

/// The probability that the duration is exactly `t` periods under the limit model; `t` starts at one.
pub(crate) fn duration_probability(model: LimitModel, t: u32) -> Result<f64, Error> {
    validate(model)?;
    if t == 0 {
        return Err(Error::invalid("Duration period starts at one."));
    }
    let first = t == 1;
    match model {
        LimitModel::Common { p } => resolved(
            p * common_power(p, t - 1),
            "Insufficient precision for the sBG duration probability.",
        ),
        LimitModel::Never => Ok(0.),
        LimitModel::Polarized { share } => Ok(if first { share } else { 0. }),
        LimitModel::Immediate => Ok(if first { 1. } else { 0. }),
    }
}

/// The discounted lifetime of the limit model: timing case (i) with `renewal_period` `None`, and case (iii) before
/// renewal `n` with `Some(n)`, in closed form, after the argument checks of [`super::discounted_series`].
pub(crate) fn discounted_series(
    model: LimitModel,
    d: f64,
    renewal_period: Option<u32>,
    relative_tolerance: f64,
    max_terms: u32,
) -> Result<DiscountedLifetime, Error> {
    validate(model)?;
    if !d.is_finite() || d < 0. {
        return Err(Error::invalid(
            "sBG infinite discounted value needs a nonnegative finite per-period discount.",
        ));
    }
    if !relative_tolerance.is_finite()
        || relative_tolerance <= 0.
        || relative_tolerance > 0.001
        || max_terms == 0
        || max_terms > 1_000_000
    {
        return Err(Error::invalid(
            "Invalid sBG discounted-series tolerance or term cap.",
        ));
    }
    if renewal_period == Some(0) {
        return Err(Error::invalid("Renewal period starts at one."));
    }
    if relative_tolerance < CLOSED_FORM_TOLERANCE {
        return Err(Error::precision(TOLERANCE));
    }
    let value = match (model, renewal_period) {
        (LimitModel::Common { p }, None) => (1. + d) / (d + p),
        (LimitModel::Common { p }, Some(_)) => ((1. - p) * (1. + d)) / (d + p),
        (LimitModel::Immediate, Some(n)) if n >= 2 => {
            return Err(Error::not_identified(AFTER_IMMEDIATE));
        }
        (LimitModel::Immediate, _) if d == 0. => return Err(Error::not_identified(UNDETERMINED)),
        (LimitModel::Immediate, None) => 1.,
        (LimitModel::Immediate, Some(_)) => 0.,
        _ if d == 0. => return Err(Error::not_convergent(UNBOUNDED)),
        (LimitModel::Polarized { share }, None) => 1. + (1. - share) / d,
        (LimitModel::Polarized { share }, Some(1)) => ((1. - share) * (1. + d)) / d,
        (LimitModel::Never | LimitModel::Polarized { .. }, _) => (1. + d) / d,
    };
    Ok(DiscountedLifetime {
        value: super::finite(value)?,
        series_terms: 0,
        remaining_upper_bound: 0.,
    })
}
