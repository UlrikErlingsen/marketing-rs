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

//! The means of a gamma-gamma limit model, from its own parameters in the caller's amount unit.
//!
//! "Means at a model limit" in the module documentation of `gamma_gamma` derives each formula here and states the
//! accuracy and the refusals.

use super::{LimitModel, finite_positive, input, validate_observation};
use crate::Error;

/// The refusal of the population mean of no spend variation with `q <= 1`.
pub(crate) const SHAPE_AT_MOST_ONE: &str = "The gamma-gamma fit is AtModelLimit(NoSpendVariation) with q <= 1: the \
     customers' mean spends are inverse gamma with shape q at most one, whose mean is infinite; no population mean is \
     available.";
/// The refusal of a limit model whose parameters a fit cannot return.
pub(crate) const INVALID: &str = "The gamma-gamma limit model has a parameter that is not positive and finite; no forecast is available.";

/// The two parameters of `model`, refused unless both are positive and finite.
fn parameters(model: LimitModel) -> Result<(f64, f64), Error> {
    let (a, b) = match model {
        LimitModel::CommonSpendRate { p, rate } => (p, rate),
        LimitModel::NoSpendVariation { q, scale } => (q, scale),
    };
    if [a, b].iter().all(|v| v.is_finite() && *v > 0.) {
        Ok((a, b))
    } else {
        Err(input(INVALID))
    }
}

/// The expected spend per purchase of a new customer under `model`: `p / rate` for a common spend rate, rounded once;
/// `scale / (q - 1)` for no spend variation with `q > 1`, with `q - 1` exact for `q <= 2` and rounded once above, and
/// the quotient rounded once. Refuses a parameter that is not positive and finite, `q <= 1` for no spend variation,
/// and a mean that overflows or underflows to zero.
pub(crate) fn population_mean(model: LimitModel) -> Result<f64, Error> {
    let (a, b) = parameters(model)?;
    match model {
        LimitModel::CommonSpendRate { .. } => finite_positive(a / b),
        LimitModel::NoSpendVariation { .. } => {
            if a <= 1. {
                return Err(crate::Error::not_convergent(SHAPE_AT_MOST_ONE));
            }
            finite_positive(b / (a - 1.))
        }
    }
}

/// The expected future average of a customer with `x` repeat purchases of average `m` under `model`: `p / rate`, the
/// same for every customer, for a common spend rate; `m` itself for no spend variation. Refuses a parameter that is
/// not positive and finite, the histories that [`super::conditional_mean`] refuses as invalid (`x = 0`, or `m` not
/// positive and finite), and a mean that overflows or underflows to zero.
pub(crate) fn conditional_mean(model: LimitModel, x: u32, m: f64) -> Result<f64, Error> {
    let (a, b) = parameters(model)?;
    validate_observation(x, m)?;
    match model {
        LimitModel::CommonSpendRate { .. } => finite_positive(a / b),
        LimitModel::NoSpendVariation { .. } => Ok(m),
    }
}
