//! Marketing methods, tested against independent answer keys.
//!
//! Use [`rfm`] for descriptive segmentation, [`clv`] for constant-margin and value formulas, and
//! [`cost_metrics`] for CPM, CPC, cost per redemption and ROAS.
//! [`bgnbd`], [`sbg`], [`exponential_gamma`], [`bgbb`], [`pareto_nbd`] and [`gamma_gamma`] fit and forecast
//! customer purchasing, contract duration and spending; [`beta_binomial`] models supplied-prior response
//! counts.
//! [`adstock`], [`ets`] and [`tsb`] smooth and forecast nonnegative, additive-error or intermittent series;
//! [`logistic`] fits unpenalized ML binary response models; [`networks`] detects communities in weighted networks.
//! Each fitted lifetime and spending model has free functions that take supplied parameters, and a `Fit`
//! whose methods of the same names check the fit's [`FitStatus`], answering from the fit or its limit model
//! when qualified and refusing otherwise. The free functions check the parameters, not a fit: given the
//! parameters of a fit that did not qualify, they still return a number.
//!
//! # Optional feature `serde`
//!
//! The feature `serde`, off by default, derives `serde::Serialize` and `serde::Deserialize` on the
//! parameters and histories of the lifetime and spending models (BG/NBD, BG/BB, Pareto/NBD, sBG,
//! exponential-gamma and gamma-gamma), on their predictions, on `bgbb::DiscountedTransactions`,
//! `sbg::DiscountedLifetime`, `rfm::RfmScore` and `logistic::Coefficient`. A history read without a
//! `weight` gets weight 1. The BG/NBD, BG/BB, Pareto/NBD, sBG, exponential-gamma and gamma-gamma fits
//! derive `Serialize` only, so that a fit read from a file cannot pass the checks of the methods that need
//! a qualified fit. Errors are not serialized. Field names are the names in the documentation; a change to
//! the format comes only in a minor release, with a changelog entry. Numbers round-trip exactly with a
//! format writer that prints the shortest round-trip form of an `f64`.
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

#![forbid(unsafe_code)]
#![deny(missing_docs)]
pub mod adstock;
pub mod beta_binomial;
pub mod bgbb;
pub mod bgnbd;
mod cholesky;
pub mod clv;
pub mod cost_metrics;
pub mod ets;
pub mod exponential_gamma;
mod exponential_integral;
mod fit_screen;
mod fit_status;
pub use fit_status::{FitStatus, ModelLimit, StallReason};
pub mod gamma_gamma;
pub mod logistic;
pub mod networks;
mod optimizer;
pub mod pareto_nbd;
// The fixed proptest configuration of the repository's property tests.
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/property_config.rs"]
mod property_config;
pub mod rfm;
pub mod sbg;
mod separation;
pub mod tsb;

/// Why a call refused. Read it with [`Error::kind`].
///
/// The kind is the stable part of an [`Error`]: a refusal keeps its kind between releases, and a
/// change of kind is named in the changelog. The message text may change in any release. New kinds
/// may be added in a minor release, so a `match` on a kind needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// An argument is outside the domain the function admits: not finite, negative where it must
    /// not be, of the wrong length, inconsistent with another argument, or empty where a value is
    /// needed.
    InvalidInput,
    /// A result or a step on the way to it lies outside the range of finite binary64 numbers the
    /// method supports, for example an overflow.
    OutOfRange,
    /// The exact result is not zero, but its magnitude lies below the range where the crate vouches
    /// for its accuracy: below `f64::MIN_POSITIVE`, or a subnormal number with too few bits for the
    /// stated tolerance. Where the function's documentation says so, [`Error::value`] gives the
    /// computed value, which can be a subnormal number or zero.
    BelowNormal,
    /// The crate cannot compute the value to the accuracy it states for these inputs.
    InsufficientPrecision,
    /// The model quantity is infinite for these inputs, for example a series that diverges.
    NotConvergent,
    /// The input exceeds a work, memory, term or size limit of the function. The limits that have a
    /// public constant may rise in any release and fall only in a minor release.
    WorkLimit,
    /// A fit could not calculate the likelihood of the supplied histories at a point it needed.
    LikelihoodNotComputable,
    /// A checked method was called on a fit that did not qualify for it.
    FitNotQualified,
    /// The data do not determine the estimate: the likelihood has no maximum at finite
    /// coefficients, or the maximum lies too far out for the method to report it.
    NotIdentified,
    /// An iterative search stopped without meeting its stopping rule, and the function refuses
    /// instead of returning the point it reached.
    SearchFailed,
}

/// Where a fitted parameter lies in the search box, as a fit's `diagnostics()` reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum Bound {
    /// More than the model's margin inside both bounds.
    Interior,
    /// Within the margin of the lower bound.
    Lower,
    /// Within the margin of the upper bound.
    Upper,
}
impl Bound {
    /// The side of each coordinate of `x` in the box `bounds`, with `margin` the distance that counts as
    /// at a bound; `inclusive` says whether a coordinate exactly at the margin counts.
    pub(crate) fn of<const N: usize>(
        x: [f64; N],
        bounds: (f64, f64),
        margin: f64,
        inclusive: bool,
    ) -> [Self; N] {
        x.map(|v| {
            let (low, high) = if inclusive {
                (v <= bounds.0 + margin, v >= bounds.1 - margin)
            } else {
                (v < bounds.0 + margin, v > bounds.1 - margin)
            };
            if low {
                Self::Lower
            } else if high {
                Self::Upper
            } else {
                Self::Interior
            }
        })
    }
}

/// A refusal: its [`ErrorKind`], a readable message and, for some kinds, the computed value.
///
/// `Display` gives the message. The message text may change in any release; match on
/// [`Error::kind`] instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Error {
    kind: ErrorKind,
    message: &'static str,
    value: Option<f64>,
    status: Option<FitStatus>,
}
impl Error {
    /// Why the call refused.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }
    /// The computed value that the function did not return, where its documentation names one.
    /// In this version, only [`ErrorKind::BelowNormal`] refusals carry a value.
    pub fn value(&self) -> Option<f64> {
        self.value
    }
    /// The status of the fit, for an [`ErrorKind::FitNotQualified`] refusal of a checked method.
    pub fn fit_status(&self) -> Option<FitStatus> {
        self.status
    }
    pub(crate) const fn new(kind: ErrorKind, message: &'static str) -> Self {
        Self {
            kind,
            message,
            value: None,
            status: None,
        }
    }
    pub(crate) const fn not_qualified_with(message: &'static str, status: FitStatus) -> Self {
        Self {
            kind: ErrorKind::FitNotQualified,
            message,
            value: None,
            status: Some(status),
        }
    }
    pub(crate) const fn invalid(message: &'static str) -> Self {
        Self::new(ErrorKind::InvalidInput, message)
    }
    pub(crate) const fn out_of_range(message: &'static str) -> Self {
        Self::new(ErrorKind::OutOfRange, message)
    }
    pub(crate) const fn below_normal(message: &'static str, value: f64) -> Self {
        Self {
            kind: ErrorKind::BelowNormal,
            message,
            value: Some(value),
            status: None,
        }
    }
    pub(crate) const fn below_normal_unvalued(message: &'static str) -> Self {
        Self::new(ErrorKind::BelowNormal, message)
    }
    pub(crate) const fn precision(message: &'static str) -> Self {
        Self::new(ErrorKind::InsufficientPrecision, message)
    }
    pub(crate) const fn not_convergent(message: &'static str) -> Self {
        Self::new(ErrorKind::NotConvergent, message)
    }
    pub(crate) const fn work_limit(message: &'static str) -> Self {
        Self::new(ErrorKind::WorkLimit, message)
    }
    pub(crate) const fn likelihood(message: &'static str) -> Self {
        Self::new(ErrorKind::LikelihoodNotComputable, message)
    }
    pub(crate) const fn not_identified(message: &'static str) -> Self {
        Self::new(ErrorKind::NotIdentified, message)
    }
    pub(crate) const fn search_failed(message: &'static str) -> Self {
        Self::new(ErrorKind::SearchFailed, message)
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message)
    }
}
impl std::error::Error for Error {}

// The weight of a history read without one: a single customer.
#[cfg(feature = "serde")]
fn unit_weight() -> f64 {
    1.
}

// Compare a result with the refusal message a unit test expects.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct Refused(pub(crate) &'static str);
#[cfg(test)]
impl<T> PartialEq<Refused> for Result<T, Error> {
    fn eq(&self, other: &Refused) -> bool {
        matches!(self, Err(e) if e.message == other.0)
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
