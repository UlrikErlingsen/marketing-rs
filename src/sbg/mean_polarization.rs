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

//! Mean-and-polarization parameterization of the shifted beta-geometric model,
//! constant-churn boundary fitting (`polarization == 0`), and the 50:50
//! boundary likelihood-ratio test of heterogeneity.
//!
//! For the shifted beta-geometric model of Peter S. Fader and Bruce G. S.
//! Hardie (2007), "How to Project Customer Retention", *Journal of Interactive
//! Marketing* 21(1), 76-90, <https://doi.org/10.1002/dir.20074>, and Peter S.
//! Fader and Bruce G. S. Hardie (2010), "Customer-Base Valuation in a
//! Contractual Setting: The Perils of Ignoring Heterogeneity", *Marketing
//! Science* 29(1), 85-93, <https://doi.org/10.1287/mksc.1080.0482>, individual
//! churn probabilities follow `Beta(alpha, beta)` with `alpha, beta > 0`.
//!
//! Reparameterizing by the population mean churn probability
//! `mu = alpha / (alpha + beta)` in `(0, 1)` and polarization
//! `phi = 1 / (alpha + beta + 1)` in `[0, 1)` (derived here from the beta
//! variance `Var(theta) = mu * (1 - mu) * phi`) gives conditional churn and
//! retention probabilities at renewal `t >= 1` (`j = t - 1`):
//!
//! ```text
//! pi_t(mu, phi) = mu * (1 - phi) / (1 - phi + j * phi),
//! r_t(mu, phi)  = ((1 - mu) * (1 - phi) + j * phi) / (1 - phi + j * phi).
//! ```
//!
//! Both are smooth up to and including the boundary `phi = 0`, where
//! `pi_t = mu` and `r_t = 1 - mu` recover the exact constant-churn
//! shifted-geometric model without shape parameters diverging to infinity.
//!
//! Testing `H_0: phi = 0` (constant churn) against `H_1: phi > 0`
//! (heterogeneous churn) places `phi` on the boundary of `[0, 1)` while `mu`
//! is an unconstrained interior nuisance parameter. By Case 5 of Steven G. Self
//! and Kung-Yee Liang (1987), "Asymptotic Properties of Maximum Likelihood
//! Estimators and Likelihood Ratio Tests Under Nonstandard Conditions",
//! *Journal of the American Statistical Association* 82(398), 605-610,
//! <https://doi.org/10.1080/01621459.1987.10478472>, page 608, the asymptotic
//! null distribution of `2 * (ll_sbg - ll_geometric)` is the 50:50 mixture
//! `0.5 * chi^2(0) + 0.5 * chi^2(1)`.

use super::closed_survival::u_minus_ln1p;
use super::{Parameters, likelihood_precision, limits, precision};
use crate::Error;
use crate::close_fit::Own;
use std::cmp::Ordering;

/// Mean-and-polarization parameterization of the shifted beta-geometric model.
///
/// For `theta ~ Beta(alpha, beta)` (Fader and Hardie 2007, 2010), the
/// population mean churn probability is `mean_churn = alpha / (alpha + beta)`
/// in `(0, 1)` and the polarization index is
/// `polarization = 1 / (alpha + beta + 1)` in `[0, 1)`, so that
/// `Var(theta) = mean_churn * (1 - mean_churn) * polarization`.
///
/// The boundary `polarization == 0.0` is the exact constant-churn
/// shifted-geometric limit (`alpha + beta -> infinity` at fixed `mean_churn`).
///
/// ```
/// use marketing::sbg::{MeanPolarization, Parameters};
/// let p = Parameters { alpha: 1.5, beta: 4.5 };
/// let mp = MeanPolarization::from_parameters(p)?;
/// assert!((mp.mean_churn - 0.25).abs() < 1e-15);
/// assert!((mp.polarization - 1.0 / 7.0).abs() < 1e-15);
/// let back = mp.to_parameters()?.unwrap();
/// assert!((back.alpha - p.alpha).abs() < 1e-14);
/// assert!((back.beta - p.beta).abs() < 1e-14);
/// # Ok::<(), marketing::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MeanPolarization {
    /// Population mean churn probability `mu = alpha / (alpha + beta)` in `(0, 1)`.
    pub mean_churn: f64,
    /// Churn polarization `phi = 1 / (alpha + beta + 1)` in `[0, 1)`.
    /// Zero represents the constant-churn shifted-geometric boundary.
    pub polarization: f64,
}

impl MeanPolarization {
    /// Validate that `mean_churn` is finite and strictly in `(0, 1)` and that
    /// `polarization` is finite and in `[0, 1)`.
    /// Returns `InvalidInput` if either check fails.
    pub fn validate(self) -> Result<(), Error> {
        if !self.mean_churn.is_finite() || self.mean_churn <= 0.0 || self.mean_churn >= 1.0 {
            return Err(Error::invalid(
                "sBG mean_churn must be finite and strictly between 0 and 1.",
            ));
        }
        if !self.polarization.is_finite() || !(0.0..1.0).contains(&self.polarization) {
            return Err(Error::invalid(
                "sBG polarization must be finite and in [0, 1).",
            ));
        }
        Ok(())
    }

    /// Convert beta shape [`Parameters`] `(alpha, beta)` into
    /// `(mean_churn, polarization)`.
    ///
    /// Refuses invalid [`Parameters`] (`InvalidInput`) or extreme shapes where
    /// `mean_churn` or `polarization` rounds onto `{0, 1}` in binary64
    /// (`InsufficientPrecision`).
    pub fn from_parameters(p: Parameters) -> Result<Self, Error> {
        p.validate()?;
        let sum = p.alpha + p.beta;
        let mean_churn = p.alpha / sum;
        let polarization = 1.0 / (sum + 1.0);
        if !mean_churn.is_finite()
            || mean_churn <= 0.0
            || mean_churn >= 1.0
            || !polarization.is_finite()
            || !(0.0..1.0).contains(&polarization)
        {
            return Err(Error::precision(
                "sBG parameters cannot be represented within (0, 1) x [0, 1) in binary64.",
            ));
        }
        Ok(Self {
            mean_churn,
            polarization,
        })
    }

    /// Convert `(mean_churn, polarization)` into beta shape [`Parameters`]
    /// `(alpha, beta)`.
    ///
    /// Returns `Ok(None)` at the constant-churn boundary (`polarization == 0.0`),
    /// where `alpha + beta -> infinity`. Invalid inputs give `InvalidInput`.
    /// For positive polarization, `OutOfRange` means a shape rounds to zero
    /// or a shape or the sum overflows binary64.
    ///
    /// `alpha` is exactly 1 where rounding of the two numbers explains its whole distance from 1, which is less
    /// than `3e-15`. Then the lifetime has no bound, as before the conversion.
    pub fn to_parameters(self) -> Result<Option<Parameters>, Error> {
        self.validate()?;
        if self.polarization == 0.0 {
            return Ok(None);
        }
        let concentration = (1.0 - self.polarization) / self.polarization;
        let alpha = if self.excess().is_nothing() {
            1.0
        } else {
            self.mean_churn * concentration
        };
        let beta = (1.0 - self.mean_churn) * concentration;
        if !alpha.is_finite()
            || !beta.is_finite()
            || alpha <= 0.0
            || beta <= 0.0
            || !(alpha + beta).is_finite()
        {
            return Err(Error::out_of_range(
                "sBG mean-and-polarization parameters exceed finite beta-shape range.",
            ));
        }
        Ok(Some(Parameters { alpha, beta }))
    }

    /// `mu * (1 - phi) - phi`, which is `phi * (alpha - 1)`: the lifetime has a bound where this is above zero.
    /// [`Self::from_parameters`] rounds `mu` twice and `phi` three times.
    fn excess(self) -> Own {
        let phi = Own::after(3.0, self.polarization);
        Own::after(2.0, self.mean_churn) * (Own::of(1.0) - phi) - phi
    }

    /// Whether the parameterization lies on the constant-churn boundary
    /// (`polarization == 0.0`).
    pub fn is_constant_churn(self) -> bool {
        self.polarization == 0.0
    }
}

/// Boundary likelihood-ratio test of churn heterogeneity (`polarization > 0`)
/// against the constant-churn shifted-geometric null (`polarization == 0`).
///
/// The test statistic is `2 * (sbg_log_likelihood - geometric_log_likelihood)`
/// (nonnegative). Under the null `polarization == 0` on the boundary of
/// `[0, 1)` with unconstrained interior nuisance parameter `mean_churn`, the
/// asymptotic null distribution is the 50:50 mixture
/// `0.5 * chi^2(0) + 0.5 * chi^2(1)` (Case 5 of Self and Liang 1987,
/// *Journal of the American Statistical Association* 82(398), 605-610,
/// <https://doi.org/10.1080/01621459.1987.10478472>, page 608).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HeterogeneityTest {
    /// Likelihood-ratio test statistic `2 * (ll_sbg - ll_geometric)`, nonnegative.
    pub statistic: f64,
    /// Asymptotic upper-tail p-value under `0.5 * chi^2(0) + 0.5 * chi^2(1)`.
    /// Equals `1.0` when `statistic == 0.0` and `0.5 * erfc(sqrt(statistic / 2))`
    /// when `statistic > 0.0`.
    pub p_value: f64,
    /// Total log likelihood of the constant-churn shifted-geometric baseline.
    pub geometric_log_likelihood: f64,
    /// Total log likelihood of the fitted sBG model.
    pub sbg_log_likelihood: f64,
}

/// Result of fitting the shifted beta-geometric model in mean-and-polarization
/// coordinates, with the constant-churn boundary `polarization == 0` included
/// as a reachable optimum.
///
/// Returned by [`fit_mean_polarization`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MeanPolarizationFit {
    /// Fitted `(mean_churn, polarization)` in `(0, 1) x [0, 1)`.
    /// Equals `polarization == 0.0` when the constant-churn boundary maximizes
    /// the likelihood.
    pub parameters: MeanPolarization,
    /// Equivalent beta shape [`Parameters`] when `polarization > 0.0` and the
    /// shapes are finite in binary64; `None` on the constant-churn boundary.
    pub beta_parameters: Option<Parameters>,
    /// Total cohort log likelihood at `parameters`.
    pub log_likelihood: f64,
    /// `true` when the maximum lies on the constant-churn boundary
    /// (`polarization == 0.0`).
    pub at_constant_churn_boundary: bool,
    /// Boundary likelihood-ratio test of heterogeneity against constant churn
    /// under `0.5 * chi^2(0) + 0.5 * chi^2(1)` (Self and Liang 1987).
    pub heterogeneity_test: HeterogeneityTest,
}

impl MeanPolarizationFit {
    /// Survivor probability `S(period)` at the fitted parameters, validating
    /// `self.parameters` first. Works cleanly at `polarization == 0.0` and
    /// evaluates in `O(1)` time for long horizons.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`mean_polarization_survival`] for these parameters.
    pub fn survival(&self, period: u32) -> Result<f64, Error> {
        mean_polarization_survival(self.parameters, period)
    }

    /// Conditional retention probability `r(period)` (`period >= 1`) at the
    /// fitted parameters.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`mean_polarization_retention`] for these parameters.
    pub fn retention(&self, period: u32) -> Result<f64, Error> {
        mean_polarization_retention(self.parameters, period)
    }

    /// Probability `P(T = period)` (`period >= 1`) that duration is exactly
    /// `period` periods at the fitted parameters.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`mean_polarization_duration_probability`] for these parameters.
    pub fn duration_probability(&self, period: u32) -> Result<f64, Error> {
        mean_polarization_duration_probability(self.parameters, period)
    }

    /// Expected total duration including the initial period, or `None` when
    /// the mean diverges (`alpha <= 1`, which is
    /// `mean_churn * (1 - polarization) <= polarization` up to rounding).
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`mean_polarization_expected_lifetime`] for these parameters.
    pub fn expected_lifetime(&self) -> Result<Option<f64>, Error> {
        mean_polarization_expected_lifetime(self.parameters)
    }
}

/// Complementary error function `erfc(x)` for `x >= 0` in pure `std` arithmetic.
///
/// Uses the positive-term series `erf(x) = (2 / sqrt(pi)) * exp(-x^2) *
/// sum_{n>=0} (2^n x^(2n+1)) / (1 * 3 * ... * (2n + 1))` for `0 <= x <= 1.25`,
/// and Laplace's continued fraction via modified Lentz evaluation for `x > 1.25`.
fn erfc_nonnegative(x: f64) -> f64 {
    debug_assert!(x >= 0.0 && x.is_finite());
    if x == 0.0 {
        return 1.0;
    }
    if x > 28.0 {
        return 0.0;
    }
    let inv_sqrt_pi = std::f64::consts::FRAC_2_SQRT_PI * 0.5;
    if x <= 1.25 {
        let x2 = x * x;
        let two_x2 = 2.0 * x2;
        let mut term = x;
        let mut total = x;
        for n in 1..100_u32 {
            term *= two_x2 / f64::from(2 * n + 1);
            let next = total + term;
            if next == total {
                break;
            }
            total = next;
        }
        let erf_x = std::f64::consts::FRAC_2_SQRT_PI * (-x2).exp() * total;
        (1.0 - erf_x).max(0.0)
    } else {
        // erfc(x) = (exp(-x^2) / sqrt(pi)) / (x + (1/2) / (x + 1 / (x + (3/2) / ...)))
        const TINY: f64 = 1e-300;
        let mut f = x;
        let mut c = x;
        let mut d = 0.0;
        for n in 1..200_u32 {
            let an = 0.5 * f64::from(n);
            d = x + an * d;
            if d.abs() < TINY {
                d = TINY;
            }
            c = x + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() <= 1e-16 {
                break;
            }
        }
        ((-x * x).exp() * inv_sqrt_pi / f).max(0.0)
    }
}

/// Asymptotic upper-tail p-value of the 50:50 boundary mixture
/// `0.5 * chi^2(0) + 0.5 * chi^2(1)` (Case 5 of Self and Liang 1987, page 608).
///
/// Returns `1.0` when `statistic == 0.0` (the point mass at zero plus the
/// continuous half) and `0.5 * erfc(sqrt(statistic / 2))` when
/// `statistic > 0.0`.
///
/// Refuses negative or nonfinite statistics with
/// [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput).
///
/// ```
/// use marketing::sbg::boundary_lrt_p_value;
/// assert_eq!(boundary_lrt_p_value(0.0)?, 1.0);
/// // 90th percentile of chi^2(1) gives p = 0.05 under the 50:50 mixture.
/// assert!((boundary_lrt_p_value(2.705543454095404)? - 0.05).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn boundary_lrt_p_value(statistic: f64) -> Result<f64, Error> {
    if !statistic.is_finite() || statistic < 0.0 {
        return Err(Error::invalid(
            "Likelihood-ratio statistic must be finite and nonnegative.",
        ));
    }
    if statistic == 0.0 {
        return Ok(1.0);
    }
    Ok(0.5 * erfc_nonnegative((0.5 * statistic).sqrt()))
}

/// Survivor probability `S(period)` for a [`MeanPolarization`] parameterization.
///
/// At `polarization == 0.0`, evaluates `(1 - mean_churn)^period` directly via
/// `exp(period * ln_1p(-mean_churn))`. For `polarization > 0.0`, delegates to
/// [`super::survival`] (in `O(1)` time for `period > 128`).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): invalid
///   [`MeanPolarization`] (`mean_churn` outside `(0, 1)` or `polarization`
///   outside `[0, 1)`).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): nonfinite
///   calculated value.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): probability is
///   zero or a subnormal number that cannot be resolved within `2e-12`
///   relative error (matching [`super::survival`]), with the computed value in
///   [`Error::value`].
pub fn mean_polarization_survival(mp: MeanPolarization, period: u32) -> Result<f64, Error> {
    mp.validate()?;
    if period == 0 {
        return Ok(1.0);
    }
    if mp.polarization > 0.0
        && let Ok(Some(p)) = mp.to_parameters()
    {
        return super::survival(p, period);
    }
    let value = (f64::from(period) * (-mp.mean_churn).ln_1p()).exp();
    let value = super::finite(value)?;
    if !precision::supports_positive(value, precision::PROBABILITY_TOLERANCE) {
        return Err(Error::below_normal(
            "Insufficient precision for the sBG probability.",
            value,
        ));
    }
    Ok(value)
}

/// Conditional retention probability `r(period)` (`period >= 1`) for a
/// [`MeanPolarization`] parameterization.
///
/// Evaluates `((1 - mu) * (1 - phi) + (period - 1) * phi) / ((1 - phi) + (period - 1) * phi)`,
/// which equals `1 - mu` at `polarization == 0.0`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): invalid
///   [`MeanPolarization`] or `period == 0`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): nonfinite
///   calculated value.
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): probability is
///   zero or a subnormal number below `2e-12` relative resolution, with the
///   computed value in [`Error::value`].
pub fn mean_polarization_retention(mp: MeanPolarization, period: u32) -> Result<f64, Error> {
    mp.validate()?;
    if period == 0 {
        return Err(Error::invalid("renewal period starts at one"));
    }
    let value = if mp.polarization == 0.0 {
        1.0 - mp.mean_churn
    } else {
        let q = 1.0 - mp.polarization;
        let j_phi = f64::from(period - 1) * mp.polarization;
        let num = (1.0 - mp.mean_churn) * q + j_phi;
        let den = q + j_phi;
        super::finite(num / den)?
    };
    if !precision::supports_positive(value, precision::PROBABILITY_TOLERANCE) {
        return Err(Error::below_normal(
            "Insufficient precision for the sBG probability.",
            value,
        ));
    }
    Ok(value)
}

/// Duration probability `P(T = t)` (`t >= 1`) for a [`MeanPolarization`]
/// parameterization.
///
/// At `t == 1`, returns `mean_churn` directly (since `P(T = 1) = pi_1 = mu`
/// identically for every `polarization` in `[0, 1)`). At `t >= 2`, evaluates
/// `mean_churn * (1 - mean_churn)^(t - 1)` when `polarization == 0.0` and
/// delegates to [`super::duration_probability`] (`O(1)` for large `t`) when
/// `polarization > 0.0`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): invalid
///   [`MeanPolarization`] or `t == 0`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): nonfinite
///   calculated value.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision):
///   probability underflows to zero or cannot be resolved when delegated to
///   [`super::duration_probability`].
/// - [`ErrorKind::BelowNormal`](crate::ErrorKind::BelowNormal): probability is
///   zero or a subnormal number below `2e-12` relative resolution, with the
///   computed value in [`Error::value`].
pub fn mean_polarization_duration_probability(mp: MeanPolarization, t: u32) -> Result<f64, Error> {
    mp.validate()?;
    if t == 0 {
        return Err(Error::invalid("Duration period starts at one."));
    }
    if t == 1 {
        if !precision::supports_positive(mp.mean_churn, precision::PROBABILITY_TOLERANCE) {
            return Err(Error::below_normal(
                "Insufficient precision for the sBG duration probability.",
                mp.mean_churn,
            ));
        }
        return Ok(mp.mean_churn);
    }
    if mp.polarization > 0.0
        && let Ok(Some(p)) = mp.to_parameters()
    {
        return super::duration_probability(p, t);
    }
    let value = mp.mean_churn * (f64::from(t - 1) * (-mp.mean_churn).ln_1p()).exp();
    let value = super::finite(value)?;
    if !precision::supports_positive(value, precision::PROBABILITY_TOLERANCE) {
        return Err(Error::below_normal(
            "Insufficient precision for the sBG duration probability.",
            value,
        ));
    }
    Ok(value)
}

/// Expected total duration including the initial period for a
/// [`MeanPolarization`] parameterization, or `None` when the mean diverges.
///
/// Derived here from `(alpha + beta - 1) / (alpha - 1)` with
/// `alpha = mu (1 - phi) / phi` and `alpha + beta = (1 - phi) / phi`:
/// the mean is finite if and only if `mu * (1 - phi) > phi` (equivalently
/// `alpha > 1`), where it equals `(1 - 2 * phi) / (mu * (1 - phi) - phi)`.
/// At `polarization == 0.0` this reduces to `1 / mean_churn`.
/// An `alpha` whose distance from 1 is rounding of the two numbers, less than
/// `3e-15`, is 1, and the mean diverges.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): invalid
///   [`MeanPolarization`].
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): nonfinite
///   expected lifetime (for example when `mean_churn` or
///   `mean_churn * (1 - polarization) - polarization` is tiny).
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision):
///   calculated positive expected lifetime underflows to nonpositive.
pub fn mean_polarization_expected_lifetime(mp: MeanPolarization) -> Result<Option<f64>, Error> {
    mp.validate()?;
    if mp.polarization == 0.0 {
        return super::finite(1.0 / mp.mean_churn).map(Some);
    }
    let excess = mp.excess();
    let denom = excess.value();
    if denom <= 0.0 || excess.is_nothing() {
        return Ok(None);
    }
    // Since mu < 1 and denom = mu*(1 - phi) - phi > 0, phi < mu / (1 + mu) < 0.5,
    // so 1 - 2 * phi > 0 strictly.
    let value = super::finite((1.0 - 2.0 * mp.polarization) / denom)?;
    if value <= 0.0 {
        return Err(Error::precision(
            "Insufficient precision for undiscounted sBG value.",
        ));
    }
    Ok(Some(value))
}

/// Neumaier compensated accumulator.
#[derive(Clone, Copy, Default)]
struct Sum {
    sum: f64,
    lost: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        self.lost += if self.sum.abs() >= x.abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }

    fn value(self) -> f64 {
        self.sum + self.lost
    }
}

const LIKELIHOOD_RELATIVE_RESOLUTION: f64 = 2e-14;

/// `ln(1 + opposite / own)` and an upper bound on any subnormal rounding error
/// omitted per unit count, matching the resolution policy of
/// `likelihood_precision::stable`. Returns `None` if either operand is not
/// strictly positive and finite, or if the result is nonfinite.
fn stable_loss(own: f64, opposite: f64) -> Option<(f64, f64)> {
    if !own.is_finite() || !opposite.is_finite() || own <= 0.0 || opposite <= 0.0 {
        return None;
    }
    let ratio = opposite / own;
    let value = if ratio.is_infinite() {
        opposite.ln() - own.ln()
    } else {
        if ratio == 0.0 {
            return Some((0.0, f64::from_bits(1)));
        }
        if f64::from_bits(1) / ratio > LIKELIHOOD_RELATIVE_RESOLUTION {
            return Some((ratio, f64::from_bits(1)));
        }
        ratio.ln_1p()
    };
    (value.is_finite() && value > 0.0).then_some((value, 0.0))
}

/// Cohort log likelihood in mean-and-polarization coordinates `(mean_churn, polarization)`,
/// valid across the full domain `(0, 1) x [0, 1)` including `polarization == 0.0`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): invalid
///   [`MeanPolarization`] or invalid survivor cohort (fewer than 3 counts,
///   zero initial count, or increasing counts).
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): more than 10,000
///   observed periods (matching [`super::log_likelihood`]).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): exposure sum
///   exceeds `u128` or calculated likelihood overflows binary64.
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision):
///   positive loss terms underflow or cannot be resolved within `2e-14`
///   relative error.
pub fn mean_polarization_log_likelihood(mp: MeanPolarization, s: &[u64]) -> Result<f64, Error> {
    mp.validate()?;
    super::validate(s)?;
    if s.len() > likelihood_precision::MAX_PERIODS + 1 {
        return Err(Error::work_limit(
            "sBG likelihood exceeds 10000 observed periods.",
        ));
    }
    if mp.polarization == 0.0 {
        let last = s.len() - 1;
        let exposure = s[..last]
            .iter()
            .try_fold(0_u128, |acc, &v| acc.checked_add(u128::from(v)))
            .ok_or_else(|| {
                Error::out_of_range(
                    "The geometric exposure count exceeds its supported integer range.",
                )
            })?;
        let departed = u128::from(s[0] - s[last]);
        let stayed = exposure - departed;
        let mut total = 0.0;
        let mut omitted_bound = 0.0;
        if departed > 0 {
            let (loss_d, bound_d) =
                stable_loss(mp.mean_churn, 1.0 - mp.mean_churn).ok_or_else(|| {
                    Error::precision("Insufficient precision for the sBG likelihood.")
                })?;
            omitted_bound += departed as f64 * bound_d;
            total += departed as f64 * loss_d;
        }
        if stayed > 0 {
            let (loss_s, bound_s) =
                stable_loss(1.0 - mp.mean_churn, mp.mean_churn).ok_or_else(|| {
                    Error::precision("Insufficient precision for the sBG likelihood.")
                })?;
            omitted_bound += stayed as f64 * bound_s;
            total += stayed as f64 * loss_s;
        }
        if !total.is_finite() {
            return Err(Error::out_of_range(
                "The sBG calculation exceeds the finite numerical range.",
            ));
        }
        if total <= 0.0 || omitted_bound > LIKELIHOOD_RELATIVE_RESOLUTION * total {
            return Err(Error::precision(
                "Insufficient precision for the sBG likelihood.",
            ));
        }
        return Ok(-total);
    }

    let q = 1.0 - mp.polarization;
    let a = mp.mean_churn * q;
    let mut total = Sum::default();
    let mut omitted_bound = 0.0;
    for t in 1..s.len() {
        let before = s[t - 1];
        if before == 0 {
            break;
        }
        let churned = before - s[t];
        let stayed = s[t];
        let j = (t - 1) as f64;
        // Period 1 (j == 0) has pi_1 = mu and r_1 = 1 - mu independently of q,
        // avoiding underflow of mu * q when polarization is near 1.
        let (a_t, b_t) = if t == 1 {
            (mp.mean_churn, 1.0 - mp.mean_churn)
        } else {
            if a <= 0.0 {
                return Err(Error::precision(
                    "Insufficient precision for the sBG likelihood.",
                ));
            }
            (a, (1.0 - mp.mean_churn) * q + j * mp.polarization)
        };
        if churned > 0 {
            let (loss, bound) = if t > 1 && a_t.is_subnormal() {
                // Do not take the log of a rounded subnormal product. The denominator
                // q + j*phi is at least one, so the three logs are well resolved here.
                let loss = (q + j * mp.polarization).ln() - mp.mean_churn.ln() - q.ln();
                (loss, 0.)
            } else {
                stable_loss(a_t, b_t).ok_or_else(|| {
                    Error::precision("Insufficient precision for the sBG likelihood.")
                })?
            };
            omitted_bound += churned as f64 * bound;
            let term = churned as f64 * loss;
            if !term.is_finite() {
                return Err(Error::out_of_range(
                    "The sBG calculation exceeds the finite numerical range.",
                ));
            }
            total.add(term);
        }
        if stayed > 0 {
            let (loss, bound) = stable_loss(b_t, a_t).ok_or_else(|| {
                Error::precision("Insufficient precision for the sBG likelihood.")
            })?;
            // For j >= 1 the denominator is >= 1. Account for rounding mu*q itself
            // in addition to the ratio rounding allowed for by stable_loss.
            let product_error = if t > 1 && a_t.is_subnormal() {
                f64::from_bits(1)
            } else {
                0.
            };
            omitted_bound += stayed as f64 * (bound + product_error);
            let term = stayed as f64 * loss;
            if !term.is_finite() {
                return Err(Error::out_of_range(
                    "The sBG calculation exceeds the finite numerical range.",
                ));
            }
            total.add(term);
        }
    }
    let sum = total.value();
    if !sum.is_finite() {
        return Err(Error::out_of_range(
            "The sBG calculation exceeds the finite numerical range.",
        ));
    }
    if sum <= 0.0 || omitted_bound > LIKELIHOOD_RELATIVE_RESOLUTION * sum {
        return Err(Error::precision(
            "Insufficient precision for the sBG likelihood.",
        ));
    }
    Ok(-sum)
}

/// Exact integer difference `c * e - st * d` converted to `f64` when both
/// products fit in `u128`, or `None` if a product overflows `u128`.
fn exact_signed_cross(c: u64, e: u128, st: u64, d: u128) -> Option<f64> {
    let left = u128::from(c).checked_mul(e)?;
    let right = u128::from(st).checked_mul(d)?;
    Some(if left >= right {
        (left - right) as f64
    } else {
        -((right - left) as f64)
    })
}

/// Split an exact `u128` into `(hi, lo)` such that `hi + lo == v` to ~106 bits.
fn u128_hi_lo(v: u128) -> (f64, f64) {
    let hi = v as f64;
    if v < (1_u128 << 53) {
        return (hi, 0.0);
    }
    let bits = hi.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if exp >= 128 {
        let half = 1_u128 << 127;
        let diff = half - (v - half);
        return (hi, -(diff as f64));
    }
    let mant = (bits & ((1_u64 << 52) - 1)) | (1_u64 << 52);
    let hi_int = u128::from(mant) << (exp - 52);
    let lo = if v >= hi_int {
        (v - hi_int) as f64
    } else {
        -((hi_int - v) as f64)
    };
    (hi, lo)
}

/// Residual `(D / X) - pg` to 53-bit precision, where `pg = (D as f64) / (X as f64)`.
fn geometric_prob_residual(d_tot: u128, x_tot: u128, pg: f64) -> f64 {
    let (d_hi, d_lo) = u128_hi_lo(d_tot);
    let (x_hi, x_lo) = u128_hi_lo(x_tot);
    let rem = (-pg).mul_add(x_hi, d_hi) + d_lo - pg * x_lo;
    rem / x_hi
}

/// Cancellation-free log-likelihood gain `LL(m, p) - LL(D/X, 0)` over the exact
/// geometric baseline `D / X = pg + pg_err`, parameterized by `dm = m - D/X`
/// and `p = polarization`.
#[allow(clippy::too_many_arguments)]
fn delta_ll(
    dm: f64,
    p: f64,
    d_tot: u128,
    e_tot: u128,
    x_tot: u128,
    pg: f64,
    pg_err: f64,
    s: &[u64],
) -> f64 {
    if p == 0.0 && dm == 0.0 {
        return 0.0;
    }
    let q = 1.0 - p;
    let one_m_pg = (1.0 - pg) - pg_err;
    let denom_pg = (x_tot as f64) * pg * one_m_pg;
    let mut lin_sum = Sum::default();
    let mut quad_sum = Sum::default();

    for t in 1..s.len() {
        let before = s[t - 1];
        if before == 0 {
            break;
        }
        let c = before - s[t];
        let st = s[t];
        let j = (t - 1) as f64;
        let den = q + j * p;
        let x = (dm * q - (pg + pg_err) * j * p) / den;
        let u = x / (pg + pg_err);
        let v = -x / one_m_pg;
        if u <= -1.0 || v <= -1.0 || !u.is_finite() || !v.is_finite() {
            return f64::NEG_INFINITY;
        }
        let lin = if denom_pg.is_finite() && denom_pg > 0.0 {
            if let Some(cross) = exact_signed_cross(c, e_tot, st, d_tot) {
                (cross / denom_pg) * x
            } else {
                (c as f64) * u + (st as f64) * v
            }
        } else {
            (c as f64) * u + (st as f64) * v
        };
        lin_sum.add(lin);

        let mut quad = 0.0;
        if c > 0 {
            quad += (c as f64) * u_minus_ln1p(u);
        }
        if st > 0 {
            quad += (st as f64) * u_minus_ln1p(v);
        }
        quad_sum.add(quad);
    }

    lin_sum.value() - quad_sum.value()
}

/// Exact score `(gm, gp)` and Hessian `(hmm, hmp, hpp)` of `LL(m, p)` with
/// respect to `(m, p)` at `m = D/X + dm`, using Neumaier compensated summation.
/// When `c * E` and `st * D` fit in `u128`, forms the shared score numerator
/// `c * b - st * m * q` directly from `dm = m - D/X` without catastrophic
/// cancellation near the constant-churn boundary.
#[allow(clippy::too_many_arguments)]
fn grad_hess(
    dm: f64,
    p: f64,
    d_tot: u128,
    e_tot: u128,
    x_tot: u128,
    pg: f64,
    pg_err: f64,
    s: &[u64],
) -> (f64, f64, f64, f64, f64) {
    let m = pg + (pg_err + dm);
    let q = 1.0 - p;
    let x_f = x_tot as f64;
    let (mut gm, mut gp) = (Sum::default(), Sum::default());
    let (mut hmm, mut hmp, mut hpp) = (Sum::default(), Sum::default(), Sum::default());
    for t in 1..s.len() {
        let before = s[t - 1];
        if before == 0 {
            break;
        }
        let c_u = before - s[t];
        let st_u = s[t];
        let c = c_u as f64;
        let st = st_u as f64;
        let j = (t - 1) as f64;
        let b = (1.0 - m) * q + j * p;
        let d = q + j * p;
        if let Some(cross) = exact_signed_cross(c_u, e_tot, st_u, d_tot) {
            let num = ((cross / x_f) - (before as f64) * dm) * q + c * j * p;
            gm.add(num / (m * b));
            if j > 0.0 {
                gp.add(-(j / (d * b * q)) * num);
            }
        } else {
            gm.add(c / m);
            gm.add(-(st * q / b));
            if j > 0.0 {
                let j_over_d = j / d;
                gp.add(j_over_d * (st * m / b));
                gp.add(-(j_over_d * (c / q)));
            }
        }
        hmm.add(-(c / (m * m)));
        hmm.add(-(st * (q * q) / (b * b)));
        if j > 0.0 {
            hmp.add(st * j / (b * b));
            let jm1 = j - 1.0;
            let bd = b * d;
            let qd = q * d;
            hpp.add(-(st * m * j * ((jm1 + m) * d + jm1 * b) / (bd * bd)));
            hpp.add(c * j * ((j - 2.0) * q - j * p) / (qd * qd));
        }
    }
    (
        gm.value(),
        gp.value(),
        hmm.value(),
        hmp.value(),
        hpp.value(),
    )
}

/// Maximize `LL(D/X + dm, p)` over `dm` (keeping `m in (0, 1)`) for a fixed
/// `p in [0, 1)`, returning the optimal offset `dm`.
#[allow(clippy::too_many_arguments)]
fn solve_dm_given_p(
    p: f64,
    dm_init: f64,
    d_tot: u128,
    e_tot: u128,
    x_tot: u128,
    pg: f64,
    pg_err: f64,
    s: &[u64],
) -> f64 {
    let min_dm = 1e-12 - pg - pg_err;
    let max_dm = (1.0 - 1e-12) - pg - pg_err;
    let mut dm = dm_init.clamp(min_dm, max_dm);
    let q = 1.0 - p;
    let x_f = x_tot as f64;
    for _ in 0..35 {
        let m = pg + (pg_err + dm);
        let mut gm = Sum::default();
        let mut hmm = Sum::default();
        for t in 1..s.len() {
            let before = s[t - 1];
            if before == 0 {
                break;
            }
            let c_u = before - s[t];
            let st_u = s[t];
            let c = c_u as f64;
            let st = st_u as f64;
            let j = (t - 1) as f64;
            let b = (1.0 - m) * q + j * p;
            if let Some(cross) = exact_signed_cross(c_u, e_tot, st_u, d_tot) {
                let num = ((cross / x_f) - (before as f64) * dm) * q + c * j * p;
                gm.add(num / (m * b));
            } else {
                gm.add(c / m);
                gm.add(-(st * q / b));
            }
            hmm.add(-(c / (m * m)));
            hmm.add(-(st * (q * q) / (b * b)));
        }
        let g = gm.value();
        let h = hmm.value();
        if !g.is_finite() || !h.is_finite() || h >= 0.0 {
            break;
        }
        if g.abs() <= 1e-14 * (1.0 + h.abs() * dm.abs().max(1e-30)) {
            break;
        }
        let mut step = -g / h;
        let m_next = pg + (pg_err + dm + step);
        if m_next <= 0.0 {
            step = -0.5 * m;
        } else if m_next >= 1.0 {
            step = 0.5 * (1.0 - m);
        }
        dm += step;
        if step.abs() <= 1e-15 * dm.abs().max(1e-30) {
            break;
        }
    }
    dm
}

/// Projected damped Newton ascent on `delta_ll(dm, p)` over `m = D/X + dm in (0, 1)`
/// and `p in [0, 1)`. Returns `(mean_churn, polarization, delta_ll)`.
#[allow(clippy::too_many_arguments)]
fn polish_from(
    dm0: f64,
    p0: f64,
    d_tot: u128,
    e_tot: u128,
    x_tot: u128,
    pg: f64,
    pg_err: f64,
    s: &[u64],
) -> (f64, f64, f64) {
    let min_dm = 1e-14 - pg - pg_err;
    let max_dm = (1.0 - 1e-14) - pg - pg_err;
    let mut dm = dm0.clamp(min_dm, max_dm);
    let mut p = p0.clamp(0.0, 1.0 - 1e-14);
    let mut f = delta_ll(dm, p, d_tot, e_tot, x_tot, pg, pg_err, s);
    if !f.is_finite() {
        return (pg, 0.0, 0.0);
    }

    for _ in 0..150 {
        let m = pg + (pg_err + dm);
        let (gm, gp, hmm, hmp, hpp) = grad_hess(dm, p, d_tot, e_tot, x_tot, pg, pg_err, s);
        if !gm.is_finite() || !gp.is_finite() {
            break;
        }
        let g_norm = gm.hypot(if p == 0.0 && gp <= 0.0 { 0.0 } else { gp });

        let (mut step_m, mut step_p) = if p == 0.0 && gp <= 0.0 {
            let sm = if hmm < 0.0 && hmm.is_finite() {
                -gm / hmm
            } else {
                0.0
            };
            if sm.abs() <= 1e-14 * m {
                break;
            }
            (sm, 0.0)
        } else {
            let a00 = -hmm;
            let a01 = -hmp;
            let a11 = -hpp;
            let det = a00 * a11 - a01 * a01;
            if a00 > 0.0 && a11 > 0.0 && det > 1e-14 * a00 * a11 {
                ((a11 * gm - a01 * gp) / det, (-a01 * gm + a00 * gp) / det)
            } else {
                // Levenberg-Marquardt damping on -H so the step is strictly ascent.
                let diag_scale = a00.abs().max(a11.abs()).max(1.0);
                let mut lam = diag_scale * 1e-6;
                let mut step = None;
                for _ in 0..30 {
                    let b00 = a00 + lam;
                    let b11 = a11 + lam;
                    let bdet = b00 * b11 - a01 * a01;
                    if b00 > 0.0 && b11 > 0.0 && bdet > 0.0 {
                        let cand_m = (b11 * gm - a01 * gp) / bdet;
                        let cand_p = (-a01 * gm + b00 * gp) / bdet;
                        if gm * cand_m + gp * cand_p > 0.0 {
                            step = Some((cand_m, cand_p));
                            break;
                        }
                    }
                    lam *= 10.0;
                }
                match step {
                    Some(v) => v,
                    None => {
                        if g_norm == 0.0 {
                            break;
                        }
                        let scale = 0.01_f64.min(0.5 * m.min(1.0 - m).min(1.0 - p)) / g_norm;
                        (gm * scale, gp * scale)
                    }
                }
            }
        };

        if p == 0.0 && step_p < 0.0 {
            step_p = 0.0;
            step_m = if hmm < 0.0 && hmm.is_finite() {
                -gm / hmm
            } else {
                0.0
            };
        }

        if gm * step_m + gp * step_p <= 0.0 {
            let fm = gm;
            let fp = if p > 0.0 || gp > 0.0 { gp } else { 0.0 };
            let norm = fm.hypot(fp);
            if norm == 0.0 {
                break;
            }
            let scale = 0.05_f64.min(0.5 * m.min(1.0 - m).min(1.0 - p)) / norm;
            step_m = fm * scale;
            step_p = fp * scale;
        }

        if !step_m.is_finite() || !step_p.is_finite() {
            break;
        }

        // Bound initial step length inside (0, 1) x [0, 1) while allowing exact hits on p == 0.
        let mut alpha = 1.0;
        if m + alpha * step_m <= 0.0 {
            alpha = alpha.min(-0.9 * m / step_m);
        } else if m + alpha * step_m >= 1.0 {
            alpha = alpha.min(0.9 * (1.0 - m) / step_m);
        }
        if p + alpha * step_p >= 1.0 {
            alpha = alpha.min(0.9 * (1.0 - p) / step_p);
        }

        let mut accepted = false;
        let round_slack = 8.0 * f64::EPSILON * (1.0 + f.abs());
        for _ in 0..55 {
            let dm_new = dm + alpha * step_m;
            let m_new = pg + (pg_err + dm_new);
            let p_new = (p + alpha * step_p).max(0.0);
            if !(m_new > 0.0 && m_new < 1.0 && (0.0..1.0).contains(&p_new)) {
                alpha *= 0.5;
                continue;
            }
            let f_new = delta_ll(dm_new, p_new, d_tot, e_tot, x_tot, pg, pg_err, s);
            let improves = f_new > f || (f_new == f && p_new == 0.0 && p > 0.0);
            let polishes_grad = if !improves && f_new >= f - round_slack {
                let (gm2, gp2, _, _, _) =
                    grad_hess(dm_new, p_new, d_tot, e_tot, x_tot, pg, pg_err, s);
                let g2 = gm2.hypot(if p_new == 0.0 && gp2 <= 0.0 { 0.0 } else { gp2 });
                g2 < 0.5 * g_norm
            } else {
                false
            };
            if improves || polishes_grad {
                let dm_taken = (dm_new - dm).abs();
                let dp_taken = (p_new - p).abs();
                dm = dm_new;
                p = p_new;
                f = f_new;
                accepted = true;
                let dm_scale = dm.abs().max(1e-30).min(m_new);
                if dm_taken <= 1e-14 * dm_scale && dp_taken <= 1e-14 * p.max(1e-30) {
                    return (pg + (pg_err + dm), p, f);
                }
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    (pg + (pg_err + dm), p, f)
}

/// Fit the shifted beta-geometric model in mean-and-polarization coordinates
/// `(mean_churn, polarization)` in `(0, 1) x [0, 1)`, including the
/// constant-churn geometric boundary `polarization == 0.0` as a reachable
/// optimum, together with the 50:50 boundary likelihood-ratio test of
/// heterogeneity (Self and Liang 1987).
///
/// Unlike [`super::fit`], which searches in bounded `(ln alpha, ln beta)` space
/// `[-12, 12]^2` and can hit the upper wall or stall on constant-churn or
/// mildly heterogeneous cohorts, this routine works directly in `(mu, phi)`
/// coordinates where `phi = 0` is smooth and reachable. Two renewals are solved
/// exactly from the counts. With three or more, a search finds the parameters, and
/// an `alpha` within `1e-6` of 1 is 1, where the expected lifetime has no bound.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): fewer than 3
///   counts, zero initial count, or increasing survivor counts.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): more than 10,000
///   observed periods.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified): degenerate
///   boundary cohorts with no interior mean or polarization in `(0, 1) x [0, 1)`:
///   zero departures across all periods (`mean_churn -> 0`), complete
///   first-period departure (`mean_churn -> 1`), or no departures after the
///   first period (`polarization -> 1`).
/// - [`ErrorKind::InsufficientPrecision`](crate::ErrorKind::InsufficientPrecision)
///   or [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): extreme counts
///   whose geometric ratio rounds onto `{0, 1}` in binary64 or overflows `u128`.
///
/// ```
/// use marketing::sbg;
/// // Exact constant-churn cohort (10% per period): converges cleanly at polarization == 0.
/// let fit = sbg::fit_mean_polarization(&[1000, 900, 810, 729])?;
/// assert!(fit.at_constant_churn_boundary);
/// assert_eq!(fit.parameters.polarization, 0.0);
/// assert!((fit.parameters.mean_churn - 0.1).abs() < 1e-15);
/// assert_eq!(fit.heterogeneity_test.statistic, 0.0);
/// assert_eq!(fit.heterogeneity_test.p_value, 1.0);
/// assert!(fit.beta_parameters.is_none());
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn fit_mean_polarization(s: &[u64]) -> Result<MeanPolarizationFit, Error> {
    super::validate(s)?;
    if s.len() > likelihood_precision::MAX_PERIODS + 1 {
        return Err(Error::work_limit(
            "sBG likelihood exceeds 10000 observed periods.",
        ));
    }

    let last = s.len() - 1;
    let departed = u128::from(s[0] - s[last]);
    if departed == 0 {
        return Err(Error::not_identified(
            "No departures occurred; mean churn approaches zero outside (0, 1).",
        ));
    }
    if s[1] == 0 {
        return Err(Error::not_identified(
            "Everyone departed in the first period; mean churn approaches one outside (0, 1).",
        ));
    }
    if s[1] == s[last] {
        return Err(Error::not_identified(
            "No departures occurred after the first period; polarization approaches one outside [0, 1).",
        ));
    }

    let exposure = s[..last]
        .iter()
        .try_fold(0_u128, |acc, &v| acc.checked_add(u128::from(v)))
        .ok_or_else(|| {
            Error::out_of_range("The geometric exposure count exceeds its supported integer range.")
        })?;
    let stayed = exposure - departed;
    let p_geom = departed as f64 / exposure as f64;
    if !p_geom.is_finite() || p_geom <= 0.0 || p_geom >= 1.0 {
        return Err(Error::precision(
            "Insufficient precision for the geometric churn probability.",
        ));
    }
    let pg_err = geometric_prob_residual(departed, exposure, p_geom);
    let geom_mp = MeanPolarization {
        mean_churn: p_geom,
        polarization: 0.0,
    };
    let ll_geom = mean_polarization_log_likelihood(geom_mp, s)?;

    // Exact theorem (see `limits::head_rates_at_most_overall`): when every
    // cumulative prefix hazard is at most the overall hazard, the unique global
    // supremum over all beta laws and limits is the constant-churn boundary.
    if limits::head_rates_at_most_overall(s) == Some(true) {
        return Ok(MeanPolarizationFit {
            parameters: geom_mp,
            beta_parameters: None,
            log_likelihood: ll_geom,
            at_constant_churn_boundary: true,
            heterogeneity_test: HeterogeneityTest {
                statistic: 0.0,
                p_value: 1.0,
                geometric_log_likelihood: ll_geom,
                sbg_log_likelihood: ll_geom,
            },
        });
    }

    // Exact closed-form MLE when exactly two periods have anyone at risk:
    // pi_1 = mu = d_1 / s_0 and pi_2 = mu * (1 - phi) = d_2 / s_1,
    // hence phi = (d_1 * s_1 - d_2 * s_0) / (d_1 * s_1).
    if limits::periods_at_risk(s) == 2 {
        let s0 = u128::from(s[0]);
        let s1 = u128::from(s[1]);
        let s2 = u128::from(s[2]);
        let d1 = s0 - s1;
        let d2 = s1 - s2;
        if d2 > 0 && d2 * s0 < d1 * s1 {
            let m = d1 as f64 / s0 as f64;
            let p = (d1 * s1 - d2 * s0) as f64 / (d1 * s1) as f64;
            if m > 0.0 && m < 1.0 && p > 0.0 && p < 1.0 {
                let mp = MeanPolarization {
                    mean_churn: m,
                    polarization: p,
                };
                let dm_exact = (m - p_geom) - pg_err;
                let delta =
                    delta_ll(dm_exact, p, departed, stayed, exposure, p_geom, pg_err, s).max(0.0);
                let ll_sbg = mean_polarization_log_likelihood(mp, s)?;
                let statistic = 2.0 * delta;
                let p_value = boundary_lrt_p_value(statistic)?;
                return Ok(MeanPolarizationFit {
                    parameters: mp,
                    beta_parameters: mp.to_parameters().ok().flatten(),
                    log_likelihood: ll_sbg,
                    at_constant_churn_boundary: false,
                    heterogeneity_test: HeterogeneityTest {
                        statistic,
                        p_value,
                        geometric_log_likelihood: ll_geom,
                        sbg_log_likelihood: ll_sbg,
                    },
                });
            }
        }
    }

    // Multi-start profile grid + projected damped Newton in (dm, phi) with m = D/X + dm.
    const GRID_P: [f64; 15] = [
        0.0, 1e-13, 1e-11, 1e-9, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.15, 0.3, 0.5, 0.75, 0.95,
    ];
    let mut grid_cands: [(f64, f64, f64); 15] = [(f64::NEG_INFINITY, 0.0, 0.0); 15];
    for (slot, &p0) in grid_cands.iter_mut().zip(GRID_P.iter()) {
        let dm0 = if p0 == 0.0 {
            0.0
        } else {
            solve_dm_given_p(p0, 0.0, departed, stayed, exposure, p_geom, pg_err, s)
        };
        let f0 = delta_ll(dm0, p0, departed, stayed, exposure, p_geom, pg_err, s);
        *slot = (f0, dm0, p0);
    }
    grid_cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let mut starts: Vec<(f64, f64)> = grid_cands
        .iter()
        .take(5)
        .map(|&(_, dm0, p0)| (dm0, p0))
        .collect();
    starts.push((0.0, 0.0));

    // When the one-sided derivative at the geometric boundary is positive,
    // add a Newton-scaled interior seed close to phi = 0 so ultra-mild
    // heterogeneity (e.g. phi ~ 1e-12) is found cleanly.
    if limits::common_slope(s) == Some(Ordering::Greater) {
        let (_, gp, _, _, hpp) = grad_hess(0.0, 0.0, departed, stayed, exposure, p_geom, pg_err, s);
        if gp.is_finite() && gp > 0.0 {
            let p_step = if hpp.is_finite() && hpp < 0.0 {
                (gp / (-hpp)).clamp(1e-15, 0.1)
            } else {
                1e-6
            };
            let dm_step =
                solve_dm_given_p(p_step, 0.0, departed, stayed, exposure, p_geom, pg_err, s);
            starts.push((dm_step, p_step));
        }
    }

    let mut best = (p_geom, 0.0_f64, 0.0_f64);
    for (dm0, p0) in starts {
        let (m1, p1, f1) = polish_from(dm0, p0, departed, stayed, exposure, p_geom, pg_err, s);
        if f1.is_finite() && f1 > best.2 {
            best = (m1, p1, f1);
        }
    }

    let (best_m, best_p, best_delta) = best;
    if best_p == 0.0 || best_delta <= 0.0 {
        Ok(MeanPolarizationFit {
            parameters: geom_mp,
            beta_parameters: None,
            log_likelihood: ll_geom,
            at_constant_churn_boundary: true,
            heterogeneity_test: HeterogeneityTest {
                statistic: 0.0,
                p_value: 1.0,
                geometric_log_likelihood: ll_geom,
                sbg_log_likelihood: ll_geom,
            },
        })
    } else {
        let mut mp = MeanPolarization {
            mean_churn: best_m,
            polarization: best_p,
        };
        let shapes = mp.to_parameters().ok().flatten();
        if shapes.is_some_and(|p| (p.alpha - 1.0).abs() <= super::ONE) {
            mp.polarization = best_m / (1.0 + best_m);
        }
        let p = mp.polarization;
        let delta = if p == best_p {
            best_delta
        } else {
            let dm = (best_m - p_geom) - pg_err;
            delta_ll(dm, p, departed, stayed, exposure, p_geom, pg_err, s).max(0.0)
        };
        let ll_sbg = mean_polarization_log_likelihood(mp, s)?;
        let statistic = 2.0 * delta;
        let p_value = boundary_lrt_p_value(statistic)?;
        Ok(MeanPolarizationFit {
            parameters: mp,
            beta_parameters: mp.to_parameters().ok().flatten(),
            log_likelihood: ll_sbg,
            at_constant_churn_boundary: false,
            heterogeneity_test: HeterogeneityTest {
                statistic,
                p_value,
                geometric_log_likelihood: ll_geom,
                sbg_log_likelihood: ll_sbg,
            },
        })
    }
}
