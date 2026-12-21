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

//! Market response functions, calibration from anchor points, and marketing resource allocation.
//!
//! This module implements four parametric response curve families ([`ResponseCurve`]), closed-form
//! and nonlinear least-squares calibration ([`calibrate_adbudg`],
//! [`calibrate_adbudg_least_squares`], [`calibrate_exponential`], [`calibrate_hill`],
//! [`calibrate_hill_least_squares`]), unconstrained profit-maximizing channel sizing
//! ([`optimize_profit`]), and budget-constrained multi-channel reallocation
//! ([`optimize_fixed_budget`]).
//!
//! # Sources and conventions
//!
//! - J. D. C. Little (1970; read in the Massachusetts Institute of Technology working paper
//!   403-69 of June 1969, equation (1) on page 13), "Models and Managers: The Concept of a Decision Calculus",
//!   *Management Science* 16(8), B466-B485. <https://doi.org/10.1287/mnsc.16.8.B466>.
//! - A. V. Hill (1910, not opened), "The possible effects of the aggregation of the molecules of haemoglobin on
//!   its dissociation curves", *Journal of Physiology* 40(Suppl), iv-vii.
//!   The Hill curve in this crate has its midpoint at the half-saturation parameter.
//! - L. M. Lodish (1971, not opened), "CALLPLAN: An Interactive Salesman's Call Planning System",
//!   *Management Science* 18(4), P25-P40. <https://doi.org/10.1287/mnsc.18.4.P25>.
//! - L. M. Lodish (1980, not opened), "A User-Oriented Model for Sales Force Size, Product, and Market
//!   Allocation Decisions", *Journal of Marketing* 44(3), 70-78. <https://doi.org/10.2307/1251113>.
//!
//! Conventions of this crate:
//!
//! - [`ResponseCurve::Exponential`], [`ResponseCurve::Logistic`], [`ResponseCurve::Hill`],
//!   nonlinear least-squares calibration ([`calibrate_adbudg_least_squares`],
//!   [`calibrate_hill_least_squares`]), and the continuous-effort KKT,
//!   active-set, Lagrangian-relaxation, and pair-exchange solvers in [`optimize_profit`] and
//!   [`optimize_fixed_budget`] operate on continuous effort.
//!   Background reference: Lodish (1971, not opened).
//!
//! - In [`ResponseCurve::Adbudg`], `half_saturation` is the denominator constant `d > 0` in
//!   `y(x) = min + (max - min) * x^shape / (half_saturation + x^shape)`. The response reaches the
//!   midpoint `(min + max) / 2` at effort `x = half_saturation^(1 / shape)`.
//! - In [`ResponseCurve::Hill`], `half_saturation` is the effort `K > 0` directly, so
//!   `y(x) = max * x^shape / (K^shape + x^shape)` satisfies `y(K) = max / 2` and `y(0) = 0`.
//! - [`ResponseCurve::Adbudg`], [`ResponseCurve::Exponential`], and [`ResponseCurve::Hill`]
//!   require finite effort `x >= 0`.
//!   [`ResponseCurve::Logistic`] admits any finite `x` on the real line when evaluated directly;
//!   [`ChannelSpec`] requires `min_effort >= 0` for all curve families during allocation.
//! - Marginal return in [`AllocationResult::marginal_returns`] is the marginal gross margin per
//!   unit of cost spent, `(unit_margin / unit_cost) * f'(x)`. In the model, interior channels
//!   have marginal return `1.0 + lambda` at an optimum, where `lambda` is the shadow price of
//!   the budget (zero for a slack budget). Numerical solutions can leave residuals.
//!
//! ```
//! use marketing::allocation::{
//!     ChannelSpec, ResponseCurve, calibrate_adbudg, optimize_fixed_budget, optimize_profit,
//! };
//!
//! let tv = calibrate_adbudg(10.0, 1.0, 50.0, 1.5, 70.0, 100.0)?;
//! let search = ResponseCurve::Exponential { min: 5.0, max: 80.0, rate: 0.6 };
//! let channels = vec![
//!     ChannelSpec { curve: tv, unit_cost: 10.0, unit_margin: 2.0, min_effort: 0.0, max_effort: None },
//!     ChannelSpec { curve: search, unit_cost: 10.0, unit_margin: 2.0, min_effort: 0.0, max_effort: None },
//! ];
//! let unconstrained = optimize_profit(&channels)?;
//! let constrained = optimize_fixed_budget(&channels, unconstrained.total_cost * 0.6)?;
//! assert!(constrained.total_cost <= unconstrained.total_cost * 0.6);
//! assert!(constrained.total_net_profit <= unconstrained.total_net_profit + 1e-9);
//! # Ok::<(), marketing::Error>(())
//! ```

use crate::Error;

const MAX_EXACT_S_SUBSETS: usize = 10;

/// Parametric market response curve mapping marketing effort `x` to expected response `y(x)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ResponseCurve {
    /// Little (1970) ADBUDG response curve:
    /// `y(x) = min + (max - min) * x^shape / (half_saturation + x^shape)`.
    ///
    /// Concave on `[0, +inf)` when `0 < shape <= 1` and S-shaped with a unique inflection point at
    /// `x_inf = (half_saturation * (shape - 1) / (shape + 1))^(1 / shape)` when `shape > 1`.
    Adbudg {
        /// Minimum response at zero effort (`y(0)`).
        min: f64,
        /// Asymptotic saturation response as effort approaches infinity (`max >= min`).
        max: f64,
        /// Shape exponent (`shape > 0`).
        shape: f64,
        /// Denominator scale constant `d > 0` in `d + x^shape`.
        half_saturation: f64,
    },
    /// Concave modified-exponential response curve:
    /// `y(x) = min + (max - min) * (1 - exp(-rate * x))`.
    Exponential {
        /// Minimum response at zero effort (`y(0)`).
        min: f64,
        /// Asymptotic saturation response as effort approaches infinity (`max >= min`).
        max: f64,
        /// Exponential rate parameter (`rate > 0`).
        rate: f64,
    },
    /// Logistic (sigmoid) response curve:
    /// `y(x) = min + (max - min) / (1 + exp(-steepness * (x - midpoint)))`.
    Logistic {
        /// Lower asymptote as `x -> -inf`.
        min: f64,
        /// Upper asymptote as `x -> +inf` (`max >= min`).
        max: f64,
        /// Steepness (slope) parameter (`steepness > 0`).
        steepness: f64,
        /// Inflection midpoint (finite).
        midpoint: f64,
    },
    /// Hill-type media-saturation response curve, in this crate's form
    /// `y(x) = max * x^shape / (half_saturation^shape + x^shape)` (background reference: Hill 1910,
    /// not opened).
    ///
    /// Satisfies `y(0) = 0`, `y(half_saturation) = max / 2`, and `lim_{x -> +inf} y(x) = max`.
    /// Concave on `[0, +inf)` when `0 < shape <= 1` and S-shaped with a unique inflection point at
    /// `x_inf = half_saturation * ((shape - 1) / (shape + 1))^(1 / shape)` when `shape > 1`.
    Hill {
        /// Asymptotic saturation response (`max >= 0`).
        max: f64,
        /// Effort level `K > 0` at which `y(K) = max / 2`.
        half_saturation: f64,
        /// Hill slope / shape exponent (`shape > 0`).
        shape: f64,
    },
}

/// Specification of a single marketing channel for resource allocation.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ChannelSpec {
    /// Market response curve mapping effort to expected response.
    pub curve: ResponseCurve,
    /// Cost per unit of effort (`> 0`).
    pub unit_cost: f64,
    /// Gross margin per unit of response (`> 0`).
    pub unit_margin: f64,
    /// Lower bound on effort (`>= 0`).
    pub min_effort: f64,
    /// Optional upper bound on effort (`>= min_effort` when `Some`).
    pub max_effort: Option<f64>,
}

/// Result of multi-channel resource allocation from [`optimize_profit`] or
/// [`optimize_fixed_budget`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AllocationResult {
    /// Optimal effort allocated to each channel.
    pub efforts: Vec<f64>,
    /// Expected response `curve.evaluate(effort)` for each channel.
    pub responses: Vec<f64>,
    /// Gross margin `unit_margin * response` for each channel.
    pub gross_margins: Vec<f64>,
    /// Spend `unit_cost * effort` for each channel.
    pub costs: Vec<f64>,
    /// Net profit `gross_margin - cost` for each channel.
    pub net_profits: Vec<f64>,
    /// Total cost across all channels.
    pub total_cost: f64,
    /// Total gross margin across all channels.
    pub total_gross_margin: f64,
    /// Total net profit across all channels.
    pub total_net_profit: f64,
    /// Marginal gross margin per unit of cost spent, `(unit_margin / unit_cost) * f'(effort)`,
    /// for each channel.
    ///
    /// The model gives `1.0` at an unconstrained interior optimum and `1.0 + lambda`
    /// for interior channels at a binding optimum, up to solver and rounding error.
    /// If a channel with
    /// an ADBUDG curve having `0 < shape < 1` and `max > min` is forced to `effort == 0.0`, the
    /// derivative diverges and the entry is `f64::INFINITY`.
    pub marginal_returns: Vec<f64>,
    /// Effort elasticity `(effort / response) * f'(effort)` for each channel.
    ///
    /// When a channel has `effort == 0.0` and `response == 0.0`, this is recorded as `0.0`.
    pub elasticities: Vec<f64>,
}

/// Stable sigmoid `1 / (1 + exp(-z))`.
#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

/// Stable `s * (1 - s)` where `s = sigmoid(z)`.
#[inline]
fn sigmoid_deriv(z: f64) -> f64 {
    let e = (-z.abs()).exp();
    let denom = 1.0 + e;
    e / (denom * denom)
}

/// Stable `ln(1 + exp(z))`.
#[inline]
fn softplus(z: f64) -> f64 {
    if z >= 0.0 {
        z + (-z).exp().ln_1p()
    } else {
        z.exp().ln_1p()
    }
}

impl ResponseCurve {
    /// Validate the curve's parameters.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any parameter is
    /// nonfinite, `max < min`, `max - min` overflows, `shape <= 0`, `half_saturation <= 0`,
    /// `rate <= 0`, or `steepness <= 0`.
    pub fn validate(&self) -> Result<(), Error> {
        match *self {
            Self::Adbudg {
                min,
                max,
                shape,
                half_saturation,
            } => {
                if !min.is_finite() || !max.is_finite() || !(max - min).is_finite() {
                    return Err(Error::invalid("adbudg min and max must be finite"));
                }
                if max < min {
                    return Err(Error::invalid("adbudg max must be at least min"));
                }
                if !shape.is_finite() || shape <= 0.0 {
                    return Err(Error::invalid("adbudg shape must be finite and positive"));
                }
                if !half_saturation.is_finite() || half_saturation <= 0.0 {
                    return Err(Error::invalid(
                        "adbudg half_saturation must be finite and positive",
                    ));
                }
            }
            Self::Exponential { min, max, rate } => {
                if !min.is_finite() || !max.is_finite() || !(max - min).is_finite() {
                    return Err(Error::invalid("exponential min and max must be finite"));
                }
                if max < min {
                    return Err(Error::invalid("exponential max must be at least min"));
                }
                if !rate.is_finite() || rate <= 0.0 {
                    return Err(Error::invalid(
                        "exponential rate must be finite and positive",
                    ));
                }
            }
            Self::Logistic {
                min,
                max,
                steepness,
                midpoint,
            } => {
                if !min.is_finite() || !max.is_finite() || !(max - min).is_finite() {
                    return Err(Error::invalid("logistic min and max must be finite"));
                }
                if max < min {
                    return Err(Error::invalid("logistic max must be at least min"));
                }
                if !steepness.is_finite() || steepness <= 0.0 {
                    return Err(Error::invalid(
                        "logistic steepness must be finite and positive",
                    ));
                }
                if !midpoint.is_finite() {
                    return Err(Error::invalid("logistic midpoint must be finite"));
                }
            }
            Self::Hill {
                max,
                half_saturation,
                shape,
            } => {
                if !max.is_finite() || max < 0.0 {
                    return Err(Error::invalid("hill max must be finite and nonnegative"));
                }
                if !half_saturation.is_finite() || half_saturation <= 0.0 {
                    return Err(Error::invalid(
                        "hill half_saturation must be finite and positive",
                    ));
                }
                if !shape.is_finite() || shape <= 0.0 {
                    return Err(Error::invalid("hill shape must be finite and positive"));
                }
            }
        }
        Ok(())
    }

    fn check_effort(&self, x: f64) -> Result<f64, Error> {
        if !x.is_finite() {
            return Err(Error::invalid("effort must be finite"));
        }
        match *self {
            Self::Adbudg { .. } | Self::Exponential { .. } | Self::Hill { .. } if x < 0.0 => {
                return Err(Error::invalid("effort must be nonnegative"));
            }
            _ => {}
        }
        Ok(if x == 0.0 { 0.0 } else { x })
    }

    /// Evaluate the response `y(x)` at effort `x`.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the curve is invalid,
    /// `x` is nonfinite, or `x < 0` for [`ResponseCurve::Adbudg`],
    /// [`ResponseCurve::Exponential`], or [`ResponseCurve::Hill`].
    pub fn evaluate(&self, x: f64) -> Result<f64, Error> {
        self.validate()?;
        let x = self.check_effort(x)?;
        Ok(self.eval_unchecked(x))
    }

    /// Evaluate a pre-validated curve at a pre-validated effort.
    fn eval_unchecked(&self, x: f64) -> f64 {
        match *self {
            Self::Adbudg {
                min,
                max,
                shape,
                half_saturation,
            } => {
                let span = max - min;
                if x == 0.0 || span == 0.0 {
                    return min;
                }
                let xc = x.powf(shape);
                let frac = if xc.is_normal() && half_saturation.is_normal() {
                    let denom = half_saturation + xc;
                    if denom.is_finite() {
                        xc / denom
                    } else {
                        sigmoid(shape * x.ln() - half_saturation.ln())
                    }
                } else {
                    sigmoid(shape * x.ln() - half_saturation.ln())
                };
                min + span * frac
            }
            Self::Exponential { min, max, rate } => {
                let span = max - min;
                if x == 0.0 || span == 0.0 {
                    return min;
                }
                let rx = rate * x;
                let frac = if rx.is_finite() { -(-rx).exp_m1() } else { 1.0 };
                min + span * frac
            }
            Self::Logistic {
                min,
                max,
                steepness,
                midpoint,
            } => {
                let span = max - min;
                if span == 0.0 {
                    return min;
                }
                let z = steepness * (x - midpoint);
                min + span * sigmoid(z)
            }
            Self::Hill {
                max,
                half_saturation,
                shape,
            } => {
                if x == 0.0 || max == 0.0 {
                    return 0.0;
                }
                let ratio = x / half_saturation;
                let frac = if ratio.is_normal() {
                    if ratio <= 1.0 {
                        let p = ratio.powf(shape);
                        if p.is_normal() {
                            p / (1.0 + p)
                        } else {
                            sigmoid(shape * (x.ln() - half_saturation.ln()))
                        }
                    } else {
                        let inv_p = (half_saturation / x).powf(shape);
                        if inv_p.is_normal() {
                            1.0 / (1.0 + inv_p)
                        } else {
                            sigmoid(shape * (x.ln() - half_saturation.ln()))
                        }
                    }
                } else {
                    sigmoid(shape * (x.ln() - half_saturation.ln()))
                };
                max * frac
            }
        }
    }

    /// Compute the analytic derivative `dy/dx` at effort `x`.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the curve is invalid,
    ///   `x` is nonfinite, or `x < 0` for [`ResponseCurve::Adbudg`],
    ///   [`ResponseCurve::Exponential`], or [`ResponseCurve::Hill`].
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the derivative diverges or
    ///   overflows finite binary64 (for example [`ResponseCurve::Adbudg`] or
    ///   [`ResponseCurve::Hill`] at `x == 0` when `0 < shape < 1` and `max > min`).
    pub fn derivative(&self, x: f64) -> Result<f64, Error> {
        self.validate()?;
        let x = self.check_effort(x)?;
        let d = self.deriv_unchecked(x);
        if !d.is_finite() {
            return Err(Error::out_of_range(
                "response curve derivative exceeds finite binary64 range",
            ));
        }
        Ok(d)
    }

    /// Analytic derivative on a pre-validated curve and effort. May return `+inf` on overflow/pole.
    fn deriv_unchecked(&self, x: f64) -> f64 {
        match *self {
            Self::Adbudg {
                min,
                max,
                shape,
                half_saturation,
            } => {
                let span = max - min;
                if span == 0.0 {
                    return 0.0;
                }
                if x == 0.0 {
                    if shape > 1.0 {
                        return 0.0;
                    } else if shape == 1.0 {
                        return span / half_saturation;
                    } else {
                        return f64::INFINITY;
                    }
                }
                let xc = x.powf(shape);
                let direct = if xc.is_normal() && half_saturation.is_normal() {
                    let denom = half_saturation + xc;
                    if denom.is_finite() {
                        let p = xc / denom;
                        let q = half_saturation / denom;
                        let prod = p * q;
                        if prod.is_normal() {
                            Some(span * (shape / x) * prod)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(v) = direct
                    && v.is_normal()
                {
                    return v;
                }
                let z = shape * x.ln() - half_saturation.ln();
                let az = z.abs();
                let ln_d = span.ln() + shape.ln() - x.ln() - az - 2.0 * (-az).exp().ln_1p();
                ln_d.exp()
            }
            Self::Exponential { min, max, rate } => {
                let span = max - min;
                if span == 0.0 {
                    return 0.0;
                }
                let rx = rate * x;
                let direct = (span * rate) * (-rx).exp();
                if direct.is_normal() {
                    return direct;
                }
                if !rx.is_finite() {
                    return 0.0;
                }
                (span.ln() + rate.ln() - rx).exp()
            }
            Self::Logistic {
                min,
                max,
                steepness,
                midpoint,
            } => {
                let span = max - min;
                if span == 0.0 {
                    return 0.0;
                }
                let z = steepness * (x - midpoint);
                let direct = (span * steepness) * sigmoid_deriv(z);
                if direct.is_normal() {
                    return direct;
                }
                let az = z.abs();
                (span.ln() + steepness.ln() - az - 2.0 * (-az).exp().ln_1p()).exp()
            }
            Self::Hill {
                max,
                half_saturation,
                shape,
            } => {
                if max == 0.0 {
                    return 0.0;
                }
                if x == 0.0 {
                    if shape > 1.0 {
                        return 0.0;
                    } else if shape == 1.0 {
                        return max / half_saturation;
                    } else {
                        return f64::INFINITY;
                    }
                }
                let z = shape * (x.ln() - half_saturation.ln());
                let sd = sigmoid_deriv(z);
                let direct = max * (shape / x) * sd;
                if direct.is_normal() {
                    return direct;
                }
                let az = z.abs();
                let ln_d = max.ln() + shape.ln() - x.ln() - az - 2.0 * (-az).exp().ln_1p();
                ln_d.exp()
            }
        }
    }

    /// Compute the effort elasticity `(x / y(x)) * dy/dx` at effort `x`.
    ///
    /// For [`ResponseCurve::Adbudg`] with `min != 0`, `x * y'(x)` approaches `0` as `x -> 0+`
    /// for every `shape > 0`, so elasticity at `x == 0` is `0.0` whenever `y(0) != 0`.
    ///
    /// # Errors
    ///
    /// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if the curve is invalid,
    ///   `x` is nonfinite, `x < 0` for [`ResponseCurve::Adbudg`] or
    ///   [`ResponseCurve::Exponential`], or `y(x) == 0.0` (division by zero).
    /// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the elasticity overflows
    ///   finite binary64.
    pub fn elasticity(&self, x: f64) -> Result<f64, Error> {
        self.validate()?;
        let x = self.check_effort(x)?;
        let y = self.eval_unchecked(x);
        if y == 0.0 {
            return Err(Error::invalid(
                "elasticity is undefined where response is zero",
            ));
        }
        if x == 0.0 {
            return Ok(0.0);
        }
        let x_dy = match *self {
            Self::Adbudg {
                min,
                max,
                shape,
                half_saturation,
            } => {
                let span = max - min;
                if span == 0.0 {
                    0.0
                } else {
                    let z = shape * x.ln() - half_saturation.ln();
                    let sd = sigmoid_deriv(z);
                    let direct = span * shape * sd;
                    if direct.is_normal() {
                        direct
                    } else {
                        let az = z.abs();
                        (span.ln() + shape.ln() - az - 2.0 * (-az).exp().ln_1p()).exp()
                    }
                }
            }
            Self::Exponential { min, max, rate } => {
                let span = max - min;
                if span == 0.0 {
                    0.0
                } else {
                    let rx = rate * x;
                    let direct = if rx.is_normal() {
                        span * rx * (-rx).exp()
                    } else {
                        0.0
                    };
                    if direct.is_normal() {
                        direct
                    } else if rx.is_finite() {
                        (span.ln() + rate.ln() + x.ln() - rx).exp()
                    } else {
                        0.0
                    }
                }
            }
            Self::Logistic {
                min,
                max,
                steepness,
                midpoint,
            } => {
                let span = max - min;
                if span == 0.0 {
                    0.0
                } else {
                    let z = steepness * (x - midpoint);
                    let kx = steepness * x;
                    let sd = sigmoid_deriv(z);
                    let direct = if kx.is_finite() {
                        span * kx * sd
                    } else {
                        f64::NAN
                    };
                    if direct.is_normal() {
                        direct
                    } else {
                        let az = z.abs();
                        let mag = (span.ln() + steepness.ln() + x.abs().ln()
                            - az
                            - 2.0 * (-az).exp().ln_1p())
                        .exp();
                        x.signum() * mag
                    }
                }
            }
            Self::Hill {
                max,
                half_saturation,
                shape,
            } => {
                // Exact elasticity for Hill is shape * sigmoid(-z), so x * dy/dx = y * shape * sigmoid(-z).
                if max == 0.0 {
                    0.0
                } else {
                    let z = shape * (x.ln() - half_saturation.ln());
                    let sd = sigmoid_deriv(z);
                    let direct = max * shape * sd;
                    if direct.is_normal() {
                        direct
                    } else {
                        let az = z.abs();
                        (max.ln() + shape.ln() - az - 2.0 * (-az).exp().ln_1p()).exp()
                    }
                }
            }
        };
        let e = x_dy / y;
        if !e.is_finite() {
            return Err(Error::out_of_range(
                "response curve elasticity exceeds finite binary64 range",
            ));
        }
        Ok(if e == 0.0 { 0.0 } else { e })
    }

    /// Inflection point of the curve on `(0, +inf)`, if it is S-shaped with an interior inflection.
    ///
    /// Returns `Some(x_inf)` when the curve is strictly convex below `x_inf` and strictly concave
    /// above `x_inf`, or `None` when the curve is concave everywhere on `[0, +inf)`.
    fn inflection_point(&self) -> Option<f64> {
        match *self {
            Self::Adbudg {
                min,
                max,
                shape,
                half_saturation,
            } => {
                if max == min || shape <= 1.0 {
                    None
                } else {
                    let ln_x =
                        (half_saturation.ln() + ((shape - 1.0) / (shape + 1.0)).ln()) / shape;
                    Some(ln_x.exp())
                }
            }
            Self::Hill {
                max,
                half_saturation,
                shape,
            } => {
                if max == 0.0 || shape <= 1.0 {
                    None
                } else {
                    let ln_x = half_saturation.ln() + ((shape - 1.0) / (shape + 1.0)).ln() / shape;
                    Some(ln_x.exp())
                }
            }
            Self::Exponential { .. } => None,
            Self::Logistic {
                min, max, midpoint, ..
            } => {
                if max == min || midpoint <= 0.0 {
                    None
                } else {
                    Some(midpoint)
                }
            }
        }
    }

    /// Whether the curve is concave on `[lo, hi]`.
    fn is_concave_on(&self, lo: f64, hi: f64) -> bool {
        if lo >= hi {
            return true;
        }
        match self.inflection_point() {
            None => true,
            Some(x_inf) => lo >= x_inf,
        }
    }

    /// Find the unique stationary point `x_max` on the concave branch where
    /// `ln(f'(x_max)) == ln_target`, returning `None` if `ln(f'(x)) <= ln_target` everywhere on
    /// `(0, +inf)` (or if `max == min`). May return `Some(f64::INFINITY)` if the exact root
    /// overflows `f64::MAX`.
    fn concave_branch_root_ln(&self, ln_target: f64) -> Option<f64> {
        debug_assert!(ln_target.is_finite());
        match *self {
            Self::Exponential { min, max, rate } => {
                let span = max - min;
                if span == 0.0 {
                    return None;
                }
                let ln_peak = span.ln() + rate.ln();
                if ln_target >= ln_peak {
                    return None;
                }
                Some((ln_peak - ln_target) / rate)
            }
            Self::Logistic {
                min,
                max,
                steepness,
                midpoint,
            } => {
                let span = max - min;
                if span == 0.0 {
                    return None;
                }
                let ln_r = ln_target - span.ln() - steepness.ln();
                let r = ln_r.exp();
                if !r.is_finite() || r >= 0.25 {
                    return None;
                }
                let delta = (0.25 - r).max(0.0).sqrt();
                let s_high = 0.5 + delta;
                // s_low = r / s_high avoids cancellation when r is tiny.
                let ln_ratio = s_high.ln() - (ln_r - s_high.ln());
                let x_max = midpoint + ln_ratio / steepness;
                if x_max <= 0.0 { None } else { Some(x_max) }
            }
            Self::Adbudg {
                min,
                max,
                shape,
                half_saturation,
            } => {
                let span = max - min;
                if span == 0.0 {
                    return None;
                }
                if shape == 1.0 {
                    // f'(x) = span * d / (d + x)^2 = exp(ln_target) => x = sqrt(span * d / target) - d
                    let ln_rad = 0.5 * (span.ln() + half_saturation.ln() - ln_target);
                    let rad = ln_rad.exp();
                    if rad <= half_saturation {
                        return None;
                    }
                    return Some(rad - half_saturation);
                }

                let ln_d = half_saturation.ln();
                let ln_s_c = span.ln() + shape.ln();
                let ln_t = ln_target;
                // g(u) = ln(f'(e^u)) - ln(target), strictly decreasing on the concave branch.
                let g = |u: f64| -> f64 {
                    let z = shape * u - ln_d;
                    ln_s_c - ln_t - ln_d + (shape - 1.0) * u - 2.0 * softplus(z)
                };
                let dg = |u: f64| -> f64 {
                    let z = shape * u - ln_d;
                    (shape - 1.0) - 2.0 * shape * sigmoid(z)
                };
                solve_power_sigmoid_root(shape, ln_d / shape, g, dg)
            }
            Self::Hill {
                max,
                half_saturation,
                shape,
            } => {
                if max == 0.0 {
                    return None;
                }
                if shape == 1.0 {
                    let ln_rad = 0.5 * (max.ln() + half_saturation.ln() - ln_target);
                    let rad = ln_rad.exp();
                    if rad <= half_saturation {
                        return None;
                    }
                    return Some(rad - half_saturation);
                }
                let ln_k = half_saturation.ln();
                let ln_s_c = max.ln() + shape.ln();
                let ln_t = ln_target;
                // g(u) = ln(f'(e^u)) - ln(target), with z = shape * (u - ln_k).
                let g = |u: f64| -> f64 {
                    let z = shape * (u - ln_k);
                    ln_s_c - ln_t - u + z - 2.0 * softplus(z)
                };
                let dg = |u: f64| -> f64 {
                    let z = shape * (u - ln_k);
                    (shape - 1.0) - 2.0 * shape * sigmoid(z)
                };
                solve_power_sigmoid_root(shape, ln_k, g, dg)
            }
        }
    }
}

/// Shared safeguarded Newton-bisection solver on the concave branch of ADBUDG and Hill curves.
fn solve_power_sigmoid_root(
    shape: f64,
    u_half: f64,
    g: impl Fn(f64) -> f64,
    dg: impl Fn(f64) -> f64,
) -> Option<f64> {
    let (mut u_lo, mut u_hi);
    if shape > 1.0 {
        let u_inf = u_half + ((shape - 1.0) / (shape + 1.0)).ln() / shape;
        let g_inf = g(u_inf);
        if g_inf <= 0.0 {
            return None;
        }
        u_lo = u_inf;
        let mut step = (g_inf / (shape + 1.0)).max(1.0);
        u_hi = u_lo + step;
        for _ in 0..120 {
            if g(u_hi) <= 0.0 {
                break;
            }
            u_lo = u_hi;
            step *= 2.0;
            u_hi = u_lo + step;
            if !u_hi.is_finite() {
                return Some(f64::INFINITY);
            }
        }
    } else {
        let g0 = g(u_half);
        if g0 == 0.0 {
            return Some(u_half.exp());
        } else if g0 > 0.0 {
            u_lo = u_half;
            let mut step = (g0 / (shape + 1.0)).max(1.0);
            u_hi = u_lo + step;
            for _ in 0..120 {
                if g(u_hi) <= 0.0 {
                    break;
                }
                u_lo = u_hi;
                step *= 2.0;
                u_hi = u_lo + step;
                if !u_hi.is_finite() {
                    return Some(f64::INFINITY);
                }
            }
        } else {
            u_hi = u_half;
            let mut step = (-g0 / (1.0 - shape)).max(1.0);
            u_lo = u_hi - step;
            for _ in 0..120 {
                if g(u_lo) >= 0.0 {
                    break;
                }
                u_hi = u_lo;
                step *= 2.0;
                u_lo = u_hi - step;
                if !u_lo.is_finite() {
                    return Some(0.0);
                }
            }
        }
    }

    let mut u = 0.5 * (u_lo + u_hi);
    for _ in 0..80 {
        let gu = g(u);
        if gu == 0.0 {
            break;
        }
        if gu > 0.0 {
            u_lo = u;
        } else {
            u_hi = u;
        }
        if (u_hi - u_lo) <= 1e-14 * (1.0 + u.abs()) {
            u = 0.5 * (u_lo + u_hi);
            break;
        }
        let dgu = dg(u);
        let cand = if dgu < 0.0 && dgu.is_finite() {
            u - gu / dgu
        } else {
            0.5 * (u_lo + u_hi)
        };
        if cand > u_lo && cand < u_hi {
            u = cand;
        } else {
            u = 0.5 * (u_lo + u_hi);
        }
    }
    Some(u.exp())
}

impl ChannelSpec {
    /// Validate the channel's curve, cost, margin, and effort bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `curve` is invalid,
    /// `unit_cost <= 0`, `unit_margin <= 0`, `min_effort < 0`, `max_effort < min_effort`, or any
    /// value is nonfinite.
    pub fn validate(&self) -> Result<(), Error> {
        self.curve.validate()?;
        if !self.unit_cost.is_finite() || self.unit_cost <= 0.0 {
            return Err(Error::invalid("unit_cost must be finite and positive"));
        }
        if !self.unit_margin.is_finite() || self.unit_margin <= 0.0 {
            return Err(Error::invalid("unit_margin must be finite and positive"));
        }
        if !self.min_effort.is_finite() || self.min_effort < 0.0 {
            return Err(Error::invalid("min_effort must be finite and nonnegative"));
        }
        if let Some(hi) = self.max_effort
            && (!hi.is_finite() || hi < self.min_effort)
        {
            return Err(Error::invalid(
                "max_effort must be finite and at least min_effort",
            ));
        }
        Ok(())
    }

    #[inline]
    fn lo(&self) -> f64 {
        if self.min_effort == 0.0 {
            0.0
        } else {
            self.min_effort
        }
    }

    #[inline]
    fn hi(&self) -> f64 {
        self.max_effort.unwrap_or(f64::INFINITY)
    }

    /// Net profit `unit_margin * curve(x) - unit_cost * x` for a validated channel and effort.
    #[inline]
    fn net_profit(&self, x: f64) -> f64 {
        self.unit_margin * self.curve.eval_unchecked(x) - self.unit_cost * x
    }

    /// Scaled Lagrangian objective with `u_lam = ln(1 + lambda) >= 0`.
    #[inline]
    fn lagrangian_scaled(&self, x: f64, u_lam: f64) -> f64 {
        let y = self.curve.eval_unchecked(x);
        if u_lam == 0.0 {
            return self.unit_margin * y - self.unit_cost * x;
        }
        let eff_cost = u_lam.exp() * self.unit_cost;
        if eff_cost.is_finite() {
            self.unit_margin * y - eff_cost * x
        } else {
            let inv_target = (self.unit_margin.ln() - u_lam - self.unit_cost.ln()).exp();
            inv_target * y - x
        }
    }

    /// Globally maximize `unit_margin * curve(x) - exp(u_lam) * unit_cost * x` over `[lo, hi]`.
    fn maximize_lagrangian_on(&self, u_lam: f64, lo: f64, hi: f64) -> Result<f64, Error> {
        debug_assert!(u_lam >= 0.0 && u_lam.is_finite());
        if lo >= hi {
            return Ok(lo);
        }
        let ln_target = u_lam + self.unit_cost.ln() - self.unit_margin.ln();
        if !ln_target.is_finite() {
            return Err(Error::out_of_range(
                "channel target marginal return is outside finite binary64 range",
            ));
        }
        let mut best_x = lo;
        let mut best_val = self.lagrangian_scaled(lo, u_lam);

        if let Some(x_root) = self.curve.concave_branch_root_ln(ln_target) {
            if !x_root.is_finite() {
                if hi.is_finite() {
                    let val_hi = self.lagrangian_scaled(hi, u_lam);
                    if val_hi > best_val {
                        best_x = hi;
                        best_val = val_hi;
                    }
                } else {
                    return Err(Error::out_of_range(
                        "optimal channel effort exceeds finite binary64 range",
                    ));
                }
            } else {
                let x_cand = x_root.clamp(lo, hi);
                let val = self.lagrangian_scaled(x_cand, u_lam);
                if val > best_val {
                    best_x = x_cand;
                    best_val = val;
                }
            }
        }

        if hi.is_finite() {
            let val_hi = self.lagrangian_scaled(hi, u_lam);
            if val_hi > best_val {
                best_x = hi;
            }
        }
        Ok(best_x)
    }

    /// Unique maximizer on a concave sub-interval `[lo, hi]` for log multiplier
    /// `u_lam = ln(1 + lambda) >= 0`.
    fn concave_argmax_on(&self, u_lam: f64, lo: f64, hi: f64) -> Result<f64, Error> {
        debug_assert!(self.curve.is_concave_on(lo, hi));
        if lo >= hi {
            return Ok(lo);
        }
        let ln_target = u_lam + self.unit_cost.ln() - self.unit_margin.ln();
        if !ln_target.is_finite() {
            return Err(Error::out_of_range(
                "channel target marginal return is outside finite binary64 range",
            ));
        }
        match self.curve.concave_branch_root_ln(ln_target) {
            None => Ok(lo),
            Some(x_root) if !x_root.is_finite() => {
                if hi.is_finite() {
                    Ok(hi)
                } else {
                    Err(Error::out_of_range(
                        "optimal channel effort exceeds finite binary64 range",
                    ))
                }
            }
            Some(x_root) => Ok(x_root.clamp(lo, hi)),
        }
    }
}

/// Calibrate an [`ResponseCurve::Adbudg`] curve in closed form from four judgmental anchor
/// points (Little 1970; background reference: Lodish 1971, not opened).
///
/// The four anchors are:
/// - zero effort: `(0, zero_sales)`,
/// - reference effort: `(ref_effort, ref_sales)`,
/// - high effort: `(high_effort, high_sales)`,
/// - saturation limit as effort approaches infinity: `saturation_sales`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any input is nonfinite,
///   `ref_effort <= 0`, `high_effort <= ref_effort`, or the responses do not satisfy
///   `zero_sales < ref_sales < high_sales < saturation_sales`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the calibrated `shape` or
///   `half_saturation` overflows or underflows positive finite binary64.
pub fn calibrate_adbudg(
    zero_sales: f64,
    ref_effort: f64,
    ref_sales: f64,
    high_effort: f64,
    high_sales: f64,
    saturation_sales: f64,
) -> Result<ResponseCurve, Error> {
    if ![
        zero_sales,
        ref_effort,
        ref_sales,
        high_effort,
        high_sales,
        saturation_sales,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(Error::invalid(
            "adbudg calibration anchor points must be finite",
        ));
    }
    if ref_effort <= 0.0 || high_effort <= ref_effort {
        return Err(Error::invalid(
            "adbudg calibration requires 0 < ref_effort < high_effort",
        ));
    }
    if !(zero_sales < ref_sales && ref_sales < high_sales && high_sales < saturation_sales) {
        return Err(Error::invalid(
            "adbudg calibration requires zero_sales < ref_sales < high_sales < saturation_sales",
        ));
    }
    let ln_r1 = (ref_sales - zero_sales).ln() - (saturation_sales - ref_sales).ln();
    let ln_r2 = (high_sales - zero_sales).ln() - (saturation_sales - high_sales).ln();
    let ln_x_ratio = (high_effort / ref_effort).ln();
    if !ln_x_ratio.is_finite() || ln_x_ratio <= 0.0 {
        return Err(Error::out_of_range(
            "adbudg calibration effort ratio is outside finite binary64 range",
        ));
    }
    let shape = (ln_r2 - ln_r1) / ln_x_ratio;
    if !shape.is_finite() || shape <= 0.0 {
        return Err(Error::out_of_range(
            "calibrated adbudg shape is outside positive finite binary64 range",
        ));
    }
    // Average the two log-d estimates from the two interior anchor points for symmetric rounding.
    let ln_d1 = shape * ref_effort.ln() - ln_r1;
    let ln_d2 = shape * high_effort.ln() - ln_r2;
    let half_saturation = (0.5 * (ln_d1 + ln_d2)).exp();
    if !half_saturation.is_finite() || half_saturation <= 0.0 {
        return Err(Error::out_of_range(
            "calibrated adbudg half_saturation is outside positive finite binary64 range",
        ));
    }
    let curve = ResponseCurve::Adbudg {
        min: zero_sales,
        max: saturation_sales,
        shape,
        half_saturation,
    };
    curve.validate()?;
    Ok(curve)
}

/// Calibrate an [`ResponseCurve::Exponential`] curve in closed form from zero, reference,
/// and saturation anchor points.
///
/// The anchors are `(0, zero_sales)`, `(ref_effort, ref_sales)`, and the asymptotic limit
/// `saturation_sales`.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any input is nonfinite,
///   `ref_effort <= 0`, or the responses do not satisfy
///   `zero_sales < ref_sales < saturation_sales`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the calibrated `rate` overflows or
///   underflows positive finite binary64.
pub fn calibrate_exponential(
    zero_sales: f64,
    ref_effort: f64,
    ref_sales: f64,
    saturation_sales: f64,
) -> Result<ResponseCurve, Error> {
    if ![zero_sales, ref_effort, ref_sales, saturation_sales]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(Error::invalid(
            "exponential calibration anchor points must be finite",
        ));
    }
    if ref_effort <= 0.0 {
        return Err(Error::invalid(
            "exponential calibration requires ref_effort > 0",
        ));
    }
    if !(zero_sales < ref_sales && ref_sales < saturation_sales) {
        return Err(Error::invalid(
            "exponential calibration requires zero_sales < ref_sales < saturation_sales",
        ));
    }
    let span = saturation_sales - zero_sales;
    if !span.is_finite() || span <= 0.0 {
        return Err(Error::out_of_range(
            "exponential calibration span is outside finite binary64 range",
        ));
    }
    let frac = (ref_sales - zero_sales) / span;
    let neg_ln = if frac <= 0.5 {
        -(-frac).ln_1p()
    } else {
        -((saturation_sales - ref_sales) / span).ln()
    };
    let rate = neg_ln / ref_effort;
    if !rate.is_finite() || rate <= 0.0 {
        return Err(Error::out_of_range(
            "calibrated exponential rate is outside positive finite binary64 range",
        ));
    }
    let curve = ResponseCurve::Exponential {
        min: zero_sales,
        max: saturation_sales,
        rate,
    };
    curve.validate()?;
    Ok(curve)
}

/// Solve a small 4x4 symmetric positive-definite linear system `A x = b` via Gaussian elimination
/// with partial pivoting.
fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for (row, rvals) in a.iter().enumerate().skip(col + 1) {
            let v = rvals[col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs < 1e-30 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for row in (col + 1)..4 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..4 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 4];
    for i in (0..4).rev() {
        let mut sum = b[i];
        for (&ak, &xk) in a[i][(i + 1)..4].iter().zip(&x[(i + 1)..4]) {
            sum -= ak * xk;
        }
        let val = sum / a[i][i];
        if !val.is_finite() {
            return None;
        }
        x[i] = val;
    }
    Some(x)
}

/// Variable-projection closed-form optimal `(min, span, rss)` for fixed `(u = ln c, v = ln x_half)`.
fn varproj_adbudg(points: &[(f64, f64)], ln_xs: &[Option<f64>], u: f64, v: f64) -> (f64, f64, f64) {
    let c = u.exp();
    let n = points.len() as f64;
    let mut sum_b = 0.0;
    let mut sum_y = 0.0;
    for (i, &(_, y)) in points.iter().enumerate() {
        let b = match ln_xs[i] {
            None => 0.0,
            Some(lx) => sigmoid(c * (lx - v)),
        };
        sum_b += b;
        sum_y += y;
    }
    let mean_b = sum_b / n;
    let mean_y = sum_y / n;
    let mut s_bb = 0.0;
    let mut s_by = 0.0;
    for (i, &(_, y)) in points.iter().enumerate() {
        let b = match ln_xs[i] {
            None => 0.0,
            Some(lx) => sigmoid(c * (lx - v)),
        };
        let db = b - mean_b;
        s_bb += db * db;
        s_by += db * (y - mean_y);
    }
    let (min, span) = if s_bb > 1e-30 && s_by > 0.0 {
        let span = s_by / s_bb;
        (mean_y - span * mean_b, span)
    } else {
        (mean_y, 0.0)
    };
    let mut rss = 0.0;
    for (i, &(_, y)) in points.iter().enumerate() {
        let b = match ln_xs[i] {
            None => 0.0,
            Some(lx) => sigmoid(c * (lx - v)),
        };
        let r = (min + span * b) - y;
        rss += r * r;
    }
    (min, span, rss)
}

#[derive(Clone, Copy)]
struct AdbudgFitState {
    min: f64,
    span: f64,
    u: f64,
    v: f64,
    rss: f64,
}

/// 2D Nelder-Mead on the variable-projection RSS over `(u = ln c, v = ln x_half)`.
fn nelder_mead_2d(
    points: &[(f64, f64)],
    ln_xs: &[Option<f64>],
    u0: f64,
    v0: f64,
    u_bounds: (f64, f64),
    v_bounds: (f64, f64),
) -> AdbudgFitState {
    let eval = |u: f64, v: f64| -> (f64, f64, f64) {
        if u < u_bounds.0 || u > u_bounds.1 || v < v_bounds.0 || v > v_bounds.1 {
            return (0.0, 0.0, f64::INFINITY);
        }
        varproj_adbudg(points, ln_xs, u, v)
    };

    let mut simp = [
        (u0, v0, eval(u0, v0).2),
        ((u0 + 0.25).min(u_bounds.1), v0, 0.0),
        (u0, (v0 + 0.25).min(v_bounds.1), 0.0),
    ];
    simp[1].2 = eval(simp[1].0, simp[1].1).2;
    simp[2].2 = eval(simp[2].0, simp[2].1).2;

    for _ in 0..300 {
        simp.sort_by(|a, b| a.2.total_cmp(&b.2));
        let spread = (simp[1].0 - simp[0].0)
            .abs()
            .max((simp[1].1 - simp[0].1).abs())
            .max((simp[2].0 - simp[0].0).abs())
            .max((simp[2].1 - simp[0].1).abs());
        if spread < 1e-10 {
            break;
        }
        let cu = 0.5 * (simp[0].0 + simp[1].0);
        let cv = 0.5 * (simp[0].1 + simp[1].1);
        let ru = cu + (cu - simp[2].0);
        let rv = cv + (cv - simp[2].1);
        let rf = eval(ru, rv).2;
        if rf < simp[0].2 {
            let eu = cu + 2.0 * (ru - cu);
            let ev = cv + 2.0 * (rv - cv);
            let ef = eval(eu, ev).2;
            simp[2] = if ef < rf { (eu, ev, ef) } else { (ru, rv, rf) };
        } else if rf < simp[1].2 {
            simp[2] = (ru, rv, rf);
        } else {
            let (ku, kv) = if rf < simp[2].2 {
                (cu + 0.5 * (ru - cu), cv + 0.5 * (rv - cv))
            } else {
                (cu + 0.5 * (simp[2].0 - cu), cv + 0.5 * (simp[2].1 - cv))
            };
            let kf = eval(ku, kv).2;
            if kf < simp[2].2 {
                simp[2] = (ku, kv, kf);
            } else {
                for j in 1..3 {
                    simp[j].0 = 0.5 * (simp[0].0 + simp[j].0);
                    simp[j].1 = 0.5 * (simp[0].1 + simp[j].1);
                    simp[j].2 = eval(simp[j].0, simp[j].1).2;
                }
            }
        }
    }
    simp.sort_by(|a, b| a.2.total_cmp(&b.2));
    let (u, v, _) = simp[0];
    let (min, span, rss) = varproj_adbudg(points, ln_xs, u, v);
    AdbudgFitState {
        min,
        span,
        u,
        v,
        rss,
    }
}

/// Damped Levenberg-Marquardt refinement on `(min, span, u = ln c, v = ln x_half)`.
fn refine_adbudg_lm(
    points: &[(f64, f64)],
    ln_xs: &[Option<f64>],
    init: AdbudgFitState,
    u_bounds: (f64, f64),
    v_bounds: (f64, f64),
) -> AdbudgFitState {
    let mut min = init.min;
    let mut span = init.span;
    let mut u = init.u;
    let mut v = init.v;
    let rss_of = |min: f64, span: f64, u: f64, v: f64| -> f64 {
        let c = u.exp();
        let mut s = 0.0;
        for (i, &(_, y)) in points.iter().enumerate() {
            let b = match ln_xs[i] {
                None => 0.0,
                Some(lx) => sigmoid(c * (lx - v)),
            };
            let r = (min + span * b) - y;
            s += r * r;
        }
        s
    };

    let mut rss = rss_of(min, span, u, v);
    let mut damp = 1e-4;

    for _ in 0..120 {
        if span <= 0.0 || !rss.is_finite() {
            break;
        }
        let c = u.exp();
        let mut jtj = [[0.0; 4]; 4];
        let mut jtr = [0.0; 4];
        for (i, &(_, y)) in points.iter().enumerate() {
            let (b, j2, j3) = match ln_xs[i] {
                None => (0.0, 0.0, 0.0),
                Some(lx) => {
                    let z = c * (lx - v);
                    let p = sigmoid(z);
                    let pq = sigmoid_deriv(z);
                    (p, span * pq * z, -span * pq * c)
                }
            };
            let r = (min + span * b) - y;
            let row = [1.0, b, j2, j3];
            for a in 0..4 {
                jtr[a] += row[a] * r;
                for k in 0..4 {
                    jtj[a][k] += row[a] * row[k];
                }
            }
        }
        let grad_inf = jtr.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
        if grad_inf <= 1e-13 * (1.0 + rss.sqrt()) {
            break;
        }
        let mut accepted = false;
        for _ in 0..12 {
            let mut mat = jtj;
            for (k, row) in mat.iter_mut().enumerate() {
                row[k] += damp * (row[k].max(1e-6));
            }
            let rhs = [-jtr[0], -jtr[1], -jtr[2], -jtr[3]];
            let Some(step) = solve_4x4(mat, rhs) else {
                damp *= 10.0;
                continue;
            };
            let n_min = min + step[0];
            let n_span = span + step[1];
            let n_u = (u + step[2]).clamp(u_bounds.0, u_bounds.1);
            let n_v = (v + step[3]).clamp(v_bounds.0, v_bounds.1);
            if n_span > 0.0 && n_min.is_finite() && (n_min + n_span).is_finite() {
                let n_rss = rss_of(n_min, n_span, n_u, n_v);
                if n_rss.is_finite() && n_rss < rss {
                    let improvement = rss - n_rss;
                    min = n_min;
                    span = n_span;
                    u = n_u;
                    v = n_v;
                    rss = n_rss;
                    damp = (damp * 0.3).max(1e-14);
                    accepted = true;
                    if improvement <= 1e-15 * (1.0 + rss) && step.iter().all(|s| s.abs() < 1e-12) {
                        return AdbudgFitState {
                            min,
                            span,
                            u,
                            v,
                            rss,
                        };
                    }
                    break;
                }
            }
            damp *= 10.0;
            if damp > 1e14 {
                break;
            }
        }
        if !accepted {
            break;
        }
    }
    AdbudgFitState {
        min,
        span,
        u,
        v,
        rss,
    }
}

// A change of response units multiplies RSS by a constant. Normalize
// before both the grid and the local solver so neither its stopping test
// nor the penalty used for invalid points depends on the units.
fn normalized_responses(points: &[(f64, f64)]) -> (Vec<(f64, f64)>, f64) {
    let peak = points.iter().map(|&(_, y)| y.abs()).fold(0.0, f64::max);
    let scale = if peak == 0.0 { 1.0 } else { peak };
    (points.iter().map(|&(x, y)| (x, y / scale)).collect(), scale)
}

/// Calibrate an [`ResponseCurve::Adbudg`] curve by nonlinear least squares from four or more
/// `(effort, response)` pairs.
///
/// Uses separable variable projection over `(ln(shape), ln(x_half))` with multi-start grid search
/// and Nelder-Mead followed by damped Levenberg-Marquardt refinement on the full four-parameter
/// residual sum of squares.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if fewer than four pairs are
///   given, fewer than four distinct effort values appear, any value is nonfinite, or any effort
///   is negative.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if positive log efforts
///   are indistinguishable, the search cannot resolve an interior fit, or the data show no positive
///   response trend (so `shape` and `half_saturation` are not identified).
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the fitted parameters overflow
///   or underflow finite positive binary64.
pub fn calibrate_adbudg_least_squares(points: &[(f64, f64)]) -> Result<ResponseCurve, Error> {
    if points.len() < 4 {
        return Err(Error::invalid(
            "adbudg least-squares calibration requires at least 4 effort/response pairs",
        ));
    }
    for &(x, y) in points {
        if !x.is_finite() || x < 0.0 || !y.is_finite() {
            return Err(Error::invalid(
                "adbudg least-squares points must have finite nonnegative effort and finite response",
            ));
        }
    }
    let mut sorted_x: Vec<f64> = points
        .iter()
        .map(|&(x, _)| if x == 0.0 { 0.0 } else { x })
        .collect();
    sorted_x.sort_by(f64::total_cmp);
    sorted_x.dedup();
    if sorted_x.len() < 4 {
        return Err(Error::invalid(
            "adbudg least-squares calibration requires at least 4 distinct effort levels",
        ));
    }
    let pos_x: Vec<f64> = sorted_x.iter().copied().filter(|&x| x > 0.0).collect();
    let ln_x_min = pos_x[0].ln();
    let ln_x_max = pos_x[pos_x.len() - 1].ln();
    let ln_xs: Vec<Option<f64>> = points
        .iter()
        .map(|&(x, _)| if x == 0.0 { None } else { Some(x.ln()) })
        .collect();

    let u_bounds = (-4.0_f64, 4.0_f64); // shape in [e^-4 ~ 0.018, e^4 ~ 54.6]
    if ln_x_max - ln_x_min <= 16.0 * f64::EPSILON * ln_x_max.abs().max(ln_x_min.abs()).max(1.0) {
        return Err(Error::not_identified(
            "positive efforts are indistinguishable on the log scale",
        ));
    }
    let (normalized, response_scale) = normalized_responses(points);
    let points = normalized.as_slice();
    let v_pad = ((ln_x_max - ln_x_min) * 1.5).max(12.0);
    let v_bounds = (ln_x_min - v_pad, ln_x_max + v_pad);

    let c_grid: [f64; 8] = [0.2, 0.4, 0.7, 1.0, 1.5, 2.2, 3.5, 6.0];
    let v_steps = 15usize;
    let mut grid_candidates: Vec<(f64, f64, f64)> = Vec::with_capacity(c_grid.len() * v_steps);
    for &c in &c_grid {
        let u = c.ln();
        for j in 0..v_steps {
            let frac = j as f64 / (v_steps - 1) as f64;
            let v = (ln_x_min - 2.0) + frac * ((ln_x_max + 2.0) - (ln_x_min - 2.0));
            let v = v.clamp(v_bounds.0, v_bounds.1);
            let (_, span, rss) = varproj_adbudg(points, &ln_xs, u, v);
            if span > 0.0 && rss.is_finite() {
                grid_candidates.push((u, v, rss));
            }
        }
    }
    if grid_candidates.is_empty() {
        return Err(Error::not_identified(
            "adbudg least-squares data show no positive response trend",
        ));
    }
    grid_candidates.sort_by(|a, b| a.2.total_cmp(&b.2));

    // Pick up to 5 well-spaced top grid starts.
    let mut starts: Vec<(f64, f64)> = Vec::new();
    for &(u, v, _) in &grid_candidates {
        if starts
            .iter()
            .all(|&(su, sv)| (u - su).abs() > 0.25 || (v - sv).abs() > 0.35)
        {
            starts.push((u, v));
            if starts.len() >= 5 {
                break;
            }
        }
    }

    let mut best: Option<AdbudgFitState> = None;
    for (u0, v0) in starts {
        let s1 = nelder_mead_2d(points, &ln_xs, u0, v0, u_bounds, v_bounds);
        let cand = if s1.span > 0.0 {
            let s2 = refine_adbudg_lm(points, &ln_xs, s1, u_bounds, v_bounds);
            if s2.rss <= s1.rss { s2 } else { s1 }
        } else {
            s1
        };
        if cand.span > 0.0 && cand.rss.is_finite() && best.is_none_or(|b| cand.rss < b.rss) {
            best = Some(cand);
        }
    }

    let Some(AdbudgFitState {
        min,
        span,
        u,
        v,
        rss: _,
    }) = best
    else {
        return Err(Error::not_identified(
            "adbudg least-squares data do not identify an increasing curve",
        ));
    };
    if u <= u_bounds.0 || u >= u_bounds.1 || v <= v_bounds.0 || v >= v_bounds.1 {
        return Err(Error::not_identified(
            "least-squares optimum reaches a search boundary",
        ));
    }
    let shape = u.exp();
    let half_saturation = (shape * v).exp();
    let max = (min + span) * response_scale;
    let min = min * response_scale;
    if !max.is_finite()
        || !min.is_finite()
        || max <= min
        || !shape.is_finite()
        || shape <= 0.0
        || !half_saturation.is_finite()
        || half_saturation <= 0.0
    {
        return Err(Error::out_of_range(
            "fitted adbudg parameters are outside finite binary64 range",
        ));
    }
    let curve = ResponseCurve::Adbudg {
        min,
        max,
        shape,
        half_saturation,
    };
    curve.validate()?;
    Ok(curve)
}

/// Calibrate a [`ResponseCurve::Hill`] curve in closed form from two interior anchor points
/// and the asymptotic saturation ceiling.
///
/// The anchors are `(ref_effort, ref_sales)`, `(high_effort, high_sales)`, and `saturation_sales`
/// (with `y(0) = 0` fixed by the Hill functional form).
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if any input is nonfinite,
///   `ref_effort <= 0`, `high_effort <= ref_effort`, or `0 < ref_sales < high_sales < saturation_sales`
///   does not hold.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the calibrated `shape` or
///   `half_saturation` overflows or underflows positive finite binary64.
pub fn calibrate_hill(
    ref_effort: f64,
    ref_sales: f64,
    high_effort: f64,
    high_sales: f64,
    saturation_sales: f64,
) -> Result<ResponseCurve, Error> {
    if ![
        ref_effort,
        ref_sales,
        high_effort,
        high_sales,
        saturation_sales,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(Error::invalid(
            "hill calibration anchor points must be finite",
        ));
    }
    if ref_effort <= 0.0 || high_effort <= ref_effort {
        return Err(Error::invalid(
            "hill calibration requires 0 < ref_effort < high_effort",
        ));
    }
    if !(0.0 < ref_sales && ref_sales < high_sales && high_sales < saturation_sales) {
        return Err(Error::invalid(
            "hill calibration requires 0 < ref_sales < high_sales < saturation_sales",
        ));
    }
    let ln_r1 = ref_sales.ln() - (saturation_sales - ref_sales).ln();
    let ln_r2 = high_sales.ln() - (saturation_sales - high_sales).ln();
    let ln_x_ratio = (high_effort / ref_effort).ln();
    if !ln_x_ratio.is_finite() || ln_x_ratio <= 0.0 {
        return Err(Error::out_of_range(
            "hill calibration effort ratio is outside finite binary64 range",
        ));
    }
    let shape = (ln_r2 - ln_r1) / ln_x_ratio;
    if !shape.is_finite() || shape <= 0.0 {
        return Err(Error::out_of_range(
            "calibrated hill shape is outside positive finite binary64 range",
        ));
    }
    // Average log-K estimates from both anchor points for symmetric rounding.
    let ln_k1 = ref_effort.ln() - ln_r1 / shape;
    let ln_k2 = high_effort.ln() - ln_r2 / shape;
    let half_saturation = (0.5 * (ln_k1 + ln_k2)).exp();
    if !half_saturation.is_finite() || half_saturation <= 0.0 {
        return Err(Error::out_of_range(
            "calibrated hill half_saturation is outside positive finite binary64 range",
        ));
    }
    let curve = ResponseCurve::Hill {
        max: saturation_sales,
        half_saturation,
        shape,
    };
    curve.validate()?;
    Ok(curve)
}

/// Variable projection for Hill `y = max * f(x; u, v)` with `shape = exp(u)`,
/// `half_saturation = exp(v)`, and closed-form optimal `max = sum(f_i y_i) / sum(f_i^2)`.
fn varproj_hill(points: &[(f64, f64)], ln_xs: &[Option<f64>], u: f64, v: f64) -> (f64, f64) {
    let shape = u.exp();
    let mut sum_ff = 0.0;
    let mut sum_fy = 0.0;
    for (&(_, y), &ln_x) in points.iter().zip(ln_xs) {
        let f = match ln_x {
            None => 0.0,
            Some(lx) => sigmoid(shape * (lx - v)),
        };
        sum_ff += f * f;
        sum_fy += f * y;
    }
    if !sum_ff.is_finite() || sum_ff <= 0.0 || !sum_fy.is_finite() || sum_fy <= 0.0 {
        return (0.0, f64::INFINITY);
    }
    let max = sum_fy / sum_ff;
    if !max.is_finite() || max <= 0.0 {
        return (0.0, f64::INFINITY);
    }
    let mut rss = 0.0;
    for (&(_, y), &ln_x) in points.iter().zip(ln_xs) {
        let f = match ln_x {
            None => 0.0,
            Some(lx) => sigmoid(shape * (lx - v)),
        };
        let resid = y - max * f;
        rss += resid * resid;
    }
    (max, if rss.is_finite() { rss } else { f64::INFINITY })
}

/// Calibrate a [`ResponseCurve::Hill`] curve by nonlinear least squares from three or more
/// `(effort, response)` pairs.
///
/// Uses separable variable projection over `(ln(shape), ln(half_saturation))` with closed-form
/// linear projection of `max`, initialized by a coarse 2D grid and refined with bounded
/// Nelder-Mead.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if fewer than three pairs are
///   given, fewer than three distinct effort values appear (with at least two positive), any value
///   is nonfinite, or any effort is negative.
/// - [`ErrorKind::NotIdentified`](crate::ErrorKind::NotIdentified) if positive log efforts
///   are indistinguishable, the search cannot resolve an interior fit, or the data show no positive
///   Hill response fit.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if the fitted parameters lie outside
///   positive finite binary64.
pub fn calibrate_hill_least_squares(points: &[(f64, f64)]) -> Result<ResponseCurve, Error> {
    if points.len() < 3 {
        return Err(Error::invalid(
            "hill least-squares calibration requires at least 3 effort/response pairs",
        ));
    }
    for &(x, y) in points {
        if !x.is_finite() || x < 0.0 || !y.is_finite() {
            return Err(Error::invalid(
                "hill least-squares points must have finite nonnegative effort and finite response",
            ));
        }
    }
    let mut sorted_x: Vec<f64> = points
        .iter()
        .map(|&(x, _)| if x == 0.0 { 0.0 } else { x })
        .collect();
    sorted_x.sort_by(f64::total_cmp);
    sorted_x.dedup();
    let pos_x: Vec<f64> = sorted_x.iter().copied().filter(|&x| x > 0.0).collect();
    if sorted_x.len() < 3 || pos_x.len() < 2 {
        return Err(Error::invalid(
            "hill least-squares calibration requires at least 3 distinct effort levels (at least 2 positive)",
        ));
    }
    let ln_x_min = pos_x[0].ln();
    let ln_x_max = pos_x[pos_x.len() - 1].ln();
    let ln_xs: Vec<Option<f64>> = points
        .iter()
        .map(|&(x, _)| if x == 0.0 { None } else { Some(x.ln()) })
        .collect();

    let u_bounds = (-4.0_f64, 4.0_f64);
    if ln_x_max - ln_x_min <= 16.0 * f64::EPSILON * ln_x_max.abs().max(ln_x_min.abs()).max(1.0) {
        return Err(Error::not_identified(
            "positive efforts are indistinguishable on the log scale",
        ));
    }
    let (normalized, response_scale) = normalized_responses(points);
    let points = normalized.as_slice();
    let v_pad = ((ln_x_max - ln_x_min) * 1.5).max(12.0);
    let v_bounds = (ln_x_min - v_pad, ln_x_max + v_pad);

    let c_grid: [f64; 8] = [0.2, 0.4, 0.7, 1.0, 1.5, 2.2, 3.5, 6.0];
    let v_steps = 15usize;
    let mut grid_candidates: Vec<(f64, f64, f64)> = Vec::with_capacity(c_grid.len() * v_steps);
    for &c in &c_grid {
        let u = c.ln();
        for j in 0..v_steps {
            let frac = j as f64 / (v_steps - 1) as f64;
            let v = (ln_x_min - 2.0) + frac * ((ln_x_max + 2.0) - (ln_x_min - 2.0));
            let v = v.clamp(v_bounds.0, v_bounds.1);
            let (max, rss) = varproj_hill(points, &ln_xs, u, v);
            if max > 0.0 && rss.is_finite() {
                grid_candidates.push((u, v, rss));
            }
        }
    }
    if grid_candidates.is_empty() {
        return Err(Error::not_identified(
            "hill least-squares data show no positive response trend",
        ));
    }
    grid_candidates.sort_by(|a, b| a.2.total_cmp(&b.2));

    let mut starts: Vec<[f64; 2]> = Vec::new();
    for &(u, v, _) in &grid_candidates {
        if starts
            .iter()
            .all(|&[su, sv]| (u - su).abs() > 0.25 || (v - sv).abs() > 0.35)
        {
            starts.push([u, v]);
            if starts.len() >= 5 {
                break;
            }
        }
    }

    // The solver has an absolute cost tolerance of 1e-10. Scaling the
    // normalized RSS by 1e16 resolves residuals down to order 1e-13.
    let mut best: Option<(f64, f64, f64, f64)> = None;
    for start in starts {
        // Normalize (u, v) into [0, 1] box so both axes use their exact bounds in minimize_counted.
        let to_uv = |t: [f64; 2]| -> (f64, f64) {
            (
                u_bounds.0 + t[0] * (u_bounds.1 - u_bounds.0),
                v_bounds.0 + t[1] * (v_bounds.1 - v_bounds.0),
            )
        };
        let t0 = [
            (start[0] - u_bounds.0) / (u_bounds.1 - u_bounds.0),
            (start[1] - v_bounds.0) / (v_bounds.1 - v_bounds.0),
        ];
        let (sol1, _) = crate::optimizer::minimize_counted(&[t0], (0.0, 1.0), |t| {
            let (u, v) = to_uv(t);
            1e16 * varproj_hill(points, &ln_xs, u, v).1
        });
        let (sol2, _) = crate::optimizer::minimize_counted(&[sol1.x], (0.0, 1.0), |t| {
            let (u, v) = to_uv(t);
            1e16 * varproj_hill(points, &ln_xs, u, v).1
        });
        let sol = if sol2.cost <= sol1.cost { sol2 } else { sol1 };
        if !sol.cost.is_finite() || !sol.converged {
            continue;
        }
        let (u, v) = to_uv(sol.x);
        let (max, rss) = varproj_hill(points, &ln_xs, u, v);
        if max > 0.0 && rss.is_finite() && best.is_none_or(|b| rss < b.3) {
            best = Some((max, u, v, rss));
        }
    }

    let Some((max, u, v, _)) = best else {
        return Err(Error::not_identified(
            "hill least-squares data do not identify an increasing curve",
        ));
    };
    if u <= u_bounds.0 || u >= u_bounds.1 || v <= v_bounds.0 || v >= v_bounds.1 {
        return Err(Error::not_identified(
            "least-squares optimum reaches a search boundary",
        ));
    }
    let shape = u.exp();
    let half_saturation = v.exp();
    let max = max * response_scale;
    if !max.is_finite()
        || max <= 0.0
        || !shape.is_finite()
        || shape <= 0.0
        || !half_saturation.is_finite()
        || half_saturation <= 0.0
    {
        return Err(Error::out_of_range(
            "fitted hill parameters are outside positive finite binary64 range",
        ));
    }
    let curve = ResponseCurve::Hill {
        max,
        half_saturation,
        shape,
    };
    curve.validate()?;
    Ok(curve)
}

/// Overflow- and NaN-safe marginal gross margin per unit of cost spent:
/// `(unit_margin / unit_cost) * deriv`.
fn marginal_return_of(ch: &ChannelSpec, deriv: f64) -> f64 {
    if deriv == 0.0 {
        return 0.0;
    }
    if deriv.is_infinite() {
        return f64::INFINITY;
    }
    let ratio = ch.unit_margin / ch.unit_cost;
    if ratio.is_normal() {
        let direct = ratio * deriv;
        if direct.is_normal() {
            return direct;
        }
    }
    (ch.unit_margin.ln() - ch.unit_cost.ln() + deriv.ln()).exp()
}

/// Assemble [`AllocationResult`] from validated channels and optimal efforts.
fn build_result(channels: &[ChannelSpec], efforts: Vec<f64>) -> Result<AllocationResult, Error> {
    let n = channels.len();
    let mut responses = Vec::with_capacity(n);
    let mut gross_margins = Vec::with_capacity(n);
    let mut costs = Vec::with_capacity(n);
    let mut net_profits = Vec::with_capacity(n);
    let mut marginal_returns = Vec::with_capacity(n);
    let mut elasticities = Vec::with_capacity(n);
    let mut total_cost = 0.0;
    let mut total_gross_margin = 0.0;
    let mut total_net_profit = 0.0;

    for (ch, &x) in channels.iter().zip(&efforts) {
        let y = ch.curve.eval_unchecked(x);
        let gm = ch.unit_margin * y;
        let cost = ch.unit_cost * x;
        let profit = gm - cost;
        if !y.is_finite() || !gm.is_finite() || !cost.is_finite() || !profit.is_finite() {
            return Err(Error::out_of_range(
                "allocation result exceeds finite binary64 range",
            ));
        }
        let deriv = ch.curve.deriv_unchecked(x);
        let mr = marginal_return_of(ch, deriv);
        let elast = if y == 0.0 && x == 0.0 {
            0.0
        } else if y == 0.0 {
            return Err(Error::out_of_range(
                "channel elasticity is undefined where response is zero at positive effort",
            ));
        } else {
            ch.curve.elasticity(x)?
        };
        responses.push(y);
        gross_margins.push(gm);
        costs.push(cost);
        net_profits.push(profit);
        marginal_returns.push(mr);
        elasticities.push(elast);
        total_cost += cost;
        total_gross_margin += gm;
        total_net_profit += profit;
    }

    if !total_cost.is_finite() || !total_gross_margin.is_finite() || !total_net_profit.is_finite() {
        return Err(Error::out_of_range(
            "allocation totals exceed finite binary64 range",
        ));
    }

    Ok(AllocationResult {
        efforts,
        responses,
        gross_margins,
        costs,
        net_profits,
        total_cost,
        total_gross_margin,
        total_net_profit,
        marginal_returns,
        elasticities,
    })
}

/// Maximize total unconstrained net profit across independent marketing channels (sizing).
///
/// Solves
/// `max sum_i (unit_margin_i * curve_i(x_i) - unit_cost_i * x_i)`
/// subject to `min_effort_i <= x_i <= max_effort_i` for every channel `i`.
/// Each channel is evaluated at its boundaries and any computed interior stationary
/// candidate on the concave branch. Rounding can affect both the root and the comparison.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `channels` is empty or any
///   [`ChannelSpec`] fails [`ChannelSpec::validate`].
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if an optimal effort or result total
///   exceeds finite binary64.
pub fn optimize_profit(channels: &[ChannelSpec]) -> Result<AllocationResult, Error> {
    if channels.is_empty() {
        return Err(Error::invalid("allocation requires at least one channel"));
    }
    for ch in channels {
        ch.validate()?;
    }
    let mut efforts = Vec::with_capacity(channels.len());
    for ch in channels {
        efforts.push(ch.maximize_lagrangian_on(0.0, ch.lo(), ch.hi())?);
    }
    build_result(channels, efforts)
}

/// Exact KKT solver when every channel `i` is concave on its restricted box `[los[i], his[i]]`.
///
/// Searches in log-multiplier space `u_lam = ln(1 + lambda) >= 0` so extreme margin-to-cost or
/// tight-budget scales never overflow the multiplier bracket.
///
/// Returns `Ok(Some(efforts))` when feasible (`sum c_i * los[i] <= total_budget`), or `Ok(None)`
/// if the restricted lower bounds exceed `total_budget`.
fn solve_concave_kkt(
    channels: &[ChannelSpec],
    los: &[f64],
    his: &[f64],
    total_budget: f64,
) -> Result<Option<Vec<f64>>, Error> {
    let min_cost: f64 = channels
        .iter()
        .zip(los)
        .map(|(ch, &lo)| ch.unit_cost * lo)
        .sum();
    if !min_cost.is_finite() {
        return Err(Error::out_of_range(
            "minimum channel cost exceeds finite binary64 range",
        ));
    }
    if min_cost > total_budget {
        return Ok(None);
    }
    if min_cost == total_budget {
        return Ok(Some(los.to_vec()));
    }

    let eval_at_u = |u_lam: f64| -> Result<(Vec<f64>, f64), Error> {
        let mut xs = Vec::with_capacity(channels.len());
        let mut cost = 0.0;
        for ((ch, &lo), &hi) in channels.iter().zip(los).zip(his) {
            let x = ch.concave_argmax_on(u_lam, lo, hi)?;
            cost += ch.unit_cost * x;
            xs.push(x);
        }
        Ok((xs, cost))
    };

    // Check unconstrained optimum (u_lam = 0, i.e., lambda = 0) first.
    let (xs0, cost0) = eval_at_u(0.0)?;
    if cost0 <= total_budget {
        return Ok(Some(xs0));
    }

    // Bracket u_hi in log space (doubling u_hi covers exp(1e6) in ~20 steps).
    let mut u_lo = 0.0_f64;
    let mut u_hi = 1.0_f64;
    let (mut best_xs, mut best_cost) = eval_at_u(u_hi)?;
    for _ in 0..30 {
        if best_cost <= total_budget {
            break;
        }
        u_lo = u_hi;
        u_hi *= 2.0;
        if !u_hi.is_finite() {
            return Ok(Some(los.to_vec()));
        }
        let (xs, c) = eval_at_u(u_hi)?;
        best_xs = xs;
        best_cost = c;
    }
    if best_cost > total_budget {
        return Ok(Some(los.to_vec()));
    }

    // Bisection on u_lam in [u_lo, u_hi]; keep best_xs from the feasible upper side.
    for _ in 0..110 {
        let mid = u_lo + 0.5 * (u_hi - u_lo);
        if mid == u_lo || mid == u_hi {
            break;
        }
        let (xs, c) = eval_at_u(mid)?;
        if c <= total_budget {
            u_hi = mid;
            best_xs = xs;
            if (total_budget - c) <= 1e-14 * total_budget && (u_hi - u_lo) <= 1e-14 * (1.0 + u_hi) {
                break;
            }
        } else {
            u_lo = mid;
        }
        if (u_hi - u_lo) <= 1e-15 * (1.0 + u_hi) {
            break;
        }
    }

    Ok(Some(best_xs))
}

fn total_profit_of(channels: &[ChannelSpec], xs: &[f64]) -> f64 {
    channels
        .iter()
        .zip(xs)
        .map(|(ch, &x)| ch.net_profit(x))
        .sum()
}

fn total_cost_of(channels: &[ChannelSpec], xs: &[f64]) -> f64 {
    channels
        .iter()
        .zip(xs)
        .map(|(ch, &x)| ch.unit_cost * x)
        .sum()
}

/// Trim floating-point rounding overshoot so sequential `total_cost_of` never exceeds `total_budget`.
fn enforce_budget_cap(channels: &[ChannelSpec], xs: &mut [f64], total_budget: f64) {
    for _ in 0..8 {
        let cost = total_cost_of(channels, xs);
        if cost <= total_budget {
            return;
        }
        let excess = cost - total_budget;
        // Trim the channel with the most spend above its lower bound.
        let best_idx = channels
            .iter()
            .enumerate()
            .filter(|&(i, ch)| xs[i] > ch.lo())
            .max_by(|&(i, ci), &(j, cj)| {
                let si = ci.unit_cost * (xs[i] - ci.lo());
                let sj = cj.unit_cost * (xs[j] - cj.lo());
                si.total_cmp(&sj)
            })
            .map(|(i, _)| i);
        let Some(idx) = best_idx else {
            return;
        };
        let lo = channels[idx].lo();
        let reduced = (xs[idx] - excess / channels[idx].unit_cost).max(lo);
        xs[idx] = if reduced < xs[idx] {
            reduced
        } else {
            xs[idx].next_down().max(lo)
        };
    }
}

/// Golden-section maximization of a 1D function `f` on `[a, b]`.
fn golden_max<F: Fn(f64) -> f64>(f: F, mut a: f64, mut b: f64) -> (f64, f64) {
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    const INV_PHI2: f64 = 0.381_966_011_250_105_1;
    let mut h = b - a;
    if h <= 0.0 {
        let fa = f(a);
        return (a, fa);
    }
    let mut c = a + INV_PHI2 * h;
    let mut d = a + INV_PHI * h;
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..80 {
        if h <= 1e-14 * (1.0 + a.abs() + b.abs()) {
            break;
        }
        if fc >= fd {
            b = d;
            d = c;
            fd = fc;
            h = b - a;
            c = a + INV_PHI2 * h;
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            h = b - a;
            d = a + INV_PHI * h;
            fd = f(d);
        }
    }
    let mid = 0.5 * (a + b);
    let fmid = f(mid);
    if fc >= fd && fc >= fmid {
        (c, fc)
    } else if fd >= fmid {
        (d, fd)
    } else {
        (mid, fmid)
    }
}

/// Globally optimize a single pair of channels `(i, j)` keeping all other channels fixed,
/// respecting box bounds and `c_i * x_i + c_j * x_j <= pair_budget`.
fn optimize_pair(
    channels: &[ChannelSpec],
    xs: &mut [f64],
    i: usize,
    j: usize,
    other_cost: f64,
    total_budget: f64,
) -> f64 {
    let pair_budget = (total_budget - other_cost).max(0.0);
    let ci = channels[i].unit_cost;
    let cj = channels[j].unit_cost;
    let li = channels[i].lo();
    let lj = channels[j].lo();
    let ui = channels[i].hi();
    let uj = channels[j].hi();

    let cur_xi = xs[i];
    let cur_xj = xs[j];
    let mut best_xi = cur_xi;
    let mut best_xj = cur_xj;
    let mut best_val = channels[i].net_profit(cur_xi) + channels[j].net_profit(cur_xj);

    // 1. Check unconstrained optimum on the pair if it fits in pair_budget.
    if let (Ok(uxi), Ok(uxj)) = (
        channels[i].maximize_lagrangian_on(0.0, li, ui),
        channels[j].maximize_lagrangian_on(0.0, lj, uj),
    ) && ci * uxi + cj * uxj <= pair_budget
    {
        let val = channels[i].net_profit(uxi) + channels[j].net_profit(uxj);
        if val > best_val {
            best_val = val;
            best_xi = uxi;
            best_xj = uxj;
        }
    }

    // 2. Check boundary where one channel is fixed at lo or unconstrained and the other absorbs
    // remaining budget (handles unspent slack).
    for &fix_i in &[li, cur_xi] {
        let rem_j = ((pair_budget - ci * fix_i) / cj).min(uj);
        if rem_j >= lj
            && let Ok(opt_j) = channels[j].maximize_lagrangian_on(0.0, lj, rem_j)
            && ci * fix_i + cj * opt_j <= pair_budget
        {
            let val = channels[i].net_profit(fix_i) + channels[j].net_profit(opt_j);
            if val > best_val {
                best_val = val;
                best_xi = fix_i;
                best_xj = opt_j;
            }
        }
    }
    for &fix_j in &[lj, cur_xj] {
        let rem_i = ((pair_budget - cj * fix_j) / ci).min(ui);
        if rem_i >= li
            && let Ok(opt_i) = channels[i].maximize_lagrangian_on(0.0, li, rem_i)
            && ci * opt_i + cj * fix_j <= pair_budget
        {
            let val = channels[i].net_profit(opt_i) + channels[j].net_profit(fix_j);
            if val > best_val {
                best_val = val;
                best_xi = opt_i;
                best_xj = fix_j;
            }
        }
    }

    // 3. Global 1D optimization along the budget-binding line ci * xi + cj * xj == pair_budget.
    let s_lo = (ci * li).max(if uj.is_finite() {
        pair_budget - cj * uj
    } else {
        0.0
    });
    let s_hi = (pair_budget - cj * lj).min(if ui.is_finite() { ci * ui } else { pair_budget });

    if s_hi > s_lo {
        let eval_s = |s: f64| -> (f64, f64, f64) {
            let xi = (s / ci).clamp(li, ui);
            let mut xj = ((pair_budget - ci * xi) / cj).clamp(lj, uj);
            if other_cost + ci * xi + cj * xj > total_budget && xj > lj {
                xj = ((total_budget - other_cost - ci * xi) / cj).clamp(lj, uj);
            }
            let val = channels[i].net_profit(xi) + channels[j].net_profit(xj);
            (xi, xj, val)
        };

        // Build critical grid points: endpoints, current, inflection points, and 32 uniform points.
        let mut pts = Vec::with_capacity(40);
        pts.push(s_lo);
        pts.push(s_hi);
        let cur_s = (ci * cur_xi).clamp(s_lo, s_hi);
        pts.push(cur_s);
        if let Some(xinf) = channels[i].curve.inflection_point() {
            let si = ci * xinf;
            if si > s_lo && si < s_hi {
                pts.push(si);
            }
        }
        if let Some(xinf) = channels[j].curve.inflection_point() {
            let si = pair_budget - cj * xinf;
            if si > s_lo && si < s_hi {
                pts.push(si);
            }
        }
        let steps = 32usize;
        for k in 1..steps {
            pts.push(s_lo + (s_hi - s_lo) * (k as f64 / steps as f64));
        }
        pts.sort_by(f64::total_cmp);
        pts.dedup();

        let vals: Vec<f64> = pts.iter().map(|&s| eval_s(s).2).collect();
        // Polish every local peak on the grid (and endpoints) via golden-section search.
        for idx in 0..pts.len() {
            let (xi, xj, v) = eval_s(pts[idx]);
            if v > best_val && other_cost + ci * xi + cj * xj <= total_budget {
                best_val = v;
                best_xi = xi;
                best_xj = xj;
            }
            let is_peak = (idx == 0 || vals[idx] >= vals[idx - 1])
                && (idx + 1 == pts.len() || vals[idx] >= vals[idx + 1]);
            if is_peak {
                let a = if idx == 0 { pts[0] } else { pts[idx - 1] };
                let b = if idx + 1 == pts.len() {
                    pts[idx]
                } else {
                    pts[idx + 1]
                };
                if b > a {
                    let (s_opt, _) = golden_max(|s| eval_s(s).2, a, b);
                    let (xi, xj, v) = eval_s(s_opt);
                    if v > best_val && other_cost + ci * xi + cj * xj <= total_budget {
                        best_val = v;
                        best_xi = xi;
                        best_xj = xj;
                    }
                }
            }
        }
    }

    let gain = best_val - (channels[i].net_profit(cur_xi) + channels[j].net_profit(cur_xj));
    if gain > 0.0 {
        xs[i] = best_xi;
        xs[j] = best_xj;
    }
    gain.max(0.0)
}

/// Polish a feasible allocation via single-channel slack absorption, pair-exchange sweeps, and
/// exact KKT refinement on channels currently in their concave regions.
fn polish_candidate(
    channels: &[ChannelSpec],
    xs: &mut [f64],
    total_budget: f64,
) -> Result<(), Error> {
    let n = channels.len();
    let mut cur_cost = total_cost_of(channels, xs);

    // 1. Absorb any unspent budget on individual channels.
    for i in 0..n {
        let other_cost = (cur_cost - channels[i].unit_cost * xs[i]).max(0.0);
        let rem_hi = ((total_budget - other_cost) / channels[i].unit_cost)
            .min(channels[i].hi())
            .max(channels[i].lo());
        let cand = channels[i].maximize_lagrangian_on(0.0, channels[i].lo(), rem_hi)?;
        if channels[i].net_profit(cand) > channels[i].net_profit(xs[i])
            && other_cost + channels[i].unit_cost * cand <= total_budget
        {
            xs[i] = cand;
            cur_cost = total_cost_of(channels, xs);
        }
    }

    // 2. Pair-exchange sweeps.
    for _ in 0..12 {
        let mut sweep_gain = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                let other_cost =
                    (cur_cost - channels[i].unit_cost * xs[i] - channels[j].unit_cost * xs[j])
                        .max(0.0);
                let g = optimize_pair(channels, xs, i, j, other_cost, total_budget);
                if g > 0.0 {
                    cur_cost = total_cost_of(channels, xs);
                    sweep_gain += g;
                }
            }
        }
        let cur_p = total_profit_of(channels, xs);
        if sweep_gain <= 1e-13 * (1.0 + cur_p.abs()) {
            break;
        }
    }

    // 3. Exact KKT polish on the concave subset (holding any channel strictly below its
    // inflection point fixed at its current effort).
    let mut los = Vec::with_capacity(n);
    let mut his = Vec::with_capacity(n);
    for (ch, &x) in channels.iter().zip(xs.iter()) {
        let lo = ch.lo();
        let hi = ch.hi();
        if let Some(x_inf) = ch.curve.inflection_point() {
            if x >= x_inf && lo < x_inf {
                los.push(x_inf.min(hi));
                his.push(hi);
            } else if lo >= x_inf {
                los.push(lo);
                his.push(hi);
            } else {
                // Pin channel currently in its convex region (including at lower bound).
                los.push(x);
                his.push(x);
            }
        } else {
            los.push(lo);
            his.push(hi);
        }
    }
    if let Some(kkt_xs) = solve_concave_kkt(channels, &los, &his, total_budget)?
        && total_cost_of(channels, &kkt_xs) <= total_budget
        && total_profit_of(channels, &kkt_xs) > total_profit_of(channels, xs)
    {
        xs.copy_from_slice(&kkt_xs);
    }

    Ok(())
}

/// Maximize total net profit across marketing channels subject to a shared budget cap
/// `sum_i unit_cost_i * x_i <= total_budget` and per-channel box bounds
/// `min_effort_i <= x_i <= max_effort_i`.
///
/// - When the unconstrained profit-maximizing allocation from [`optimize_profit`] costs at most
///   `total_budget`, it is returned directly (non-binding budget).
/// - When every channel is concave on its feasible interval, the solver searches for the
///   KKT multiplier numerically. The computed solution can differ from the model optimum.
/// - When one or more channels are S-shaped on their feasible intervals, the solver combines
///   active-set KKT enumeration (when at most 10 channels are non-concave), Lagrangian
///   relaxation starts, greedy return-on-spend starts, and pair-exchange refinement. This search can miss the global maximum.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput) if `channels` is empty, any
///   [`ChannelSpec`] fails [`ChannelSpec::validate`], `total_budget` is nonfinite or negative, or
///   `total_budget` is smaller than the minimum required cost `sum_i unit_cost_i * min_effort_i`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange) if an intermediate cost, effort, or
///   result total exceeds finite binary64.
pub fn optimize_fixed_budget(
    channels: &[ChannelSpec],
    total_budget: f64,
) -> Result<AllocationResult, Error> {
    if channels.is_empty() {
        return Err(Error::invalid("allocation requires at least one channel"));
    }
    for ch in channels {
        ch.validate()?;
    }
    if !total_budget.is_finite() || total_budget < 0.0 {
        return Err(Error::invalid(
            "total_budget must be finite and nonnegative",
        ));
    }

    let n = channels.len();
    let los: Vec<f64> = channels.iter().map(ChannelSpec::lo).collect();
    let his: Vec<f64> = channels.iter().map(ChannelSpec::hi).collect();
    let min_cost: f64 = channels
        .iter()
        .zip(&los)
        .map(|(ch, &lo)| ch.unit_cost * lo)
        .sum();
    if !min_cost.is_finite() {
        return Err(Error::out_of_range(
            "minimum required effort cost exceeds finite binary64 range",
        ));
    }
    if min_cost > total_budget {
        return Err(Error::invalid(
            "total_budget is below the minimum required effort cost",
        ));
    }
    if min_cost == total_budget {
        return build_result(channels, los);
    }

    // 1. Check unconstrained profit optimum first (non-binding budget).
    let mut unconstrained = Vec::with_capacity(n);
    for ch in channels {
        unconstrained.push(ch.maximize_lagrangian_on(0.0, ch.lo(), ch.hi())?);
    }
    if total_cost_of(channels, &unconstrained) <= total_budget {
        return build_result(channels, unconstrained);
    }

    // 2. Identify channels that are non-concave on their feasible box [lo, hi].
    let non_concave: Vec<usize> = channels
        .iter()
        .enumerate()
        .filter(|(_, ch)| !ch.curve.is_concave_on(ch.lo(), ch.hi()))
        .map(|(idx, _)| idx)
        .collect();

    if non_concave.is_empty() {
        // Strictly concave problem: exact KKT Lagrange multiplier search is globally optimal.
        let mut xs =
            solve_concave_kkt(channels, &los, &his, total_budget)?.unwrap_or_else(|| los.clone());
        enforce_budget_cap(channels, &mut xs, total_budget);
        return build_result(channels, xs);
    }

    // 3. S-shaped (non-convex) portfolio optimization.
    let mut best_xs = los.clone();
    let mut best_profit = total_profit_of(channels, &best_xs);

    let mut consider = |mut cand: Vec<f64>, do_polish: bool| -> Result<(), Error> {
        if total_cost_of(channels, &cand) > total_budget {
            return Ok(());
        }
        if do_polish {
            polish_candidate(channels, &mut cand, total_budget)?;
        }
        if total_cost_of(channels, &cand) <= total_budget {
            let p = total_profit_of(channels, &cand);
            if p > best_profit {
                best_profit = p;
                best_xs = cand;
            }
        }
        Ok(())
    };

    // 3a. Exact active-set KKT enumeration over all ON/OFF subsets when non_concave.len() <= 10.
    if non_concave.len() <= MAX_EXACT_S_SUBSETS {
        let num_masks = 1usize << non_concave.len();
        let mut sub_los = los.clone();
        let mut sub_his = his.clone();
        let mut top_subsets: Vec<(Vec<f64>, f64)> = Vec::new();

        for mask in 0..num_masks {
            sub_los.copy_from_slice(&los);
            sub_his.copy_from_slice(&his);
            for (bit, &idx) in non_concave.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    // ON: if capped below inflection (strictly convex on [lo, hi]), the ON
                    // extreme point is hi; otherwise restrict to the concave branch [x_inf, hi].
                    if let Some(x_inf) = channels[idx].curve.inflection_point() {
                        if x_inf >= his[idx] {
                            sub_los[idx] = his[idx];
                            sub_his[idx] = his[idx];
                        } else {
                            sub_los[idx] = los[idx].max(x_inf);
                        }
                    }
                } else {
                    // OFF: pin at lower bound lo.
                    sub_his[idx] = los[idx];
                }
            }
            if let Some(xs) = solve_concave_kkt(channels, &sub_los, &sub_his, total_budget)? {
                let p = total_profit_of(channels, &xs);
                consider(xs.clone(), false)?;
                if top_subsets.len() < 8 {
                    top_subsets.push((xs, p));
                    top_subsets.sort_by(|a, b| b.1.total_cmp(&a.1));
                } else if p > top_subsets[7].1 {
                    top_subsets[7] = (xs, p);
                    top_subsets.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
            }
        }
        // Polish the top active-set solutions (also catches any single convex-branch channel).
        for (xs, _) in top_subsets {
            consider(xs, true)?;
        }
    }

    // 3b. Lagrangian relaxation sweep in log-multiplier space u_lam = ln(1 + lambda) >= 0.
    let lagrangian_at = |u_lam: f64| -> Result<(Vec<f64>, f64), Error> {
        let mut xs = Vec::with_capacity(n);
        let mut cost = 0.0;
        for ch in channels {
            let x = ch.maximize_lagrangian_on(u_lam, ch.lo(), ch.hi())?;
            cost += ch.unit_cost * x;
            xs.push(x);
        }
        Ok((xs, cost))
    };

    let mut u_lo = 0.0_f64;
    let mut u_hi = 1.0_f64;
    let (mut xs_hi, mut cost_hi) = lagrangian_at(u_hi)?;
    for _ in 0..30 {
        if cost_hi <= total_budget {
            break;
        }
        u_lo = u_hi;
        u_hi *= 2.0;
        if !u_hi.is_finite() {
            break;
        }
        let (xs, c) = lagrangian_at(u_hi)?;
        xs_hi = xs;
        cost_hi = c;
    }
    if cost_hi <= total_budget {
        let mut xs_lo = unconstrained.clone();
        for _ in 0..90 {
            let mid = u_lo + 0.5 * (u_hi - u_lo);
            if mid == u_lo || mid == u_hi {
                break;
            }
            let (xs, c) = lagrangian_at(mid)?;
            if c <= total_budget {
                u_hi = mid;
                xs_hi = xs;
            } else {
                u_lo = mid;
                xs_lo = xs;
            }
            if (u_hi - u_lo) <= 1e-13 * (1.0 + u_hi) {
                break;
            }
        }
        consider(xs_hi.clone(), true)?;

        // Bridge any duality gap between xs_lo (just over budget) and xs_hi (just under budget).
        let mut sub_los = los.clone();
        let mut sub_his = his.clone();
        for i in 0..n {
            if let Some(x_inf) = channels[i].curve.inflection_point()
                && los[i] < x_inf
            {
                if xs_hi[i] >= x_inf {
                    sub_los[i] = x_inf.min(his[i]);
                } else if xs_hi[i] >= his[i] {
                    sub_los[i] = his[i];
                    sub_his[i] = his[i];
                } else {
                    sub_his[i] = los[i];
                }
            }
        }
        if let Some(kkt_hi) = solve_concave_kkt(channels, &sub_los, &sub_his, total_budget)? {
            consider(kkt_hi, true)?;
        }
        // Try activating each channel that jumped OFF between u_lo and u_hi one at a time,
        // keeping the top starts to polish rather than polishing O(n) starts in full.
        let mut top_jump_starts: Vec<(Vec<f64>, f64)> = Vec::new();
        for j in 0..n {
            if xs_lo[j] > los[j] && xs_hi[j] <= los[j] {
                let mut try_los = sub_los.clone();
                let mut try_his = sub_his.clone();
                if let Some(x_inf) = channels[j].curve.inflection_point() {
                    if x_inf >= his[j] {
                        try_los[j] = his[j];
                        try_his[j] = his[j];
                    } else {
                        try_los[j] = los[j].max(x_inf);
                        try_his[j] = his[j];
                    }
                    if let Some(xs) = solve_concave_kkt(channels, &try_los, &try_his, total_budget)?
                        && total_cost_of(channels, &xs) <= total_budget
                    {
                        let p = total_profit_of(channels, &xs);
                        consider(xs.clone(), false)?;
                        if top_jump_starts.len() < 4 {
                            top_jump_starts.push((xs, p));
                            top_jump_starts.sort_by(|a, b| b.1.total_cmp(&a.1));
                        } else if p > top_jump_starts[3].1 {
                            top_jump_starts[3] = (xs, p);
                            top_jump_starts.sort_by(|a, b| b.1.total_cmp(&a.1));
                        }
                    }
                }
            }
        }
        for (xs, _) in top_jump_starts {
            consider(xs, true)?;
        }
    }

    // 3c. Single-channel concentration starts (especially important when budget is tight).
    let slack = total_budget - min_cost;
    let mut top_single_starts: Vec<(Vec<f64>, f64)> = Vec::new();
    for i in 0..n {
        let mut cand = los.clone();
        let hi_i = (los[i] + slack / channels[i].unit_cost).min(his[i]);
        cand[i] = channels[i].maximize_lagrangian_on(0.0, los[i], hi_i)?;
        if total_cost_of(channels, &cand) <= total_budget {
            let p = total_profit_of(channels, &cand);
            consider(cand.clone(), false)?;
            if top_single_starts.len() < 3 {
                top_single_starts.push((cand, p));
                top_single_starts.sort_by(|a, b| b.1.total_cmp(&a.1));
            } else if p > top_single_starts[2].1 {
                top_single_starts[2] = (cand, p);
                top_single_starts.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
        }
    }
    for (cand, _) in top_single_starts {
        consider(cand, true)?;
    }

    // 3d. Greedy average-return-on-spend starts (for large portfolios where n > 10).
    if non_concave.len() > MAX_EXACT_S_SUBSETS {
        let mut scores: Vec<(usize, f64)> = (0..n)
            .map(|i| {
                let x_ref = unconstrained[i];
                let d_cost = channels[i].unit_cost * (x_ref - los[i]);
                let d_profit = channels[i].net_profit(x_ref) - channels[i].net_profit(los[i]);
                let score = if d_cost > 0.0 { d_profit / d_cost } else { 0.0 };
                (i, score)
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut active_los = los.clone();
        let mut active_his = his.clone();
        for &idx in &non_concave {
            active_his[idx] = los[idx];
        }
        let mut used = min_cost;
        for &(idx, score) in &scores {
            if score <= 0.0 {
                continue;
            }
            if let Some(x_inf) = channels[idx].curve.inflection_point()
                && los[idx] < x_inf
            {
                let on_lo = x_inf.min(his[idx]);
                let add_min = channels[idx].unit_cost * (on_lo - los[idx]);
                if used + add_min <= total_budget {
                    active_los[idx] = on_lo;
                    active_his[idx] = his[idx];
                    used += add_min;
                    if let Some(xs) =
                        solve_concave_kkt(channels, &active_los, &active_his, total_budget)?
                    {
                        consider(xs, false)?;
                    }
                }
            }
        }
        if let Some(xs) = solve_concave_kkt(channels, &active_los, &active_his, total_budget)? {
            consider(xs, true)?;
        }

        // Uniform slack start.
        let mut unif = los.clone();
        let per_ch = slack / (n as f64);
        for i in 0..n {
            unif[i] = (los[i] + per_ch / channels[i].unit_cost).min(his[i]);
        }
        consider(unif, true)?;
    }

    // Final polish of the overall winner.
    polish_candidate(channels, &mut best_xs, total_budget)?;
    enforce_budget_cap(channels, &mut best_xs, total_budget);
    build_result(channels, best_xs)
}
