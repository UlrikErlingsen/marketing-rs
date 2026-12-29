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

//! Sensitivity analysis for unmeasured confounding in observational studies.
//!
//! The E-value is the strength, on the risk-ratio scale, that an unmeasured confounder would need in its links with
//! the treatment and with the outcome, when both links are equally strong, to fully explain away an observed risk ratio
//! or to shift its confidence interval to include the null (`1.0`). It is not a minimum for each link: when it is above
//! 1, one can be weaker if the other is stronger. [`e_value_contour`] gives the pairs.
//!
//! # Sources
//!
//! - P. Ding and T. J. VanderWeele (2016), "Sensitivity Analysis Without Assumptions,"
//!   *Epidemiology* 27(3), 368–377, [DOI: 10.1097/EDE.0000000000000457](https://doi.org/10.1097/EDE.0000000000000457)
//!   (author manuscript `https://arxiv.org/pdf/1507.03984`: Section 2 Result 1, eq. (1), p. 7;
//!   Appendix 2.3 Proposition A.3, p. 35; Appendix 2.4 Proposition A.4, p. 36).
//! - T. J. VanderWeele and P. Ding (2017), "Sensitivity Analysis in Observational Research:
//!   Introducing the E-Value," *Annals of Internal Medicine* 167(4), 268–274,
//!   [DOI: 10.7326/M16-2607](https://doi.org/10.7326/M16-2607) (author manuscript: pp. 8–9,
//!   Box "Formula for the E-Value" and Table 1).

use crate::Error;

/// E-value sensitivity bound for an observed risk ratio point estimate.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EValuePoint {
    /// Observed risk ratio (`risk_ratio > 0`).
    pub risk_ratio: f64,
    /// Standardized risk ratio `R* >= 1` (`risk_ratio` if `>= 1`, `1 / risk_ratio` if `< 1`).
    pub effective_risk_ratio: f64,
    /// `true` when `risk_ratio < 1.0` (protective ratio inverted to `1 / risk_ratio`).
    pub is_protective: bool,
    /// E-value `R* + sqrt(R* * (R* - 1))`.
    pub e_value: f64,
}

/// E-value sensitivity bounds for an observed risk ratio and its confidence interval.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EValueResult {
    /// Observed risk ratio (`risk_ratio > 0`).
    pub risk_ratio: f64,
    /// Lower confidence interval bound (`0 < ci_lower <= risk_ratio`).
    pub ci_lower: f64,
    /// Upper confidence interval bound (`risk_ratio <= ci_upper`).
    pub ci_upper: f64,
    /// Standardized point risk ratio `R* >= 1`.
    pub effective_risk_ratio: f64,
    /// Standardized confidence limit nearest `1.0` (`1.0` when `ci_includes_null`).
    pub effective_ci_limit: f64,
    /// `true` when `risk_ratio < 1.0` (protective association).
    pub is_protective: bool,
    /// `true` when `ci_lower <= 1.0 && 1.0 <= ci_upper`.
    pub ci_includes_null: bool,
    /// E-value for the point estimate `risk_ratio`.
    pub point_e_value: f64,
    /// E-value for the confidence limit nearest `1.0` (`1.0` when `ci_includes_null`).
    pub ci_e_value: f64,
}

fn standardize_ratio(rr: f64) -> Result<(f64, bool), Error> {
    if !rr.is_finite() || rr <= 0.0 {
        return Err(Error::invalid(
            "Risk ratio must be finite and strictly positive (pass a ratio > 0, not a risk difference or log risk ratio).",
        ));
    }
    if rr < 1.0 {
        let inv = 1.0 / rr;
        if !inv.is_finite() {
            return Err(Error::out_of_range(
                "Inverted protective risk ratio `1 / RR` overflowed binary64.",
            ));
        }
        Ok((inv, true))
    } else {
        Ok((rr, false))
    }
}

fn compute_e_from_ge_one(r_star: f64) -> Result<f64, Error> {
    if !r_star.is_finite() || r_star < 1.0 {
        return Err(Error::out_of_range(
            "Standardized risk ratio must be finite and at least 1.0.",
        ));
    }
    if r_star == 1.0 {
        return Ok(1.0);
    }
    // Avoid intermediate `r_star * (r_star - 1.0)` overflow near `sqrt(f64::MAX)` (~1e154).
    let e = if r_star <= 1e150 {
        r_star + (r_star * (r_star - 1.0)).sqrt()
    } else {
        r_star * (1.0 + (1.0 - 1.0 / r_star).sqrt())
    };
    if !e.is_finite() {
        return Err(Error::out_of_range("E-value overflowed binary64."));
    }
    Ok(e)
}

fn compute_e_from_protective(rr: f64) -> Result<f64, Error> {
    if !rr.is_finite() || rr <= 0.0 || rr >= 1.0 {
        return Err(Error::out_of_range(
            "Protective risk ratio must be finite and strictly inside (0, 1).",
        ));
    }
    // Exact identity for R* = 1 / rr > 1:
    //   R* + sqrt(R* * (R* - 1)) = (1 + sqrt(1 - rr)) / rr.
    // Subtracting `1.0 - rr` directly is exact near `1.0` by Sterbenz's lemma and avoids
    // 1-ULP rounding loss in `1.0 / rr` inflating `sqrt(R* * (R* - 1))` by up to sqrt(2).
    let e = (1.0 + (1.0 - rr).sqrt()) / rr;
    if !e.is_finite() {
        return Err(Error::out_of_range("E-value overflowed binary64."));
    }
    Ok(e)
}

/// Computes the E-value for an observed risk ratio point estimate.
///
/// For harmful/increasing risk ratios (`RR >= 1`), evaluates `E = RR + sqrt(RR * (RR - 1))`.
/// For protective risk ratios (`0 < RR < 1`), inverts `R* = 1 / RR` per Ding and VanderWeele
/// (2016), Proposition A.4, and evaluates `E = R* + sqrt(R* * (R* - 1)) = (1 + sqrt(1 - RR)) / RR`.
/// At the null `RR = 1.0`, `E = 1.0`.
///
/// Both links of a confounder need this strength only when they are equal. Away from the null, a weaker one is
/// enough next to a stronger one (see [`e_value_contour`]).
///
/// Note that this quantifies unmeasured confounding on the risk-ratio scale and does not establish
/// causality or address measurement error or selection bias.
///
/// # Units
///
/// - `risk_ratio`: strictly positive dimensionless risk ratio (`1.0` = null).
/// - Returned `effective_risk_ratio` and `e_value`: dimensionless risk-ratio scale (`>= 1.0`).
///
/// # Limits
///
/// `O(1)` scalar operation with no heap allocation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `risk_ratio` is non-finite
///   or `<= 0.0`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): `1 / risk_ratio` or the resulting
///   E-value overflows `binary64`.
///
/// # Source
///
/// P. Ding and T. J. VanderWeele (2016), *Epidemiology* 27(3), 368–377 (author manuscript:
/// Result 1, eq. (1), p. 7; Props. A.3–A.4, pp. 35–36); T. J. VanderWeele and P. Ding (2017),
/// *Annals of Internal Medicine* 167(4), 268–274 (author manuscript: pp. 8–9).
///
/// # Examples
///
/// ```
/// use marketing::sensitivity::e_value_risk_ratio;
///
/// let harmful = e_value_risk_ratio(2.0)?;
/// assert!(!harmful.is_protective);
/// assert!((harmful.e_value - (2.0 + 2.0_f64.sqrt())).abs() < 1e-12);
///
/// let protective = e_value_risk_ratio(15.0 / 64.0)?;
/// assert!(protective.is_protective);
/// assert!((protective.e_value - 8.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn e_value_risk_ratio(risk_ratio: f64) -> Result<EValuePoint, Error> {
    let (effective_risk_ratio, is_protective) = standardize_ratio(risk_ratio)?;
    let e_value = if is_protective {
        compute_e_from_protective(risk_ratio)?
    } else {
        compute_e_from_ge_one(effective_risk_ratio)?
    };
    Ok(EValuePoint {
        risk_ratio,
        effective_risk_ratio,
        is_protective,
        e_value,
    })
}

/// Named inputs for [`e_value_risk_ratio_ci`].
///
/// Naming `risk_ratio`, `ci_lower`, and `ci_upper` guards against swapping the point estimate and
/// confidence bounds at the call site.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EValueCiInput {
    /// Observed point-estimate risk ratio (`> 0.0`, between `ci_lower` and `ci_upper`).
    pub risk_ratio: f64,
    /// Lower confidence limit on the risk-ratio scale (`0 < ci_lower <= risk_ratio`).
    pub ci_lower: f64,
    /// Upper confidence limit on the risk-ratio scale (`risk_ratio <= ci_upper`).
    pub ci_upper: f64,
}

/// Computes E-values for an observed risk ratio and its confidence limit nearest `1.0`.
///
/// Requires `0 < ci_lower <= risk_ratio <= ci_upper` (all finite). Following VanderWeele and
/// Ding (2017):
///
/// - If `ci_lower <= 1.0 <= ci_upper` (the interval includes the null), `ci_e_value = 1.0`.
/// - If `risk_ratio > 1.0` and `ci_lower > 1.0`, `ci_e_value` applies the E-value formula to
///   `ci_lower`.
/// - If `risk_ratio < 1.0` and `ci_upper < 1.0`, `ci_e_value` applies the E-value formula to
///   `1.0 / ci_upper`.
///
/// # Units
///
/// - `risk_ratio`, `ci_lower`, and `ci_upper`: strictly positive dimensionless risk ratios.
/// - Returned `effective_risk_ratio`, `effective_ci_limit`, `point_e_value`, and `ci_e_value`:
///   dimensionless risk-ratio scale (`>= 1.0`).
///
/// # Limits
///
/// `O(1)` scalar operation with no heap allocation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): any input is non-finite or
///   `<= 0.0`, or the ordering `ci_lower <= risk_ratio <= ci_upper` is violated.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): an inverted ratio or E-value
///   overflows `binary64`.
///
/// # Source
///
/// T. J. VanderWeele and P. Ding (2017), "Sensitivity Analysis in Observational Research:
/// Introducing the E-Value," *Annals of Internal Medicine* 167(4), 268–274 (author manuscript:
/// pp. 8–9 and Table 1); P. Ding and T. J. VanderWeele (2016), *Epidemiology* 27(3), 368–377
/// (author manuscript: Props. A.3–A.4).
///
/// # Examples
///
/// ```
/// use marketing::sensitivity::{EValueCiInput, e_value_risk_ratio_ci};
///
/// let protective = e_value_risk_ratio_ci(&EValueCiInput {
///     risk_ratio: 15.0 / 64.0,
///     ci_lower: 1.0 / 8.0,
///     ci_upper: 7.0 / 16.0,
/// })?;
/// assert!(!protective.ci_includes_null);
/// assert!((protective.point_e_value - 8.0).abs() < 1e-12);
/// assert!((protective.ci_e_value - 4.0).abs() < 1e-12);
///
/// let spans_null = e_value_risk_ratio_ci(&EValueCiInput {
///     risk_ratio: 1.8,
///     ci_lower: 0.95,
///     ci_upper: 3.4,
/// })?;
/// assert!(spans_null.ci_includes_null);
/// assert_eq!(spans_null.ci_e_value, 1.0);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Passing three positional numbers (which would allow swapping the point estimate and bounds)
/// is rejected at compile time:
///
/// ```compile_fail
/// use marketing::sensitivity::e_value_risk_ratio_ci;
///
/// let _ = e_value_risk_ratio_ci(1.0 / 8.0, 15.0 / 64.0, 7.0 / 16.0);
/// ```
pub fn e_value_risk_ratio_ci(input: &EValueCiInput) -> Result<EValueResult, Error> {
    let EValueCiInput {
        risk_ratio,
        ci_lower,
        ci_upper,
    } = *input;
    if !ci_lower.is_finite() || !ci_upper.is_finite() || ci_lower <= 0.0 || ci_upper <= 0.0 {
        return Err(Error::invalid(
            "Confidence interval bounds must be finite and strictly positive.",
        ));
    }
    let (effective_risk_ratio, is_protective) = standardize_ratio(risk_ratio)?;
    if ci_lower > risk_ratio || risk_ratio > ci_upper {
        return Err(Error::invalid(
            "Observed risk ratio and confidence interval must satisfy ci_lower <= risk_ratio <= ci_upper.",
        ));
    }

    let point_e_value = if is_protective {
        compute_e_from_protective(risk_ratio)?
    } else {
        compute_e_from_ge_one(effective_risk_ratio)?
    };
    let ci_includes_null = ci_lower <= 1.0 && 1.0 <= ci_upper;
    let (effective_ci_limit, ci_e_value) = if ci_includes_null {
        (1.0, 1.0)
    } else if !is_protective {
        (ci_lower, compute_e_from_ge_one(ci_lower)?)
    } else {
        let inv_upper = 1.0 / ci_upper;
        if !inv_upper.is_finite() {
            return Err(Error::out_of_range(
                "Inverted upper confidence bound `1 / ci_upper` overflowed binary64.",
            ));
        }
        (inv_upper, compute_e_from_protective(ci_upper)?)
    };

    Ok(EValueResult {
        risk_ratio,
        ci_lower,
        ci_upper,
        effective_risk_ratio,
        effective_ci_limit,
        is_protective,
        ci_includes_null,
        point_e_value,
        ci_e_value,
    })
}

/// Maximum number of contour points admitted by [`e_value_contour`] and [`e_value_contour_curve`].
pub const MAX_CONTOUR_POINTS: usize = 100_000;

/// One point on the Ding–VanderWeele confounding-bias contour where the bounding factor equals
/// the standardized observed risk ratio `R*`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EValueContourPoint {
    /// Confounder–outcome risk ratio `RR_UD >= 1` (dimensionless risk ratio).
    pub rr_ud: f64,
    /// Minimum exposure–confounder risk ratio `RR_EU >= 1` required to explain away `R*`.
    pub rr_eu: f64,
    /// Resulting Ding–VanderWeele bounding factor `B(RR_EU, RR_UD)` (equals `R*` up to rounding).
    pub bias_factor: f64,
}

/// Two-dimensional Ding–VanderWeele `(RR_UD, RR_EU)` confounding-bias contour for an observed
/// risk ratio (Ding and VanderWeele 2016, Result 1 eq. 1; VanderWeele and Ding 2017, Figure 1).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EValueContour {
    /// Observed risk ratio (`risk_ratio > 0`).
    pub risk_ratio: f64,
    /// Standardized risk ratio `R* >= 1` (`risk_ratio` if `>= 1`, `1 / risk_ratio` if `< 1`).
    pub effective_risk_ratio: f64,
    /// `true` when `risk_ratio < 1.0`.
    pub is_protective: bool,
    /// Symmetric E-value `E` where the contour intersects the diagonal `RR_EU = RR_UD = E`.
    pub e_value: f64,
    /// Horizontal and vertical asymptote value `R*` approached by the contour as the other axis
    /// grows without bound.
    pub asymptote: f64,
    /// Contour points `(rr_ud, rr_eu, bias_factor)` in input/grid order.
    pub points: Vec<EValueContourPoint>,
}

/// Evaluates the Ding and VanderWeele (2016, Result 1, eq. 1) unmeasured-confounding bounding
/// factor `B = (RR_EU * RR_UD) / (RR_EU + RR_UD - 1)` for `RR_EU >= 1` and `RR_UD >= 1`.
///
/// The bounding factor gives the maximum multiplicative bias that an unmeasured confounder
/// with exposure–confounder risk ratio `RR_EU` and confounder–outcome risk ratio `RR_UD` can
/// induce on the observed risk ratio. Both arguments and the returned factor are dimensionless
/// risk ratios `>= 1.0`.
///
/// # Units
///
/// - `rr_eu`, `rr_ud`, and return value: dimensionless risk ratios `>= 1.0`.
///
/// # Limits
///
/// `O(1)` scalar operation with no heap allocation.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): `rr_eu` or `rr_ud` is
///   non-finite or strictly less than `1.0`.
///
/// # Source
///
/// P. Ding and T. J. VanderWeele (2016), "Sensitivity Analysis Without Assumptions,"
/// *Epidemiology* 27(3), 368–377 (author manuscript `https://arxiv.org/pdf/1507.03984`:
/// Section 2 Result 1, eq. (1), p. 7).
///
/// ```
/// use marketing::sensitivity::confounding_bias_factor;
///
/// // Equal strengths give a bias factor of x² / (2x - 1).
/// let b = confounding_bias_factor(3.7313, 3.7313)?;
/// assert!((b - 2.154_334_120_942_036).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn confounding_bias_factor(rr_eu: f64, rr_ud: f64) -> Result<f64, Error> {
    if !rr_eu.is_finite() || !rr_ud.is_finite() || rr_eu < 1.0 || rr_ud < 1.0 {
        return Err(Error::invalid(
            "Confounder risk ratios rr_eu and rr_ud must be finite and at least 1.0.",
        ));
    }
    // Rewrite a * b / (a + b - 1) = a / (1 + (a - 1) / b) with a = min <= b = max
    // so intermediate products never overflow even near f64::MAX.
    let (a, b) = if rr_eu <= rr_ud {
        (rr_eu, rr_ud)
    } else {
        (rr_ud, rr_eu)
    };
    Ok(a / (1.0 + (a - 1.0) / b))
}

fn contour_rr_eu(r_star: f64, rr_ud: f64) -> Result<f64, Error> {
    if r_star == 1.0 {
        return Ok(1.0);
    }
    let denom = rr_ud - r_star;
    if denom <= 0.0 {
        return Err(Error::invalid(
            "Each rr_ud grid point must strictly exceed the standardized risk ratio R*.",
        ));
    }
    // Exact identity: R* * (u - 1) / (u - R*) = R* + (R* / (u - R*)) * (R* - 1),
    // avoiding overflow of R* * (u - 1) when u is very large.
    let excess = if r_star <= 1e150 && rr_ud <= 1e150 {
        (r_star * (r_star - 1.0)) / denom
    } else {
        (r_star / denom) * (r_star - 1.0)
    };
    let rr_eu = r_star + excess;
    if !rr_eu.is_finite() {
        return Err(Error::out_of_range(
            "Contour exposure-confounder risk ratio overflowed binary64.",
        ));
    }
    Ok(rr_eu)
}

/// Evaluates the Ding–VanderWeele `(RR_UD, RR_EU)` confounding-bias contour at caller-supplied
/// `rr_ud_grid` coordinates for an observed risk ratio `risk_ratio`.
///
/// Letting `R* = max(risk_ratio, 1 / risk_ratio)`, every point on the contour satisfies
/// `B(RR_EU, RR_UD) = R*`, i.e., `RR_EU = R* * (RR_UD - 1) / (RR_UD - R*)` for `RR_UD > R*`
/// (and `RR_EU = 1.0` for all `RR_UD >= 1.0` at the null `R* = 1.0`). All values are
/// dimensionless risk ratios `>= 1.0`.
///
/// # Units
///
/// - `risk_ratio`, `rr_ud_grid`, and all returned contour values: dimensionless risk ratios.
///
/// # Limits
///
/// At most [`MAX_CONTOUR_POINTS`] (`100,000`) grid coordinates.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): non-finite or non-positive
///   `risk_ratio`, empty `rr_ud_grid`, any non-finite grid coordinate, `rr_ud < 1.0` when
///   `R* == 1.0`, or `rr_ud <= R*` when `R* > 1.0`.
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `rr_ud_grid.len()` exceeds
///   [`MAX_CONTOUR_POINTS`].
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): inverted protective ratio, E-value,
///   or `RR_EU` overflows `binary64`.
///
/// # Source
///
/// P. Ding and T. J. VanderWeele (2016), *Epidemiology* 27(3), 368–377 (Result 1, eq. 1, p. 7);
/// T. J. VanderWeele and P. Ding (2017), *Annals of Internal Medicine* 167(4), 268–274 (Figure 1).
///
/// ```
/// use marketing::sensitivity::e_value_contour;
///
/// // Sample on each side of the point where both strengths equal the E-value.
/// let contour = e_value_contour(1.937, &[2.749, 3.284_207_853_302_526, 4.631])?;
/// assert!((contour.points[0].rr_eu - 4.172_183_497_536_945).abs() < 1e-12);
/// assert!((contour.points[1].rr_eu - contour.e_value).abs() < 1e-11);
/// assert!((contour.points[2].rr_eu - 2.610_707_869_339_272_2).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
pub fn e_value_contour(risk_ratio: f64, rr_ud_grid: &[f64]) -> Result<EValueContour, Error> {
    let pt = e_value_risk_ratio(risk_ratio)?;
    if rr_ud_grid.is_empty() {
        return Err(Error::invalid("Contour grid rr_ud_grid must not be empty."));
    }
    if rr_ud_grid.len() > MAX_CONTOUR_POINTS {
        return Err(Error::work_limit(
            "Contour grid length exceeds MAX_CONTOUR_POINTS.",
        ));
    }
    let mut points = Vec::new();
    points
        .try_reserve_exact(rr_ud_grid.len())
        .map_err(|_| Error::work_limit("Failed to reserve memory for E-value contour points."))?;
    let r_star = pt.effective_risk_ratio;
    for &u in rr_ud_grid {
        if !u.is_finite() {
            return Err(Error::invalid("All rr_ud grid coordinates must be finite."));
        }
        if r_star == 1.0 {
            if u < 1.0 {
                return Err(Error::invalid(
                    "All rr_ud grid coordinates must be at least 1.0.",
                ));
            }
            points.push(EValueContourPoint {
                rr_ud: u,
                rr_eu: 1.0,
                bias_factor: 1.0,
            });
        } else {
            let rr_eu = contour_rr_eu(r_star, u)?;
            let bias_factor = confounding_bias_factor(rr_eu, u)?;
            points.push(EValueContourPoint {
                rr_ud: u,
                rr_eu,
                bias_factor,
            });
        }
    }
    Ok(EValueContour {
        risk_ratio: pt.risk_ratio,
        effective_risk_ratio: r_star,
        is_protective: pt.is_protective,
        e_value: pt.e_value,
        asymptote: r_star,
        points,
    })
}

/// Named inputs for [`e_value_contour_curve`].
///
/// Naming `risk_ratio` and `max_rr_ud` guards against swapping the observed risk ratio and the
/// plot axis upper limit at the call site.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EValueContourCurveInput {
    /// Observed risk ratio (`> 0.0`; protective ratios `< 1.0` are standardized to `1 / RR`).
    pub risk_ratio: f64,
    /// Upper plot bound for `RR_UD` (must exceed the standardized risk ratio `R*`).
    pub max_rr_ud: f64,
    /// Number of curve points to generate (`2 <= n_points <= MAX_CONTOUR_POINTS`).
    pub n_points: usize,
}

/// Generates a smooth `n_points` Ding–VanderWeele `(RR_UD, RR_EU)` confounding-bias contour
/// with `RR_UD` in `[R*, max_rr_ud]` for plotting (VanderWeele and Ding 2017, Figure 1).
///
/// When `max_rr_ud > e_value` and `R* > 1.0`, the left endpoint is placed at the symmetric
/// boundary `rr_ud_min = R* * (max_rr_ud - 1) / (max_rr_ud - R*)` where `RR_EU = max_rr_ud`, so
/// every returned point lies inside `[R*, max_rr_ud] x [R*, max_rr_ud]`. When
/// `max_rr_ud <= e_value`, up to rounding, the grid starts 5% of the way from `R*` to `max_rr_ud`, and `RR_EU` can
/// exceed `max_rr_ud`. In both cases the excess of `RR_UD` over the asymptote `R*` is log-spaced.
/// At the null `R* = 1.0` the grid is evenly spaced and `RR_EU = 1.0`.
///
/// # Units
///
/// - `risk_ratio`, `max_rr_ud`, and all returned contour coordinates: dimensionless risk ratios;
///   `n_points`: integer point count (`>= 2`).
///
/// # Limits
///
/// At most [`MAX_CONTOUR_POINTS`] (`100,000`) generated contour points.
///
/// # Errors
///
/// - [`ErrorKind::InvalidInput`](crate::ErrorKind::InvalidInput): invalid `risk_ratio`,
///   `n_points < 2`, or `max_rr_ud` non-finite or `<= effective_risk_ratio` (or `<= 1.0` at null).
/// - [`ErrorKind::WorkLimit`](crate::ErrorKind::WorkLimit): `n_points > MAX_CONTOUR_POINTS`.
/// - [`ErrorKind::OutOfRange`](crate::ErrorKind::OutOfRange): arithmetic overflow in `binary64`,
///   or `max_rr_ud` so close to `R*`, or so far above it beside the distance from `R*` to 1, that the grid
///   cannot be formed.
///
/// # Source
///
/// P. Ding and T. J. VanderWeele (2016), *Epidemiology* 27(3), 368–377 (Result 1, eq. 1, p. 7);
/// T. J. VanderWeele and P. Ding (2017), *Annals of Internal Medicine* 167(4), 268–274 (Figure 1).
///
/// # Examples
///
/// ```
/// use marketing::sensitivity::{EValueContourCurveInput, e_value_contour_curve};
///
/// let curve = e_value_contour_curve(&EValueContourCurveInput {
///     risk_ratio: 2.0,
///     max_rr_ud: 10.0,
///     n_points: 25,
/// })?;
/// assert_eq!(curve.points.len(), 25);
/// assert!((curve.points.first().unwrap().rr_eu - 10.0).abs() < 1e-11);
/// assert!((curve.points.last().unwrap().rr_ud - 10.0).abs() < 1e-12);
/// # Ok::<(), marketing::Error>(())
/// ```
///
/// Positional arguments (which would allow swapping `risk_ratio` and `max_rr_ud`) are rejected at
/// compile time:
///
/// ```compile_fail
/// use marketing::sensitivity::e_value_contour_curve;
///
/// let _ = e_value_contour_curve(10.0, 2.0, 25);
/// ```
pub fn e_value_contour_curve(input: &EValueContourCurveInput) -> Result<EValueContour, Error> {
    let EValueContourCurveInput {
        risk_ratio,
        max_rr_ud,
        n_points,
    } = *input;
    let pt = e_value_risk_ratio(risk_ratio)?;
    if n_points < 2 {
        return Err(Error::invalid(
            "Contour curve requires at least 2 points (n_points >= 2).",
        ));
    }
    if n_points > MAX_CONTOUR_POINTS {
        return Err(Error::work_limit(
            "Contour curve n_points exceeds MAX_CONTOUR_POINTS.",
        ));
    }
    let r_star = pt.effective_risk_ratio;
    if !max_rr_ud.is_finite() || max_rr_ud <= r_star {
        return Err(Error::invalid(
            "max_rr_ud must be finite and strictly greater than the standardized risk ratio R*.",
        ));
    }
    let mut grid = Vec::new();
    grid.try_reserve_exact(n_points)
        .map_err(|_| Error::work_limit("Failed to reserve memory for E-value contour grid."))?;
    let denom = (n_points - 1) as f64;
    // Whether the first point is the last one with its two coordinates exchanged.
    let mut mirrored = false;
    if r_star == 1.0 {
        let span = max_rr_ud - 1.0;
        for i in 0..n_points {
            let t = (i as f64) / denom;
            let u = if i + 1 == n_points {
                max_rr_ud
            } else {
                1.0 + t * span
            };
            grid.push(u);
        }
    } else {
        // At the E-value itself the boundary point is `max_rr_ud`, and the curve would be one point.
        mirrored = max_rr_ud > pt.e_value * (1.0 + 8.0 * f64::EPSILON);
        let u_min = if mirrored {
            contour_rr_eu(r_star, max_rr_ud)?
        } else {
            r_star + 0.05 * (max_rr_ud - r_star)
        };
        let d_min = u_min - r_star;
        let d_max = max_rr_ud - r_star;
        if d_min <= 0.0 || d_max <= d_min || !d_min.is_finite() || !d_max.is_finite() {
            return Err(Error::out_of_range(
                "Contour grid range underflowed or overflowed binary64.",
            ));
        }
        let log_min = d_min.ln();
        let log_max = d_max.ln();
        for i in 0..n_points {
            let u = if i == 0 {
                u_min
            } else if i + 1 == n_points {
                max_rr_ud
            } else {
                let t = (i as f64) / denom;
                let u_cand = r_star + (log_min + t * (log_max - log_min)).exp();
                u_cand.clamp(u_min, max_rr_ud)
            };
            grid.push(u);
        }
    }
    let mut contour = e_value_contour(risk_ratio, &grid)?;
    if mirrored {
        // Close to `R*` the other coordinate comes from a tiny distance that is itself rounded.
        for point in &mut contour.points {
            point.rr_eu = point.rr_eu.min(max_rr_ud);
        }
        let last = contour.points[n_points - 1];
        contour.points[0] = EValueContourPoint {
            rr_ud: last.rr_eu,
            rr_eu: last.rr_ud,
            ..last
        };
    }
    Ok(contour)
}
