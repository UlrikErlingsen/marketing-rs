//! The scaled exponential integral `F(r, z) = exp(z) * E_r(z)`, with a bound on its error.
//!
//! `E_r(z)` is the integral of `exp(-z x) x^(-r)` over `x > 1`. Equivalent forms:
//! `F = integral of exp(-z v) (1 + v)^(-r)` over `v > 0` (DLMF 8.19.3 with `x = 1 + v`), `F = z^(r - 1) U(r, r, z)`
//! with the confluent hypergeometric function `U` (DLMF 8.19.16), and `F = E[1 / (z + S)]` for `S` gamma with shape `r`
//! and scale one (from DLMF 8.19.4 with `s = z t`), so `1 / (z + r) <= F <= 1 / z` (derived here by Jensen's inequality
//! for `S >= 0`). The scaled function `z exp(z) E_r(z) = z F` lies between 0 and 1. This
//! module returns `F` rather than `z F`, because `z F` falls below the normal range when `z / r < 2^-1022`
//! while `F` stays normal on the whole admitted range.
//!
//! Error bounds below are derived here for this implementation.
//!
//! Discounted lifetimes and discounted purchase counts reduce to this function: with a continuous discount
//! rate `delta` and a gamma-distributed rate with shape `r` and rate parameter `s` (scale `1 / s`), the present
//! value of one unit per unit of time over an exponential lifetime is `s F(r, delta s)`.
//!
//! The formulas are the standard ones in a handbook, not a journal article: F. W. J. Olver, A. B. Olde Daalhuis,
//! D. W. Lozier, B. I. Schneider, R. F. Boisvert, C. W. Clark, B. R. Miller, B. V. Saunders, H. S. Cohl and
//! M. A. McClain, eds., *NIST Digital Library of Mathematical Functions*, <https://dlmf.nist.gov/>, Release 1.2.8
//! of 2026-09-15. Section 8.19 gives the continued fraction, equation 8.19.17; the series for `r` not an
//! integer, 8.19.10; the series for integer `r`, 8.19.8; and the relation to `U`, 8.19.16. Section 5.7 gives
//! the series of `ln Gamma(1 + x)`, equation 5.7.3.
//!
//! Two methods, each with a bound on its rounding and truncation error; the bounds assume that the platform's
//! `ln`, `exp`, `ln_1p` and `exp_m1` are within one unit in the last place.
//!
//! - When `z >= 1` or `r >= 2000`: the continued fraction (8.19.17)
//!   `F = 1/(z + r/(1 + 1/(z + (r + 1)/(1 + 2/(z + ...)))))`. All its elements are positive, so the value lies
//!   between any two consecutive truncations. Evaluating a truncation from the innermost level outward passes a
//!   relative error in the tail through each level without growth and adds that level's roundings: at most three,
//!   1.5 `f64::EPSILON`, at an even level and two, one `f64::EPSILON`, at an odd level. The bound budgets
//!   1.5 `f64::EPSILON` per level. Truncations of 16, 32, ..., 1024 levels are tried; the first whose distance to
//!   the truncation one level shorter is at most one `f64::EPSILON` per level is returned, with a bound of that
//!   distance plus three times the rounding budget. In the admitted range no input needs more than 512 levels,
//!   where the bound is below `7e-13`.
//! - When `z < 1` and `r < 2000`: the power series of `E_r(z)` about zero, (8.19.10) and, at integer `r`, (8.19.8).
//!   With `n` the integer nearest to `r`, the two terms that are infinite at `r = n` are combined into one term
//!   computed with `exp_m1`, so that `r` at and next to an integer loses nothing. `ln Gamma(1 + e)` for
//!   `|e| <= 1/2` comes from its series (5.7.3), whose coefficients are `zeta(k) - 1`.
//!
//! [`evaluate`] admits `0 < r <= 2^1000` and `2^-1000 <= z <= 2^1000`; any positive `r` up to that limit is
//! admitted, a subnormal one included. The rounding bounds of both methods are derived for intermediate values in
//! the normal range, where each rounding error is relative. A very small `r` can make an intermediate value
//! subnormal, and the rounding error of a subnormal value is absolute: with a subnormal `r`, the outermost (first)
//! partial quotient `r / (1 + tail)` of the continued fraction, the one evaluated last, is subnormal; on the series
//! route the product `r * ln z` can be subnormal when `r` is below `2^-969`, about `2e-292`, and `z` is just below one.
//! For a shape below about `2e-292` the bounds are therefore not derived. The smallest shape in the
//! exponential-gamma answer key is `1e-12`. [`evaluate`] refuses when the bound exceeds [`TOLERANCE`] less four
//! units of `f64::EPSILON`, so that a caller may add up to four `f64::EPSILON` of its own rounding and stay within
//! `TOLERANCE`.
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

/// Largest relative error bound of an accepted value, after a caller's own rounding. See the module documentation.
pub(crate) const TOLERANCE: f64 = 1e-12;
const EPS: f64 = f64::EPSILON;
/// 2^-1000 and 2^1000, exact powers of two.
pub(crate) const SMALLEST_Z: f64 = f64::from_bits(0x0170_0000_0000_0000);
pub(crate) const LARGEST_Z: f64 = f64::from_bits(0x7e70_0000_0000_0000);

/// `F(r, z)` and a bound on its relative error.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Scaled {
    /// `exp(z) * E_r(z)`.
    pub value: f64,
    /// Bound on the relative error of `value`, at most `TOLERANCE - 4 * f64::EPSILON`.
    pub bound: f64,
}

/// `F(r, z) = exp(z) * E_r(z)` within its error bound, or an error.
///
/// Returns `exp(z) * E_r(z)`, not `z * exp(z) * E_r(z)` and not `U(r, r, z) = z^(1 - r) * exp(z) * E_r(z)`; a
/// caller forms either from this value, for example in logarithms. Admitted: `0 < r <= 2^1000` and
/// `2^-1000 <= z <= 2^1000`; anything else is an error. The returned `bound` is a bound on the relative error of
/// `value` for the given binary64 `r` and `z`, and is at most `TOLERANCE - 4 * f64::EPSILON`. A caller may add up
/// to four roundings of at most `f64::EPSILON` each, including the effect of rounding in its own `z`, whose
/// relative condition number in `F` is at most one, and its result stays within `TOLERANCE`.
///
/// Warning for a caller that forms `U(s, s, z) = z^(1 - s) * exp(z) * E_s(z)` from this value: the relative
/// condition number of `U` with respect to `z` is up to `|1 - s| + 1`, not one, so a relative error in its own `z`
/// is amplified by that factor and must be counted in its budget.
pub(crate) fn evaluate(r: f64, z: f64) -> Result<Scaled, crate::Error> {
    if !(r > 0. && r <= LARGEST_Z && (SMALLEST_Z..=LARGEST_Z).contains(&z)) {
        return Err(crate::Error::out_of_range(
            "The discounted value needs a shape between 0 and 2^1000 and z between 2^-1000 and 2^1000.",
        ));
    }
    admit(scaled_exponential_integral(r, z))
}

/// Accepts a value only when its bound leaves the caller four `f64::EPSILON` within `TOLERANCE`.
fn admit(result: Option<(f64, f64)>) -> Result<Scaled, crate::Error> {
    match result {
        Some((value, bound)) if bound + 4. * EPS <= TOLERANCE => Ok(Scaled { value, bound }),
        _ => Err(crate::Error::precision(
            "The discounted value could not be bounded within its tolerance.",
        )),
    }
}

/// Below this shape and below z = 1 the series answers; elsewhere the continued fraction does.
const SERIES_SHAPE: f64 = 2000.;
/// `F = exp(z) * E_r(z)` with a bound on its relative error, without the admission checks of [`evaluate`].
fn scaled_exponential_integral(r: f64, z: f64) -> Option<(f64, f64)> {
    if z < 1. && r < SERIES_SHAPE {
        let (e, error) = series(r, z)?;
        let f = z.exp() * e;
        let bound = error / e + 2. * EPS;
        (f.is_normal() && e > 0.).then_some((f, bound))
    } else {
        continued_fraction(r, z)
    }
}

/// One truncation of `1/(z + r/(1 + 1/(z + (r+1)/(1 + 2/(z + ...)))))` with `levels` partial fractions,
/// evaluated from the innermost level outward. Every quantity is positive, so a relative error in the tail passes
/// through a level without growth, and each level adds its own roundings, each at most `EPS / 2`: an even level
/// rounds the coefficient `r + j - 1`, the sum and the quotient, at most 1.5 EPS; an odd level, whose coefficient
/// `j` is exact, rounds the sum and the quotient, at most one EPS.
fn truncation(r: f64, z: f64, levels: u32) -> f64 {
    let mut tail = 0.;
    for k in (2..=levels).rev() {
        let j = f64::from(k / 2);
        tail = if k % 2 == 0 {
            (r + (j - 1.)) / (1. + tail)
        } else {
            j / (z + tail)
        };
    }
    1. / (z + tail)
}
/// Rounding budget of one truncation, per level, relative: 1.5 EPS, the largest that one level can add.
pub(crate) const LEVEL_ROUNDING: f64 = 1.5 * EPS;
fn continued_fraction(r: f64, z: f64) -> Option<(f64, f64)> {
    let mut levels = 16;
    while levels <= 1024 {
        let f = truncation(r, z, levels);
        let shorter = truncation(r, z, levels - 1);
        let width = (f - shorter).abs();
        if !f.is_normal() || !shorter.is_normal() {
            return None;
        }
        // The value lies between the exact truncations of `levels` and `levels - 1` partial fractions, and each
        // computed truncation is within `rounding` of its exact value. Stop once the distance between the two is
        // at most one EPS per level, below the rounding scale; the bound then counts the distance and three times
        // the rounding: twice to reach the exact truncations, once from the returned value to its exact one.
        let rounding = f64::from(levels) * LEVEL_ROUNDING * f;
        if width <= f64::from(levels) * EPS * f {
            return Some((f, (width + 3. * rounding) / f));
        }
        levels *= 2;
    }
    None
}

const EULER_GAMMA: f64 = 0.5772156649015329;
/// zeta(k) - 1 for k = 2, ..., 40.
const ZETA_MINUS_ONE: [f64; 39] = [
    0.6449340668482264,
    0.2020569031595943,
    0.08232323371113819,
    0.03692775514336993,
    0.01734306198444914,
    0.008349277381922827,
    0.00407735619794434,
    0.0020083928260822143,
    0.0009945751278180853,
    0.0004941886041194645,
    0.0002460865533080483,
    0.00012271334757848915,
    6.124813505870483e-5,
    3.058823630702049e-5,
    1.528225940865187e-5,
    7.637197637899763e-6,
    3.81729326499984e-06,
    1.908212716553939e-6,
    9.539620338727962e-7,
    4.769329867878064e-7,
    2.38450502727733e-07,
    1.1921992596531106e-7,
    5.960818905125948e-8,
    2.980350351465228e-8,
    1.4901554828365043e-8,
    7.45071178983543e-09,
    3.725334024788457e-9,
    1.862659723513049e-9,
    9.313274324196682e-10,
    4.656629065033784e-10,
    2.3283118336765053e-10,
    1.164155017270052e-10,
    5.820772087902701e-11,
    2.9103850444971e-11,
    1.4551921891041985e-11,
    7.275959835057482e-12,
    3.637979547378651e-12,
    1.818989650307066e-12,
    9.094947840263888e-13,
];
/// `ln_1p(x) / x`, with its limit 1 at zero.
fn log_ratio(x: f64) -> f64 {
    if x == 0. { 1. } else { x.ln_1p() / x }
}
/// `ln Gamma(1 + x) / x` for `|x| <= 1/2`, with its limit `-EULER_GAMMA` at zero, from
/// `ln Gamma(1 + x) = -ln(1 + x) + (1 - EULER_GAMMA) x + sum over k >= 2 of (-1)^k (zeta(k) - 1) x^k / k`.
/// The omitted terms are below 2^-80. Absolute error at most 4 EPS.
fn log_gamma_ratio(x: f64) -> f64 {
    let mut sum = 0.;
    for (i, c) in ZETA_MINUS_ONE.iter().enumerate().rev() {
        let k = (i + 2) as f64;
        let sign = if i % 2 == 0 { 1. } else { -1. };
        sum = sum * x + sign * c / k;
    }
    // sum is now the series divided by x: terms c_k x^(k-1) / k with alternating signs.
    -log_ratio(x) + (1. - EULER_GAMMA) + x * sum
}
/// The power series of `E_r(z)` about zero for `z < 1`, with a bound on its absolute error.
fn series(r: f64, z: f64) -> Option<(f64, f64)> {
    let n = r.round();
    let epsilon = n - r; // exact: r lies in [n/2, 2n] when n >= 1, and epsilon = -r when n = 0
    let log_z = z.ln();
    let (head, head_error, m) = if n == 0. {
        // E_r(z) = Gamma(1 - r) z^(r - 1) - sum_k (-z)^k / (k! (k + 1 - r)).
        let arg = epsilon * log_gamma_ratio(epsilon) + r * log_z;
        let arg_error = 4. * EPS * epsilon.abs() + 2. * EPS * (epsilon.abs() + r * log_z.abs());
        let head = arg.exp() / z;
        (head, head * (arg_error + 2. * EPS), -1.)
    } else {
        // m = n - 1. The k = m term of the series and Gamma(1 - r) z^(r - 1) combine into
        // (-1)^m z^m / m! * (exp(Q) - 1) / epsilon, with Q = epsilon * q and
        // q = ln Gamma(1 + epsilon) / epsilon - ln z + sum_{j=1}^m ln(1 - epsilon / j) / (-epsilon).
        let m = n - 1.;
        let mut sum_log = 0.;
        let mut power = 1.;
        let mut j = 1.;
        while j <= m {
            sum_log += log_ratio(-epsilon / j) / j;
            power *= z / j;
            j += 1.;
        }
        let lg = log_gamma_ratio(epsilon);
        let q = lg - log_z + sum_log;
        let q_error = EPS * (5. + 2. * log_z.abs() + 2. * lg.abs() + (3. + m) * sum_log);
        let x = epsilon * q;
        let relative = if x == 0. { 1. } else { x.exp_m1() / x };
        let growth = x.exp();
        let sign = if m % 2. == 0. { 1. } else { -1. };
        let head = sign * power * q * relative;
        let magnitude = head.abs();
        // An error dq in q moves (exp(epsilon q) - 1) / epsilon by exp(epsilon q) dq; the rounding of
        // epsilon * q moves it by exp(epsilon q) |q| u. The factor z^m / m! carries m roundings of each kind.
        let mut error = power * growth * (q_error + q.abs() * EPS) + magnitude * (m + 3.) * EPS;
        if power < f64::MIN_POSITIVE {
            error += f64::MIN_POSITIVE * (q.abs() + 1.) * growth;
        }
        (head, error, m)
    };
    if !head.is_finite() || !head_error.is_finite() {
        return None;
    }
    // The remaining terms w_k = (-z)^k / (k! (k - m + epsilon)) for k != m. For k + 1 < m the factor
    // |k - m + epsilon| / |k + 1 - m + epsilon| is at most 3, across the omitted k = m it is at most 3 over two
    // steps, and past m it is below one, so every later term is at most rho = 3 z / (k + 1) times the one before.
    let lower = (-z).exp() / (z + r); // E_r(z) is at least this, by Jensen's inequality
    let (mut term, mut sum, mut error) = (1., 0., 0.);
    let mut k = 0.;
    while k <= m + 200. {
        if k > 0. {
            term *= -z / k;
        }
        if k != m {
            let w = term / ((k - m) + epsilon);
            sum += w;
            error += (k + 2.) * EPS * w.abs() + EPS * sum.abs();
            let ratio = 3. * z / (k + 1.);
            if ratio <= 0.5 {
                let tail = w.abs() * ratio / (1. - ratio);
                if tail <= 1e-18 * lower {
                    let e = head - sum;
                    let total = head_error + error + tail + EPS * e.abs();
                    return (e.is_finite() && total.is_finite()).then_some((e, total));
                }
            }
        }
        k += 1.;
    }
    None
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/exponential_integral_checks.rs"]
mod internal;
