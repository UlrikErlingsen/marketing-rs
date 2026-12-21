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

//! Cancellation-free `O(1)` closed-form evaluation of `ln S(t)` for long
//! horizons in the shifted beta-geometric model.
//!
//! From Fader and Hardie (2007), "How to Project Customer Retention",
//! *Journal of Interactive Marketing* 21(1), 76-90,
//! <https://doi.org/10.1002/dir.20074>, equation (6) on page 80, and Fader and
//! Hardie (2010), "Customer-Base Valuation in a Contractual Setting: The Perils
//! of Ignoring Heterogeneity", *Marketing Science* 29(1), 85-93,
//! <https://doi.org/10.1287/mksc.1080.0482>, equations (1) and (2) on page 87,
//! the survivor function is the Beta-function ratio
//!
//! ```text
//! S(t) = prod_{k=0}^{t-1} (beta + k) / (alpha + beta + k)
//!      = B(alpha, beta + t) / B(alpha, beta)
//!      = exp(ln Gamma(beta + t) + ln Gamma(alpha + beta)
//!            - ln Gamma(beta) - ln Gamma(alpha + beta + t)).
//! ```
//!
//! Evaluating the four `ln Gamma` terms separately suffers severe catastrophic
//! cancellation when `t` is large (for example, `ln Gamma(beta + u32::MAX)` is
//! around `9.1e10`, whose binary64 spacing is `2e-5`). Instead, derived here
//! from Euler-Maclaurin / Stirling's asymptotic expansion of `ln Gamma` for
//! `x >= 16`:
//!
//! 1. If `beta < 16`, factor out the first `m = min(period, 16)` exact log
//!    retention factors `-ln(1 + alpha / (beta + k))`, leaving `x = beta + m >= 16`
//!    and `rem = period - m`.
//! 2. With `y = x + rem` and `a = alpha`, the remaining sum
//!    `-sum_{k=0}^{rem-1} ln(1 + a / (x + k))` equals
//!    `-I(a, x, rem) - 0.5 * ln(1 + a * rem / (x * (y + a))) + Delta_R(a, x, rem)`,
//!    where all three parts are nonpositive:
//!    - `I(a, x, rem) = integral_{x}^{y} ln(1 + a / s) ds > 0`, evaluated by
//!      10-point Gauss-Legendre quadrature (positive terms only) when
//!      `rem <= 0.5 * x`, and by the exact antiderivative
//!      `[x g(a/x) - y g(a/y)] + a ln(1 + rem/(x + a))` (for `a <= x`, where
//!      `g(u) = u - ln(1 + u)`) or `[y ln(1 + a/y) - x ln(1 + a/x)] + a ln(1 + rem/(x + a))`
//!      (for `a > x`) when `rem > 0.5 * x`.
//!    - `Delta_R(a, x, rem) = [R(y) - R(y + a)] - [R(x) - R(x + a)] <= 0`,
//!      evaluated from the first 8 Stirling-Bernoulli terms (`B_2` through
//!      `B_16`, truncation error below `3e-20` for `x >= 16`) in algebraically
//!      factored form so that neither small `a` nor small `rem` cancels.

/// Periods at or below this threshold use the direct per-period product loop
/// to preserve bit-for-bit continuity with earlier releases; larger periods use
/// the `O(1)` Beta-function closed form.
pub(super) const LOOP_LIMIT: u32 = 128;

/// 10-point Gauss-Legendre quadrature nodes mapped from `[-1, 1]` to `[0, 1]`.
const GL_X: [f64; 10] = [
    0.01304673574141414,
    0.06746831665550775,
    0.1602952158504878,
    0.2833023029353764,
    0.4255628305091844,
    0.5744371694908156,
    0.7166976970646236,
    0.8397047841495122,
    0.9325316833444922,
    0.9869532642585859,
];

/// 10-point Gauss-Legendre quadrature weights mapped from `[-1, 1]` to `[0, 1]`.
const GL_W: [f64; 10] = [
    0.03333567215434407,
    0.0747256745752903,
    0.10954318125799102,
    0.13463335965499817,
    0.14776211235737644,
    0.14776211235737644,
    0.13463335965499817,
    0.10954318125799102,
    0.0747256745752903,
    0.03333567215434407,
];

/// Stirling remainder coefficients `c_k = B_{2k} / (2k * (2k - 1))` for `k = 1..=8`.
const STIRLING_C: [f64; 8] = [
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360_360.0,
    1.0 / 156.0,
    -3617.0 / 122_400.0,
];

/// `u - ln(1 + u)` for `u > -1`, evaluated by Horner's method without
/// cancellation for `|u| <= 0.125`.
pub(super) fn u_minus_ln1p(u: f64) -> f64 {
    if u.abs() <= 0.125 {
        let mut s = 0.0;
        let mut k = 20_u32;
        while k >= 2 {
            let term = if (k & 1) == 0 {
                1.0 / f64::from(k)
            } else {
                -1.0 / f64::from(k)
            };
            s = term + u * s;
            k -= 1;
        }
        u * u * s
    } else {
        u - u.ln_1p()
    }
}

/// `ln(1 + alpha / b)` without overflow when `alpha / b` exceeds `f64::MAX`.
fn neg_log_retention(alpha: f64, b: f64) -> f64 {
    let ratio = alpha / b;
    if ratio.is_infinite() {
        alpha.ln() - b.ln()
    } else {
        ratio.ln_1p()
    }
}

/// `integral_{x}^{x + t} ln(1 + a / s) ds > 0` for `x >= 16`, `a > 0`, `t > 0`.
fn integral_ln1p_a_over_s(a: f64, x: f64, t: f64) -> f64 {
    if t <= 0.5 * x {
        let mut acc = 0.0;
        for i in 0..GL_X.len() {
            let s = x + t * GL_X[i];
            acc += GL_W[i] * neg_log_retention(a, s);
        }
        return t * acc;
    }
    let y = x + t;
    let term_a = a * (t / (x + a)).ln_1p();
    if a <= x {
        let diff = x * u_minus_ln1p(a / x) - y * u_minus_ln1p(a / y);
        diff + term_a
    } else {
        let diff = y * neg_log_retention(a, y) - x * neg_log_retention(a, x);
        diff + term_a
    }
}

/// Factored Stirling remainder difference
/// `[R(y) - R(y + a)] - [R(x) - R(x + a)] <= 0` for `y = x + t > x >= 16`, `a > 0`.
fn stirling_diff(a: f64, x: f64, t: f64) -> f64 {
    let y = x + t;
    let u1 = 1.0 / x;
    let v1 = 1.0 / (x + a);
    let u2 = 1.0 / y;
    let v2 = 1.0 / (y + a);

    // Precompute powers 0..=14 of u1, v1, u2, v2 (max m - 1 = 14 for k = 8).
    let mut u1p = [1.0; 15];
    let mut v1p = [1.0; 15];
    let mut u2p = [1.0; 15];
    let mut v2p = [1.0; 15];
    for i in 1..15 {
        u1p[i] = u1p[i - 1] * u1;
        v1p[i] = v1p[i - 1] * v1;
        u2p[i] = u2p[i - 1] * u2;
        v2p[i] = v2p[i - 1] * v2;
    }

    let a_over_xa = a / (x + a);
    let d1 = a_over_xa * u1;
    // d2 - d1 = -(t / y) * (a / (x + a)) * (1/x + 1/(y + a))
    let dd = -(t / y) * a_over_xa * (u1 + v2);
    let du = -(t / y) * u1;
    let dv = -(t / (y + a)) * v1;

    let mut total = 0.0;
    for (idx, &ck) in STIRLING_C.iter().enumerate() {
        let m = 2 * idx + 1;
        let mut p_sum = 0.0;
        let mut dp_sum = 0.0;
        for j in 0..m {
            let r = m - 1 - j;
            p_sum += u2p[j] * v2p[r];
            let du_j = if j > 0 {
                let mut s = 0.0;
                for i in 0..j {
                    s += u2p[i] * u1p[j - 1 - i];
                }
                du * s
            } else {
                0.0
            };
            let dv_r = if r > 0 {
                let mut s = 0.0;
                for i in 0..r {
                    s += v2p[i] * v1p[r - 1 - i];
                }
                dv * s
            } else {
                0.0
            };
            dp_sum += du_j * v2p[r] + u1p[j] * dv_r;
        }
        let dm = dd * p_sum + d1 * dp_sum;
        total += ck * dm;
    }
    total
}

/// Exact `O(1)` evaluation of `ln S(period) = ln(B(alpha, beta + period) / B(alpha, beta))`
/// for validated positive `alpha, beta` with finite `alpha + beta` and `period > 0`.
pub(super) fn ln_survival_closed(alpha: f64, beta: f64, period: u32) -> f64 {
    let mut prefix = 0.0;
    let (x, rem) = if beta < 16.0 {
        let m = period.min(16);
        for k in 0..m {
            prefix -= neg_log_retention(alpha, beta + f64::from(k));
        }
        if m == period {
            return prefix;
        }
        (beta + f64::from(m), f64::from(period - m))
    } else {
        (beta, f64::from(period))
    };
    let y = x + rem;
    let integ = integral_ln1p_a_over_s(alpha, x, rem);
    let half_arg = (alpha / (y + alpha)) * (rem / x);
    let half = 0.5 * half_arg.ln_1p();
    let rem_stirling = stirling_diff(alpha, x, rem);
    prefix - integ - half + rem_stirling
}
