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

//! Fast certified evaluation of the sBG discounted series using compensated
//! binary64 and non-interval double-word arithmetic with proven running error
//! bounds.
//!
//! # Mathematical background and references
//!
//! - P. S. Fader and B. G. S. Hardie (2007), "How to Project Customer
//!   Retention", *Journal of Interactive Marketing* 21(1), 76–90,
//!   <https://doi.org/10.1002/dir.20074>.
//! - P. S. Fader and B. G. S. Hardie (2010), "Customer-Base Valuation in a
//!   Contractual Setting: The Perils of Ignoring Heterogeneity", *Marketing
//!   Science* 29(1), 85–93, <https://doi.org/10.1287/mksc.1080.0482>.
//! - T. J. Dekker (1971), "A Floating-Point Technique for Extending the
//!   Available Precision", *Numerische Mathematik* 18(3), 224–242,
//!   <https://doi.org/10.1007/BF01397083>.
//! - D. E. Knuth (1997, not opened), *The Art of Computer Programming, Volume 2:
//!   Seminumerical Algorithms*, 3rd ed., Addison-Wesley.
//! - N. J. Higham (2002, not opened), *Accuracy and Stability of Numerical Algorithms*,
//!   2nd ed., SIAM.
//! - M. Joldes, J.-M. Muller, and V. Popescu (2017, not opened), "Tight and Rigorous Error
//!   Bounds for Basic Building Blocks of Double-Word Arithmetic", *ACM
//!   Transactions on Mathematical Software* 44(2), Article 15,
//!   <https://doi.org/10.1145/3121432>.
//!
//! # Certification proof
//!
//! Let `u = 2^-53` be the IEEE-754 binary64 unit roundoff, and treat the binary64
//! inputs `alpha > 0`, `beta > 0`, `d > 0` as exact real numbers. Define
//! `z = 1 / (1 + d) in (0, 1)`, `m_0 = 0` for case (i) (`renewal = None`) and
//! `m_0 = n` for case (iii) (`renewal = Some(n)`). The exact series terms are:
//!
//! - `tau_0 = 1` for case (i), `tau_0 = (beta + n - 1) / (alpha + beta + n - 1)`
//!   for case (iii);
//! - `tau_k = tau_{k-1} * ((beta + m_0 + k - 1) / (alpha + beta + m_0 + k - 1)) / (1 + d)`
//!   for `k >= 1`.
//!
//! The exact infinite sum is `V* = S_K + R_K`, where `S_K = sum_{k=0}^{K-1} tau_k`
//! and `R_K = sum_{k=K}^{infinity} tau_k`. Because every retention factor
//! `(beta + m) / (alpha + beta + m)` is strictly less than 1, every omitted term
//! satisfies `tau_{K - 1 + j} < tau_{K - 1} * z^j` for `j >= 1`, giving the
//! rigorous geometric tail upper bound
//!
//! `0 < R_K < tau_{K - 1} * z / (1 - z) = tau_{K - 1} / d`.
//!
//! Suppose a candidate `value > 0` has proven bounds `|value - S_K| <= delta_S`
//! and `R_K <= tail_ub`. Forming directed binary64 bounds (with `up` stepping
//! one ULP toward `+infinity` and `down` stepping one ULP toward `-infinity`):
//!
//! - `lower = down(value - delta_S) > 0` guarantees `V* > S_K >= lower > 0`;
//! - `total_err = up(delta_S + tail_ub)` satisfies
//!   `|value - V*| <= max(delta_S, delta_S + tail_ub) <= total_err`;
//! - `total_err <= down(tol * lower)` guarantees `|value - V*| <= tol * lower <= tol * V*`;
//! - `tail_ub <= down(tol * value)` guarantees `R_K <= tail_ub <= tol * value`.
//!
//! Two fast certified tiers produce `(value, delta_S, tail_ub)` without per-term
//! interval arithmetic or 16-part Shewchuk expansions:
//!
//! 1. **Tier 1 (binary64 compensated sum + running error bound):** runs Knuth's
//!    `TwoSum` compensated summation on the binary64 recurrence while tracking
//!    `W = sum_{k=1}^{K-1} k * tau_hat_k`. Each step contributes at most 7
//!    roundings (`(1 + u)^5 / (1 - u)^2 < 1 + 7.001 u`), so for `K <= 1_000_000`
//!    the cumulative term error satisfies `|tau_hat_k - tau_k| <= (r_0 + 7.02 k u) * tau_hat_k`,
//!    and `TwoSum` residual accumulation has error at most `(K - 1)^2 u^2 / (1 - (K - 1) u) * sum`.
//!    Because the weighted mean index
//!    `W / sum` is strictly increasing with `K`, Tier 1 aborts immediately once
//!    its term-error bound reaches `0.9 * tol * sum` (typically within 64 steps
//!    for small discounts) and hands off to Tier 2.
//! 2. **Tier 2 (non-interval double-word recurrence + running error bound):**
//!    keeps `term`, `sum`, and `q_k = (alpha + beta + m_k) * (1 + d)` as
//!    normalized double-word pairs `(hi, lo)` with `|lo| <= 0.5 ulp(hi)` inside
//!    the overflow/underflow-free normal band `[2^-250, 2^450]`. Using exact
//!    `two_sum` and `two_prod` (hardware FMA where enabled, Veltkamp-Dekker split
//!    otherwise), the first-principles bounds derived here give worst-case relative
//!    errors `<= 3.02 u^2` for positive addition, `<= 8.1 u^2` for multiplication,
//!    and `<= 32 u^2` for one-division quotient (see Joldes, Muller, and Popescu
//!    2017, not opened, for double-word error-analysis background). Across `K <= 1_000_000` terms, the total partial-sum relative
//!    error is rigorously bounded by `(e_0 + 56 (K - 1) + 1.53 (K - 1)^2) u^2 < 2e-20`,
//!    certifying `2e-14` (and tighter tolerances) in one fast branchless loop.
//! 3. **Fallback:** any input outside the safe normal band, any subnormal or
//!    non-finite intermediate, or any failure to certify returns
//!    [`FastOutcome::Fallback`], delegating to the existing directed double-double
//!    interval evaluator. No unproven result is ever returned.

use super::duration::DiscountedLifetime;

/// IEEE-754 binary64 unit roundoff `u = 2^-53`.
pub(super) const U: f64 = 0.5 * f64::EPSILON;

/// Safe normal bounds for Tier 1 inputs and intermediates (`[2^-300, 2^300]`).
/// Every product/quotient in Tier 1 remains strictly normal (`>= 2^-602 >> 2^-1022`).
const F64_MIN: f64 = f64::from_bits((1023 - 300) << 52); // 2^-300
const F64_MAX: f64 = f64::from_bits((1023 + 300) << 52); // 2^300

/// Safe normal bounds for Tier 2 double-word inputs (`[2^-200, 2^200]`) and
/// terms (`>= 2^-250`). Guarantees every `two_prod(a, b)` operand lies in
/// `[2^-450, 2^450]` so Veltkamp splitting and FMA residuals never overflow or
/// underflow into subnormals (`2^-900 - 104 = 2^-1004 >> 2^-1022`).
const DD_MIN: f64 = f64::from_bits((1023 - 200) << 52); // 2^-200
const DD_MAX: f64 = f64::from_bits((1023 + 200) << 52); // 2^200
const DD_TERM_MIN: f64 = f64::from_bits((1023 - 250) << 52); // 2^-250

/// Outcome of the fast certified evaluator.
pub(super) enum FastOutcome {
    /// Certified result proven to satisfy the requested relative tolerance and
    /// tail bound contract.
    Certified(DiscountedLifetime),
    /// Proven that the geometric tail bound at `max_terms` strictly exceeds
    /// `tolerance * sum`, matching the work-limit refusal of the interval path.
    WorkLimit,
    /// Fast path could not certify (outside safe normal band, tight margin, or
    /// borderline at `max_terms`); caller must run the directed interval fallback.
    Fallback,
}

#[inline]
fn up(x: f64) -> f64 {
    if x == f64::INFINITY || x.is_nan() {
        return x;
    }
    if x == 0. {
        return f64::from_bits(1);
    }
    f64::from_bits(if x > 0. {
        x.to_bits() + 1
    } else {
        x.to_bits() - 1
    })
}

#[inline]
fn down(x: f64) -> f64 {
    if x == f64::NEG_INFINITY || x.is_nan() {
        return x;
    }
    if x == 0. {
        return -f64::from_bits(1);
    }
    f64::from_bits(if x > 0. {
        x.to_bits() - 1
    } else {
        x.to_bits() + 1
    })
}

/// Certify that `value` is within `tolerance` (relative to the true infinite sum
/// `V*`) given proven upper bounds `sum_err_ub >= |value - S_K|` and
/// `tail_ub >= R_K > 0`, and that `tail_ub <= down(tolerance * value)`.
#[inline]
fn certifies(value: f64, sum_err_ub: f64, tail_ub: f64, tolerance: f64) -> bool {
    if !value.is_finite()
        || value <= 0.
        || !sum_err_ub.is_finite()
        || sum_err_ub < 0.
        || !tail_ub.is_finite()
        || tail_ub <= 0.
    {
        return false;
    }
    let lower = down(value - sum_err_ub);
    if !lower.is_finite() || lower <= 0. {
        return false;
    }
    let total_err = up(sum_err_ub + tail_ub);
    let threshold = down(tolerance * lower).max(0.);
    let tail_threshold = down(tolerance * value).max(0.);
    total_err.is_finite() && total_err <= threshold && tail_ub <= tail_threshold
}

/// Complete the prefix with a lower bound on all future payments. If the current term
/// is t and x = alpha/(beta + m) for the next step, successive payment ratios increase
/// from 1/((1+d)(1+x)) towards 1/(1+d). Summing these two geometric progressions
/// brackets the entire tail between t/(d+(1+d)x) and t/d. Only their *difference*
/// remains unaccounted for. Each operation rounds outwards, including the final add.
/// The geometric payment counts as one term of the budget.
fn complete_tail(
    prefix: (f64, f64),
    term: (f64, f64),
    x_upper: f64,
    discount: f64,
    tolerance: f64,
    terms: u32,
) -> Option<DiscountedLifetime> {
    let (value, error) = prefix;
    let (lo, hi) = term;
    let denominator = up(discount + up(up(1. + discount) * x_upper));
    let credit = down(lo / denominator);
    let tail = up(up(hi / discount) - credit);
    if !(credit > 0. && credit.is_finite() && tail > 0.) {
        return None;
    }
    let result = two_sum(value, credit);
    certifies(result.hi, up(error + result.lo.abs()), tail, tolerance).then_some(
        DiscountedLifetime {
            value: result.hi,
            series_terms: terms,
            remaining_upper_bound: tail,
        },
    )
}

/// When the two shapes are tiny, adding them or dividing them into a rounded
/// subnormal can lose most of the first retention probability. Enclose r = 1/(1+a/b)
/// by dividing first. All later ratios have x <= alpha. For a new customer the tail
/// starts with r/(1+d), at least r/((1+d)(1+x)), so the same bracket applies.
fn tiny_shape_series(
    alpha: f64,
    beta: f64,
    discount: f64,
    renewal: Option<u32>,
    tolerance: f64,
) -> Option<DiscountedLifetime> {
    let offset = renewal.map_or(0., |n| f64::from(n - 1));
    let (b_lo, b_hi) = if offset == 0. {
        (beta, beta)
    } else {
        (down(beta + offset), up(beta + offset))
    };
    let lo = down(1. / up(1. + up(alpha / b_lo)));
    let hi = up(1. / down(1. + down(alpha / b_hi).max(0.))).min(1.);
    if !lo.is_normal() || lo <= 0. {
        return None;
    }
    let prefix = if renewal.is_some() {
        (lo, up(hi - lo))
    } else {
        (1., 0.)
    };
    complete_tail(prefix, (lo, hi), alpha, discount, tolerance, 2)
}

/// Evaluate the positive-discount sBG series via Tier 1 (binary64 compensated
/// sum) then Tier 2 (non-interval double-word), falling back cleanly whenever a
/// strict proof cannot be established.
pub(super) fn evaluate(
    alpha: f64,
    beta: f64,
    discount: f64,
    renewal: Option<u32>,
    tolerance: f64,
    max_terms: u32,
) -> FastOutcome {
    if alpha < DD_MIN
        && max_terms >= 2
        && let Some(result) = tiny_shape_series(alpha, beta, discount, renewal, tolerance)
    {
        return FastOutcome::Certified(result);
    }
    match evaluate_f64(alpha, beta, discount, renewal, tolerance, max_terms) {
        FastOutcome::Fallback => evaluate_dd(alpha, beta, discount, renewal, tolerance, max_terms),
        done => done,
    }
}

/// Tier 1: fast binary64 Knuth-`TwoSum` compensated summation with this crate's
/// running error bound (derived in the module documentation; background reference:
/// Higham 2002, not opened) on both the multiplicative recurrence and the
/// compensated sum.
fn evaluate_f64(
    alpha: f64,
    beta: f64,
    discount: f64,
    renewal: Option<u32>,
    tolerance: f64,
    max_terms: u32,
) -> FastOutcome {
    if !(F64_MIN..=F64_MAX).contains(&alpha)
        || !(F64_MIN..=F64_MAX).contains(&beta)
        || discount > F64_MAX
    {
        return FastOutcome::Fallback;
    }
    let z = 1.0 / (1.0 + discount);
    if !z.is_normal() || z >= 1.0 {
        return FastOutcome::Fallback;
    }
    let (offset, initial, r0_ub) = match renewal {
        None => (0u64, 1.0, 0.0),
        Some(n) => {
            let m = f64::from(n - 1);
            let num = beta + m;
            let den = alpha + num;
            let init = num / den;
            if init < F64_MIN || !init.is_finite() {
                return FastOutcome::Fallback;
            }
            // Proof: num = (beta + m)(1 + d1), den = (alpha + beta + m)(1 + theta1)(1 + d2)
            // with theta1 = c * d1, c in [0, 1], so (1 + d1)/(1 + theta1) in [1 - u, 1 + u].
            // Thus init / tau_0 in [(1 - u)^2 / (1 + u), (1 + u)^2 / (1 - u)] -> error <= 3.01 u.
            (u64::from(n), init, 3.03 * U)
        }
    };

    // Screen: while `term > screen * sum`, exact tau_{k-1} / d > tol * S_k so
    // certification cannot yet succeed.
    let screen = (1.0 + 1.0 / 1_048_576.0) * tolerance * discount;
    let use_screen = screen >= f64::MIN_POSITIVE;

    let mut term = initial;
    let mut sum = initial;
    let mut comp = 0.0;
    let mut weighted_sum = 0.0;

    for terms in 1..=max_terms {
        let may_stop = !use_screen || term <= screen * sum;
        if may_stop {
            let value = sum + comp;
            let km1 = f64::from(terms - 1);
            // Proof of summation error bound:
            // Knuth TwoSum guarantees sum + sum_j e_j = S_hat_K exactly with
            // |e_j| <= u * sum_j <= u * sum. Recursive summation of K - 1
            // residuals has error <= ((K - 1)^2 u^2 / (1 - (K - 1) u)) * sum.
            let comp_err = up(up(up(km1 * km1) * up(U * U)) * up(1.001 * sum));
            let round_err = up(up(1.001 * U) * value);
            let summation_err = up(round_err + comp_err);
            let s_hat_ub = up(value + summation_err);
            // Proof of recurrence term error bound:
            // Each step multiplies by (1 + rho_j) with |rho_j| <= 7.001 u:
            // (1 + d1)/(1 + theta1) in [1 - u, 1 + u], 1/(1 + d2), (1 + d3) [div],
            // (1 + d4) [mul ratio], (1 + d5) [mul z], and (1 + dz2)/(1 + dz1) [z].
            // For K <= 1_000_000, |tau_hat_k - tau_k| <= (r0_ub + 7.02 k u) * tau_hat_k,
            // and sum_{k=1}^{K-1} k tau_hat_k <= 1.0001 * weighted_sum.
            let term_err = up(up(r0_ub * s_hat_ub) + up(up(7.03 * U) * weighted_sum));
            let sum_err_ub = up(summation_err + term_err);
            let e_last = up(r0_ub + up(up(7.02 * U) * km1));
            let term_hi = up(term * up(1.0 + up(1.001 * e_last)));
            let tail_ub = up(term_hi / discount);
            if certifies(value, sum_err_ub, tail_ub, tolerance) {
                return FastOutcome::Certified(DiscountedLifetime {
                    value,
                    series_terms: terms,
                    remaining_upper_bound: tail_ub,
                });
            }
            if sum_err_ub >= down(tolerance * sum) {
                // Weighted mean index is strictly increasing, so binary64
                // cannot certify any later term count either.
                return FastOutcome::Fallback;
            }
        } else if (terms & 31) == 0 && 7.02 * U * weighted_sum >= 0.9 * tolerance * sum {
            // Early exit to Tier 2 (~32-64 iterations = ~200 ns) whenever the
            // monotonically increasing relative recurrence bound already
            // approaches the requested tolerance.
            return FastOutcome::Fallback;
        }

        if terms == max_terms {
            break;
        }

        let m = (offset + u64::from(terms) - 1) as f64;
        let num = beta + m;
        let den = alpha + num;
        let ratio = num / den;
        let next = (term * ratio) * z;
        if next < F64_MIN || !next.is_finite() {
            return FastOutcome::Fallback;
        }
        // Knuth TwoSum: t + err == sum + next exactly.
        let t = sum + next;
        let v = t - sum;
        let err = (sum - (t - v)) + (next - v);
        comp += err;
        sum = t;
        weighted_sum += f64::from(terms) * next;
        term = next;
        if !sum.is_finite() || !comp.is_finite() || !weighted_sum.is_finite() {
            return FastOutcome::Fallback;
        }
    }

    FastOutcome::Fallback
}

/// Normalized double-word number `hi + lo` with `hi = fl(hi + lo)` and
/// `|lo| <= 0.5 ulp(hi) <= u |hi|`.
#[derive(Clone, Copy)]
pub(super) struct Dd {
    pub(super) hi: f64,
    pub(super) lo: f64,
}

impl Dd {
    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }
}

/// Dekker's `QuickTwoSum` (Dekker 1971): exact `hi + lo = a + b` when `|a| >= |b|`.
#[inline(always)]
fn quick_two_sum(a: f64, b: f64) -> Dd {
    let hi = a + b;
    let lo = b - (hi - a);
    Dd { hi, lo }
}

/// Knuth's `TwoSum`: exact `hi + lo = a + b`.
#[inline(always)]
pub(super) fn two_sum(a: f64, b: f64) -> Dd {
    let hi = a + b;
    let v = hi - a;
    let lo = (a - (hi - v)) + (b - v);
    Dd { hi, lo }
}

/// Exact product `hi + lo = a * b` for `|a|, |b| in [2^-450, 2^450]`.
/// Uses hardware FMA when enabled by the target, and Veltkamp-Dekker splitting
/// (Dekker 1971) on baseline targets to avoid calling `libm::fma`.
#[inline(always)]
pub(super) fn two_prod(a: f64, b: f64) -> Dd {
    let hi = a * b;
    #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
    let lo = a.mul_add(b, -hi);
    #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
    let lo = {
        const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
        let ca = SPLIT * a;
        let a_hi = ca - (ca - a);
        let a_lo = a - a_hi;
        let cb = SPLIT * b;
        let b_hi = cb - (cb - b);
        let b_lo = b - b_hi;
        ((a_hi * b_hi - hi) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    };
    Dd { hi, lo }
}

/// Addition of two positive normalized double-word numbers (`x > 0, y > 0`).
///
/// Proven relative error bound `<= 3.02 u^2` (derived here: `two_sum(x.hi, y.hi)`
/// is exact with `|s.lo| <= u s.hi`, `c = fl(x.lo + y.lo)` has error
/// `<= u^2 (x.hi + y.hi)`, `v = fl(s.lo + c)` has error `<= 2.01 u^2 (x.hi + y.hi)`
/// and `|v| <= 2.01 u (x.hi + y.hi) < s.hi`, so `quick_two_sum(s.hi, v)` is exact).
#[inline(always)]
pub(super) fn dd_add_pos(x: Dd, y: Dd) -> Dd {
    let s = two_sum(x.hi, y.hi);
    let c = x.lo + y.lo;
    quick_two_sum(s.hi, s.lo + c)
}

/// Product of two positive normalized double-word numbers in the safe normal band.
///
/// Proven relative error bound `<= 8.1 u^2` (derived here: omitted
/// `|x.lo * y.lo| <= u^2 x.hi y.hi`, `two_prod(x.hi, y.hi)` is exact, cross
/// products and additions contribute at most `7.02 u^2 x.hi y.hi`, and
/// `|v| <= 3.02 u p.hi < p.hi`).
#[inline(always)]
pub(super) fn dd_mul(x: Dd, y: Dd) -> Dd {
    let p = two_prod(x.hi, y.hi);
    let c = x.hi * y.lo + x.lo * y.hi;
    quick_two_sum(p.hi, p.lo + c)
}

/// Quotient `x / y` of two positive normalized double-word numbers using a single
/// hardware reciprocal `inv_y = 1.0 / y.hi`.
///
/// Proven relative error bound `<= 32 u^2` (derived here):
/// - `q1 = fl(x.hi * inv_y)` lies within `2.01 u` of `x.hi / y.hi`, so
///   `qy = two_prod(q1, y.hi)` has `qy.hi` within `3.01 u` of `x.hi` and
///   `x.hi - qy.hi` is exact by Sterbenz's Lemma.
/// - `rem` approximates the exact residual `R = x - q1 * y` within `13.13 u^2 x.hi`,
///   with `|rem| <= 6.07 u x.hi`.
/// - `q2 = fl(rem * inv_y)` approximates `R / y` within `31.42 u^2 (x.hi / y.hi)`,
///   and `|q2| <= 6.1 u q1 < q1`, so `quick_two_sum(q1, q2)` is exact.
#[inline(always)]
pub(super) fn dd_div(x: Dd, y: Dd) -> Dd {
    let inv_y = 1.0 / y.hi;
    let q1 = x.hi * inv_y;
    let qy = two_prod(q1, y.hi);
    let rem = ((x.hi - qy.hi) - qy.lo) + (x.lo - q1 * y.lo);
    let q2 = rem * inv_y;
    quick_two_sum(q1, q2)
}

/// Tier 2: fast non-interval double-word recurrence and summation with a proven
/// deterministic `O(K^2 u^2)` running error bound (`< 2e-20` for `K <= 1_000_000`).
fn evaluate_dd(
    alpha: f64,
    beta: f64,
    discount: f64,
    renewal: Option<u32>,
    tolerance: f64,
    max_terms: u32,
) -> FastOutcome {
    if !(DD_MIN..=DD_MAX).contains(&alpha)
        || !(DD_MIN..=DD_MAX).contains(&beta)
        || discount > DD_MAX
    {
        return FastOutcome::Fallback;
    }

    // Exact double-word inputs: two_sum has zero error for all finite inputs in band.
    let one_plus_d = two_sum(1.0, discount);
    let ab = two_sum(alpha, beta);
    if !one_plus_d.hi.is_finite() || !ab.hi.is_finite() {
        return FastOutcome::Fallback;
    }

    let (offset, mut term, e0_u2) = match renewal {
        None => (0u64, Dd::from_f64(1.0), 0.0),
        Some(n) => {
            let m = f64::from(n - 1);
            let num0 = two_sum(beta, m);
            let den0 = dd_add_pos(ab, Dd::from_f64(m));
            let init = dd_div(num0, den0);
            if init.hi < DD_TERM_MIN || !init.hi.is_finite() || !init.lo.is_finite() {
                return FastOutcome::Fallback;
            }
            // den0 error <= 3.02 u^2, dd_div error <= 32 u^2 -> total <= 36 u^2.
            (u64::from(n), init, 36.0)
        }
    };

    // q starts at (alpha + beta + offset) * (1 + d), matching the denominator
    // of the step from term 0 to term 1, with relative error <= (3.02 + 8.1) u^2 < 11.2 u^2.
    let den_start = dd_add_pos(ab, Dd::from_f64(offset as f64));
    let mut q = dd_mul(den_start, one_plus_d);
    if !q.hi.is_finite() || !q.lo.is_finite() || q.hi <= 0.0 {
        return FastOutcome::Fallback;
    }

    let screen = (1.0 + 1e-6) * tolerance * discount;
    let use_screen = screen >= f64::MIN_POSITIVE;
    let mut sum = term;
    let mut m = offset as f64;
    let mut completion = None;

    for terms in 1..=max_terms {
        if !use_screen || term.hi <= screen * sum.hi || terms + 1 == max_terms {
            let km1 = f64::from(terms - 1);
            // Proof of cumulative double-word error bound at K = terms:
            // - At step j (1 <= j <= K - 1), q_j has been incremented j - 1 times by
            //   one_plus_d, so its relative error is <= (11.2 + 3.02 (j - 1)) u^2.
            // - num_j = two_sum(beta, m_j) is exact.
            // - factor_j = dd_div(num_j, q_j) adds <= 32 u^2 + err(q_j);
            //   dd_mul(term, factor_j) adds <= 8.1 u^2.
            // - Summing step errors over j = 1..=k gives
            //   e_k <= (e0_u2 + 52 k + 1.52 k^2) u^2 (< 1.9e-20 for k < 1_000_000).
            // - K - 1 positive dd_add_pos accumulations add <= 3.03 (K - 1) u^2.
            // - Combining gives |sum_{K-1} - S_K| <= delta_rel * (sum.hi + |sum.lo|),
            //   where delta_rel = (e0_u2 + 56 (K - 1) + 1.53 (K - 1)^2) u^2.
            // - Returning value = sum.hi adds exact rounding distance |sum.lo|.
            let u2 = up(U * U);
            let coeff = up(up(e0_u2 + up(56.0 * km1)) + up(1.53 * up(km1 * km1)));
            let delta_rel = up(coeff * u2);
            let sum_mag_ub = up(sum.hi + sum.lo.abs());
            let sum_err_ub = up(sum.lo.abs() + up(delta_rel * sum_mag_ub));
            let term_mag_ub = up(term.hi + term.lo.abs());
            let term_hi = up(term_mag_ub * up(1.0 + up(1.001 * delta_rel)));
            let tail_ub = up(term_hi / discount);
            if certifies(sum.hi, sum_err_ub, tail_ub, tolerance) {
                return FastOutcome::Certified(DiscountedLifetime {
                    value: sum.hi,
                    series_terms: terms,
                    remaining_upper_bound: tail_ub,
                });
            }
            if terms + 1 == max_terms {
                // Keep the original summation whenever it succeeds. Reserve the last
                // budget slot for an analytic tail only if the plain bound fails.
                let term_lo =
                    down(down(term.hi - term.lo.abs()) * down(1. - up(1.001 * delta_rel)));
                completion = complete_tail(
                    (sum.hi, sum_err_ub),
                    (term_lo, term_hi),
                    up(alpha / down(beta + m)),
                    discount,
                    tolerance,
                    max_terms,
                );
            }
        }

        if terms == max_terms {
            if let Some(result) = completion {
                return FastOutcome::Certified(result);
            }
            // Because relative error on term and sum is < 2e-20, if
            // term.hi > (1 + 1e-5) * tolerance * discount * sum.hi at max_terms,
            // the geometric tail tau_{max_terms - 1} / d strictly exceeds
            // tolerance * S_{max_terms}, so the directed interval evaluator
            // also refuses with WorkLimit.
            let limit_threshold = (1.0 + 1e-5) * tolerance * discount * sum.hi;
            if limit_threshold >= f64::MIN_POSITIVE && term.hi > limit_threshold {
                return FastOutcome::WorkLimit;
            }
            return FastOutcome::Fallback;
        }

        // Computing factor = num / q before multiplying by term breaks the
        // serial dependency through dd_div across iterations, letting the CPU
        // overlap divisions while keeping term * factor as the only loop-carried
        // recurrence step.
        let num = two_sum(beta, m);
        let factor = dd_div(num, q);
        q = dd_add_pos(q, one_plus_d);
        m += 1.0;
        if !(factor.hi >= DD_TERM_MIN && factor.hi <= 1.0) {
            return FastOutcome::Fallback;
        }
        let next = dd_mul(term, factor);
        if !(next.hi >= DD_TERM_MIN && next.hi <= 1.0) {
            return FastOutcome::Fallback;
        }
        sum = dd_add_pos(sum, next);
        term = next;
    }

    FastOutcome::Fallback
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dd_primitives_match_high_precision_identities() {
        // Check exactness of two_sum and two_prod on non-trivial binary64 values.
        let a = 1.234_567_890_123_456_7_f64;
        let b = 0.000_032_000_000_000_001_f64;
        let s = two_sum(a, b);
        assert_eq!(s.hi, a + b);
        assert!(s.lo.abs() <= 0.5 * f64::EPSILON * s.hi.abs());

        let p = two_prod(a, b);
        assert_eq!(p.hi, a * b);
        // Cross-check against hardware/libm mul_add.
        assert_eq!(p.lo.to_bits(), a.mul_add(b, -p.hi).to_bits());

        // Check dd_div(dd_mul(x, y), y) recovers x to within ~40 u^2.
        let x = two_sum(1.73, 1.24e-16);
        let y = two_sum(2.97, 3.11e-16);
        let prod = dd_mul(x, y);
        let recovered = dd_div(prod, y);
        let diff = (recovered.hi - x.hi) + (recovered.lo - x.lo);
        assert!(diff.abs() <= 50.0 * U * U * x.hi, "diff = {diff:e}");
    }
}
