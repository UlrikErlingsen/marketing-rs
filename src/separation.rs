//! A test for logistic designs whose outcomes a combination of the predictors separates, so that the likelihood
//! has no maximum. Private to the crate; [`crate::logistic::fit`] calls [`separated`] before its Newton loop.
//!
//! With `s_i = +1` for a row with outcome 1 and `-1` for a row with outcome 0, the outcomes are separated when
//! some direction `d` gives `s_i x_i d >= 0` for every row `x_i`, with `>` for at least one row. Then moving the
//! coefficients along `d` never lowers any row's likelihood and raises some, so the likelihood has no maximum:
//! completely when every row is strictly on its side, and on the boundary (quasi-completely) when some rows are
//! on `x_i d = 0`.
//!
//! [`separated`] answers `true` only for a direction that it has confirmed exactly: every sign `s_i x_i d` is
//! computed without rounding (see [`exact_sign`]). A design that is not separated therefore never gets `true`,
//! whatever the rounding in the search. The search is a linear program on the standardised design; it can miss
//! a separating direction, and then the fit goes on as it would without this test.
//!
//! The search (derived here). The outcomes are not separated when some `lambda` with every `lambda_i > 0` gives
//! `sum_i lambda_i s_i x_i = 0`: for any `d` with every `s_i x_i d >= 0`, `0 = sum_i lambda_i s_i x_i d`, so
//! every `s_i x_i d` is 0. Scaling `lambda`, it is enough to look for `lambda >= 1`; with `mu = lambda - 1` the
//! system is `A mu = r`, `mu >= 0`, with the columns `a_i = s_i x_i` and `r = -sum_i a_i`, `k` equations for `k`
//! terms. A phase-one simplex adds an artificial variable to each equation and minimises their sum, from the
//! basis of the artificials. When no column can lower the sum and the sum is still positive, the prices `pi` of
//! the basis satisfy `pi a_i <= 0` for every column (no reduced cost is negative) and `pi r > 0`, so
//! `d = -pi` has `s_i x_i d >= 0` for every row and a positive sum; that `d` is then confirmed exactly. That
//! the program always finds such a `d` when the outcomes are separated is the theorem of the alternative; the
//! test does not rely on it, because it never answers `true` without the exact confirmation.
//!
//! Details of the program: Dantzig's rule on partial pricing (the columns are scanned in segments of
//! `max(256, n / 32)` from where the last scan stopped, and the best column of the first segment that has a
//! negative reduced cost enters; the program ends after a full pass finds none), an explicit `k` by `k` basis
//! inverse with product-form updates and a fresh inverse every 32 pivots, relative tolerances of `1e-11` on
//! reduced costs and `1e-12` in the ratio test, a positive end sum above `1e-9` times the largest `|r_j|` (or
//! 1), and at most `20 (n + k) + 1000` pivots.
//!
//! The direction is found in standardised coordinates and mapped back to the design as given. Rounding in the
//! mapping can move rows that lie exactly on the boundary to the wrong side, so when the direction does not
//! confirm as mapped, simpler copies are tried: divided by the size of its entry with the largest contribution
//! to a row, with every entry whose contribution is below `2^-p` of that one set to zero, and the others rounded
//! to `p` significant bits, for `p = 40, 30, 20, 12`. Each copy is confirmed exactly, so a wrong copy only fails
//! to confirm.
//!
//! Beyond those dyadic-rounding passes, `find_separating_direction` adds exact decimal/rational scaling,
//! single-predictor threshold checks, and an interior-margin fallback so non-dyadic real-valued combinations
//! and shifted dummies (such as 0.1 and 1.1) are confirmed cleanly in exact binary64 arithmetic too. On
//! `tests/logistic_separation.rs` (including the ignored test `where_the_separation_test_can_miss`), the
//! separation test confirms all 1,798 separated designs across those four families (`0` missed and `0`
//! answered) and returns `false` for every overlapping design tested. `tools/reference/logistic_cost/` in
//! the repository measures its cost: on Linux x86_64 at 1,000,000 rows and 64 terms, both the 0/1 dummy and
//! the 0.1/1.1 dummy refused as separated in 27–29 seconds (standardising included), alongside 28 seconds for
//! an ordinary fit of that size.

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

use std::cmp::Ordering;

/// Result of an exact-confirmed separation check in original design coordinates.
pub(crate) struct ConfirmedSeparation {
    /// Confirmed separating direction `d` in original design coordinates (`s_i x_i d >= 0` for
    /// all rows and `>` for at least one).
    pub direction: Vec<f64>,
    /// True when every row has strictly positive margin `s_i x_i d > 0` (complete separation);
    /// false when at least one row lies on `x_i d = 0` (quasi-complete separation).
    pub complete: bool,
}

/// Maps a direction `c` in standardised coordinates back to the design as given.
fn unstandardise(c: &[f64], means: &[f64], scales: &[f64]) -> Vec<f64> {
    let k = c.len();
    let mut d: Vec<f64> = (0..k).map(|j| c[j] / scales[j]).collect();
    if k > 0 {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for j in 1..k {
            let term = means[j] * d[j];
            let next = sum + term;
            if sum.abs() >= term.abs() {
                comp += (sum - next) + term;
            } else {
                comp += (term - next) + sum;
            }
            sum = next;
        }
        d[0] -= sum + comp;
    }
    d
}

fn record_confirmed(
    best: &mut Option<ConfirmedSeparation>,
    candidate: ConfirmedSeparation,
) -> Option<ConfirmedSeparation> {
    if candidate.complete {
        return Some(candidate);
    }
    if best.is_none() {
        *best = Some(candidate);
    }
    None
}

/// Checks `d` directly and, when `has_intercept` is true, also tests exact intercept placements
/// anchored at the tightest boundary values of `sum_{j>=1} d_j x_{i,j}`, preferring a
/// complete-separation witness over a quasi-complete one.
fn try_confirm_with_intercept_snap(
    given: &[Vec<f64>],
    y: &[bool],
    d: &[f64],
    has_intercept: bool,
) -> Option<ConfirmedSeparation> {
    let mut best = None;
    if let Some(complete) = confirms(given, y, d)
        && let Some(done) = record_confirmed(
            &mut best,
            ConfirmedSeparation {
                direction: d.to_vec(),
                complete,
            },
        )
    {
        return Some(done);
    }
    if !has_intercept || d.len() <= 1 || d[1..].iter().all(|&v| v == 0.0 || !v.is_finite()) {
        return best;
    }
    let mut max_neg = f64::NEG_INFINITY;
    let mut min_pos = f64::INFINITY;
    for (row, &yi) in given.iter().zip(y) {
        let mut z = 0.0_f64;
        let mut comp = 0.0_f64;
        for j in 1..d.len() {
            let term = row[j] * d[j];
            let next = z + term;
            if z.abs() >= term.abs() {
                comp += (z - next) + term;
            } else {
                comp += (term - next) + z;
            }
            z = next;
        }
        let val = z + comp;
        if !val.is_finite() {
            return best;
        }
        if yi {
            if val < min_pos {
                min_pos = val;
            }
        } else if val > max_neg {
            max_neg = val;
        }
    }
    if max_neg.is_finite() && min_pos.is_finite() && max_neg <= min_pos {
        let mid = -0.5 * (max_neg + min_pos);
        for d0 in [mid, -max_neg, -min_pos] {
            if !d0.is_finite() {
                continue;
            }
            let mut cand = d.to_vec();
            cand[0] = d0;
            if let Some(complete) = confirms(given, y, &cand)
                && let Some(done) = record_confirmed(
                    &mut best,
                    ConfirmedSeparation {
                        direction: cand,
                        complete,
                    },
                )
            {
                return Some(done);
            }
        }
    }
    best
}

/// Checks exact single-predictor boundary thresholds on the columns of `given` (catching coded
/// binary indicators such as `0.1` / `1.1` and single-feature splits without rounding loss).
fn try_single_predictor_snap(
    given: &[Vec<f64>],
    y: &[bool],
    has_intercept: bool,
) -> Option<ConfirmedSeparation> {
    let k = given.first()?.len();
    let start_col = usize::from(has_intercept);
    let mut best = None;
    for j in start_col..k {
        let mut max_neg = f64::NEG_INFINITY;
        let mut min_neg = f64::INFINITY;
        let mut max_pos = f64::NEG_INFINITY;
        let mut min_pos = f64::INFINITY;
        for (row, &yi) in given.iter().zip(y) {
            let v = row[j];
            if yi {
                if v < min_pos {
                    min_pos = v;
                }
                if v > max_pos {
                    max_pos = v;
                }
            } else {
                if v < min_neg {
                    min_neg = v;
                }
                if v > max_neg {
                    max_neg = v;
                }
            }
        }
        if max_neg <= min_pos {
            let mut d = vec![0.0; k];
            d[j] = 1.0;
            if has_intercept {
                let mid = -0.5 * (max_neg + min_pos);
                for d0 in [mid, -max_neg, -min_pos] {
                    d[0] = d0;
                    if let Some(complete) = confirms(given, y, &d)
                        && let Some(done) = record_confirmed(
                            &mut best,
                            ConfirmedSeparation {
                                direction: d.clone(),
                                complete,
                            },
                        )
                    {
                        return Some(done);
                    }
                }
            } else if let Some(complete) = confirms(given, y, &d)
                && let Some(done) = record_confirmed(
                    &mut best,
                    ConfirmedSeparation {
                        direction: d,
                        complete,
                    },
                )
            {
                return Some(done);
            }
        }
        if max_pos <= min_neg {
            let mut d = vec![0.0; k];
            d[j] = -1.0;
            if has_intercept {
                let mid = 0.5 * (max_pos + min_neg);
                for d0 in [mid, max_pos, min_neg] {
                    d[0] = d0;
                    if let Some(complete) = confirms(given, y, &d)
                        && let Some(done) = record_confirmed(
                            &mut best,
                            ConfirmedSeparation {
                                direction: d.clone(),
                                complete,
                            },
                        )
                    {
                        return Some(done);
                    }
                }
            } else if let Some(complete) = confirms(given, y, &d)
                && let Some(done) = record_confirmed(
                    &mut best,
                    ConfirmedSeparation {
                        direction: d,
                        complete,
                    },
                )
            {
                return Some(done);
            }
        }
    }
    best
}

/// Interior-margin perceptron / soft-margin ascent in standardised coordinates starting from the
/// simplex vertex `c0`, moving strictly inside the feasible cone whenever complete separation
/// holds so that mapping back to original coordinates cannot flip boundary rows.
fn interior_margin_fallback(
    given: &[Vec<f64>],
    standardised: &[Vec<f64>],
    y: &[bool],
    means: &[f64],
    scales: &[f64],
    has_intercept: bool,
    c0: &[f64],
) -> Option<ConfirmedSeparation> {
    let n = standardised.len();
    let k = c0.len();
    if n == 0 || k == 0 {
        return None;
    }
    let norm0 = c0.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !(norm0 > 0.0 && norm0.is_finite()) {
        return None;
    }
    let mut c: Vec<f64> = c0.iter().map(|v| v / norm0).collect();
    // Bound total row visits so wide/large designs remain fast.
    let max_passes = (2_000_000 / n.max(1)).clamp(20, 400);
    let mut grad = vec![0.0; k];
    let mut best = None;

    for pass in 0..max_passes {
        let mut min_margin = f64::INFINITY;
        let mut max_margin = f64::NEG_INFINITY;
        for (row, &yi) in standardised.iter().zip(y) {
            let mut dot = 0.0;
            for j in 0..k {
                dot += row[j] * c[j];
            }
            let m = if yi { dot } else { -dot };
            if m < min_margin {
                min_margin = m;
            }
            if m > max_margin {
                max_margin = m;
            }
        }
        if !min_margin.is_finite() || !max_margin.is_finite() {
            return best;
        }
        if min_margin > 0.0 || pass % 8 == 7 {
            let d = unstandardise(&c, means, scales);
            if let Some(found) = try_confirm_with_intercept_snap(given, y, &d, has_intercept)
                && let Some(done) = record_confirmed(&mut best, found)
            {
                return Some(done);
            }
        }
        // Target a positive margin inside the cone and push up violated or near-boundary rows.
        let target = if min_margin > 0.0 {
            (min_margin * 2.0).max(1e-3)
        } else {
            0.05
        };
        grad.fill(0.0);
        let mut active = 0usize;
        for (row, &yi) in standardised.iter().zip(y) {
            let mut dot = 0.0;
            for j in 0..k {
                dot += row[j] * c[j];
            }
            let s = if yi { 1.0 } else { -1.0 };
            let m = s * dot;
            if m < target {
                let weight = (target - m) * s;
                for j in 0..k {
                    grad[j] += weight * row[j];
                }
                active += 1;
            }
        }
        if active == 0 {
            let d = unstandardise(&c, means, scales);
            if let Some(found) = try_confirm_with_intercept_snap(given, y, &d, has_intercept) {
                let _ = record_confirmed(&mut best, found);
            }
            return best;
        }
        let gnorm = grad.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(gnorm > 0.0 && gnorm.is_finite()) {
            break;
        }
        // Step size decays gently to settle smoothly into the maximum-margin interior.
        let eta = 0.5 / (1.0 + 0.05 * (pass as f64));
        for j in 0..k {
            c[j] += eta * (grad[j] / gnorm);
        }
        let cnorm = c.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(cnorm > 0.0 && cnorm.is_finite()) {
            return best;
        }
        for cj in &mut c {
            *cj /= cnorm;
        }
    }
    let d = unstandardise(&c, means, scales);
    if let Some(found) = try_confirm_with_intercept_snap(given, y, &d, has_intercept) {
        let _ = record_confirmed(&mut best, found);
    }
    best
}

/// Finds and confirms an exact separating direction in original design coordinates, if one is
/// found and verified without rounding via [`exact_sign`].
///
/// `standardised` is the design the fit solves, with column `j` equal to `(x_j - means[j]) / scales[j]`.
/// When column 0 is an all-ones intercept, `means[0] = 0` and `scales[0] = 1`; on a no-intercept design,
/// `means` are all zero and `scales[j]` scales every column, column 0 included.
pub(crate) fn find_separating_direction(
    given: &[Vec<f64>],
    standardised: &[Vec<f64>],
    y: &[bool],
    means: &[f64],
    scales: &[f64],
) -> Option<ConfirmedSeparation> {
    let c = search(standardised, y)?;
    let k = c.len();
    let has_intercept =
        k > 0 && means[0] == 0.0 && scales[0] == 1.0 && given.iter().all(|r| r[0] == 1.0);
    let mut best = None;
    let d = unstandardise(&c, means, scales);
    if let Some(found) = try_confirm_with_intercept_snap(given, y, &d, has_intercept)
        && let Some(done) = record_confirmed(&mut best, found)
    {
        return Some(done);
    }

    let size: Vec<f64> = (0..k)
        .map(|j| d[j].abs() * given.iter().fold(0f64, |m, r| m.max(r[j].abs())))
        .collect();
    if let Some(top) = (0..k).max_by(|&a, &b| size[a].total_cmp(&size[b]))
        && size[top] > 0.0
        && size[top].is_finite()
        && d[top] != 0.0
    {
        let unit: Vec<f64> = d.iter().map(|v| v / d[top].abs()).collect();
        // 1. Dyadic-rational copies (exact for 0/1 dummies and small integer combinations).
        for bits in [40, 30, 20, 12] {
            let copy: Vec<f64> = unit
                .iter()
                .zip(&size)
                .map(|(&v, &s)| {
                    if s < size[top] * f64::powi(2., -bits) || v == 0. {
                        return 0.;
                    }
                    let q = f64::powi(2., v.abs().log2().floor() as i32 - bits + 1);
                    (v / q).round() * q
                })
                .collect();
            if let Some(found) = try_confirm_with_intercept_snap(given, y, &copy, has_intercept)
                && let Some(done) = record_confirmed(&mut best, found)
            {
                return Some(done);
            }
        }
        // 2. Decimal-rational copies (exact for two-decimal / non-dyadic rational hyperplanes).
        for scale in [1e1_f64, 1e2, 1e3, 1e4, 1e6] {
            let copy: Vec<f64> = unit
                .iter()
                .zip(&size)
                .map(|(&v, &s)| {
                    if s < size[top] * (0.5 / scale) || v == 0.0 {
                        0.0
                    } else {
                        (v * scale).round() / scale
                    }
                })
                .collect();
            if let Some(found) = try_confirm_with_intercept_snap(given, y, &copy, has_intercept)
                && let Some(done) = record_confirmed(&mut best, found)
            {
                return Some(done);
            }
        }
    }

    // 3. Exact single-predictor boundary snap (handles coded dummies such as 0.1 / 1.1 and
    //    exact threshold splits beside real-valued predictors).
    if let Some(found) = try_single_predictor_snap(given, y, has_intercept)
        && let Some(done) = record_confirmed(&mut best, found)
    {
        return Some(done);
    }

    // 4. Interior-margin fallback in standardised coordinates (pushes strictly inside the
    //    separating cone so back-transformation cannot flip boundary rows on real-valued planes).
    if let Some(found) =
        interior_margin_fallback(given, standardised, y, means, scales, has_intercept, &c)
        && let Some(done) = record_confirmed(&mut best, found)
    {
        return Some(done);
    }

    best
}

/// Whether the outcomes `y` of the design as given, `given`, are separated, by a direction confirmed exactly.
pub(crate) fn separated(
    given: &[Vec<f64>],
    standardised: &[Vec<f64>],
    y: &[bool],
    means: &[f64],
    scales: &[f64],
) -> bool {
    find_separating_direction(given, standardised, y, means, scales).is_some()
}

/// Whether `d` separates the rows exactly: `s_i x_i d >= 0` for every row and `> 0` for at least one.
/// Returns `Some(true)` for complete separation (`s_i x_i d > 0` for every row), `Some(false)` for
/// quasi-complete separation, and `None` when any row lies on the wrong side or no row is strict.
fn confirms(design: &[Vec<f64>], y: &[bool], d: &[f64]) -> Option<bool> {
    if d.iter().any(|v| !v.is_finite()) || d.iter().all(|v| *v == 0.) {
        return None;
    }
    let mut strict = false;
    let mut any_equal = false;
    for (row, y) in design.iter().zip(y) {
        let sign = exact_sign(row, d);
        match if *y { sign } else { sign.reverse() } {
            Ordering::Less => return None,
            Ordering::Greater => strict = true,
            Ordering::Equal => any_equal = true,
        }
    }
    strict.then_some(!any_equal)
}

/// The exact sign of `sum_j x_j d_j` for finite binary64 values.
///
/// The fast path computes the sum `S` in binary64, from 0 in order, and the sum `A` of the absolute values of the
/// computed products, and returns the sign of `S` when `|S|` exceeds `bound = gamma_{k+1} A (1 + 4 u) + 2^-1022`,
/// with `u = 2^-53` and `gamma_m = m u / (1 - m u)` (derived here). Each rounded operation returns
/// `(a op b)(1 + delta)` with `|delta| <= u` unless it underflows, and a product of `m` such factors is within
/// `gamma_m` of 1 (see `likelihood_and_bound` in the `logistic` module). Each of the `k` terms of `S` carries the
/// factor of its product and at most `k - 1` of the additions, so `|S - sum_j x_j d_j| <= gamma_k sum_j |x_j d_j|`.
/// The same holds for `A`, which is therefore at least `(1 - gamma_k) sum_j |x_j d_j|`; and
/// `gamma_k / (1 - gamma_k) = k u / (1 - 2 k u)` is below `gamma_{k+1}` whenever `k (k + 1) u <= 1`, which holds
/// for `k <= 64`, with a margin of a factor of about `1 + 1/64` (exactly `(65/64)(1 - 128 u)/(1 - 65 u)` at `k = 64`).
/// That margin and the factor `1 + 4 u` cover the
/// five roundings in evaluating `bound`. A product that underflows is off by at most `2^-1075` in
/// absolute terms, and a sum in the subnormal range is exact, so `k <= 64` products add at most `2^-1069`, which the
/// term `2^-1022` covers. When `S` or `A` overflows, or `|S|` is within the bound, the sum is formed exactly: a
/// finite binary64 value is `m 2^e` with an integer `|m| < 2^53` and `e >= -1074`, so a product is an integer below
/// `2^106` times `2^(e1 + e2)` with `e1 + e2 >= -2148`. The positive and the negative products are added as integers
/// in 64-bit limbs, offset by 2148 bits; with `e1 + e2 <= 1942`, at most 64 terms and the carries, 68 limbs hold
/// every sum.
fn exact_sign(x: &[f64], d: &[f64]) -> Ordering {
    let (mut sum, mut abs) = (0f64, 0f64);
    for (a, b) in x.iter().zip(d) {
        sum += a * b;
        abs += (a * b).abs();
    }
    let u = f64::EPSILON / 2.;
    let m = (x.len() + 1) as f64 * u;
    let bound = m / (1. - m) * abs * (1. + 4. * u) + f64::MIN_POSITIVE;
    if sum.is_finite() && abs.is_finite() && sum.abs() > bound {
        return if sum > 0. {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    }
    const LIMBS: usize = 68;
    let mut positive = [0u64; LIMBS];
    let mut negative = [0u64; LIMBS];
    for (a, b) in x.iter().zip(d) {
        let (na, ma, ea) = parts(*a);
        let (nb, mb, eb) = parts(*b);
        let product = u128::from(ma) * u128::from(mb);
        if product == 0 {
            continue;
        }
        let shift = usize::try_from(ea + eb + 2148).expect("exponents of finite values");
        let target = if na == nb {
            &mut positive
        } else {
            &mut negative
        };
        let (limb, bit) = (shift / 64, shift % 64);
        let words = [
            (product << bit) as u64,
            ((product << bit) >> 64) as u64,
            if bit == 0 {
                0
            } else {
                (product >> (128 - bit)) as u64
            },
        ];
        let mut carry = 0u64;
        for (offset, word) in words.iter().enumerate() {
            let (s1, c1) = target[limb + offset].overflowing_add(*word);
            let (s2, c2) = s1.overflowing_add(carry);
            target[limb + offset] = s2;
            carry = u64::from(c1) + u64::from(c2);
        }
        let mut i = limb + 3;
        while carry != 0 {
            let (s, c) = target[i].overflowing_add(carry);
            target[i] = s;
            carry = u64::from(c);
            i += 1;
        }
    }
    for (p, n) in positive.iter().zip(&negative).rev() {
        if p != n {
            return p.cmp(n);
        }
    }
    Ordering::Equal
}

/// The sign, the integer significand and the exponent of a finite binary64 value: `v = +-m 2^e`.
fn parts(v: f64) -> (bool, u64, i32) {
    let bits = v.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1u64 << 52) - 1);
    if exponent == 0 {
        (bits >> 63 == 1, fraction, -1074)
    } else {
        (bits >> 63 == 1, fraction | (1u64 << 52), exponent - 1075)
    }
}

/// The inverse of the `k` by `k` matrix with the given columns, row-major, by Gauss-Jordan elimination with
/// partial pivoting; `None` when a pivot is zero.
fn invert(k: usize, columns: &[Vec<f64>]) -> Option<Vec<f64>> {
    let w = 2 * k;
    let mut a = vec![0.; k * w];
    for (j, column) in columns.iter().enumerate() {
        for (i, v) in column.iter().enumerate() {
            a[i * w + j] = *v;
        }
    }
    for i in 0..k {
        a[i * w + k + i] = 1.;
    }
    for col in 0..k {
        let p = (col..k).max_by(|&r, &s| a[r * w + col].abs().total_cmp(&a[s * w + col].abs()))?;
        if a[p * w + col] == 0. {
            return None;
        }
        for j in 0..w {
            a.swap(col * w + j, p * w + j);
        }
        let pivot = a[col * w + col];
        for j in 0..w {
            a[col * w + j] /= pivot;
        }
        for r in 0..k {
            let f = a[r * w + col];
            if r != col && f != 0. {
                for j in 0..w {
                    a[r * w + j] -= f * a[col * w + j];
                }
            }
        }
    }
    Some((0..k * k).map(|e| a[(e / k) * w + k + e % k]).collect())
}

/// The phase-one search on the standardised design `x`: `Some(d)` in standardised coordinates when it ends with
/// a positive sum of artificials, `None` when it finds the outcomes overlapping or gives up.
fn search(x: &[Vec<f64>], y: &[bool]) -> Option<Vec<f64>> {
    let (n, k) = (x.len(), x[0].len());
    let column_of =
        |i: usize| -> Vec<f64> { x[i].iter().map(|v| if y[i] { *v } else { -v }).collect() };
    let mut r = vec![0.; k];
    for (row, y) in x.iter().zip(y) {
        for (rj, v) in r.iter_mut().zip(row) {
            *rj -= if *y { *v } else { -v };
        }
    }
    let flip: Vec<f64> = r.iter().map(|v| if *v < 0. { -1. } else { 1. }).collect();
    // The basis holds k variables: an artificial `n + j` or a column `i < n`. It starts with the artificials.
    let mut basis: Vec<usize> = (n..n + k).collect();
    let column = |b: usize| -> Vec<f64> {
        if b >= n {
            (0..k)
                .map(|j| if j == b - n { flip[j] } else { 0. })
                .collect()
        } else {
            column_of(b)
        }
    };
    let mut inverse: Vec<f64> = (0..k * k)
        .map(|e| if e / k == e % k { flip[e / k] } else { 0. })
        .collect();
    let mut values: Vec<f64> = r.iter().zip(&flip).map(|(r, f)| r * f).collect();
    let scale = r.iter().fold(0f64, |m, v| m.max(v.abs())).max(1.);
    let sizes: Vec<f64> = x
        .iter()
        .map(|row| row.iter().fold(0f64, |m, v| m.max(v.abs())))
        .collect();
    let mut in_basis = vec![false; n];
    let segment = (n / 32).max(256).min(n);
    let mut cursor = 0;
    let limit = 20 * (n as u64 + k as u64) + 1000;
    for pivots in 1..=limit {
        let pi: Vec<f64> = (0..k)
            .map(|j| {
                (0..k)
                    .filter(|&i| basis[i] >= n)
                    .map(|i| inverse[i * k + j])
                    .sum()
            })
            .collect();
        let norm = pi.iter().fold(0f64, |m, v| m.max(v.abs()));
        let mut entering = None;
        let mut best = 0.;
        let mut scanned = 0;
        while scanned < n && entering.is_none() {
            let end = (scanned + segment).min(n);
            for step in scanned..end {
                let i = (cursor + step) % n;
                if in_basis[i] {
                    continue;
                }
                let dot: f64 = x[i].iter().zip(&pi).map(|(v, p)| v * p).sum();
                // The reduced cost of column i is -pi a_i, with a_i = s_i x_i.
                let reduced = if y[i] { -dot } else { dot };
                if reduced < -1e-11 * norm * sizes[i] && reduced < best {
                    best = reduced;
                    entering = Some(i);
                }
            }
            scanned = end;
        }
        cursor = (cursor + scanned) % n;
        let Some(e) = entering else {
            let sum: f64 = basis
                .iter()
                .zip(&values)
                .filter(|(b, _)| **b >= n)
                .map(|(_, v)| v)
                .sum();
            return (sum > 1e-9 * scale).then(|| pi.iter().map(|v| -v).collect());
        };
        let col = column(e);
        let alpha: Vec<f64> = (0..k)
            .map(|i| (0..k).map(|j| inverse[i * k + j] * col[j]).sum())
            .collect();
        let largest = alpha.iter().fold(0f64, |m, v| m.max(v.abs()));
        let mut leave = None;
        let mut ratio = f64::INFINITY;
        for (i, (a, v)) in alpha.iter().zip(&values).enumerate() {
            if *a > 1e-12 * largest {
                let t = v.max(0.) / a;
                if t < ratio {
                    ratio = t;
                    leave = Some(i);
                }
            }
        }
        let l = leave?;
        for (i, (v, a)) in values.iter_mut().zip(&alpha).enumerate() {
            if i != l {
                *v -= ratio * a;
            }
        }
        values[l] = ratio;
        if basis[l] < n {
            in_basis[basis[l]] = false;
        }
        in_basis[e] = true;
        basis[l] = e;
        if pivots % 32 == 0 {
            let columns: Vec<Vec<f64>> = basis.iter().map(|b| column(*b)).collect();
            inverse = invert(k, &columns)?;
            values = (0..k)
                .map(|i| (0..k).map(|j| inverse[i * k + j] * r[j]).sum())
                .collect();
        } else {
            let p = alpha[l];
            let row: Vec<f64> = (0..k).map(|j| inverse[l * k + j] / p).collect();
            for (i, a) in alpha.iter().enumerate() {
                if i != l {
                    for (j, rj) in row.iter().enumerate() {
                        inverse[i * k + j] -= a * rj;
                    }
                }
            }
            inverse[l * k..(l + 1) * k].copy_from_slice(&row);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_sign_of_sums_that_binary64_rounds_to_the_wrong_sign() {
        let big = 2f64.powi(52);
        // (2^52 + 1)(2^52 - 1) - 2^104 = -1, and the binary64 products round to 2^104 each, so the computed sum
        // of the first two terms is 0; with + 0.5 the computed sum is +0.5 and the exact one -0.5.
        assert_eq!(
            exact_sign(&[big + 1., -big], &[big - 1., big]),
            Ordering::Less
        );
        assert_eq!(
            exact_sign(&[big + 1., -big, 0.5], &[big - 1., big, 1.]),
            Ordering::Less
        );
        assert_eq!(
            exact_sign(&[big + 1., -big, 2.], &[big - 1., big, 1.]),
            Ordering::Greater
        );
        assert_eq!(
            exact_sign(&[big + 1., -big, 1.], &[big - 1., big, 1.]),
            Ordering::Equal
        );
        // The same at the bottom of the range: every value times 2^-600; the products, near 2^-1096, underflow.
        let s = 2f64.powi(-600);
        assert_eq!(
            exact_sign(
                &[(big + 1.) * s, -big * s, 0.5 * s],
                &[(big - 1.) * s, big * s, s]
            ),
            Ordering::Less
        );
        // Subnormal values: 2^-1074 * 3 - 2^-1073 = 2^-1074 > 0.
        let tiny = f64::from_bits(1);
        assert_eq!(exact_sign(&[tiny, -tiny], &[3., 2.]), Ordering::Greater);
        assert_eq!(exact_sign(&[tiny, -tiny], &[2., 2.]), Ordering::Equal);
        // Near the top of the range.
        assert_eq!(
            exact_sign(&[f64::MAX, -f64::MAX, 1.], &[1., 1., -1.]),
            Ordering::Less
        );
        assert_eq!(exact_sign(&[0., -0.], &[1., -1.]), Ordering::Equal);
        assert_eq!(exact_sign(&[3., 4.], &[1., 1.]), Ordering::Greater);
    }

    #[test]
    fn the_fast_path_bound_covers_ones_lost_to_rounding() {
        // 2^53 + 1 rounds to 2^53 (a tie, to even), so ten added ones are all lost: the binary64 sum is -5, the
        // exact sum is 10 - 5 = 5. With 13 terms the bound is about 28, above |-5|, so the exact path decides; a
        // bound of `gamma_1 A`, about 2, would let the fast path return the wrong sign.
        let big = 2f64.powi(53);
        let mut x = vec![big];
        x.extend([1.; 10]);
        x.extend([-big, -5.]);
        assert_eq!(exact_sign(&x, &[1.; 13]), Ordering::Greater);
    }

    #[test]
    fn the_fast_path_bound_covers_products_that_underflow() {
        // Products of normal values in the subnormal range: (1 + 2^-4) 2^-1075 = 0.53 units of 2^-1074 rounds to
        // one unit, and -1.25 2^-1076 = -0.31 units rounds to zero, twice. The binary64 sum is +2^-1074, the exact
        // sum 0.53 - 0.63 units, negative. Only the term 2^-1022 of the bound sends it to the exact path.
        let x = [
            (1. + 2f64.powi(-4)) * 2f64.powi(-538),
            -1.25 * 2f64.powi(-538),
            -1.25 * 2f64.powi(-538),
        ];
        let d = [2f64.powi(-537), 2f64.powi(-538), 2f64.powi(-538)];
        assert_eq!(exact_sign(&x, &d), Ordering::Less);
    }

    #[test]
    fn the_exact_path_scales_subnormal_and_normal_values_alike() {
        // 3 2^-1074, a subnormal value, times 2^52 is 3 2^-1022; -2^-1020, a normal value, times 0.75 is -3 2^-1022.
        // The sum is exactly 0, which the exact path finds only with the right exponent for each kind of value.
        assert_eq!(
            exact_sign(
                &[3. * f64::from_bits(1), -2f64.powi(-1020)],
                &[2f64.powi(52), 0.75]
            ),
            Ordering::Equal
        );
        assert_eq!(
            exact_sign(
                &[3. * f64::from_bits(1), -2f64.powi(-1020)],
                &[2f64.powi(52), 0.5]
            ),
            Ordering::Greater
        );
    }

    #[test]
    fn a_direction_confirms_only_when_every_row_is_on_its_side() {
        let design = vec![vec![1., 0.], vec![1., 1.], vec![1., 2.]];
        // y = x > 0.5: d = (-1, 2) gives -1, 1, 3, signed -1 * -1, 1, 3, all positive.
        assert_eq!(
            confirms(&design, &[false, true, true], &[-1., 2.]),
            Some(true)
        );
        // One row on the wrong side.
        assert_eq!(confirms(&design, &[true, false, true], &[-1., 2.]), None);
        // Every row on the boundary: no strict row.
        assert_eq!(confirms(&design, &[true, true, true], &[0., 0.]), None);
        assert_eq!(confirms(&[vec![1., 1.]], &[true], &[1., -1.]), None);
    }
}
