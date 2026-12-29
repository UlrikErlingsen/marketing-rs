// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Exact sums of `binary64` numbers, rounded once to the nearest number.
//!
//! Every finite `binary64` number is a whole multiple of `2^-1074`. A sum is kept as two numbers
//! that hold it exactly in ordinary use, by the error-free `TwoSum` transformation (stated and
//! proved in Shewchuk 1997, Sec. 2.3, Theorem 7, p. 8, author PDF
//! <https://people.eecs.berkeley.edu/~jrs/papers/robustr.pdf>; this crate also cites Knuth 1997, not
//! opened). What does not fit there goes into one whole number of 2,176 bits, which covers the full
//! range. The result is therefore a function of the exact sum alone: neither the order of the
//! values nor cancellation between them can change a bit.

use crate::Error;
use crate::bgbb::dd::{self, Dd};

/// `2^512`.
const SCALE_UP: f64 = f64::from_bits((1023_u64 + 512) << 52);
/// `2^400`, above which quotients are formed on a smaller scale.
const LARGE: f64 = f64::from_bits((1023_u64 + 400) << 52);
/// `2^1000`. The two leading numbers stay below it. A value that would take the first past it goes
/// into the whole number.
const LEADING_LIMIT: f64 = f64::from_bits((1023_u64 + 1000) << 52);
/// Digits of 32 bits. The largest number reaches bit 2098, and `2^64` of them reach bit 2162.
const DIGITS: usize = 68;
const DIGIT: i64 = 0xffff_ffff;

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Error-free `TwoSum` (Shewchuk 1997, Theorem 7, p. 8):
/// returns `(s, err)` with `s + err == a + b` exactly, unless `s` overflows.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bv = s - a;
    let err = (a - (s - bv)) + (b - bv);
    (s, err)
}

/// A whole number of units of `2^-1074`: the sum of `digits[i] * 2^(32 i)`.
#[derive(Debug, Clone)]
struct Whole {
    digits: [i64; DIGITS],
    /// Numbers added since the digits were last brought below `2^32`, plus one. Zero when empty.
    added: u32,
}

impl Whole {
    const EMPTY: Self = Self {
        digits: [0; DIGITS],
        added: 0,
    };

    /// Adds a finite number exactly.
    fn add(&mut self, value: f64) {
        let bits = value.to_bits();
        let exponent = (bits >> 52 & 0x7ff) as usize;
        let mantissa = bits & ((1 << 52) - 1);
        // A subnormal number has the unit of the smallest normal ones and no leading bit.
        let (mantissa, shift) = match exponent {
            0 => (mantissa, 0),
            _ => (mantissa | 1 << 52, exponent - 1),
        };
        let wide = u128::from(mantissa) << (shift % 32);
        for (i, digit) in self.digits[shift / 32..][..3].iter_mut().enumerate() {
            let part = (wide >> (32 * i)) as i64 & DIGIT;
            *digit += if bits >> 63 == 0 { part } else { -part };
        }
        self.added = self.added.max(1) + 1;
        // Each number moves a digit by less than 2^32, so 2^30 of them stay far from 2^63.
        if self.added > 1 << 30 {
            self.carry();
        }
    }

    /// Brings every digit but the last into `0..2^32`. The last one keeps the sign.
    fn carry(&mut self) {
        let mut carry = 0;
        for digit in &mut self.digits[..DIGITS - 1] {
            let v = *digit + carry;
            *digit = v & DIGIT;
            carry = v >> 32;
        }
        self.digits[DIGITS - 1] += carry;
        self.added = 1;
    }

    /// The nearest number, ties to even, divided by `2^512` when `small` is set. Infinite on overflow.
    fn nearest(mut self, small: bool) -> f64 {
        self.carry();
        let negative = self.digits[DIGITS - 1] < 0;
        if negative {
            for digit in &mut self.digits {
                *digit = -*digit;
            }
            self.carry();
        }
        let Some(top) = self.digits.iter().rposition(|&d| d != 0) else {
            return 0.0;
        };
        // The three leading digits hold more than 53 bits, or all of the number.
        let low = top.saturating_sub(2);
        let lead = self.digits[low..=top]
            .iter()
            .rev()
            .fold(0_u128, |lead, &d| lead << 32 | d as u128);
        let below = self.digits[..low].iter().any(|&d| d != 0);
        let drop = (128 - lead.leading_zeros()).saturating_sub(53);
        let mut kept = (lead >> drop) as u64;
        if drop > 0 {
            let half = 1_u128 << (drop - 1);
            let rest = lead & ((half << 1) - 1);
            if rest > half || (rest == half && (below || kept & 1 == 1)) {
                kept += 1;
            }
        }
        // `kept * 2^shift` units: the leading bit of `kept` adds one to the exponent field.
        let shift = 32 * low as u64 + u64::from(drop);
        let shift = if small {
            shift.saturating_sub(512)
        } else {
            shift
        };
        let bits = ((shift << 52) + kept).min(f64::INFINITY.to_bits());
        let size = f64::from_bits(bits);
        if negative { -size } else { size }
    }
}

/// A sum above zero that others are divided by.
pub(crate) struct Divisor {
    /// The sum with about 32 digits, when it has an ordinary size.
    double: Option<Dd>,
    /// The nearest number to the sum.
    rounded: f64,
}

/// The exact sum of finite `binary64` numbers.
///
/// It equals `leading + rest + whole`. Ordinary sums stay in the first two, without allocation.
#[derive(Debug, Clone, Default)]
pub(crate) struct ExactSum {
    leading: f64,
    rest: f64,
    whole: Option<Box<Whole>>,
}

impl ExactSum {
    /// Creates an empty exact accumulator with zero heap allocation.
    #[inline]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Collect finite terms. Callers must bound the terms or check each one first.
    #[inline]
    pub(crate) fn from_finite(values: impl IntoIterator<Item = f64>) -> Self {
        let mut total = Self::new();
        for v in values {
            total.add(v);
        }
        total
    }

    /// The exact sum of a finite column. Independent lanes keep two
    /// parts each. If even one remainder needs another part or a lane
    /// overflows, go through the general accumulator instead.
    pub(crate) fn column(values: &[f64]) -> Self {
        let mut leading = [0.0; 8];
        let mut rest = [0.0; 8];
        let mut missed = [0_u64; 8];
        let (chunks, remainder) = values.as_chunks::<8>();
        for chunk in chunks {
            for j in 0..8 {
                let (s, e) = two_sum(leading[j], chunk[j]);
                let (r, tail) = two_sum(rest[j], e);
                leading[j] = s;
                rest[j] = r;
                missed[j] |= tail.to_bits();
            }
        }
        if missed.iter().any(|bits| bits << 1 != 0) {
            return Self::from_finite(values.iter().copied());
        }
        Self::from_finite(
            leading
                .into_iter()
                .chain(rest)
                .chain(remainder.iter().copied()),
        )
    }

    /// Resets the accumulator to zero while retaining any allocated capacity.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.leading = 0.0;
        self.rest = 0.0;
        if let Some(whole) = self.whole.as_mut().filter(|w| w.added > 0) {
            **whole = Whole::EMPTY;
        }
    }

    /// Adds a finite `f64` value to the accumulator.
    ///
    /// Callers must validate finiteness before calling `add`.
    #[inline]
    pub(crate) fn add(&mut self, value: f64) {
        debug_assert!(value.is_finite());
        let (leading, err) = two_sum(self.leading, value);
        if leading.abs() >= LEADING_LIMIT {
            return self.spill(value);
        }
        self.leading = leading;
        if err != 0.0 {
            let (rest, err) = two_sum(self.rest, err);
            self.rest = rest;
            if err != 0.0 {
                self.spill(err);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn spill(&mut self, value: f64) {
        if value.is_finite() {
            self.whole
                .get_or_insert_with(|| Box::new(Whole::EMPTY))
                .add(value);
        } else {
            // Stays, so that every result is refused.
            self.leading = f64::NAN;
        }
    }

    /// Adds all components of `other` multiplied by `-1.0`.
    pub(crate) fn sub_assign(&mut self, other: &Self) {
        self.merge(other, -1);
    }

    /// Adds the exact sum of `other`.
    pub(crate) fn add_assign(&mut self, other: &Self) {
        self.merge(other, 1);
    }

    fn merge(&mut self, other: &Self, sign: i32) {
        self.add(f64::from(sign) * other.leading);
        self.add(f64::from(sign) * other.rest);
        if let Some(theirs) = other.whole.as_ref().filter(|w| w.added > 0) {
            let mut theirs = theirs.clone();
            theirs.carry();
            let ours = self.whole.get_or_insert_with(|| Box::new(Whole::EMPTY));
            ours.carry();
            for (a, b) in ours.digits.iter_mut().zip(&theirs.digits) {
                *a += i64::from(sign) * b;
            }
        }
    }

    /// Whether the exact sum is above that of `other`.
    pub(crate) fn is_above(&self, other: &Self) -> bool {
        let ((a, a_scale), (b, b_scale)) = (self.rounded(), other.rounded());
        if a_scale == b_scale && a != b {
            // Rounding keeps the order of two sums, or makes them equal.
            return a > b;
        }
        let mut diff = self.clone();
        diff.sub_assign(other);
        diff.is_positive()
    }

    /// Adds `a * b` without rounding. `false` when the product is too large to store.
    ///
    /// The products of one `a` keep the order of the `b`, also where they are too small to be exact.
    #[inline]
    pub(crate) fn add_product(&mut self, a: f64, b: f64) -> bool {
        let product = dd::two_prod(a, b);
        if !product.hi.is_finite() {
            return false;
        }
        self.add(product.hi);
        if product.lo != 0.0 {
            self.add(product.lo);
        }
        true
    }

    /// The quotient of two sums, divided with about 32 digits where both have an ordinary size. `total` is above zero.
    pub(crate) fn over(&self, total: &Self, overflow_msg: &'static str) -> Result<f64, Error> {
        self.over_divisor(&total.divisor(overflow_msg)?, overflow_msg)
    }

    /// This sum, made ready to divide many others by [`over_divisor`](Self::over_divisor).
    pub(crate) fn divisor(&self, overflow_msg: &'static str) -> Result<Divisor, Error> {
        let double = self.double();
        let rounded = match double {
            Some(all) => all.hi,
            None => self.sum(overflow_msg)?,
        };
        Ok(Divisor { double, rounded })
    }

    /// [`over`](Self::over) a sum that was made ready before.
    pub(crate) fn over_divisor(
        &self,
        total: &Divisor,
        overflow_msg: &'static str,
    ) -> Result<f64, Error> {
        match (self.double(), total.double) {
            (Some(part), Some(all)) => Ok(dd::div(part, all).hi),
            _ => self.div_by(total.rounded, overflow_msg),
        }
    }

    /// The nearest number to the exact sum, as `(v, scale)` with the value `v * scale`. The scale is
    /// `2^512` when the sum is large, so that a quotient of it can be formed before it overflows.
    #[inline]
    fn rounded(&self) -> (f64, f64) {
        match &self.whole {
            Some(whole) if whole.added > 0 && !self.leading.is_nan() => self.rounded_whole(whole),
            _ => (normalize_zero(self.leading + self.rest), 1.0),
        }
    }

    #[cold]
    #[inline(never)]
    fn rounded_whole(&self, whole: &Whole) -> (f64, f64) {
        let mut total = whole.clone();
        total.add(self.leading);
        total.add(self.rest);
        let v = total.clone().nearest(false);
        if v.abs() < LARGE {
            (v, 1.0)
        } else {
            (total.nearest(true), SCALE_UP)
        }
    }

    /// Returns the rounded finite sum, or `ErrorKind::OutOfRange` if the true sum overflows `binary64`.
    #[inline]
    pub(crate) fn sum(&self, overflow_msg: &'static str) -> Result<f64, Error> {
        self.quotient(1.0, overflow_msg)
    }

    /// Returns `true` if the exact accumulated sum is strictly zero.
    #[allow(dead_code)]
    pub(crate) fn is_exact_zero(&self) -> bool {
        self.rounded().0 == 0.0
    }

    /// Whether the exact sum is zero or positive. A nonzero sum of
    /// binary64 terms is at least one subnormal step from zero.
    #[inline]
    pub(crate) fn is_nonnegative(&self) -> bool {
        self.rounded().0 >= 0.0
    }

    /// Whether the exact sum is above zero.
    pub(crate) fn is_positive(&self) -> bool {
        self.rounded().0 > 0.0
    }

    /// Compare two averages by cross multiplication. The carried digits
    /// take 32 bits and the counts fit in usize, so the products and the
    /// carry fit in i128. This also handles unequal group sizes.
    pub(crate) fn mean_above(&self, n: usize, other: &Self, m: usize) -> bool {
        if n == m {
            let mut diff = self.clone();
            diff.sub_assign(other);
            return diff.is_positive();
        }
        let digits = |sum: &Self| {
            let mut total = sum.whole.as_deref().cloned().unwrap_or(Whole::EMPTY);
            total.add(sum.leading);
            total.add(sum.rest);
            total.carry();
            total.digits
        };
        let mut carry = 0i128;
        let mut nonzero = false;
        for (x, y) in digits(self).into_iter().zip(digits(other)) {
            let diff = carry + i128::from(x) * m as i128 - i128::from(y) * n as i128;
            nonzero |= diff & i128::from(DIGIT) != 0;
            carry = diff >> 32;
        }
        carry > 0 || (carry == 0 && nonzero)
    }

    /// Returns the rounded arithmetic mean `sum / count` without spurious intermediate sum overflow.
    #[inline]
    pub(crate) fn mean(&self, count: usize, overflow_msg: &'static str) -> Result<f64, Error> {
        debug_assert!(count > 0);
        self.quotient(count as f64, overflow_msg)
    }

    /// Mean of finite values, keeping the remainder through division. Rounding the sum
    /// first can move even the mean of identical values. The first quotient can round
    /// past the largest finite number, though the mean of the inputs cannot.
    pub(crate) fn mean_parts(&self, count: usize, overflow_msg: &'static str) -> Result<Dd, Error> {
        debug_assert!(count > 0);
        let (sum, scale) = self.rounded();
        let guess = (sum / count as f64 * scale).clamp(-f64::MAX, f64::MAX);
        let mut rest = self.clone();
        if !rest.add_product(-guess, count as f64) {
            // The product need not fit even though every term does.
            for _ in 0..count {
                rest.add(-guess);
            }
        }
        let mean = dd::two_sum(guess, rest.mean(count, overflow_msg)?);
        if mean.hi.is_finite() {
            Ok(mean)
        } else {
            Err(Error::out_of_range(overflow_msg))
        }
    }

    /// The sum as a leading part and a correction, when it is neither huge nor tiny.
    pub(crate) fn double(&self) -> Option<Dd> {
        let (hi, scale) = self.rounded();
        if scale != 1.0 || !(1.0 / LARGE..LARGE).contains(&hi.abs()) {
            return None;
        }
        let mut rest = self.clone();
        rest.add(-hi);
        Some(dd::two_sum(hi, rest.rounded().0))
    }

    /// The sum with about 32 digits, with zero included, or `None` when it is too large or too small.
    pub(crate) fn double_or_zero(&self) -> Option<Dd> {
        if self.is_exact_zero() {
            return Some(dd::ZERO);
        }
        self.double()
    }

    /// The share `self / total` of two nonnegative sums, divided with about 32 digits.
    ///
    /// Dividing two rounded sums can miss a share such as 5/6 by one step, which moves a quantile.
    pub(crate) fn share_of(&self, total: &Self, overflow_msg: &'static str) -> Result<f64, Error> {
        if let (Some(part), Some(all)) = (self.double(), total.double())
            && part.hi > 0.0
        {
            return Ok(dd::div(part, all).hi);
        }
        self.div_by(total.sum(overflow_msg)?, overflow_msg)
    }

    /// Returns the rounded quotient `sum / denom` without spurious intermediate sum overflow.
    #[inline]
    pub(crate) fn div_by(&self, denom: f64, overflow_msg: &'static str) -> Result<f64, Error> {
        debug_assert!(denom.is_finite() && denom > 0.0);
        self.quotient(denom, overflow_msg)
    }

    #[inline]
    fn quotient(&self, denom: f64, overflow_msg: &'static str) -> Result<f64, Error> {
        let (v, scale) = self.rounded();
        let v = normalize_zero(v / denom * scale);
        if v.is_finite() {
            Ok(v)
        } else {
            Err(Error::out_of_range(overflow_msg))
        }
    }
}

/// Computes the mean of a non-empty finite slice from its exact sum, rounded once, divided by the
/// length.
pub(crate) fn exact_mean(values: &[f64], overflow_msg: &'static str) -> Result<f64, Error> {
    let mut acc = ExactSum::new();
    for &v in values {
        acc.add(v);
    }
    let mean = acc.mean(values.len(), overflow_msg)?;
    // Rounding the sum and then the quotient can take the mean of equal values past them.
    let low = values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok(if mean < low {
        low
    } else if mean > high {
        high
    } else {
        mean
    })
}

/// What the rounding of `mean` left over: the mean of `v - mean`.
///
/// `v - mean - rest` is then centred also when the values differ by only a few rounding steps.
pub(crate) fn mean_rest(
    values: &[f64],
    mean: f64,
    overflow_msg: &'static str,
) -> Result<f64, Error> {
    let mut acc = ExactSum::new();
    for &v in values {
        acc.add(v);
        acc.add(-mean);
    }
    acc.mean(values.len(), overflow_msg)
}

/// A whole number of at most 106 bits.
pub(crate) fn whole_number(v: u128) -> Dd {
    let hi = v as f64;
    let rounded = hi as u128;
    let lo = if rounded > v {
        -((rounded - v) as f64)
    } else {
        (v - rounded) as f64
    };
    Dd { hi, lo }
}

/// An exact sum of values times whole numbers. A difference of means is such a sum over the product of their counts,
/// so that no rounding can change its sign or hide that it is zero.
#[derive(Clone)]
pub(crate) struct CountedSum {
    sum: ExactSum,
    /// A power of two that the values are divided by, one unless a product could overflow.
    scale: f64,
}

impl CountedSum {
    /// An empty sum for these values.
    pub(crate) fn new(a: &[f64], b: &[f64]) -> Self {
        let largest = a.iter().chain(b).fold(0.0_f64, |max, v| max.max(v.abs()));
        Self {
            sum: ExactSum::new(),
            scale: if largest > LARGE {
                power_of_two_below(largest)
            } else {
                1.0
            },
        }
    }

    /// An empty sum for values up to `largest` in size, whose counts need not be whole. Tiny values are scaled up,
    /// so that no product loses digits below the normal range.
    pub(crate) fn up_to(largest: f64) -> Self {
        let ordinary = largest == 0.0 || (1.0 / LARGE..=LARGE).contains(&largest);
        Self {
            sum: ExactSum::new(),
            scale: if ordinary {
                1.0
            } else {
                power_of_two_below(largest)
            },
        }
    }

    /// Adds one value once.
    #[inline]
    pub(crate) fn add_once(&mut self, value: f64) {
        self.sum.add(value / self.scale);
    }

    /// Whether the sum is exactly zero.
    pub(crate) fn is_exact_zero(&self) -> bool {
        self.sum.is_exact_zero()
    }

    pub(crate) fn add(&mut self, value: f64, count: Dd) {
        for part in [count.hi, count.lo] {
            if part != 0.0 {
                let product = dd::two_prod(value / self.scale, part);
                self.sum.add(product.hi);
                self.sum.add(product.lo);
            }
        }
    }

    /// The sum divided by `total`, a product of counts.
    pub(crate) fn over(&self, total: Dd, overflow_msg: &'static str) -> Result<f64, Error> {
        let share = match self.sum.double() {
            Some(sum) => dd::div(sum, total).hi,
            None => self.sum.div_by(total.hi, overflow_msg)?,
        };
        let value = normalize_zero(share * self.scale);
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Error::out_of_range(overflow_msg))
        }
    }
}

/// `mean(a) - mean(b)` of two non-empty slices, from one exact sum and rounded once: neither a large common offset nor
/// cancelling giants lose digits, and equal means give zero.
pub(crate) fn exact_mean_diff(
    a: &[f64],
    b: &[f64],
    overflow_msg: &'static str,
) -> Result<f64, Error> {
    let mut sum = CountedSum::new(a, b);
    let (n_a, n_b) = (a.len() as u128, b.len() as u128);
    if n_a == n_b {
        a.iter().for_each(|&v| sum.add(v, dd::ONE));
        b.iter().for_each(|&v| sum.add(-v, dd::ONE));
        return sum.over(whole_number(n_a), overflow_msg);
    }
    a.iter().for_each(|&v| sum.add(v, whole_number(n_b)));
    b.iter().for_each(|&v| sum.add(-v, whole_number(n_a)));
    sum.over(whole_number(n_a * n_b), overflow_msg)
}

/// `(mean(d) - mean(c)) - (mean(b) - mean(a))` of four non-empty cells, from one exact sum and rounded once, so that the
/// order of the rows does not matter.
pub(crate) fn exact_change_diff(
    cells: [&[f64]; 4],
    overflow_msg: &'static str,
) -> Result<f64, Error> {
    let mut sum = CountedSum::new(&cells[..2].concat(), &cells[2..].concat());
    let rows = cells.map(|cell| cell.len() as u128);
    let equal = rows.iter().all(|&n| n == rows[0]);
    for (k, cell) in cells.into_iter().enumerate() {
        let others = (0..4).filter(|&j| j != k).map(|j| rows[j]).product();
        let count = if equal { dd::ONE } else { whole_number(others) };
        let sign = if k == 0 || k == 3 { 1.0 } else { -1.0 };
        cell.iter().for_each(|&v| sum.add(sign * v, count));
    }
    let total = if equal {
        whole_number(rows[0])
    } else {
        dd::mul(
            whole_number(rows[0] * rows[1]),
            whole_number(rows[2] * rows[3]),
        )
    };
    sum.over(total, overflow_msg)
}

/// Whether `v` counts as stored the way it is on paper.
///
/// Those are the whole numbers, and fractions such as 0.375 whose last bits are zero. About 1 in 4,096 numbers that
/// were rounded looks like that and counts too.
pub(crate) fn is_stored_exactly(v: f64) -> bool {
    const WHOLE: f64 = (1u64 << 53) as f64;
    const LAST_BITS: u64 = (1 << 12) - 1;
    (v.abs() <= WHOLE && v == v.trunc()) || v.to_bits() & LAST_BITS == 0
}

/// How far `v` is taken to be from the number that was meant: half of its last digit, or zero by
/// the rule of [`is_stored_exactly`].
pub(crate) fn storage_rounding(v: f64) -> f64 {
    if is_stored_exactly(v) {
        0.0
    } else {
        (v.abs().next_up() - v.abs()) / 2.0
    }
}

/// The largest power of two that is not above `x`, for finite `x > 0`.
pub(crate) fn power_of_two_below(x: f64) -> f64 {
    let bits = x.to_bits();
    if x.is_normal() {
        f64::from_bits(bits & (0x7ff_u64 << 52))
    } else {
        f64::from_bits(1 << bits.ilog2())
    }
}

/// `sum u^2 - (sum u)^2 / n` for deviations `u` from a rounded mean.
///
/// The second term removes the rounding of the mean. It matters when the values differ by only a
/// few rounding steps.
pub(crate) fn centered_squares(
    deviations: impl ExactSizeIterator<Item = f64>,
    overflow_msg: &'static str,
) -> Result<f64, Error> {
    let len = deviations.len() as f64;
    let mut sum = ExactSum::new();
    let mut squares = ExactSum::new();
    for u in deviations {
        sum.add(u);
        squares.add(u * u);
    }
    let sum = sum.sum(overflow_msg)?;
    let squares = squares.sum(overflow_msg)?;
    Ok((squares - sum * sum / len).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_of_products_are_added_and_compared_exactly() {
        let of = |terms: &[(f64, f64)]| {
            let mut sum = ExactSum::new();
            assert!(terms.iter().all(|&(a, b)| sum.add_product(a, b)));
            sum
        };
        // The square of 1 + 2^-52 needs more digits than a double has.
        let next = 1.0 + f64::EPSILON;
        let (square, near) = (of(&[(next, next)]), of(&[(1.0, 1.0 + 2.0 * f64::EPSILON)]));
        assert_eq!(square.sum("").unwrap(), near.sum("").unwrap());
        assert!(square.is_above(&near) && !near.is_above(&square) && !square.is_above(&square));
        let (large, larger) = (of(&[(1e300, 3.0)]), of(&[(1e300, 3.0), (1e-300, 1e-10)]));
        assert!(larger.is_above(&large) && !large.is_above(&larger));
        let mut both = larger.clone();
        both.add_assign(&square);
        both.sub_assign(&large);
        both.sub_assign(&square);
        assert_eq!(both.sum("").unwrap(), 1e-310);
        assert!(!ExactSum::new().add_product(1e200, 1e200));
        assert_eq!(
            of(&[(1e300, 3.0)]).over(&of(&[(1e300, 2.0)]), "").unwrap(),
            1.5
        );
    }

    #[test]
    fn cancelling_giants_are_exact_and_order_invariant() {
        let cases: &[&[f64]] = &[
            &[1e308, 10.0, -1e308],
            &[10.0, 1e308, -1e308],
            &[-1e308, 10.0, 1e308],
            &[1e40, 1e20, 10.0, -1e40, -1e20],
            &[1e308, 1e150, 10.0, -1e308, -1e150],
        ];
        for vals in cases {
            let mut acc = ExactSum::new();
            for &v in *vals {
                acc.add(v);
            }
            assert_eq!(acc.sum("overflow").unwrap(), 10.0, "vals={vals:?}");
        }
    }

    #[test]
    fn huge_mean_does_not_spuriously_overflow() {
        let m1 = exact_mean(&[1e308, 1e308, -1e308], "overflow").unwrap();
        assert!((m1 - 1e308 / 3.0).abs() <= 1e-14 * (1e308 / 3.0));
        let m2 = exact_mean(&[f64::MAX, f64::MAX], "overflow").unwrap();
        assert_eq!(m2, f64::MAX);
    }

    #[test]
    fn cross_band_cancellation_to_subnormal_is_exact() {
        let vals = [1e308, 1e-315, -1e308];
        let mut acc = ExactSum::new();
        for &v in &vals {
            acc.add(v);
        }
        assert_eq!(acc.sum("overflow").unwrap(), 1e-315);
    }

    #[test]
    fn exact_mean_diff_cancels_large_common_offset() {
        let a = [1e15 + 1.0, 1e15 + 3.0];
        let b = [1e15 + 0.0, 1e15 + 1.0, 1e15 + 2.0];
        assert_eq!(exact_mean_diff(&a, &b, "overflow").unwrap(), 1.0);
        let (a, b) = ([1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(exact_mean_diff(&a, &b, "overflow").unwrap(), 0.0);
        let (a, b) = ([1e308, -1e308, 3e307], [1e308, 0.0]);
        let diff = exact_mean_diff(&a, &b, "overflow").unwrap();
        assert!((diff / -4e307 - 1.0).abs() < 1e-15);
    }
    fn draw(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Finite values whose exponents lie within `spread` of each other around `centre`.
    fn wide_values(state: &mut u64, spread: u64, centre: u64) -> Vec<f64> {
        let n = 1 + draw(state) % 40;
        let mut values: Vec<f64> = (0..n)
            .map(|_| {
                let exponent = (centre + draw(state) % spread).min(2030);
                // Few bits half of the time, so that sums end exactly halfway between two numbers.
                let bits = draw(state) & ((1 << 52) - 1);
                let bits = if draw(state).is_multiple_of(2) {
                    bits & !((1 << 49) - 1)
                } else {
                    bits
                };
                f64::from_bits((draw(state) & (1 << 63)) | (exponent << 52) | bits)
            })
            .collect();
        for i in 0..values.len() {
            if draw(state).is_multiple_of(4) {
                values.push(-values[i]);
            }
        }
        values
    }

    fn nearest(values: &[f64]) -> f64 {
        use num_bigint::BigInt;
        // Every finite number is a whole multiple of 2^-1074.
        let total: BigInt = values
            .iter()
            .map(|v| {
                let bits = v.to_bits();
                let (exponent, mantissa) = (bits >> 52 & 0x7ff, bits & ((1 << 52) - 1));
                let whole = if exponent == 0 {
                    BigInt::from(mantissa)
                } else {
                    BigInt::from(mantissa | 1 << 52) << (exponent - 1)
                };
                if v.is_sign_negative() { -whole } else { whole }
            })
            .sum();
        let size = total.magnitude();
        let drop = size.bits().saturating_sub(53);
        let mut kept = size >> drop;
        let rest = size - (&kept << drop);
        let half = if drop == 0 {
            rest.clone() + 1_u32
        } else {
            num_bigint::BigUint::from(1_u32) << (drop - 1)
        };
        if rest > half || (rest == half && kept.bit(0)) {
            kept += 1_u32;
        }
        let kept = u64::try_from(kept).unwrap() as f64;
        let mut power = drop as i32;
        let mut value = kept * f64::from_bits(1);
        if kept >= 2_f64.powi(52) && power > 0 {
            value = kept * 2_f64.powi(-1000);
            power -= 74;
            while power > 1000 {
                value *= 2_f64.powi(1000);
                power -= 1000;
            }
            value *= 2_f64.powi(power.max(-1000));
        }
        if total.sign() == num_bigint::Sign::Minus {
            -value
        } else {
            value
        }
    }

    #[test]
    #[cfg(not(debug_assertions))]
    fn a_value_that_is_not_finite_is_never_lost() {
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for values in [[1.0, bad, 1.0], [bad, 1e300, 1e-300], [1e300, 1e-300, bad]] {
                let mut sum = ExactSum::new();
                for v in values {
                    sum.add(v);
                }
                assert!(sum.sum("overflow").is_err(), "{values:?}");
                assert!(!sum.is_exact_zero());
            }
        }
    }

    #[test]
    fn sum_is_the_nearest_number_in_every_order() {
        let mut state = 0x9e37_79b9_7f4a_7c15;
        for round in 0..60_000 {
            let spread = [3, 60, 120, 400, 1500, 2030][round % 6];
            let centre = 1 + draw(&mut state) % (2031 - spread).max(1);
            let mut values = wide_values(&mut state, spread, centre);
            let want = nearest(&values);
            for _ in 0..3 {
                let i = draw(&mut state) as usize % values.len();
                values.rotate_left(i);
                let j = draw(&mut state) as usize % values.len();
                values.swap(0, j);
                let mut sum = ExactSum::new();
                for &v in &values {
                    sum.add(v);
                }
                let got = sum.sum("overflow").unwrap();
                assert_eq!(
                    got.to_bits(),
                    normalize_zero(want).to_bits(),
                    "{got:e} {want:e} {values:?}"
                );
            }
        }
    }
}
