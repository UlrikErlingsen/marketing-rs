//! A least-squares fit that is perfect or nearly so, worked out again with about 32 digits.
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

//! In `binary64` such a fit leaves residuals and small coefficients that consist of rounding, and
//! a t-statistic would compare one rounding with another. The fits of `driver`, `pricing` and `reach` that
//! leave next to nothing come here.

use crate::bgbb::dd::{self, Dd};
use crate::exact_sum::{
    ExactSum, exact_mean, is_stored_exactly, power_of_two_below, storage_rounding,
};
use crate::experiment::typed::{Steps, own_allowance, whole_steps};
use crate::products::{Products, RowSum, row_sum};
use crate::{Error, cholesky};
use std::borrow::Cow;
use std::collections::VecDeque;

/// Allow four last places for a predictor computed before it was
/// recorded. Whole numbers and simple binary fractions have no radius.
pub(crate) fn radius(value: f64) -> f64 {
    let half = crate::exact_sum::storage_rounding(value);
    if half.is_infinite() {
        4. * (f64::MAX - f64::MAX.next_down())
    } else {
        8. * half
    }
}

/// Whether rounding explains every difference between the values of a predictor.
///
/// The share covers a difference of larger numbers, such as a list price less a sale price, which
/// carries the rounding of those numbers. Whole numbers have to be equal.
pub(crate) fn constant(values: impl Iterator<Item = f64>) -> bool {
    let (low, high, whole) = extent(values);
    close(low, high, whole)
}

/// How far rounding can have moved a value, so that two equal values differ by up to [`SHARE`] of
/// their size as in [`constant`]. It is zero for a number stored as it is on paper. A typed decimal
/// carries less than a calculated one, but nothing tells them apart, so both get the same allowance.
pub(crate) fn rounding(v: f64) -> f64 {
    let share = 0.5 * SHARE * v.abs();
    if is_stored_exactly(v) {
        0.0
    } else if share.is_normal() {
        share
    } else {
        share.max(storage_rounding(v))
    }
}

/// A column less its mean, with about 32 digits, in units of its size. Returns the mean and the unit too, a power of two.
pub(crate) fn centered(column: impl Iterator<Item = f64> + Clone) -> (Vec<Dd>, Dd, f64) {
    let size = column.clone().fold(0.0_f64, |max, v| max.max(v.abs()));
    let unit = if size > 0.0 {
        power_of_two_below(size)
    } else {
        1.0
    };
    let first = column.clone().next().unwrap_or(0.0) / unit;
    let steps: Vec<Dd> = column.map(|v| dd::two_diff(v / unit, first)).collect();
    let sum = steps.iter().fold(dd::ZERO, |sum, &d| dd::add(sum, d));
    let mean = dd::div(sum, Dd::from_f64(steps.len().max(1) as f64));
    let values = steps.iter().map(|&d| dd::sub(d, mean)).collect();
    (values, dd::add_f64(mean, first), unit)
}

/// A column on paper with what [`centered`] says of it. The values less the mean are worked out when they are read.
struct Centered {
    typed: bool,
    numbers: Vec<f64>,
    mean: Dd,
    unit: f64,
    largest: f64,
    rounding: fn(f64) -> f64,
}

impl Centered {
    fn new(column: impl Iterator<Item = f64>, rounding: fn(f64) -> f64) -> Self {
        let column: Vec<f64> = column.collect();
        let paper = on_paper(&column);
        let typed = matches!(paper, Cow::Owned(_));
        let numbers = paper.into_owned();
        let (values, mean, unit) = centered(numbers.iter().copied());
        let largest = values.iter().fold(0.0_f64, |max, v| max.max(v.hi.abs()));
        Self {
            typed,
            numbers,
            mean,
            unit,
            largest,
            rounding,
        }
    }

    fn value(&self, row: usize) -> Dd {
        dd::sub(Dd::from_f64(self.numbers[row] / self.unit), self.mean)
    }

    /// How far rounding can have moved the value: not at all when the column is typed.
    fn moved(&self, row: usize) -> f64 {
        (self.rounding)(self.numbers[row]) / self.unit
    }
}

/// Sum of centered products of two columns in whole steps. Work out
/// n sum(x y) - sum(x) sum(y) exactly before dividing. Each column sum
/// fits in two doubles (at most 53 bits per entry and 53 for the count).
/// Splitting each product keeps even a single unit after cancellation.
pub(crate) fn typed_cross(x: &[f64], y: &[f64]) -> Dd {
    let n = x.len() as f64;
    let (mut sx, mut sy) = (0_i128, 0_i128);
    let mut numerator = ExactSum::new();
    for (&a, &b) in x.iter().zip(y) {
        sx += a as i128;
        sy += b as i128;
        let xy = dd::two_prod(a, b);
        numerator.add_product(n, xy.hi);
        numerator.add_product(n, xy.lo);
    }
    let parts = |v: i128| {
        let hi = v as f64;
        [hi, (v - hi as i128) as f64]
    };
    for a in parts(sx) {
        for b in parts(sy) {
            numerator.add_product(-a, b);
        }
    }
    let sum = numerator
        .double_or_zero()
        .expect("bounded integer products");
    dd::div(sum, Dd::from_f64(n))
}

/// Whether rounding explains every cross product of the centered outcome with a predictor, and with the fitted values
/// too. Then there is no effect that a share could divide or a direction could point to.
///
/// The allowance follows the values: a predictor counts with its rounding times the distance of the
/// outcome from its mean, and the outcome likewise. A column of numbers that are typed with the same few decimals counts
/// as it is on paper. Two typed columns have an exact test for zero.
/// `rounding` says how far another value can have moved: [`rounding`], or [`storage_rounding`].
pub(crate) fn no_effect<C: Iterator<Item = f64>>(
    predictors: impl Iterator<Item = C>,
    outcome: &[f64],
    rounding: fn(f64) -> f64,
) -> bool {
    let y = Centered::new(outcome.iter().copied(), rounding);
    let mut columns = Vec::new();
    let mut crosses = Vec::new();
    for column in predictors {
        let x = Centered::new(column, rounding);
        if x.typed && y.typed {
            if typed_cross(&x.numbers, &y.numbers).hi != 0.0 {
                return false;
            }
            crosses.push(dd::ZERO);
        } else {
            let mut cross = ExactSum::new();
            let mut allowance = RowSum::default();
            allowance.add(dd::NOTHING_LEFT * outcome.len() as f64 * x.largest * y.largest);
            for i in 0..outcome.len() {
                let (a, b) = (x.value(i), y.value(i));
                let product = dd::mul(a, b);
                cross.add(product.hi);
                cross.add(product.lo);
                allowance.add(a.hi.abs() * y.moved(i) + b.hi.abs() * x.moved(i));
            }
            let cross = cross.double_or_zero().unwrap_or_else(|| {
                Dd::from_f64(
                    cross
                        .sum("Centered product overflowed.")
                        .unwrap_or(f64::INFINITY),
                )
            });
            if cross.hi.abs() > allowance.total() {
                return false;
            }
            crosses.push(cross);
        }
        columns.push(x);
    }
    columns.len() < 2
        || crosses.iter().all(|v| v.hi == 0.0)
        || no_joint_effect(&columns, &y, &crosses)
}

/// The part of [`no_effect`] that asks the predictors together. Two that move together can each show next to nothing
/// while their difference explains the outcome.
///
/// Let `x[j]` and `y` be the centered columns, `b` the coefficients of a least-squares fit and `f = sum_j b[j] x[j]` the
/// fitted values, so that `f'y = f'f`. Let the numbers before the rounding be `x[j] + e[j]` and `y + d`, without any
/// effect: `(x[j] + e[j])'(y + d) = 0` for every `j`. The sum of `b[j]` times these equations gives
/// `f'y = -f'd - sum_j b[j] e[j]'(y + d)`. So `f'y` is at most
/// `sum_i (|f_i| |d_i| + |y_i| sum_j |b[j] e_ij|)` but for products of two roundings (derived here). A larger one is
/// an effect. A predictor that the others before it make up is left out, which changes no fitted value.
fn no_joint_effect(columns: &[Centered], y: &Centered, crosses: &[Dd]) -> bool {
    /// The least part of its sum of squares that a predictor must have for itself beside those before it.
    const OWN: f64 = 1e-20;
    let (n, p) = (y.numbers.len(), columns.len());
    let mut products = Products::new(p);
    let mut row = vec![dd::ZERO; p];
    for i in 0..n {
        for (v, column) in row.iter_mut().zip(columns) {
            *v = column.value(i);
        }
        products.add_double(1.0, &row);
    }
    // Append the very same right hand side that passed the marginal tests.
    let mut all = products.matrix();
    all.extend_from_slice(crosses);
    let at = |i: usize, j: usize| i * p + j;

    // Elimination, with the outcome in the last row. Its factors there are the right side of the triangular system.
    let mut left = all.clone();
    let mut factors = vec![dd::ZERO; all.len()];
    for j in 0..p {
        let pivot = left[at(j, j)];
        if pivot.hi <= OWN * all[at(j, j)].hi {
            continue;
        }
        for i in j + 1..=p {
            factors[at(i, j)] = dd::div(left[at(i, j)], pivot);
        }
        for i in j + 1..=p {
            for k in j + 1..=i.min(p - 1) {
                let part = dd::mul(factors[at(i, j)], left[at(k, j)]);
                left[at(i, k)] = dd::sub(left[at(i, k)], part);
            }
        }
    }
    let mut b = vec![dd::ZERO; p];
    for j in (0..p).rev() {
        b[j] = (j + 1..p).fold(factors[at(p, j)], |sum, i| {
            dd::sub(sum, dd::mul(factors[at(i, j)], b[i]))
        });
        if left[at(j, j)].hi <= OWN * all[at(j, j)].hi {
            b[j] = dd::ZERO;
        }
    }

    let explained = (0..p).fold(dd::ZERO, |sum, j| {
        dd::add(sum, dd::mul(b[j], all[at(p, j)]))
    });
    let sizes = b.iter().zip(columns).map(|(b, x)| b.hi.abs() * x.largest);
    let mut allowance = RowSum::default();
    allowance.add(dd::NOTHING_LEFT * n as f64 * y.largest * sizes.sum::<f64>());
    for i in 0..n {
        let mut fitted = dd::ZERO;
        let mut moved = 0.0;
        for (&b, x) in b.iter().zip(columns) {
            fitted = dd::add(fitted, dd::mul(b, x.value(i)));
            moved += b.hi.abs() * x.moved(i);
        }
        allowance.add(fitted.hi.abs() * y.moved(i) + y.value(i).hi.abs() * moved);
    }
    explained.hi <= allowance.total()
}

/// The one value a constant column stands for, and `None` when the column varies.
///
/// A function that reads this value in place of the column gives the answer or the refusal of equal
/// numbers, in any order of the rows. A list with a value that is not finite is left to vary.
pub(crate) fn level(values: &[f64]) -> Option<f64> {
    let first = *values.first()?;
    if values.iter().all(|&v| v == first) {
        Some(first)
    } else if constant(values.iter().copied()) && values.iter().all(|v| v.is_finite()) {
        exact_mean(values, "Column mean overflowed binary64.").ok()
    } else {
        None
    }
}

/// The values, or their [`level`] in every place when they vary by rounding alone.
///
/// A function that divides by the spread of a list, or of a part of it, reads the list through this door. What it does
/// with equal numbers then holds for these too.
pub(crate) fn leveled(values: &[f64]) -> Cow<'_, [f64]> {
    match level(values) {
        Some(level) if values.iter().any(|&v| v != level) => vec![level; values.len()].into(),
        _ => values.into(),
    }
}

/// A number that this library worked out, with how far rounding can have moved it: the last digit with which each
/// number in it is stored, and the rounding of each operation. A whole number that was given has none.
///
/// It is for a decision on a sum or product of the library's own, never for a number as it was given.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Own {
    value: f64,
    rounding: f64,
}

impl Own {
    pub(crate) fn of(value: f64) -> Self {
        Self::after(if is_whole(value) { 0.0 } else { 1.0 }, value)
    }

    /// A number that was rounded this many times on its way.
    pub(crate) fn after(roundings: f64, value: f64) -> Self {
        let rounding = roundings * 0.5 * f64::EPSILON * value.abs();
        Self { value, rounding }
    }

    /// Add the stored terms and their rounding allowances separately. Only the final
    /// total rounds, so the order of the terms cannot change the allowance.
    pub(crate) fn sum(
        terms: impl Iterator<Item = Self>,
        overflow: &'static str,
    ) -> Result<Self, Error> {
        let mut total = ExactSum::new();
        let mut rounding = ExactSum::new();
        for term in terms {
            if !term.value.is_finite() || !term.rounding.is_finite() {
                return Err(Error::out_of_range(overflow));
            }
            total.add(term.value);
            rounding.add(term.rounding);
        }
        Ok(Self::out(total.sum(overflow)?, rounding.sum(overflow)?))
    }

    /// This number times a factor, which gave `value` and rounded it this many times.
    pub(crate) fn scaled_to(self, value: f64, roundings: f64) -> Self {
        let mut scaled = Self::after(roundings, value);
        if self.value != 0.0 {
            scaled.rounding += self.rounding / self.value.abs() * value.abs();
        }
        scaled
    }

    /// The result of an operation on numbers with this rounding.
    fn out(value: f64, rounding: f64) -> Self {
        let last = if rounding == 0.0 {
            Self::of(value)
        } else {
            Self::after(1.0, value)
        };
        Self {
            value,
            rounding: rounding + last.rounding,
        }
    }

    pub(crate) fn value(self) -> f64 {
        self.value
    }

    /// Whether the number is below zero by more than rounding.
    pub(crate) fn is_below_zero(self) -> bool {
        self.value < -self.rounding
    }

    /// Whether rounding explains the whole number.
    pub(crate) fn is_nothing(self) -> bool {
        self.value.abs() <= self.rounding
    }
}

/// Whether the factor `r (1 + g) / (1 + d)` of an endless sum is below 1, so that the sum has an end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EndlessSum {
    /// The factor is below 1 by more than rounding, or the stored numbers decide.
    Decided,
    /// The numbers are typed, and on paper the factor is 1 or more.
    Diverges,
    /// The factor lies so close to 1 that the last digits of the numbers decide on which side.
    Unknown,
}

impl EndlessSum {
    pub(crate) fn of(r: f64, g: f64, d: f64) -> Self {
        if typed_factor_reaches_one(r, g, d) {
            return Self::Diverges;
        }
        // In this order a retention of 1 without growth leaves the discount alone, whatever its size.
        let left = (Own::of(1.0) - Own::of(r)) + Own::of(d) - Own::of(r) * Own::of(g);
        if left.is_nothing() {
            Self::Unknown
        } else {
            Self::Decided
        }
    }
}

/// Whether `r (1 + g) >= 1 + d` on paper, for numbers that are all typed. `false` when one of them was calculated.
pub(crate) fn typed_factor_reaches_one(r: f64, g: f64, d: f64) -> bool {
    let reaches = |steps: Steps<1>| {
        let one = steps.per_unit as i128;
        let [r, g, d] = [0, 1, 2].map(|i| steps.lists[0][i] as i128);
        let kept = r.checked_mul(one.checked_add(g)?)?;
        Some(kept >= one.checked_mul(one.checked_add(d)?)?)
    };
    whole_steps([&[r, g, d]]).and_then(reaches).unwrap_or(false)
}

/// Whether `p x + q <= 1` on paper, for typed `p` and `q`. `false` when one of them was calculated.
pub(crate) fn typed_shape_is_at_most_one(p: f64, x: u32, q: f64) -> bool {
    let at_most = |steps: Steps<1>| {
        let shape = (steps.lists[0][0] as i128).checked_mul(i128::from(x))?;
        Some(shape.checked_add(steps.lists[0][1] as i128)? <= steps.per_unit as i128)
    };
    whole_steps([&[p, q]]).and_then(at_most).unwrap_or(false)
}

/// Whether shares add up to 1 within `tolerance`, which itself is still allowed, in any order of the shares.
///
/// Shares that add up to about 1 are stored within half an epsilon together, however many there are, so one epsilon
/// covers it.
pub(crate) fn add_up_to_one(shares: &[f64], tolerance: f64) -> bool {
    above_one_by(shares).is_some_and(|rest| rest.abs() <= tolerance + f64::EPSILON)
}

/// Whether shares add up to at most 1, by the rule of [`add_up_to_one`].
pub(crate) fn add_up_to_at_most_one(shares: &[f64], tolerance: f64) -> bool {
    above_one_by(shares).is_some_and(|rest| rest <= tolerance + f64::EPSILON)
}

fn above_one_by(shares: &[f64]) -> Option<f64> {
    let mut rest = ExactSum::new();
    shares.iter().for_each(|&share| rest.add(share));
    rest.add(-1.0);
    rest.sum("Shares overflowed binary64.").ok()
}

/// Whether two numbers of at most about 1 differ by no more than `tolerance`, by the rule of [`add_up_to_one`].
pub(crate) fn differ_by_at_most(a: f64, b: f64, tolerance: f64) -> bool {
    (a - b).abs() <= tolerance + f64::EPSILON
}

/// How often a number is rounded at most on its way through `(1 + rate)^periods`, a power that can come from a logarithm.
pub(crate) fn compounded(rate: f64, periods: usize) -> f64 {
    if periods == 0 || rate == 0.0 {
        0.0
    } else {
        4.0 + 4.0 * (periods as f64 * rate.ln_1p()).abs()
    }
}

/// Whether a coefficient that was worked out directly, or its distance from a limit, is so small beside its standard
/// error that its sign is rounding.
pub(crate) fn has_no_sign(coefficient: f64, standard_error: f64) -> bool {
    coefficient.abs() <= SHARE * standard_error
}

/// The share of its standard error below which an estimate that a search found has no known sign.
pub(crate) const SEARCHED: f64 = 1e-6;

/// Whether an estimate that a search found is so small beside its standard error that its sign can come from the search.
/// A search stops beside the best answer, by a distance that does not shrink with the standard error as the data grow.
pub(crate) fn has_no_sign_after_search(estimate: f64, standard_error: f64) -> bool {
    estimate.abs() <= SEARCHED * standard_error
}

/// Whether a shape that a search found is above 1, for an answer that exists only above 1. A search knows its shape to
/// the place where it stops, which moves by less than `1e-10` with the order and the unit of the rows. Within one billionth
/// of 1 it counts as 1.
pub(crate) fn above_one(shape: f64) -> bool {
    shape > 1.0 + 1e-9
}

/// The place that decides the sign of a column of loadings: the first one whose size is within one millionth of the
/// largest. A mirrored column says the same, so a wide tie costs nothing, and rounding cannot choose the direction.
pub(crate) fn leading_place(column: impl Iterator<Item = f64> + Clone) -> usize {
    let largest = column.clone().fold(0.0_f64, |max, v| max.max(v.abs()));
    let mut column = column;
    (column.position(|v| v.abs() >= EQUALLY_LARGE * largest)).unwrap_or(0)
}

/// The least share of the largest at which a loading, or the variance a rotated factor explains, counts as equally large.
pub(crate) const EQUALLY_LARGE: f64 = 1.0 - 1e-6;

/// Whether typed numbers in two lists have no cross product about their means, on paper.
pub(crate) fn cancels_on_paper(x: &[f64], y: &[f64]) -> bool {
    match (whole_steps([x]), whole_steps([y])) {
        (Some(x), Some(y)) => {
            let ([x], [y]) = (&x.lists, &y.lists);
            typed_cross(x, y).hi == 0.0
        }
        _ => false,
    }
}

/// Numbers that are compared with each other only: in whole steps of their last decimal when they are typed,
/// so that the comparison is exact, and as they are otherwise.
pub(crate) fn on_paper(values: &[f64]) -> Cow<'_, [f64]> {
    match whole_steps([values]) {
        Some(steps) => {
            let [list] = steps.lists;
            list.into()
        }
        None => values.into(),
    }
}

/// The columns in whole steps of their last decimals, each in its own, when all of them are typed. A line or a plane
/// through typed numbers can then be decided exactly.
pub(crate) fn typed_columns(
    rows: usize,
    columns: usize,
    value: impl Fn(usize, usize) -> f64,
) -> Option<Vec<Vec<f64>>> {
    let column = |j: usize| -> Vec<f64> { (0..rows).map(|i| value(i, j)).collect() };
    (0..columns)
        .map(|j| whole_steps([&column(j)]).map(|steps| steps.lists.into_iter().flatten().collect()))
        .collect()
}

/// Whether one plane goes through every row, as the numbers are stored or, when all are typed, on paper. The outcome is
/// the last of `predictors + 1` columns. The answer has the intercept first, then the slopes, each `true` for zero, and
/// last whether there is such a plane. `may_be_stored` says that the residuals leave room for a plane as stored.
pub(crate) fn plane_through(
    rows: usize,
    predictors: usize,
    value: impl Fn(usize, usize) -> f64,
    may_be_stored: bool,
) -> Result<Vec<bool>, Error> {
    if may_be_stored {
        let zero = crate::plane::affine(rows, predictors, &value)?;
        if zero[predictors + 1] {
            return Ok(zero);
        }
    }
    match typed_columns(rows, predictors + 1, value) {
        Some(typed) => crate::plane::affine(rows, predictors, |i, j| typed[j][i]),
        None => Ok(vec![false; predictors + 2]),
    }
}

/// The largest residual sum of squares, in units of `scale` squared, that rounding alone can leave of rows that lie on
/// one plane. `predictors` holds the slope and the values of each predictor.
///
/// It is the question of the module text of `experiment`, for the rows of a fit: every number counts as known to four
/// last digits, or to the coarser step its column shares. Least squares takes the part of that rounding which a plane
/// can follow, so what it leaves is never longer. Typed numbers decide exactly in [`plane_through`], and the answer for
/// them is zero.
pub(crate) fn rounding_leaves(outcome: &[f64], predictors: &[(f64, &[f64])], scale: f64) -> f64 {
    let mut columns = predictors.iter().map(|&(_, x)| x).chain([outcome]);
    if columns.all(|column| whole_steps([column]).is_some()) {
        return 0.0;
    }
    let mut rounding = own_allowance(outcome);
    for &(slope, values) in predictors {
        for (sum, own) in rounding.iter_mut().zip(own_allowance(values)) {
            *sum += slope.abs() * own;
        }
    }
    row_sum(rounding.iter().map(|r| (r / scale).powi(2)))
}

/// The one difference `a - b` of all pairs, when typed numbers have it or rounding explains how the differences vary.
/// Each pair counts with the rounding of its own two numbers.
pub(crate) fn one_difference(a: &[f64], b: &[f64]) -> Option<f64> {
    if let Some(steps) = whole_steps([a, b]) {
        let [a, b] = &steps.lists;
        let first = a[0] as i64 - b[0] as i64;
        let one = a.iter().zip(b).all(|(&a, &b)| a as i64 - b as i64 == first);
        return one.then_some(first as f64 / steps.per_unit);
    }
    // Numbers above `2^53` have no decimals to round.
    let decimals = |v: f64| match v.abs() > LARGEST_EXACT {
        true => 0.0,
        false => rounding(v),
    };
    let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
    for (&a, &b) in a.iter().zip(b) {
        let rounding = decimals(a) + decimals(b);
        low = low.max(a - b - rounding);
        high = high.min(a - b + rounding);
    }
    // Zero when it can be, and else the middle of what every pair allows.
    (low <= high).then_some(if low <= 0.0 && high >= 0.0 {
        0.0
    } else {
        low + (high - low) / 2.0
    })
}

/// Whether two numbers are one number but for rounding, where typed numbers have to be equal.
pub(crate) fn same_on_paper(a: f64, b: f64) -> bool {
    let pair = [a, b];
    let pair = on_paper(&pair);
    same(pair[0], pair[1])
}

impl std::ops::Add for Own {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self::out(self.value + other.value, self.rounding + other.rounding)
    }
}

impl std::ops::Sub for Own {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self::out(self.value - other.value, self.rounding + other.rounding)
    }
}

impl std::ops::Mul for Own {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        Self::out(
            self.value * other.value,
            self.value.abs() * other.rounding + other.value.abs() * self.rounding,
        )
    }
}

/// Whether rounding explains the difference between two values.
pub(crate) fn same(a: f64, b: f64) -> bool {
    constant([a, b].into_iter())
}

/// For each value, where the run of values that ends there and is constant within rounding begins.
/// A run never holds two different whole numbers, so that every part of it is constant too.
pub(crate) fn runs(series: &[f64]) -> Vec<usize> {
    // The places of the least and of the largest value of the run, each before those that can follow it.
    let (mut lows, mut highs) = (VecDeque::<usize>::new(), VecDeque::<usize>::new());
    let mut last_whole: Option<usize> = None;
    let mut start = 0;
    (0..series.len())
        .map(|i| {
            if is_whole(series[i]) {
                match last_whole {
                    Some(j) if series[j] != series[i] => start = start.max(j + 1),
                    _ => {}
                }
                last_whole = Some(i);
            }
            while lows.back().is_some_and(|&j| series[j] >= series[i]) {
                lows.pop_back();
            }
            while highs.back().is_some_and(|&j| series[j] <= series[i]) {
                highs.pop_back();
            }
            lows.push_back(i);
            highs.push_back(i);
            loop {
                while lows[0] < start {
                    lows.pop_front();
                }
                while highs[0] < start {
                    highs.pop_front();
                }
                if close(series[lows[0]], series[highs[0]], false) {
                    return start;
                }
                start += 1;
            }
        })
        .collect()
}

/// The share of its size by which rounding alone can spread a column.
pub(crate) const SHARE: f64 = 1e-12;

/// The share of the largest number at or below which the range of a column is no spread. Numbers that lie closer are
/// rarely typed, so a line or an error between them would be made of the decimals that `binary64` cannot hold.
const FLOOR: f64 = 1e-9;

/// Whether numbers whose range is `range` have no spread, beside `largest`, the largest absolute value that they come
/// from. Two last digits of it are allowed on top, so that a range of exactly the floor stays there in every unit.
///
/// A new function asks it of the numbers as they came, before it subtracts, centers or fits anything. The answer then
/// does not depend on the order of the rows or on the side of a cutoff on which a residual falls, and a change of
/// unit can move it only at the border, where the rounding of the converted numbers decides.
pub(crate) fn is_no_spread(range: f64, largest: f64) -> bool {
    range <= (FLOOR + 2.0 * f64::EPSILON) * largest
}

/// Whether a column [has no spread](is_no_spread).
pub(crate) fn is_flat(column: &[f64]) -> bool {
    let (low, high, _) = extent(column.iter().copied());
    is_no_spread(high - low, high.max(-low))
}

fn close(low: f64, high: f64, whole: bool) -> bool {
    let size = high.max(-low);
    low == high || (!whole && size < f64::INFINITY && high - low <= SHARE * size)
}

/// Whether all values are above `2^53`. They are whole numbers then and have no decimals to round.
pub(crate) fn beyond_decimals(mut values: impl Iterator<Item = f64>) -> bool {
    values.all(|v| v.abs() > LARGEST_EXACT)
}

const LARGEST_EXACT: f64 = (1u64 << 53) as f64;

/// A whole number that a unit in the last place cannot change.
pub(crate) fn is_whole(x: f64) -> bool {
    x == x.trunc() && x.abs() <= LARGEST_EXACT
}

/// The least and the largest value, and whether all are whole numbers that a unit in the last place
/// cannot change.
fn extent(values: impl Iterator<Item = f64>) -> (f64, f64, bool) {
    values.fold(
        (f64::INFINITY, f64::NEG_INFINITY, true),
        |(low, high, whole), x| (low.min(x), high.max(x), whole && is_whole(x)),
    )
}

/// A subtraction can carry rounding from much larger operands. For
/// comparisons within groups or between group means, use the observed
/// range of the entire column. Whole numbers have no such allowance.
pub(crate) fn group_tolerance(column: impl Iterator<Item = f64>) -> f64 {
    let (low, high, whole) = extent(column);
    const SHARE: f64 = 1e-11;
    if whole {
        0.
    } else if (high - low).is_finite() {
        (high - low) * SHARE
    } else {
        high * SHARE - low * SHARE
    }
}

/// Whether rounding explains every difference within the groups `0..n_groups` of a predictor.
/// `group` gives the values of one group and `column` those of all.
pub(crate) fn constant_within<G: Iterator<Item = f64>>(
    n_groups: usize,
    group: impl Fn(usize) -> G,
    column: impl Iterator<Item = f64>,
) -> bool {
    let tolerance = group_tolerance(column);
    let whole = tolerance == 0.;
    let ranges = || (0..n_groups).map(|i| extent(group(i)));
    ranges().all(|(low, high, _)| close(low, high, whole))
        || (!whole && ranges().all(|(low, high, _)| high - low <= tolerance))
}

/// Residuals below this share of the sizes of their parts are worked out again.
pub(crate) const NEARLY_PERFECT: f64 = 1e-6;

/// The columns of a fit in the units of its cross-products. The outcome is the last column.
pub(crate) struct Columns<'a, S, C> {
    pub(crate) n_obs: usize,
    pub(crate) n_predictors: usize,
    /// Column value relative to its anchor, or a centered log contrast.
    pub(crate) step: S,
    /// The value of a predictor in a row less the mean of the predictor.
    pub(crate) centered: C,
    /// Norm of terms removed by a second centering (brand effects).
    pub(crate) removed: f64,
    pub(crate) gram: &'a [f64],
    pub(crate) solver: &'a cholesky::Solver,
}

/// The slopes and residuals of a fit that is perfect or nearly so, in the units of its columns.
pub(crate) struct CloseFit {
    pub(crate) slopes: Vec<f64>,
    /// Which slopes are zero. Decided only when the fit is perfect.
    pub(crate) is_zero: Vec<bool>,
    /// The residual sum of squares: zero when every observation lies on the plane.
    pub(crate) rss: f64,
    precise: Vec<Dd>,
    zero_intercept: Option<bool>,
    uncertainty: Vec<f64>,
    mean: Dd,
    size: f64,
}

/// Form a small log difference before rounding a quotient near one. Scaling
/// both arguments by the same power of two also covers adjacent subnormals.
pub(crate) fn log_ratio(x: f64, base: f64) -> Dd {
    if x == base {
        return dd::ZERO;
    }
    let a = Dd::from_f64(x);
    let b = Dd::from_f64(base);
    if (0.97..=1.03).contains(&(x / base)) {
        let (den, e) = dd::normalize_pow2(b);
        return dd::ln_1p(dd::div(dd::mul_pow2_dd(dd::two_diff(x, base), -e), den));
    }
    dd::ln_norm_ratio(a, b)
}

/// The numerical floor for a logarithmic fit, relative to the norm of
/// the terms in the centered equation. A linear fit instead checks the
/// original rows. Below the resolution of the solve, refuse a nonzero.
pub(crate) const LOG_FLOOR: f64 = 1e-26;
pub(crate) fn unresolved() -> Error {
    Error::precision("A nonzero residual or coefficient is too small to resolve in this fit.")
}

/// What decides whether observations lie on a plane. The fits that 0.4.1 has go by the stored numbers, and keep what they
/// answer for typed decimals that lie on a plane on paper.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Numbers {
    AsStored,
    OnPaper,
}

/// The observations by row and column, unscaled, and how they count.
type Raw<'a> = (&'a dyn Fn(usize, usize) -> f64, Numbers);

/// Corrects the slopes `start` until the residuals no longer ask for it.
///
/// The residuals come from differences between observations, so that they show whether the numbers
/// as they are stored lie on a plane. The optional raw columns are unscaled observations before any centering, and say
/// whether typed ones count as on paper.
pub(crate) fn close_fit<S: Fn(usize, usize) -> Dd, C: Fn(usize, usize) -> f64>(
    columns: &Columns<'_, S, C>,
    start: &[f64],
    raw: Option<Raw<'_>>,
) -> Result<CloseFit, Error> {
    let (n, m) = (columns.n_obs, columns.n_predictors);
    let mut slopes: Vec<Dd> = start.iter().map(|&b| Dd::from_f64(b)).collect();
    let mut residuals = vec![dd::ZERO; n];
    let mut before = f64::INFINITY;
    let mean = loop {
        for (t, residual) in residuals.iter_mut().enumerate() {
            let mut left = (columns.step)(m, t);
            let mut parts = left.hi.abs();
            for (j, &b) in slopes.iter().enumerate() {
                let part = dd::mul(b, (columns.step)(j, t));
                parts += part.hi.abs();
                left = dd::sub(left, part);
            }
            if !left.hi.is_finite() || !parts.is_finite() {
                return Err(unresolved());
            }

            *residual = left;
        }
        let mut sum = crate::exact_sum::ExactSum::new();
        for &r in &residuals {
            sum.add(r.hi);
            sum.add(r.lo);
        }
        let high = sum.sum("Residual sum overflowed.")?;
        sum.add(-high);
        let mean = dd::div(
            Dd {
                hi: high,
                lo: sum.sum("Residual sum overflowed.")?,
            },
            Dd::from_f64(n as f64),
        );
        for r in &mut residuals {
            *r = dd::sub(*r, mean);
        }
        let asked: Vec<f64> = (0..m)
            .map(|j| {
                row_sum(
                    residuals
                        .iter()
                        .enumerate()
                        .map(|(t, &r)| (columns.centered)(j, t) * r.hi),
                )
            })
            .collect();
        let correction = columns.solver.solve(&asked)?;
        let largest = correction.iter().fold(0.0_f64, |max, c| max.max(c.abs()));
        // Each round leaves a small share of the error. What no longer shrinks is rounding.
        if largest == 0.0 || largest > 0.25 * before || largest.is_nan() {
            break mean;
        }
        before = largest;
        for (b, &c) in slopes.iter_mut().zip(&correction) {
            *b = dd::add_f64(*b, c);
        }
    };

    // Use norms of centered columns, independent of the chosen origin.
    let rss = row_sum(residuals.iter().map(|r| r.hi * r.hi));
    let size = columns.removed
        + rss.sqrt()
        + slopes
            .iter()
            .enumerate()
            .map(|(j, b)| b.hi.abs() * columns.gram[j * m + j].sqrt())
            .sum::<f64>();
    let inverse = columns.solver.inverse();
    let uncertainty: Vec<_> = (0..m)
        .map(|j| LOG_FLOOR * size * inverse[j * m + j].sqrt())
        .collect();
    let mut zero_intercept = None;
    let mut is_zero = vec![false; m];
    let mut perfect = false;
    let left = rss.sqrt();
    if let Some((value, numbers)) = raw
        && (left <= 1e-20 * size || numbers == Numbers::OnPaper)
    {
        let zero = match numbers {
            Numbers::AsStored => crate::plane::affine(n, m, value)?,
            Numbers::OnPaper => plane_through(n, m, value, left <= 1e-20 * size)?,
        };
        perfect = zero[m + 1];
        if perfect {
            zero_intercept = Some(zero[0]);
            is_zero.copy_from_slice(&zero[1..=m]);
            for j in 0..m {
                if !is_zero[j] && slopes[j].hi.abs() <= uncertainty[j] {
                    return Err(unresolved());
                }
            }
        }
    }
    if !perfect && left <= LOG_FLOOR * size {
        if raw.is_some() {
            return Err(unresolved());
        }
        perfect = true;
        for j in 0..m {
            is_zero[j] = slopes[j].hi.abs() <= uncertainty[j];
        }
    }
    for (b, &zero) in slopes.iter_mut().zip(&is_zero) {
        if zero {
            *b = dd::ZERO;
        }
    }
    Ok(CloseFit {
        slopes: slopes.iter().map(|b| b.hi).collect(),
        is_zero,
        rss: if perfect { 0. } else { rss },
        precise: slopes,
        zero_intercept,
        uncertainty,
        mean,
        size,
    })
}

impl CloseFit {
    pub(crate) fn intercept(&self, anchor: impl Fn(usize) -> Dd) -> Result<f64, Error> {
        if self.zero_intercept == Some(true) {
            return Ok(0.);
        }
        let outcome = anchor(self.precise.len());
        let mut left = dd::add(outcome, self.mean);
        let mut limit = LOG_FLOOR * (outcome.hi.abs() + self.size);
        for (j, &b) in self.precise.iter().enumerate() {
            let level = anchor(j);
            let part = dd::mul(b, level);
            limit += LOG_FLOOR * part.hi.abs() + self.uncertainty[j] * level.hi.abs();
            left = dd::sub(left, part);
        }
        if self.rss == 0. && left.hi.abs() <= limit {
            if self.zero_intercept == Some(false) {
                return Err(unresolved());
            }
            return Ok(0.);
        }
        Ok(left.hi)
    }
}
