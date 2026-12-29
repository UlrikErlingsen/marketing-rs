// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Sums of products over the rows of a table, and equations with such a matrix.
//!
//! A fit inverts the matrix of the products of its columns, and the condition number multiplies
//! what rounding did to its entries. In a plain sum over hundreds of thousands of equal rows every
//! step rounds the same way, and columns that move almost together then show it in the answer. The
//! sums here keep two more parts for what each step rounds away. The equations are solved with
//! about 32 digits. The rounding of a value of the table itself does no such harm: it is a change of
//! the data, which the square root of the condition number multiplies.

use crate::Error;
use crate::bgbb::dd::{self, Dd};

/// One column of terms, when a whole matrix of products is unnecessary.
/// Keep both remainders as in [`Products`]. The terms themselves may already
/// be rounded, for example squared residuals. Nonfinite terms propagate.
#[derive(Clone, Copy, Default)]
pub(crate) struct RowSum {
    sum: f64,
    lost: f64,
    tail: f64,
}

impl RowSum {
    #[inline]
    pub(crate) fn add(&mut self, value: f64) {
        // Two error-free additions. Only the remainder of the second
        // addition goes into the plain tail. For n terms its absolute
        // rounding error is at most about (n * 2^-53)^3 times their
        // absolute sum, below 2.1e-31 for 524,288 ordinary terms.
        let first = dd::two_sum(self.sum, value);
        let second = dd::two_sum(self.lost, first.lo);
        self.sum = first.hi;
        self.lost = second.hi;
        self.tail += second.lo;
    }

    #[inline]
    pub(crate) fn total(self) -> f64 {
        // An impossible history can contribute minus infinity. TwoSum
        // then has a NaN remainder, but the leading sum has the right sign.
        if self.sum.is_finite() {
            dd::add_f64(dd::two_sum(self.sum, self.lost), self.tail).hi
        } else {
            self.sum
        }
    }
}

/// Sum the stored terms before comparing, subtracting or taking a ratio.
#[inline]
pub(crate) fn row_sum(terms: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = RowSum::default();
    for term in terms {
        sum.add(term);
    }
    sum.total()
}

#[inline]
fn join(lanes: [RowSum; 4]) -> RowSum {
    let mut total = RowSum::default();
    for lane in lanes {
        total.add(lane.sum);
        total.add(lane.lost);
        total.add(lane.tail);
    }
    total
}

/// Means and centered products for two shifted columns in units of powers of two.
/// Keep both parts of each difference and product. Correct for the means only
/// once, after summing, so an effect much smaller than the scatter survives.
pub(crate) struct Pair {
    pub(crate) means: [Dd; 2],
    pub(crate) xx: Dd,
    pub(crate) xy: Dd,
    pub(crate) yy: Dd,
}

pub(crate) fn moments(rows: impl ExactSizeIterator<Item = [Dd; 2]>) -> Pair {
    let n = Dd::from_f64(rows.len() as f64);
    let mut sums = [RowSum::default(); 5];
    for [x, y] in rows {
        for (sum, v) in sums[..2].iter_mut().zip([x, y]) {
            sum.add(v.hi);
            if v.lo != 0. {
                sum.add(v.lo);
            }
        }
        let terms = [dd::mul_norm(x, x), dd::mul_norm(x, y), dd::mul_norm(y, y)];
        for (sum, v) in sums[2..].iter_mut().zip(terms) {
            accumulate(&mut sum.sum, &mut sum.lost, &mut sum.tail, v.hi, v.lo);
        }
    }
    let [x, y, xx, xy, yy] = sums.map(|s| dd::add_f64(dd::two_sum(s.sum, s.lost), s.tail));
    let means = [x, y].map(|v| dd::div(v, n));
    Pair {
        means,
        xx: dd::sub(xx, dd::mul(x, means[0])),
        xy: dd::sub(xy, dd::mul(x, means[1])),
        yy: dd::sub(yy, dd::mul(y, means[1])),
    }
}

/// Independent lanes let the processor add the next few rows while it
/// keeps the remainders for the current ones.
#[inline]
pub(crate) fn mapped_sum(values: &[f64], term: impl Fn(f64) -> f64) -> f64 {
    let mut lanes = [RowSum::default(); 4];
    let (chunks, rest) = values.as_chunks::<4>();
    for chunk in chunks {
        for j in 0..4 {
            lanes[j].add(term(chunk[j]));
        }
    }
    let mut total = join(lanes);
    for &v in rest {
        total.add(term(v));
    }
    total.total()
}

/// Euclidean length with scaling to protect both ends of the exponent range.
pub(crate) fn norm(v: &[f64]) -> f64 {
    let scale = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return 0.0;
    }
    scale * mapped_sum(v, |x| (x / scale).powi(2)).sqrt()
}

/// The sums of `weight x[i] x[j]` over the rows `x` of a table.
#[derive(Debug, Clone)]
pub(crate) struct Products {
    n: usize,
    /// The lower half of the matrix by rows, and what rounding took from it.
    sums: Vec<f64>,
    lost: Vec<f64>,
    tail: Vec<f64>,
    row: Vec<f64>,
    /// The upper halves of the digits of `row`.
    halves: Vec<f64>,
    rest: Vec<f64>,
}

impl Products {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            n,
            sums: vec![0.0; n * n],
            lost: vec![0.0; n * n],
            tail: vec![0.0; n * n],
            row: vec![0.0; n],
            halves: vec![0.0; n],
            rest: vec![0.0; n],
        }
    }

    /// Adds a row of doubles.
    pub(crate) fn add(&mut self, weight: f64, row: &[f64]) {
        self.row.copy_from_slice(row);
        self.rest.fill(0.0);
        self.add_kept(weight);
    }

    /// Adds a row with about 32 digits.
    pub(crate) fn add_double(&mut self, weight: f64, row: &[Dd]) {
        for (j, v) in row.iter().enumerate() {
            (self.row[j], self.rest[j]) = (v.hi, v.lo);
        }
        self.add_kept(weight);
    }

    fn add_kept(&mut self, weight: f64) {
        // Up to here a product and the halves of its factors stay finite.
        const LARGE: f64 = 1e145;
        let largest = self.row.iter().fold(weight.abs(), |m, v| m.max(v.abs()));
        let is_ordinary = largest <= LARGE && (weight * largest).abs() <= LARGE;
        for (half, &v) in self.halves.iter_mut().zip(&self.row) {
            *half = upper_half(v);
        }
        for r in 0..self.n {
            let value = Dd {
                hi: self.row[r],
                lo: self.rest[r],
            };
            let by = dd::mul_f64(value, weight);
            if by.hi == 0.0 {
                continue;
            }
            let at = r * self.n;
            let sums = &mut self.sums[at..=at + r];
            let lost = &mut self.lost[at..=at + r];
            let tail = &mut self.tail[at..=at + r];
            let entries = sums.iter_mut().zip(lost).zip(tail);
            if !is_ordinary {
                for (j, ((sum, lost), tail)) in entries.enumerate() {
                    let other = Dd {
                        hi: self.row[j],
                        lo: self.rest[j],
                    };
                    let product = dd::mul(by, other);
                    accumulate(sum, lost, tail, product.hi, product.lo);
                }
                continue;
            }
            let by_half = upper_half(by.hi);
            let by_rest = by.hi - by_half;
            let row = self.row.iter().zip(&self.halves).zip(&self.rest);
            for (((sum, lost), tail), ((&v, &half), &rest)) in entries.zip(row) {
                let low = v - half;
                let product = by.hi * v;
                let split = ((by_half * half - product) + by_half * low + by_rest * half)
                    + by_rest * low
                    + (by.hi * rest + by.lo * v);
                accumulate(sum, lost, tail, product, split);
            }
        }
    }

    /// The whole matrix by rows. An entry that left the range of a double is not finite.
    pub(crate) fn matrix(&self) -> Vec<Dd> {
        let n = self.n;
        let mut out = vec![dd::ZERO; n * n];
        for r in 0..n {
            for c in 0..=r {
                let i = r * n + c;
                let v = dd::add_f64(
                    Dd {
                        hi: self.sums[i],
                        lo: self.lost[i],
                    },
                    self.tail[i],
                );
                out[r * n + c] = v;
                out[c * n + r] = v;
            }
        }
        out
    }
}

/// Keep the leading pair normalized even when a run of equal rows rounds the same way.
/// Each two-sum is exact. With unit roundoff u = 2^-53 and A the sum of absolute products,
/// the two additions to the low part have terms of order u A. Only their remainders,
/// of order u² A, enter the tail. Summing those normally loses O(n² u³ A) over n rows.
/// Forming the products and rounding the final pair cost O(u² A). Thus at 500,000 rows
/// the tail costs less than the last place of the pair (n² u < 0.00003). This assumes
/// normal arithmetic and bounds absolute error even when the answer nearly cancels.
#[inline(always)]
fn accumulate(sum: &mut f64, lost: &mut f64, tail: &mut f64, hi: f64, lo: f64) {
    // Two-sum without a branch in the inner loop. An overflow leaves a non-finite entry.
    let split = |a: f64, b: f64| {
        let s = a + b;
        let v = s - a;
        (s, (a - (s - v)) + (b - v))
    };
    let (leading, remainder) = split(*sum, hi);
    let (low, e) = split(*lost, remainder);
    let (low, f) = split(low, lo);
    (*sum, *lost) = split(leading, low);
    *tail += e + f;
}

/// The upper 26 bits of a double below `2^996`.
fn upper_half(v: f64) -> f64 {
    const SPLIT: f64 = 134_217_729.0; // 2^27 + 1
    let c = SPLIT * v;
    c - (c - v)
}

pub(crate) fn rounded(values: &[Dd]) -> Vec<f64> {
    values.iter().map(|v| v.hi).collect()
}

/// Adds `by * row` to the sums.
pub(crate) fn add_scaled(sums: &mut [Dd], row: &[f64], by: f64) {
    for (sum, &v) in sums.iter_mut().zip(row) {
        *sum = dd::add(*sum, dd::two_prod(v, by));
    }
}

/// The Cholesky factor of a positive definite matrix with about 32 digits. The refusals and the
/// proof of [`cholesky`](crate::cholesky) belong to the factor in doubles, which comes first.
#[derive(Debug, Clone)]
pub(crate) struct Factor {
    n: usize,
    /// The factor by rows, with the reciprocals of its diagonal on the diagonal.
    l: Vec<Dd>,
    half_log_det: Dd,
}

impl Factor {
    /// Reads the lower half of `a`. `None` if a pivot is not positive or leaves the range.
    pub(crate) fn new(n: usize, a: &[Dd]) -> Option<Self> {
        let mut l = vec![dd::ZERO; n * n];
        let mut half_log_det = dd::ZERO;
        for j in 0..n {
            for i in j..n {
                let mut left = a[i * n + j];
                for k in 0..j {
                    left = dd::sub(left, dd::mul(l[i * n + k], l[j * n + k]));
                }
                l[i * n + j] = if i > j {
                    dd::mul(left, l[j * n + j])
                } else if left.hi > 0.0 && left.hi.is_finite() {
                    let root = dd::sqrt(left);
                    half_log_det = dd::add(half_log_det, dd::ln(root));
                    dd::div(dd::ONE, root)
                } else {
                    return None;
                };
            }
        }
        Some(Self { n, l, half_log_det })
    }

    /// The factor in doubles.
    pub(crate) fn lower(&self) -> Vec<f64> {
        let mut lower = rounded(&self.l);
        for j in 0..self.n {
            let at = j * self.n + j;
            lower[at] = dd::div(dd::ONE, self.l[at]).hi;
        }
        lower
    }

    /// `0.5 ln det A`.
    pub(crate) fn half_log_det(&self) -> f64 {
        self.half_log_det.hi
    }

    /// `0.5 ln det A - 0.5 ln det B`.
    pub(crate) fn half_log_det_above(&self, other: &Self) -> f64 {
        dd::sub(self.half_log_det, other.half_log_det).hi
    }

    pub(crate) fn solve(&self, b: &[Dd]) -> Vec<Dd> {
        let mut x = b.to_vec();
        self.solve_from(&mut x, 0);
        x
    }

    /// Solves for a right side whose entries before `start` are zero, and leaves out the unknowns
    /// before it.
    fn solve_from(&self, x: &mut [Dd], start: usize) {
        let (n, l) = (self.n, &self.l);
        for i in start..n {
            let mut left = x[i];
            for k in start..i {
                left = dd::sub(left, dd::mul(l[i * n + k], x[k]));
            }
            x[i] = dd::mul(left, l[i * n + i]);
        }
        for i in (start..n).rev() {
            let mut left = x[i];
            for k in i + 1..n {
                left = dd::sub(left, dd::mul(l[k * n + i], x[k]));
            }
            x[i] = dd::mul(left, l[i * n + i]);
        }
    }

    pub(crate) fn inverse(&self) -> Result<Vec<f64>, Error> {
        let n = self.n;
        let mut inverse = vec![0.0; n * n];
        let mut x = vec![dd::ZERO; n];
        for j in 0..n {
            x.fill(dd::ZERO);
            x[j] = dd::ONE;
            self.solve_from(&mut x, j);
            for i in j..n {
                if !x[i].hi.is_finite() {
                    return Err(Error::out_of_range("The inverse is not finite."));
                }
                inverse[i * n + j] = x[i].hi;
                inverse[j * n + i] = x[i].hi;
            }
        }
        Ok(inverse)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Dd, b: Dd, share: f64) -> bool {
        dd::sub(a, b).hi.abs() <= share * b.hi.abs()
    }

    #[test]
    fn long_runs_of_equal_rows_leave_the_sums_that_a_count_gives() {
        let rows = [[0.1, 0.7, 1.0], [1234.57, 0.3, 1.0], [-2.9, 1e-7, 1.0]];
        let counts = [100_000, 3, 70_001];
        for order in [[0, 1, 2], [2, 0, 1]] {
            let mut products = Products::new(3);
            for at in order {
                for _ in 0..counts[at] {
                    products.add(1.0, &rows[at]);
                }
            }
            let mut counted = Products::new(3);
            for (row, count) in rows.iter().zip(counts) {
                counted.add(f64::from(count), row);
            }
            for (a, b) in products.matrix().into_iter().zip(counted.matrix()) {
                assert!(close(a, b, 1e-30), "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn a_row_with_more_digits_and_a_row_of_large_values_count_too() {
        let third = dd::div(dd::ONE, Dd::from_f64(3.0));
        let mut products = Products::new(2);
        products.add_double(3.0, &[third, dd::ONE]);
        let m = products.matrix();
        assert!(close(m[0], third, 1e-30));
        assert!(close(m[1], dd::ONE, 1e-30));
        assert_eq!(m[3].hi, 3.0);

        // On another scale the same digits come out.
        let up = 2.0_f64.powi(505);
        let (mut small, mut large) = (Products::new(2), Products::new(2));
        for row in [[0.1, 0.7], [1.3, 0.9]] {
            small.add(0.3, &row);
            large.add(0.3, &row.map(|v| v * up));
        }
        for (a, b) in small.matrix().into_iter().zip(large.matrix()) {
            assert_eq!(a.hi * up * up, b.hi);
            assert!((a.lo * up * up - b.lo).abs() <= 1e-28 * b.hi);
        }

        let mut beyond = Products::new(1);
        beyond.add(1.0, &[1e200]);
        assert!(!beyond.matrix()[0].hi.is_finite());
    }

    #[test]
    fn the_factor_solves_a_nearly_singular_matrix() {
        // [[1, 1 - e], [1 - e, 1]] has the inverse [[1, e - 1], [e - 1, 1]] / (e (2 - e)).
        let e = 2.0_f64.powi(-40);
        let off = dd::two_diff(1.0, e);
        let a = [dd::ONE, off, off, dd::ONE];
        let factor = Factor::new(2, &a).unwrap();
        let determinant = dd::mul(Dd::from_f64(e), dd::two_diff(2.0, e));
        let inverse = factor.inverse().unwrap();
        assert_eq!(inverse[0], dd::div(dd::ONE, determinant).hi);
        assert_eq!(inverse[1], dd::neg(dd::div(off, determinant)).hi);
        assert_eq!(inverse[1], inverse[2]);
        assert_eq!(inverse[3], inverse[0]);
        let log = 0.5 * dd::ln(determinant).hi;
        assert!((factor.half_log_det() - log).abs() <= 1e-15 * log.abs());
        let x = factor.solve(&[dd::ONE, dd::ONE]);
        let sum = dd::add(dd::ONE, off);
        assert!(close(x[0], dd::div(dd::ONE, sum), 1e-18));
        assert!(Factor::new(2, &[dd::ONE, dd::ONE, dd::ONE, dd::ONE]).is_none());
    }
}
