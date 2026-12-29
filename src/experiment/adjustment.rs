// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Cancellation in an adjusted arm. Work with the numerator of the residual
//! before dividing by the slope denominator. All operations up to that division
//! are sums and products of dyadic numbers.

use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::exact_sum::{ExactSum, power_of_two_below};

const OVERFLOW: &str = "An adjustment sum overflowed.";

/// Split an exact sum into non-overlapping binary64 terms, largest first.
fn terms(mut sum: ExactSum) -> Result<Vec<f64>, Error> {
    let mut out = Vec::new();
    while !sum.is_exact_zero() {
        let x = sum.sum(OVERFLOW)?;
        out.push(x);
        sum.add(-x);
    }
    Ok(out)
}

fn product(sum: &mut ExactSum, a: f64, b: f64) -> Result<(), Error> {
    if a == 0. || b == 0. {
        return Ok(());
    }
    let p = dd::two_prod(a, b);
    // Keep room below the product for every bit of its rounding error.
    if p.hi.abs() < 1e-290 || !p.hi.is_finite() {
        return Err(crate::close_fit::unresolved());
    }
    sum.add(p.hi);
    sum.add(p.lo);
    Ok(())
}

fn difference(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Result<ExactSum, Error> {
    let mut sum = ExactSum::new();
    for &x in a {
        for &y in b {
            product(&mut sum, x, y)?;
        }
    }
    for &x in c {
        for &y in d {
            product(&mut sum, -x, y)?;
        }
    }
    Ok(sum)
}

/// Common adjustment for one Lin arm or both CUPED arms. The reference
/// level cancels. Powers of two keep every original bit.
pub(super) struct Adjustment {
    xx: Vec<f64>,
    xy: Vec<f64>,
    ux: f64,
    uy: f64,
}

impl Adjustment {
    pub(super) fn new(groups: &[(&[f64], &[f64])]) -> Result<Self, Error> {
        Self::scaled(groups, Self::units(groups))
    }

    fn units(groups: &[(&[f64], &[f64])]) -> (f64, f64) {
        let unit = |x: bool| {
            let max = groups
                .iter()
                .flat_map(|&(a, b)| if x { a } else { b })
                .map(|v| v.abs())
                .fold(0., f64::max);
            if max == 0. {
                1.
            } else {
                power_of_two_below(max)
            }
        };
        (unit(true), unit(false))
    }

    fn scaled(groups: &[(&[f64], &[f64])], (ux, uy): (f64, f64)) -> Result<Self, Error> {
        let (mut sx, mut sy, mut xx, mut xy) = (
            ExactSum::new(),
            ExactSum::new(),
            ExactSum::new(),
            ExactSum::new(),
        );
        let mut n = 0;
        for &(xs, ys) in groups {
            n += xs.len();
            for (&x, &y) in xs.iter().zip(ys) {
                let (u, v) = (x / ux, y / uy);
                if u * ux != x || v * uy != y {
                    return Err(crate::close_fit::unresolved());
                }
                sx.add(u);
                sy.add(v);
                product(&mut xx, u, u)?;
                product(&mut xy, u, v)?;
            }
        }
        let (sx, sy) = (terms(sx)?, terms(sy)?);
        let xx = terms(difference(&[n as f64], &terms(xx)?, &sx, &sx)?)?;
        let xy = terms(difference(&[n as f64], &terms(xy)?, &sx, &sy)?)?;
        if xx.is_empty() {
            return Err(crate::close_fit::unresolved());
        }
        Ok(Self { xx, xy, ux, uy })
    }

    /// Sum of y - theta x, in units of uy and multiplied by xx.
    fn total(&self, x: &[f64], y: &[f64]) -> Result<Vec<f64>, Error> {
        let sum = |v: &[f64], unit: f64| {
            let mut s = ExactSum::new();
            for &a in v {
                s.add(a / unit);
            }
            terms(s)
        };
        terms(difference(
            &sum(y, self.uy)?,
            &self.xx,
            &sum(x, self.ux)?,
            &self.xy,
        )?)
    }

    pub(super) fn gap(&self, cx: &[f64], cy: &[f64], tx: &[f64], ty: &[f64]) -> Result<f64, Error> {
        let a = self.total(cx, cy)?;
        let b = self.total(tx, ty)?;
        let (n, m) = (cx.len() as f64, tx.len() as f64);
        Ok(difference(&b, &[n], &a, &[m])?.sum(OVERFLOW)? / (n * m * self.xx[0]) * self.uy)
    }

    /// Compare the two Lin lines at the pooled x. Each prediction is
    /// (N total + n sum(X) xy) / (n N xx), with N the pooled count.
    pub(super) fn lin_gap(cx: &[f64], cy: &[f64], tx: &[f64], ty: &[f64]) -> Result<f64, Error> {
        let units = Self::units(&[(cx, cy), (tx, ty)]);
        let count = (cx.len() + tx.len()) as f64;
        let mut sum = ExactSum::new();
        for &x in cx.iter().chain(tx) {
            sum.add(-x / units.0);
        }
        let minus_sum = terms(sum)?;
        let line = |x: &[f64], y: &[f64]| -> Result<_, Error> {
            let fit = Self::scaled(&[(x, y)], units)?;
            let n = x.len() as f64;
            let by = terms(difference(&[n], &minus_sum, &[], &[])?)?;
            let a = terms(difference(&[count], &fit.total(x, y)?, &by, &fit.xy)?)?;
            let b = terms(difference(&[n], &fit.xx, &[], &[])?)?;
            Ok((a, b))
        };
        let (ca, cb) = line(cx, cy)?;
        let (ta, tb) = line(tx, ty)?;
        let numerator = difference(&ta, &cb, &ca, &tb)?.sum(OVERFLOW)?;
        Ok(numerator / (count * cb[0] * tb[0]) * units.1)
    }

    /// Whether two rows keep the same value after the adjustment, without rounding.
    pub(super) fn is_same(&self, a: (f64, f64), b: (f64, f64)) -> Result<bool, Error> {
        let (dx, dy) = (
            [a.0 / self.ux, -b.0 / self.ux],
            [a.1 / self.uy, -b.1 / self.uy],
        );
        Ok(difference(&dy, &self.xx, &dx, &self.xy)?.is_exact_zero())
    }

    /// For each row whether it lies on the line through the rows of one arm, without rounding.
    pub(super) fn on_line(
        &self,
        x: &[f64],
        y: &[f64],
    ) -> Result<impl Iterator<Item = Result<bool, Error>>, Error> {
        let (n, total) = (x.len() as f64, self.total(x, y)?);
        Ok(x.iter().zip(y).map(move |(&x, &y)| {
            let left = terms(difference(
                &[y / self.uy],
                &self.xx,
                &[x / self.ux],
                &self.xy,
            )?)?;
            Ok(difference(&left, &[n], &total, &[1.])?.is_exact_zero())
        }))
    }

    pub(super) fn residuals(&self, x: &[f64], y: &[f64]) -> Result<Vec<f64>, Error> {
        let n = x.len() as f64;
        let total = self.total(x, y)?;
        let mut out = Vec::with_capacity(x.len());
        for (&x, &y) in x.iter().zip(y) {
            let numerator = difference(&[y / self.uy], &self.xx, &[x / self.ux], &self.xy)?;
            let centered = difference(&terms(numerator)?, &[n], &total, &[1.])?.sum(OVERFLOW)?;
            let residual = centered / (n * self.xx[0]) * self.uy;
            if centered != 0. && residual == 0. {
                return Err(crate::close_fit::unresolved());
            }
            out.push(residual);
        }
        Ok(out)
    }
}

/// Whether the weight of an arm's row at the covariate `at` in the prediction at the pooled mean is
/// exactly zero. `arms` holds the covariates of this arm and of the other one. With `n` and `m` rows, the
/// sums `s` and `t` and the sum of squares `q` of this arm that is
/// `(n + m) (n q - s^2) = (m s - n t) (n at - s)`.
pub(super) fn weight_is_zero(arms: [&[f64]; 2], at: f64) -> Result<bool, Error> {
    let unit = unit_of(&arms);
    let (mut s, mut t, mut q) = (ExactSum::new(), ExactSum::new(), ExactSum::new());
    for &x in arms[0] {
        let u = in_units(x, unit)?;
        s.add(u);
        product(&mut q, u, u)?;
    }
    for &x in arms[1] {
        t.add(in_units(x, unit)?);
    }
    let (s, t, q) = (terms(s)?, terms(t)?, terms(q)?);
    let (n, m) = (arms[0].len() as f64, arms[1].len() as f64);
    let squares = terms(difference(&[n], &q, &s, &s)?)?;
    let gap = terms(difference(&[m], &s, &[n], &t)?)?;
    let from_mean = terms(difference(&[n], &[at / unit], &[1.], &s)?)?;
    Ok(difference(&[n + m], &squares, &gap, &from_mean)?.is_exact_zero())
}

/// The power of two near the largest number.
fn unit_of(lists: &[&[f64]]) -> f64 {
    let max = lists.iter().copied().flatten();
    let max = max.map(|v| v.abs()).fold(0., f64::max);
    if max == 0. {
        1.
    } else {
        power_of_two_below(max)
    }
}

fn in_units(v: f64, unit: f64) -> Result<f64, Error> {
    let u = v / unit;
    if u * unit != v {
        return Err(crate::close_fit::unresolved());
    }
    Ok(u)
}

/// The four cells of a difference in differences, for exact scores of its clusters.
pub(super) struct Cells {
    rows: [f64; 4],
    totals: [Vec<f64>; 4],
    /// Puts the largest outcome near 2^600. The score is linear in the outcomes, so this leaves room
    /// for a tiny one next to it, and above it for the products of eight counts.
    scale: f64,
}

impl Cells {
    pub(super) fn new(cells: [&[f64]; 4]) -> Result<Self, Error> {
        let scale = (2f64.powi(600) / unit_of(&cells)).min(2f64.powi(1023));
        let mut totals: [Vec<f64>; 4] = Default::default();
        for (total, cell) in totals.iter_mut().zip(cells) {
            *total = scaled_sum(cell, scale)?;
        }
        let rows = cells.map(|cell| cell.len() as f64);
        Ok(Self {
            rows,
            totals,
            scale,
        })
    }

    /// The score of the cluster with these outcomes, divided at the end with about 32 digits, so that it is zero only
    /// when it is exactly zero or underflows. A cell with `n` rows and the total `t`, of which `c` rows with the
    /// total `s` are the cluster's, adds `(n s - c t) / n^2`, with the sign of the cell. A cluster with all or no
    /// rows of a cell gets nothing from it.
    pub(super) fn score(&self, cluster: [&[f64]; 4]) -> Result<f64, Error> {
        let (mut numerator, mut denominator) = (Vec::new(), vec![1.]);
        for (k, own) in cluster.into_iter().enumerate() {
            let (n, c) = (self.rows[k], own.len() as f64);
            if c == 0. || c == n {
                continue;
            }
            let own = scaled_sum(own, self.scale)?;
            // With the opposite sign, because it is subtracted below.
            let part = if k == 1 || k == 2 {
                difference(&[n], &own, &[c], &self.totals[k])?
            } else {
                difference(&[c], &self.totals[k], &[n], &own)?
            };
            let square = terms(difference(&[n], &[n], &[], &[])?)?;
            numerator = terms(difference(
                &numerator,
                &square,
                &terms(part)?,
                &denominator,
            )?)?;
            denominator = terms(difference(&denominator, &square, &[], &[])?)?;
        }
        let lead = |terms: &[f64]| Dd {
            hi: terms.first().copied().unwrap_or(0.),
            lo: terms.get(1).copied().unwrap_or(0.),
        };
        Ok(dd::div(lead(&numerator), lead(&denominator)).hi / self.scale)
    }
}

fn scaled_sum(values: &[f64], scale: f64) -> Result<Vec<f64>, Error> {
    let mut sum = ExactSum::new();
    for &v in values {
        let u = v * scale;
        if u / scale != v {
            return Err(crate::close_fit::unresolved());
        }
        sum.add(u);
    }
    terms(sum)
}
