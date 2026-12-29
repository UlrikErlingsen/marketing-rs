// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! The mix of points nearest to zero, for [`super::synthetic_control`]: `min |sum_j w_j u_j|` over weights `w >= 0`
//! that sum to one.
//!
//! The steps are those of [`super::simplex_qp::active_set`], but they work with the points and not with their products
//! `u_i' u_j`. Products square the condition number, which costs half of the digits when one point is far larger than
//! the others. All arithmetic is double-double.

use super::simplex_qp::ROUNDING;
use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::exact_sum::ExactSum;

pub(crate) fn dot(a: &[Dd], b: &[Dd]) -> Dd {
    let terms = a.iter().zip(b);
    terms.fold(dd::ZERO, |sum, (&a, &b)| dd::add(sum, dd::mul(a, b)))
}

/// `v - c e`, in place.
pub(crate) fn subtract(v: &mut [Dd], c: Dd, e: &[Dd]) {
    for (v, &e) in v.iter_mut().zip(e) {
        *v = dd::sub(*v, dd::mul(c, e));
    }
}

/// Scales `v` to length one, to about 32 digits, and returns what it was divided by.
pub(crate) fn normalize(v: &mut [Dd]) -> Dd {
    let rough = Dd::from_f64(dot(v, v).hi.sqrt());
    v.iter_mut().for_each(|v| *v = dd::div(*v, rough));
    // The square is `1 + d` for a small `d`, and `1 - d / 2` corrects the length.
    let correction = dd::mul_f64(dd::sub(Dd::from_f64(3.0), dot(v, v)), 0.5);
    v.iter_mut().for_each(|v| *v = dd::mul(*v, correction));
    dd::div(rough, correction)
}

/// Points that do not lie in a smaller plane than their number allows, with the directions between them.
struct Face<'a> {
    first: &'a [Dd],
    /// An orthonormal basis of the directions from the first point to the others, and the shares `r` of the basis in
    /// each direction: `u_i - u_0 = sum_(c <= i) r[i][c] e_c`.
    e: Vec<Vec<Dd>>,
    r: Vec<Vec<Dd>>,
}

impl<'a> Face<'a> {
    /// `None` when a point is a mix of the others, up to rounding.
    fn new(rows: &'a [Vec<Dd>], used: &[usize]) -> Option<Self> {
        let mut face = Self {
            first: &rows[used[0]],
            e: Vec::with_capacity(used.len()),
            r: Vec::with_capacity(used.len()),
        };
        (used[1..].iter().all(|&j| face.add(&rows[j]))).then_some(face)
    }

    /// Adds the point `u` as the last one. `false`, and no change, when it is a mix of the others, up to rounding.
    fn add(&mut self, u: &[Dd]) -> bool {
        let ways = u.iter().zip(self.first);
        let mut v: Vec<Dd> = ways.map(|(&a, &b)| dd::sub(a, b)).collect();
        let whole = dot(&v, &v).hi.sqrt();
        let mut shares = Vec::with_capacity(self.e.len() + 1);
        for e in &self.e {
            let share = dot(&v, e);
            subtract(&mut v, share, e);
            shares.push(share);
        }
        let left = dot(&v, &v).hi.sqrt();
        // Far above what the arithmetic leaves of zero, far below what differences of `f64` values can be.
        if left.is_nan() || left <= 1e-26 * whole {
            return false;
        }
        shares.push(normalize(&mut v));
        self.e.push(v);
        self.r.push(shares);
        true
    }

    /// The weights with sum `total` that make `g + sum_j w_j u_j` smallest. They may be negative.
    fn weights(&self, g: &[Dd], total: Dd) -> Vec<Dd> {
        let mut rest: Vec<Dd> = g
            .iter()
            .zip(self.first)
            .map(|(&g, &u)| dd::add(g, dd::mul(total, u)))
            .collect();
        let n = self.e.len();
        let mut w = vec![dd::ZERO; n + 1];
        for (e, w) in self.e.iter().zip(&mut w[1..]) {
            let share = dot(&rest, e);
            subtract(&mut rest, share, e);
            *w = dd::neg(share);
        }
        for i in (0..n).rev() {
            let known =
                (i + 1..n).fold(w[i + 1], |v, k| dd::sub(v, dd::mul(self.r[k][i], w[k + 1])));
            w[i + 1] = dd::div(known, self.r[i][i]);
        }
        w[0] = w[1..].iter().fold(total, |sum, &v| dd::sub(sum, v));
        w
    }
}

/// The mix of the points in `used`, and for each period the size of what it is a sum of.
fn mixed(rows: &[Vec<Dd>], used: &[usize], w: &[Dd]) -> (Vec<Dd>, Vec<f64>) {
    let mut p = vec![dd::ZERO; rows[0].len()];
    let mut size = vec![0.0_f64; p.len()];
    for (&j, &w) in used.iter().zip(w) {
        for ((p, size), &u) in p.iter_mut().zip(&mut size).zip(&rows[j]) {
            let term = dd::mul(w, u);
            *p = dd::add(*p, term);
            *size += term.hi.abs();
        }
    }
    (p, size)
}

/// Moves the point with the largest weight to the front. The weights of the others are then found without cancellation.
fn heaviest_first(used: &mut [usize], w: &mut [Dd]) {
    let heaviest = (0..w.len()).max_by(|&a, &b| w[a].hi.total_cmp(&w[b].hi));
    if let Some(i) = heaviest {
        used.swap(0, i);
        w.swap(0, i);
    }
}

/// What rounding can have made of a slope, as a share of the products it is a sum of.
pub(super) fn slope_rounding(points: usize, periods: usize) -> f64 {
    16.0 * (points + periods) as f64 * ROUNDING
}

/// Weights of the mix nearest to zero, from the weights `start` of a mix that is near it. The points with weight are
/// independent. `None` when the search does not end.
pub(super) fn nearest_mix(rows: &[Vec<Dd>], start: &[Dd]) -> Option<Vec<Dd>> {
    let n = rows.len();
    let periods = rows[0].len();
    let sizes: Vec<f64> = rows.iter().map(|u| dot(u, u).hi.sqrt()).collect();
    let alone = (0..n).min_by(|&a, &b| sizes[a].total_cmp(&sizes[b]))?;
    let mut used: Vec<usize> = (0..n).filter(|&j| start[j].hi > 0.0).collect();
    let mut w: Vec<Dd> = used.iter().map(|&j| start[j]).collect();
    let in_full = |used: &[usize], w: &[Dd]| {
        let mut all = vec![dd::ZERO; n];
        used.iter().zip(w).for_each(|(&j, &w)| all[j] = w);
        Some(all)
    };
    heaviest_first(&mut used, &mut w);
    let mut face = Face::new(rows, &used);
    if face.is_none() {
        (used, w) = (vec![alone], vec![dd::ONE]);
        face = Face::new(rows, &used);
    }
    let zero = vec![dd::ZERO; periods];
    let rounding = slope_rounding(n, periods);
    // Points that would only get a weight of nothing. They stay out until the mix has changed.
    let mut idle: Vec<usize> = Vec::new();
    let mut settled = used.clone();
    for _ in 0..(20 * n + 50) {
        let current = face.as_mut()?;
        let mut best = current.weights(&zero, dd::ONE);
        // Once more for what rounding left, so that the condition of the points costs nothing.
        let (p, _) = mixed(rows, &used, &best);
        let missing = best.iter().fold(dd::ONE, |sum, &v| dd::sub(sum, v));
        for (v, more) in best.iter_mut().zip(current.weights(&p, missing)) {
            *v = dd::add(*v, more);
        }

        // The longest step towards the best mix that keeps every weight nonnegative.
        let mut step = dd::ONE;
        let mut leaves = None;
        for (pos, (&old, &new)) in w.iter().zip(&best).enumerate() {
            if new.hi <= 0.0 {
                let s = dd::div(old, dd::sub(old, new));
                if leaves.is_none() || dd::sub(s, step).hi < 0.0 {
                    (step, leaves) = (s, Some(pos));
                }
            }
        }
        if let Some(pos) = leaves {
            for (old, &new) in w.iter_mut().zip(&best) {
                *old = dd::add(*old, dd::mul(step, dd::sub(new, *old)));
                if old.hi < 0.0 {
                    *old = dd::ZERO;
                }
            }
            w.remove(pos);
            used.remove(pos);
            heaviest_first(&mut used, &mut w);
            face = Face::new(rows, &used);
            continue;
        }
        w = best;
        // A weight that moves the mix by no more than the arithmetic does is none.
        let reach: Vec<f64> = (used.iter().zip(&w))
            .map(|(&j, w)| w.hi * sizes[j])
            .collect();
        let most = reach.iter().fold(0.0_f64, |m, &v| m.max(v));
        let is_none = |pos: usize| w[pos].hi < 1e-26 && reach[pos] <= 1e-26 * most;
        if let Some(pos) = (0..used.len()).find(|&pos| is_none(pos)) {
            w.remove(pos);
            idle.push(used.remove(pos));
            face = Face::new(rows, &used);
            continue;
        }
        if used.iter().any(|j| !settled.contains(j)) {
            idle.clear();
        }
        settled.clone_from(&used);

        let (p, size) = mixed(rows, &used, &w);
        // A slope against the level, and what rounding can have made of it.
        let slope = |j: usize| {
            let moved = (rows[j].iter().zip(&size))
                .map(|(u, size)| super::synthetic_control::product(u.hi.abs(), *size))
                .sum::<f64>();
            (dot(&rows[j], &p), rounding * moved)
        };
        let mut level = dd::ZERO;
        let mut level_moved = 0.0;
        for (&j, &w) in used.iter().zip(&w) {
            let (slope, moved) = slope(j);
            level = dd::add(level, dd::mul(w, slope));
            level_moved += w.hi * moved;
        }
        let enters = (0..n)
            .filter(|j| !used.contains(j) && !idle.contains(j))
            .filter_map(|j| {
                let (slope, moved) = slope(j);
                let below = dd::sub(slope, level).hi + moved + level_moved;
                (below < 0.0).then(|| (below / sizes[j].max(f64::MIN_POSITIVE), j))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let Some((_, j)) = enters else {
            return in_full(&used, &w);
        };
        if !current.add(&rows[j]) {
            // Below the level by rounding only.
            return in_full(&used, &w);
        }
        used.push(j);
        w.push(dd::ZERO);
    }
    None
}

/// The mix nearest to zero of the points in `used`, which are the ones that have weight in a better mix of all points.
pub(super) fn nearest_of(rows: &[Vec<Dd>], used: &[usize]) -> Option<Vec<Dd>> {
    let mut w = vec![dd::ZERO; rows.len()];
    // Most often all of them keep their weight.
    let face = Face::new(rows, used)?;
    let best = face.weights(&vec![dd::ZERO; rows[0].len()], dd::ONE);
    if best.iter().all(|w| w.hi >= 0.0) {
        used.iter().zip(best).for_each(|(&j, v)| w[j] = v);
        return Some(w);
    }
    let some: Vec<Vec<Dd>> = used.iter().map(|&j| rows[j].clone()).collect();
    let mut start = vec![dd::ZERO; some.len()];
    start[0] = dd::ONE;
    let best = nearest_mix(&some, &start)?;
    used.iter().zip(best).for_each(|(&j, v)| w[j] = v);
    Some(w)
}

/// A gap below this share of the differences it is a mix of is zero: every step of [`close_mix`] brings the gaps of an
/// exact fit down by many digits, and a real gap stays.
const VANISHED: f64 = 1e-90;

/// The gaps that a mix leaves, from weights with as many digits as it takes to tell a gap from rounding.
pub(super) struct CloseMix {
    /// `sum_j w_j d(j, m)` for each period `m`, zero when it is gone.
    pub gaps: Vec<f64>,
    /// Whether the gap is zero in every period that counts.
    pub exact: bool,
    /// The refined weights, rounded to about 32 digits.
    pub weights: Vec<Dd>,
}

/// Refines the weights `w` of the mix nearest to zero, where `d(j, m)` are the exact differences whose scaled values
/// `scale(m) d(j, m)` are the points `rows`. Periods with `scale(m) = 0` do not count.
///
/// Each step solves for the correction with gaps from exact sums. The weights are kept as a sum of corrections, so that
/// they gain digits at every step. `None` when the points in use are not independent.
pub(super) fn close_mix(
    rows: &[Vec<Dd>],
    w: &[Dd],
    d: impl Fn(usize, usize) -> Dd,
    scale: &[f64],
) -> Result<Option<CloseMix>, Error> {
    const OVERFLOW: &str = "Synthetic control sum overflowed binary64.";
    let mut used: Vec<usize> = (0..w.len()).filter(|&j| w[j].hi != 0.0).collect();
    let mut start: Vec<Dd> = used.iter().map(|&j| w[j]).collect();
    heaviest_first(&mut used, &mut start);
    let Some(face) = Face::new(rows, &used) else {
        return Ok(None);
    };
    let value = |sum: &ExactSum| match sum.double() {
        Some(v) => Ok(v),
        None => sum.sum(OVERFLOW).map(Dd::from_f64),
    };
    let mut parts: Vec<Vec<Dd>> = vec![start];
    let mut before = f64::INFINITY;
    loop {
        let mut gaps = Vec::with_capacity(scale.len());
        let mut is_real = Vec::with_capacity(scale.len());
        let mut worst = 0.0_f64;
        for (m, &counts) in scale.iter().enumerate() {
            let mut sum = ExactSum::new();
            let mut size = 0.0_f64;
            for (pos, &j) in used.iter().enumerate() {
                let difference = d(j, m);
                size = size.max(difference.hi.abs());
                for part in &parts {
                    for a in [part[pos].hi, part[pos].lo] {
                        for b in [difference.hi, difference.lo] {
                            let product = dd::two_prod(a, b);
                            sum.add(product.hi);
                            sum.add(product.lo);
                        }
                    }
                }
            }
            let gap = value(&sum)?;
            let share = if gap.hi == 0.0 {
                0.0
            } else {
                gap.hi.abs() / size
            };
            if counts > 0.0 {
                worst = worst.max(share);
            }
            gaps.push(gap);
            is_real.push(share > VANISHED);
        }
        // A real gap stops the progress. The steps for an exact fit gain about 32 digits each, less those lost to the
        // condition of the weights.
        if worst <= VANISHED || worst > 0.5 * before {
            let real = |(gap, &is_real): (&Dd, &bool)| if is_real { gap.hi } else { 0.0 };
            let mut weights = vec![dd::ZERO; w.len()];
            for (pos, &j) in used.iter().enumerate() {
                let mut sum = ExactSum::new();
                for part in &parts {
                    sum.add(part[pos].hi);
                    sum.add(part[pos].lo);
                }
                weights[j] = value(&sum)?;
            }
            return Ok(Some(CloseMix {
                gaps: gaps.iter().zip(&is_real).map(real).collect(),
                exact: worst <= VANISHED,
                weights,
            }));
        }
        before = worst;

        // The weights keep the sum one.
        let mut sum = ExactSum::new();
        sum.add(1.0);
        for v in parts.iter().flatten() {
            sum.add(-v.hi);
            sum.add(-v.lo);
        }
        let missing = value(&sum)?;
        let scaled: Vec<Dd> = (gaps.iter().zip(scale))
            .map(|(&gap, &counts)| dd::mul_f64(gap, counts))
            .collect();
        parts.push(face.weights(&scaled, missing));
    }
}
