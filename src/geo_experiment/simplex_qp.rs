// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Internal solver for the weights nearest to a goal: `min_{w >= 0, sum_i w_i = 1} 0.5 * w' Q w`
//! with `Q = 2 (U U' + ridge * I)`, where row `i` of `U` belongs to weight `i`.
//!
//! Used by [`super::synthetic_control`] and [`super::sdid`]. Active-set steps solve the optimality
//! conditions in double-double arithmetic, because forming `U U'` squares the condition number:
//! with the penalty `1e-6` of the SDID period weights, binary64 loses the part of `Q` that chooses
//! among mixes that fit equally well.

use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::exact_sum::{ExactSum, power_of_two_below};

/// Largest accepted bound on the distance of the weights from the exact ones when `ridge > 0`.
pub(crate) const MAX_WEIGHT_ERROR: f64 = 1e-9;

/// Relative error allowed for one entry of `Q w` in double-double arithmetic, per term summed.
pub(super) const ROUNDING: f64 = f64::EPSILON * f64::EPSILON;

/// Result of solving a convex simplex QP.
pub(crate) struct SimplexQpSolution {
    pub weights: Vec<f64>,
    /// The weights with about 32 digits, before they were rounded.
    pub exact: Vec<Dd>,
    pub kkt_gap: f64,
}

/// `2 (U U' + ridge * I)` in double-double arithmetic, row-major.
pub(crate) fn penalized_gram(rows: &[Vec<Dd>], ridge: Dd) -> Vec<Dd> {
    let n = rows.len();
    let mut q = vec![dd::ZERO; n * n];
    for (i, x) in rows.iter().enumerate() {
        for (j, y) in rows.iter().enumerate().take(i + 1) {
            let start = if i == j { ridge } else { dd::ZERO };
            let sum = x
                .iter()
                .zip(y)
                .fold(start, |sum, (&a, &b)| dd::add(sum, dd::mul(a, b)));
            q[i * n + j] = dd::add(sum, sum);
            q[j * n + i] = q[i * n + j];
        }
    }
    q
}

fn kkt_gap(w: &[f64], g: &[f64]) -> f64 {
    let min_g = g.iter().copied().fold(f64::INFINITY, f64::min);
    let mut dot_wg = ExactSum::new();
    for (&wi, &gi) in w.iter().zip(g) {
        dot_wg.add(wi * (gi - min_g));
    }
    dot_wg
        .sum("Simplex QP sum overflowed binary64.")
        .unwrap_or(f64::NAN)
        .max(0.0)
}

/// `Q w` in double-double arithmetic, for the matrix with entries `q(i, j)`. Skips weights of zero.
fn slopes(n: usize, q: impl Fn(usize, usize) -> Dd, w: &[Dd]) -> Vec<Dd> {
    let used: Vec<usize> = (0..n).filter(|&j| w[j].hi != 0.0).collect();
    let row = |i: usize| {
        used.iter()
            .fold(dd::ZERO, |sum, &j| dd::add(sum, dd::mul(q(i, j), w[j])))
    };
    (0..n).map(row).collect()
}

/// `A = L D L'` for a positive definite matrix, by elimination in double-double arithmetic, with the
/// forward half of the solution of `A x = b`. A row depends only on the rows before it, so rows can
/// be added at the end and taken away from the end.
#[derive(Default)]
struct Elimination {
    /// Unit `L` below the diagonal and `D` on it, one row after the other.
    l: Vec<Dd>,
    x: Vec<Dd>,
}

impl Elimination {
    fn len(&self) -> usize {
        self.x.len()
    }

    fn truncate(&mut self, n: usize) {
        self.x.truncate(n);
        self.l.truncate(n * (n + 1) / 2);
    }

    /// Adds the row with entries `a(j)` up to the diagonal and the right side `b`. `false`, with
    /// nothing added, when the pivot is not above `floor`.
    fn push(&mut self, a: impl Fn(usize) -> Dd, b: Dd, floor: f64) -> bool {
        let n = self.len();
        // The new row of L D, and the new row of L.
        let mut scaled = Vec::with_capacity(n);
        let mut row: Vec<Dd> = Vec::with_capacity(n + 1);
        let mut x = b;
        let less = |s: Dd, scaled: &[Dd], l: &[Dd]| {
            let terms = scaled.iter().zip(l);
            terms.fold(s, |s, (&r, &l)| dd::sub(s, dd::mul(r, l)))
        };
        for j in 0..n {
            let l = &self.l[j * (j + 1) / 2..];
            let s = less(a(j), &scaled, &l[..j]);
            scaled.push(s);
            row.push(dd::div(s, l[j]));
            x = dd::sub(x, dd::mul(row[j], self.x[j]));
        }
        let pivot = less(a(n), &scaled, &row);
        if pivot.hi.is_nan() || pivot.hi <= floor {
            return false;
        }
        row.push(pivot);
        self.l.extend(row);
        self.x.push(x);
        true
    }

    /// The solution of `A x = b`, or `None` when it is not finite.
    fn solve(&self) -> Option<Vec<Dd>> {
        let mut x = self.x.clone();
        for i in (0..x.len()).rev() {
            let row = i * (i + 1) / 2;
            x[i] = dd::div(x[i], self.l[row + i]);
            for k in i + 1..x.len() {
                x[i] = dd::sub(x[i], dd::mul(self.l[k * (k + 1) / 2 + i], x[k]));
            }
        }
        x.iter().all(|v| v.hi.is_finite()).then_some(x)
    }
}

/// Solves `A x = b` for the positive definite `n x n` matrix with entries `a(i, j)`, `j <= i`, by
/// elimination in double-double arithmetic. `None` when a pivot is not above `floor`.
pub(super) fn solve_positive(
    n: usize,
    a: impl Fn(usize, usize) -> Dd,
    b: &[Dd],
    floor: f64,
) -> Option<Vec<Dd>> {
    let mut rows = Elimination::default();
    (0..n)
        .all(|i| rows.push(|j| a(i, j), b[i], floor))
        .then(|| rows.solve())?
}

/// The minimizer over weights on `active` that sum to one but may be negative.
///
/// It solves `(Q + 1 1') x = 1` on the active rows and scales `x` to sum one. The added constant
/// moves every slope equally, and it keeps the matrix positive definite whenever the minimizer is
/// unique, also for an exact fit `U' w = 0`. `None` when the minimizer is not unique.
///
/// `rows` holds the elimination of the first rows of `active`, and gets the rest here.
fn face_minimizer(
    n: usize,
    q: impl Fn(usize, usize) -> Dd,
    active: &[usize],
    rows: &mut Elimination,
) -> Option<Vec<Dd>> {
    // The largest entry of Q lies between 1 and 2.
    let floor = 16.0 * n as f64 * ROUNDING;
    for i in rows.len()..active.len() {
        let entry = |j: usize| dd::add(q(active[i], active[j]), dd::ONE);
        if !rows.push(entry, dd::ONE, floor) {
            return None;
        }
    }
    let x = rows.solve()?;
    let total = x.iter().fold(dd::ZERO, |sum, &v| dd::add(sum, v));
    Some(x.into_iter().map(|v| dd::div(v, total)).collect())
}

/// Weights that minimize `w' Q w`, for entries `q(i, j)` of `Q` whose largest lies between 1 and 2.
///
/// P. Wolfe (1976, not opened), "Finding the nearest point in a polytope", *Mathematical Programming* 11,
/// 128-149, <https://doi.org/10.1007/BF01580381>. It starts from the best single row. The next row
/// to get weight is the one with the lowest slope. A row whose slope is below the current level is
/// never a mix of the rows in use, so the minimizer over them stays unique.
pub(super) fn active_set(n: usize, q: impl Fn(usize, usize) -> Dd) -> Option<Vec<Dd>> {
    let first = (0..n).min_by(|&a, &b| q(a, a).hi.total_cmp(&q(b, b).hi))?;
    let mut w = vec![dd::ZERO; n];
    w[first] = dd::ONE;
    let mut active = vec![first];
    let mut rows = Elimination::default();
    for _ in 0..(20 * n + 50) {
        let Some(best) = face_minimizer(n, &q, &active, &mut rows) else {
            // The slope of the last row was below the level by rounding only.
            return Some(w);
        };
        // The longest step towards the minimizer that keeps every weight nonnegative.
        let mut step = dd::ONE;
        let mut leaves = None;
        for (pos, (&i, &new)) in active.iter().zip(&best).enumerate() {
            if new.hi <= 0.0 {
                let s = dd::div(w[i], dd::sub(w[i], new));
                if leaves.is_none() || dd::sub(s, step).hi < 0.0 {
                    (step, leaves) = (s, Some(pos));
                }
            }
        }
        if let Some(pos) = leaves {
            for (&i, &new) in active.iter().zip(&best) {
                w[i] = dd::add(w[i], dd::mul(step, dd::sub(new, w[i])));
                if w[i].hi < 0.0 {
                    w[i] = dd::ZERO;
                }
            }
            w[active.remove(pos)] = dd::ZERO;
            rows.truncate(pos);
            continue;
        }
        for (&i, &new) in active.iter().zip(&best) {
            w[i] = new;
        }
        let g = slopes(n, &q, &w);
        let level = active
            .iter()
            .fold(dd::ZERO, |sum, &i| dd::add(sum, dd::mul(w[i], g[i])));
        let enters = (0..n)
            .filter(|i| !active.contains(i))
            .map(|i| (dd::sub(g[i], level).hi, i))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        match enters {
            Some((below, i)) if below < -(n as f64) * ROUNDING => active.push(i),
            _ => return Some(w),
        }
    }
    None
}

/// Upper bound on the Euclidean distance from `w` to the exact minimizer `v`, for `ridge > 0`.
///
/// `Q - 2 ridge * I` is positive semidefinite and `v` is optimal, so
/// `2 ridge |w - v|^2 <= (Q w - Q v)' (w - v) <= (Q w - level)' (w - v)`. A slope above the level
/// at a weight of zero makes its term negative. What remains is at most `|e| |w - v|`, where `e`
/// holds the other differences from the level, so `|w - v| <= |e| / (2 ridge)`.
fn weight_error(n: usize, q: &[Dd], w: &[Dd], ridge: f64, terms: usize) -> f64 {
    let g = slopes(n, |i, j| q[i * n + j], w);
    let level = w
        .iter()
        .zip(&g)
        .fold(dd::ZERO, |sum, (&w, &g)| dd::add(sum, dd::mul(w, g)));
    let rounding = (n + terms) as f64 * ROUNDING;
    let squares: f64 = w
        .iter()
        .zip(&g)
        .map(|(w, &g)| {
            let above = dd::sub(g, level).hi;
            let e = if w.hi > 0.0 {
                above.abs()
            } else {
                (-above).max(0.0)
            };
            (e + rounding).powi(2)
        })
        .sum();
    squares.sqrt() / (2.0 * ridge)
}

/// Solves `min_{w >= 0, sum w = 1} 0.5 * w' Q w` for `Q = 2 (U U' + ridge * I)` from
/// [`penalized_gram`], where each entry of `U U'` is a sum of `terms` products (`n >= 1`).
/// Scales `Q` by a power of two, so the scale of the objective does not matter.
///
/// With `ridge > 0` the weights are within [`MAX_WEIGHT_ERROR`] of the exact ones, or the problem
/// is refused. With `ridge = 0` several mixes can be best, and this returns one of them. The optimality gap of the scaled problem is at most `1e-7` times
/// the largest slope or one, whichever is larger.
pub(crate) fn solve_simplex_qp(
    n: usize,
    q_in: &[Dd],
    ridge: f64,
    terms: usize,
) -> Result<SimplexQpSolution, Error> {
    if n == 0 || q_in.len() != n * n {
        return Err(Error::invalid("Invalid simplex QP dimensions."));
    }
    if n == 1 {
        return Ok(SimplexQpSolution {
            weights: vec![1.0],
            exact: vec![dd::ONE],
            kkt_gap: 0.0,
        });
    }

    let largest = q_in.iter().fold(0.0_f64, |acc, v| acc.max(v.hi.abs()));
    if !largest.is_finite() {
        return Err(Error::out_of_range(
            "Simplex QP objective overflowed binary64.",
        ));
    }
    if largest == 0.0 {
        let mut first = vec![dd::ZERO; n];
        first[0] = dd::ONE;
        return rounded(n, q_in, first);
    }
    let obj_scale = power_of_two_below(largest);
    let exact_q: Vec<Dd> = q_in
        .iter()
        .map(|v| Dd {
            hi: v.hi / obj_scale,
            lo: v.lo / obj_scale,
        })
        .collect();
    let failed =
        || Error::search_failed("Simplex QP solver did not meet KKT optimality tolerance.");
    let entry = |i: usize, j: usize| exact_q[i * n + j];
    let best = active_set(n, entry).ok_or_else(failed)?;
    let ridge = ridge / obj_scale;
    if ridge > 0.0 && weight_error(n, &exact_q, &best, ridge, terms) > MAX_WEIGHT_ERROR {
        return Err(Error::search_failed(
            "The penalty on the weights is too small next to the outcomes to choose them reliably.",
        ));
    }
    rounded(n, q_in, best)
}

/// The solution with weights `best`, rounded, and the optimality gap that rounding leaves.
pub(super) fn rounded(n: usize, q: &[Dd], best: Vec<Dd>) -> Result<SimplexQpSolution, Error> {
    let largest = q.iter().fold(0.0_f64, |acc, v| acc.max(v.hi.abs()));
    let obj_scale = if largest > 0.0 {
        power_of_two_below(largest)
    } else {
        1.0
    };
    let entry = |i: usize, j: usize| Dd {
        hi: q[i * n + j].hi / obj_scale,
        lo: q[i * n + j].lo / obj_scale,
    };
    let mut w: Vec<f64> = best.iter().map(|v| v.hi).collect();

    // The gap of the rounded weights, with slopes in double-double arithmetic.
    let rounded: Vec<Dd> = w.iter().map(|&v| Dd::from_f64(v)).collect();
    let g: Vec<f64> = slopes(n, entry, &rounded).iter().map(|v| v.hi).collect();
    let g_scale = g.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
    let gap_norm = kkt_gap(&w, &g);
    if !gap_norm.is_finite() || gap_norm > 1e-7 * g_scale {
        return Err(Error::search_failed(
            "Simplex QP solver did not meet KKT optimality tolerance.",
        ));
    }

    for val in &mut w {
        if *val == 0.0 {
            *val = 0.0;
        }
    }

    let kkt_gap_out = if gap_norm == 0.0 {
        0.0
    } else {
        gap_norm * obj_scale
    };
    if !kkt_gap_out.is_finite() {
        return Err(Error::out_of_range(
            "Simplex QP KKT gap overflowed binary64.",
        ));
    }

    Ok(SimplexQpSolution {
        weights: w,
        exact: best,
        kkt_gap: kkt_gap_out,
    })
}
