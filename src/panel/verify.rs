// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Check potentially zero panel statistics against the uncentered input.
//! Differences remove fixed effects and sums avoid division by entity size.

use super::{EntityGroup, PanelData, column};
use crate::{
    Error,
    plane::{self, Field},
};

pub(super) fn common(data: &PanelData) -> Result<Vec<bool>, Error> {
    plane::affine(data.n_obs(), data.n_predictors, |i, j| {
        column(&data.observations[i], j)
    })
}

pub(super) fn within(
    data: &PanelData,
    groups: &[EntityGroup],
    cols: &[usize],
) -> Result<Vec<bool>, Error> {
    let mut base = vec![0; data.n_obs()];
    for group in groups {
        for &idx in &group.row_indices {
            base[idx] = group.row_indices[0];
        }
    }
    plane::plane(data.n_obs(), cols.len(), |f, i, r| {
        for (k, v) in r.iter_mut().enumerate() {
            let j = cols.get(k).copied().unwrap_or(data.n_predictors);
            let value = |idx: usize| f.value(column(&data.observations[idx], j));
            *v = f.sub(value(i), value(base[i]));
        }
    })
}

pub(super) fn between(
    data: &PanelData,
    groups: &[EntityGroup],
    cols: &[usize],
    outcome: usize,
) -> Result<bool, Error> {
    let mask = plane::plane(groups.len(), cols.len() + 1, |f, i, r| {
        let rows = &groups[i].row_indices;
        r[0] = rows.len() as u64;
        for (k, v) in r[1..].iter_mut().enumerate() {
            let j = cols.get(k).copied().unwrap_or(outcome);
            *v = rows.iter().fold(0, |s, &t| {
                f.add(s, f.value(column(&data.observations[t], j)))
            });
        }
    })?;
    Ok(mask[cols.len() + 1])
}

pub(super) enum Model<'a> {
    Pooled,
    Fixed,
    Random {
        within: &'a [usize],
        between: &'a [usize],
        weights: &'a [f64],
    },
}

// Matrices include the outcome as the final column and row.
type Matrix = Vec<Vec<u64>>;
fn square(n: usize) -> Matrix {
    vec![vec![0; n]; n]
}

fn outer(f: &Field, g: &mut Matrix, v: &[u64], weight: u64) {
    for (row, &x) in g.iter_mut().zip(v) {
        let wx = f.mul(weight, x);
        for (a, &y) in row.iter_mut().zip(v) {
            *a = f.add(*a, f.mul(wx, y));
        }
    }
}

fn dot(f: &Field, a: &[u64], b: &[u64]) -> u64 {
    a.iter().zip(b).fold(0, |s, (&x, &y)| f.add(s, f.mul(x, y)))
}

/// Invert the predictor block and project the outcome onto it.
fn solve(f: &Field, g: &Matrix, cols: &[usize]) -> Option<(Matrix, Vec<u64>, u64)> {
    let n = cols.len();
    let y = g.len() - 1;
    let mut a: Matrix = cols
        .iter()
        .map(|&j| cols.iter().map(|&k| g[j][k]).collect())
        .collect();
    let mut inv = square(n);
    for (j, row) in inv.iter_mut().enumerate() {
        row[j] = 1;
    }
    for j in 0..n {
        let pivot = (j..n).find(|&i| a[i][j] != 0)?;
        a.swap(pivot, j);
        inv.swap(pivot, j);
        let scale = f.inverse(a[j][j]);
        for v in a[j].iter_mut().chain(&mut inv[j]) {
            *v = f.mul(*v, scale);
        }
        for i in 0..n {
            if i == j {
                continue;
            }
            let by = a[i][j];
            for k in 0..n {
                a[i][k] = f.sub(a[i][k], f.mul(by, a[j][k]));
                inv[i][k] = f.sub(inv[i][k], f.mul(by, inv[j][k]));
            }
        }
    }
    let rhs: Vec<_> = cols.iter().map(|&j| g[y][j]).collect();
    let b: Vec<_> = inv.iter().map(|r| dot(f, r, &rhs)).collect();
    let rss = f.sub(g[y][y], dot(f, &rhs, &b));
    Some((inv, b, rss))
}

struct Panel<'a> {
    data: &'a PanelData,
    groups: &'a [EntityGroup],
    f: &'a Field,
}

impl Panel<'_> {
    /// Rows in [1, x, y] coordinates. Add the uncentered products and
    /// return the sums for the rank-one change of weight on entity means.
    fn add(&self, group: &EntityGroup, g: &mut Matrix) -> Vec<u64> {
        let mut row = vec![1; g.len()];
        let mut sums = vec![0; g.len()];
        for &idx in &group.row_indices {
            let obs = &self.data.observations[idx];
            for (j, x) in row[1..].iter_mut().enumerate() {
                *x = self.f.value(column(obs, j));
            }
            for (v, &x) in sums.iter_mut().zip(&row) {
                *v = self.f.add(*v, x);
            }
            outer(self.f, g, &row, 1);
        }
        sums
    }

    /// The GLS weight on an entity mean is e²/(e² + T u²).
    /// Both variances are rational before taking their square roots.
    fn variances(&self, within: &[usize], between: &[usize]) -> Option<(u64, u64)> {
        let f = self.f;
        let n = self.data.n_obs() as u64;
        let m = self.data.n_predictors + 2;
        let (mut w, mut b, mut b2) = (square(m), square(m), square(m));
        for group in self.groups {
            let sums = self.add(group, &mut w);
            let inv = f.inverse(sums[0]);
            outer(f, &mut w, &sums, f.sub(0, inv));
            outer(f, &mut b, &sums, inv);
            outer(f, &mut b2, &sums, 1);
        }
        let wc: Vec<_> = within.iter().map(|j| j + 1).collect();
        let bc: Vec<_> = std::iter::once(0)
            .chain(between.iter().map(|j| j + 1))
            .collect();
        let (_, _, rw) = solve(f, &w, &wc)?;
        let (inv, _, rb) = solve(f, &b, &bc)?;
        let e = f.mul(rw, f.inverse(n - (self.groups.len() + wc.len()) as u64));
        let mut den = n;
        for (r, &j) in bc.iter().enumerate() {
            for (c, &k) in bc.iter().enumerate() {
                den = f.sub(den, f.mul(inv[r][c], b2[j][k]));
            }
        }
        if den == 0 {
            return None;
        }
        let u = f.mul(
            f.sub(rb, f.mul((self.groups.len() - bc.len()) as u64, e)),
            f.inverse(den),
        );
        Some((e, u))
    }

    fn scores(&self, model: &Model<'_>) -> Option<Vec<bool>> {
        let f = self.f;
        let m = self.data.n_predictors + 2;
        let (e, u) = match model {
            Model::Pooled => (1, 0),
            Model::Fixed => (0, 1),
            Model::Random {
                within, between, ..
            } => self.variances(within, between)?,
        };
        let add = |group: &EntityGroup, g: &mut Matrix| -> Option<()> {
            let sums = self.add(group, g);
            if u != 0 {
                let den = f.add(e, f.mul(sums[0], u));
                if den == 0 {
                    return None;
                }
                outer(f, g, &sums, f.sub(0, f.mul(u, f.inverse(den))));
            }
            Some(())
        };
        let mut g = square(m);
        for group in self.groups {
            add(group, &mut g)?;
        }
        let first = usize::from(matches!(model, Model::Fixed));
        let cols: Vec<_> = (first..m - 1).collect();
        let (inv, b, _) = solve(f, &g, &cols)?;
        let mut zero = vec![true; cols.len()];
        for group in self.groups {
            for r in &mut g {
                r.fill(0);
            }
            add(group, &mut g)?;
            let score: Vec<_> = cols
                .iter()
                .map(|&j| f.sub(g[j][m - 1], dot(f, &g[j][first..], &b)))
                .collect();
            for (z, row) in zero.iter_mut().zip(&inv) {
                *z &= dot(f, row, &score) == 0;
            }
        }
        zero.extend(b.iter().map(|&v| v == 0));
        Some(zero)
    }
}

/// A zero diagonal of the sandwich requires every transformed entity score
/// to vanish, including when a single entity supplies all the variation.
pub(super) fn clustered(
    data: &PanelData,
    groups: &[EntityGroup],
    model: Model<'_>,
    coefficients: &mut [f64],
    classical: &[f64],
    covariance: &mut [f64],
) -> Result<(), Error> {
    let n = coefficients.len();
    let diag = |j: usize| j * n + j;
    if !(0..n).any(|j| classical[diag(j)] > 0. && covariance[diag(j)] <= 1e-16 * classical[diag(j)])
    {
        return Ok(());
    }
    let mask = plane::zeros(|f| Panel { data, groups, f }.scores(&model))?;
    if (0..n).any(|j| !mask[j] && covariance[diag(j)] <= 1e-16 * classical[diag(j)]) {
        refined(data, groups, &model, covariance)?;
    }
    for j in 0..n {
        if mask[j] {
            for k in 0..n {
                covariance[j * n + k] = 0.;
                covariance[k * n + j] = 0.;
            }
            if mask[n + j] {
                coefficients[j] = 0.;
            }
        } else if covariance[diag(j)] == 0. && classical[diag(j)] > 0. {
            return Err(crate::close_fit::unresolved());
        }
    }
    Ok(())
}

/// Resolve a tiny *nonzero* cluster contribution. Work in within and
/// between coordinates so the subtraction of the group mean comes before
/// multiplication. Recompute the whole covariance to keep its cross terms.
fn refined(
    data: &PanelData,
    groups: &[EntityGroup],
    model: &Model<'_>,
    covariance: &mut [f64],
) -> Result<(), Error> {
    use super::{
        Design, Distances, add_outer_product_lower, add_scaled, dot_dd, mirror_lower_to_upper,
        to_zero,
    };
    use crate::bgbb::dd::{self, Dd};
    use crate::products::Products;
    // Tiny scores can depend on the last digit of the mean and on
    // the order of accumulation. Use a fixed order in this rare solve.
    let ordered: Vec<_> = groups
        .iter()
        .map(|g| {
            let mut indices = g.row_indices.clone();
            indices.sort_unstable_by(|&a, &b| {
                let (x, y) = (&data.observations[a], &data.observations[b]);
                x.y.total_cmp(&y.y)
                    .then_with(|| x.x.partial_cmp(&y.x).unwrap())
            });
            indices
        })
        .collect();
    let rows: Vec<_> = ordered.iter().map(Vec::as_slice).collect();
    let distances = Distances::of(data, &rows)?;
    let offset = usize::from(!matches!(model, Model::Fixed));
    let k = data.n_predictors;
    let n = k + offset;
    let shift = if offset == 0 {
        &[][..]
    } else {
        &distances.grand[..k]
    };
    let mut row = vec![dd::ZERO; n + 1];
    let mut visit = |i: usize, apply: &mut dyn FnMut(f64, &[Dd], Dd)| {
        let entity = &distances.entities[i];
        row[0] = dd::ZERO;
        for &idx in rows[i] {
            distances.within(entity, idx, &mut row[offset..]);
            apply(1.0, &row[..n], row[n]);
        }
        if offset == 1 {
            let weight = match model {
                Model::Random { weights, .. } => weights[i],
                _ => entity.rows,
            };
            row[0] = dd::ONE;
            row[1..].copy_from_slice(&entity.between);
            apply(weight, &row[..n], row[n]);
        }
    };
    let mut products = Products::new(n);
    let mut rhs = vec![dd::ZERO; n];
    for i in 0..rows.len() {
        visit(i, &mut |w, x, y| {
            products.add_double(w, x);
            add_scaled(&mut rhs, x, dd::mul_f64(y, w));
        });
    }
    let design = Design::new(
        n,
        &products.matrix(),
        "The clustered design is singular.",
        "The clustered design is too ill-conditioned.",
    )?;
    let b = design.solver.solve_double(&rhs)?;
    // Each score column sums to zero by the normal equations. Compute
    // the contribution with the largest sum of squares from the others.
    // In particular, if only one entity changes a predictor, its score
    // can be many orders smaller than the terms that make it up.
    let mut scores = vec![dd::ZERO; rows.len() * n];
    let mut largest = vec![(0., 0); n];
    use crate::products::RowSum;
    let mut sizes = vec![RowSum::default(); n];
    for (i, score) in scores.chunks_exact_mut(n).enumerate() {
        sizes.fill(RowSum::default());
        visit(i, &mut |w, x, y| {
            add_scaled(score, x, dd::mul_f64(dd::sub(y, dot_dd(x, &b)), w));
            for (size, v) in sizes.iter_mut().zip(x) {
                size.add(w * v.hi * v.hi);
            }
        });
        for j in 0..n {
            let size = sizes[j].total();
            if size > largest[j].0 {
                largest[j] = (size, i);
            }
        }
    }
    for (j, (_, skip)) in largest.into_iter().enumerate() {
        let mut rest = dd::ZERO;
        for (i, score) in scores.chunks_exact(n).enumerate() {
            if i != skip {
                rest = dd::add(rest, score[j]);
            }
        }
        scores[skip * n + j] = dd::neg(rest);
    }
    let mut totals = vec![RowSum::default(); covariance.len()];
    for score in scores.chunks_exact(n) {
        let mut moved = design.solver.solve_double(score)?;
        to_zero(&mut moved, shift);
        let moved: Vec<_> = moved.iter().map(|v| v.hi).collect();
        add_outer_product_lower(n, &moved, &mut totals);
    }
    for (cell, sum) in covariance.iter_mut().zip(totals) {
        *cell = sum.total();
    }
    mirror_lower_to_upper(n, covariance);
    Ok(())
}
