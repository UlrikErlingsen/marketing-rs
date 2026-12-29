// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Ulrik Øhrn Erlingsen

//! Decides whether several mixes of donors fit the treated unit equally well, for [`super::synthetic_control`].
//!
//! Use the donor with the largest weight as an anchor. Write `a_j`
//! for donor j's history minus that donor's history. A combination
//! `sum c_j a_j = 0` preserves the fit when the anchor supplies the
//! remaining weight. A donor already in use can move either way. An
//! unused donor has to enter with nonnegative weight, so project these
//! donors out of the span of those in use and look for a convex mix
//! of the remainders that gives zero.
//!
//! Keep each sum together with its coefficients to charge rounding to
//! the terms that produced it. Once the feasible changes are known,
//! [`differ_after`] tests all of them against the same outcomes.

use super::nearest::{dot, nearest_mix, nearest_of, normalize, slope_rounding, subtract};
use super::simplex_qp::{ROUNDING, active_set};
use super::synthetic_control::{MAX_SYNTHETIC_WORK, product};
use crate::Error;
use crate::bgbb::dd::{self, Dd};
use crate::exact_sum::power_of_two_below;

/// A vector, and for each entry how far rounding of the data can have moved it.
#[derive(Clone)]
struct Measured {
    v: Vec<Dd>,
    moved: Vec<f64>,
}

impl Measured {
    /// How far the clearest entry stands out from its rounding. An entry within its rounding gives at most one.
    fn clarity(&self) -> f64 {
        let entries = self.v.iter().zip(&self.moved);
        entries.fold(0.0, |most, (v, &moved)| {
            if v.hi == 0.0 {
                most
            } else {
                most.max(v.hi.abs() / moved)
            }
        })
    }

    /// Scales the vector to length one.
    fn normalize(&mut self) {
        let by = normalize(&mut self.v).hi;
        self.moved.iter_mut().for_each(|m| *m /= by);
    }

    fn divide(&mut self, by: Dd) {
        self.v.iter_mut().for_each(|v| *v = dd::div(*v, by));
        self.moved.iter_mut().for_each(|m| *m /= by.hi);
    }

    /// Takes away the part along the unit vector `e`.
    fn remove(&mut self, e: &Measured) {
        let along = dot(&self.v, &e.v);
        let along_moved = self.along_moved(e);
        self.remove_share(e, along, along_moved);
    }

    /// How far rounding of the data can have moved the product with `e`, by this vector's own entries.
    fn along_moved(&self, e: &Measured) -> f64 {
        let terms = self.moved.iter().zip(&e.v);
        terms.map(|(m, e)| m * e.hi.abs()).sum()
    }

    fn remove_share(&mut self, e: &Measured, share: Dd, share_moved: f64) {
        for (((m, v), e), &e_moved) in (self.moved.iter_mut()).zip(&self.v).zip(&e.v).zip(&e.moved)
        {
            // The last term is what the arithmetic itself can add.
            *m += share_moved * e.hi.abs()
                + share.hi.abs() * e_moved
                + 1e3 * ROUNDING * (v.hi.abs() + (share.hi * e.hi).abs());
        }
        subtract(&mut self.v, share, &e.v);
    }

    /// The vector with zero in every entry that is not `free`.
    fn over(&self, free: &[bool]) -> Measured {
        let mut part = self.clone();
        for ((v, m), &free) in part.v.iter_mut().zip(&mut part.moved).zip(free) {
            if !free {
                (*v, *m) = (dd::ZERO, 0.0);
            }
        }
        part
    }
}

/// An orthonormal basis of the space of `vectors`, which has `size` dimensions, with the position of the vector that each
/// part of the basis was made from. The clearest vector comes first.
fn basis(vectors: Vec<Measured>, size: usize) -> Vec<(usize, Measured)> {
    let mut vectors: Vec<(usize, Measured)> = vectors.into_iter().enumerate().collect();
    let mut found: Vec<(usize, Measured)> = Vec::new();
    while found.len() < size {
        vectors.retain(|(_, v)| v.clarity() > 0.0);
        let clearest = (vectors.iter().enumerate())
            .map(|(i, (_, v))| (v.clarity(), i))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let Some((_, i)) = clearest else {
            break;
        };
        let (position, mut e) = vectors.swap_remove(i);
        e.normalize();
        vectors.iter_mut().for_each(|(_, v)| v.remove(&e));
        found.push((position, e));
    }
    found
}

/// A sum `sum_j c_j a_j` of the differences from the anchor donor.
#[derive(Clone)]
struct Sum {
    /// The position in [`Ways::donors`] of the donor it was made for.
    donor: usize,
    /// The sum in each period.
    v: Vec<Dd>,
    /// `c_j` for each donor in [`Ways::donors`].
    of: Vec<Dd>,
}

impl Sum {
    /// Adds `c` times `other`.
    fn add(&mut self, c: Dd, other: &Sum) {
        subtract(&mut self.v, dd::neg(c), &other.v);
        // A coefficient that cancels is zero. What rounding leaves of it would count as a weight that can change.
        for (a, &b) in self.of.iter_mut().zip(&other.of) {
            *a = add_or_cancel(*a, dd::mul(c, b));
        }
    }

    /// Eliminate the pivot coordinates without mixing different periods.
    fn remove(&mut self, span: &[(usize, Sum)]) {
        for (m, e) in span {
            if self.v[*m].hi != 0. {
                self.add(dd::neg(dd::div(self.v[*m], e.v[*m])), e);
                self.v[*m] = dd::ZERO;
            }
        }
    }
}

/// `a + b`, and zero where the two cancel to within 32-digit arithmetic.
fn add_or_cancel(a: Dd, b: Dd) -> Dd {
    let sum = dd::add(a, b);
    if sum.hi.abs() <= CANCELLED * a.hi.abs() {
        dd::ZERO
    } else {
        sum
    }
}

/// What the arithmetic can leave of a sum that is zero, as a share of its terms.
const CANCELLED: f64 = 1e-27;

/// The ways `a_j` from the anchor to the donors that can have weight, and what is known about their sums.
struct Ways {
    /// The donors, from the largest weight in the mix to the smallest: those in use, and those that can have weight as well.
    donors: Vec<usize>,
    /// For each donor and period, how far rounding can have moved `a_j`.
    moved: Vec<Vec<f64>>,
    /// Whether every value before treatment counts as exact, so that the smallest weight has a meaning.
    is_exact: bool,
    /// Independent sums that are zero. There is one for each way in which the weights can change.
    zeros: Vec<Sum>,
}

impl Ways {
    /// How far rounding can have moved the sum in each period.
    fn allowed(&self, of: &[Dd]) -> Vec<f64> {
        let mut allowed = vec![0.0_f64; self.moved[0].len()];
        for (c, moved) in of.iter().zip(&self.moved).filter(|(c, _)| c.hi != 0.0) {
            let size = c.hi.abs();
            let terms = allowed.iter_mut().zip(moved);
            terms.for_each(|(sum, &moved)| *sum += product(size, moved));
        }
        allowed
    }

    fn is_zero(&self, sum: &Sum) -> bool {
        let limits = self.allowed(&sum.of);
        (sum.v.iter().zip(limits)).all(|(v, limit)| v.hi.abs() <= limit)
    }

    /// Choose the largest remaining entry as the next pivot. Keeping
    /// the original period coordinates also keeps exact zeros in a
    /// sparse history and makes identical histories cancel exactly.
    fn extend(&mut self, mut sums: Vec<Sum>) -> Vec<(usize, Sum)> {
        let mut new = Vec::new();
        while let Some((i, m)) = pivot(&sums, |s| &s.v) {
            let e = sums.swap_remove(i);
            if self.is_zero(&e) {
                self.zeros.push(e);
                continue;
            }
            let one = (m, e);
            sums.iter_mut()
                .for_each(|a| a.remove(std::slice::from_ref(&one)));
            new.push(one);
        }
        new
    }

    /// Takes the space `part` away from the sums. Returns those that are not in it; the others are zero then.
    fn across(&mut self, part: &[(usize, Sum)], sums: Vec<Sum>) -> Vec<Sum> {
        let mut open = Vec::with_capacity(sums.len());
        for mut a in sums {
            a.remove(part);
            if self.is_zero(&a) {
                self.zeros.push(a);
            } else {
                open.push(a);
            }
        }
        open
    }

    /// The largest value of `open` in each period, zero where nothing stands out from rounding.
    fn largest_values(&self, open: &[Sum]) -> Vec<f64> {
        let mut largest = vec![0.0_f64; self.moved[0].len()];
        for a in open {
            let values = a.v.iter().zip(self.allowed(&a.of));
            for (l, (v, limit)) in largest.iter_mut().zip(values) {
                if v.hi.abs() > limit {
                    *l = l.max(v.hi.abs());
                }
            }
        }
        largest
    }

    /// A mix of `open` that is zero, with its sum. The weights are those of ways with length one.
    ///
    /// Whether a mix is zero does not depend on the scale of a period, but the mix nearest to zero does, and so does what
    /// can be seen in the products it is found with. The question is therefore asked in three scales: the units, what
    /// rounding explains in the mix that was found with those, and the values themselves.
    fn zero_mix(&self, open: &[Sum]) -> Option<Sum> {
        let mut start = vec![dd::ZERO; open.len()];
        start[0] = dd::ONE;
        let first = self.nearest(open, &vec![1.0; self.moved[0].len()], &start)?;
        if self.is_zero(&first.1) {
            return Some(first.1);
        }
        [self.allowed(&first.1.of), self.largest_values(open)]
            .iter()
            .filter_map(|scales| self.nearest(open, scales, &first.0))
            .map(|(_, sum)| sum)
            .find(|sum| self.is_zero(sum))
    }

    /// The mix of `open` nearest to zero, with each period divided by its scale, and its sum. A period with the scale zero
    /// does not count in the search, which begins at the weights `start`.
    fn nearest(&self, open: &[Sum], scales: &[f64], start: &[Dd]) -> Option<(Vec<Dd>, Sum)> {
        let (rows, lengths): (Vec<Vec<Dd>>, Vec<Dd>) = (open.iter())
            .map(|a| {
                let scaled = |(&v, &scale): (&Dd, &f64)| match scale {
                    0.0 => dd::ZERO,
                    1.0 => v,
                    _ => dd::div(v, Dd::from_f64(scale)),
                };
                let mut row: Vec<Dd> = a.v.iter().zip(scales).map(scaled).collect();
                let length = normalize(&mut row);
                (row, length)
            })
            .unzip();
        let mix = nearest_mix(&rows, start)?;
        let total = |mix: &[Dd]| {
            let mut total = self.no_sum();
            for ((a, &w), &length) in open.iter().zip(mix).zip(&lengths) {
                if w.hi > 0.0 {
                    total.add(dd::div(w, length), a);
                }
            }
            total
        };
        // In an exact panel even the smallest positive weight can
        // open a real exchange. Otherwise test whether it is needed.
        if self.is_exact {
            let nearest = total(&mix);
            return Some((mix, nearest));
        }
        let mix = without_small(&mix, &|kept| {
            let fewer = nearest_of(&rows, kept)?;
            self.is_zero(&total(&fewer)).then_some(fewer)
        });
        let nearest = total(&mix);
        Some((mix, nearest))
    }

    /// The sum of no ways.
    fn no_sum(&self) -> Sum {
        Sum {
            donor: 0,
            v: vec![dd::ZERO; self.moved[0].len()],
            of: vec![dd::ZERO; self.donors.len()],
        }
    }

    /// The change of the weights along each sum that is zero. The largest change of a weight is one, and the weights keep
    /// their sum.
    fn changes(&self) -> Vec<Vec<Dd>> {
        let along = |zero: &Sum| {
            // The anchor supplies the rest to keep the sum fixed.
            let sum = zero.of.iter().fold(dd::ZERO, |sum, &c| dd::add(sum, c));
            let mut change = zero.of.clone();
            let size: f64 = zero.of.iter().map(|v| v.hi.abs()).sum();
            change[0] = if sum.hi.abs() <= CANCELLED * size {
                dd::ZERO
            } else {
                dd::neg(sum)
            };
            let largest = change.iter().fold(0.0_f64, |l, c| l.max(c.hi.abs()));
            (largest > 0.0).then(|| {
                let by = Dd::from_f64(largest);
                change.iter_mut().for_each(|c| *c = dd::div(*c, by));
                change
            })
        };
        self.zeros.iter().filter_map(along).collect()
    }

    /// Finds the donors of `open` that have weight in some mix that is zero.
    ///
    /// When the mix nearest to zero is zero, every donor in it has weight in one, and so has every donor in the space
    /// of those, because zero lies inside their mix. What the rest have across that space decides about them, and the
    /// same question is asked there. When the nearest mix is not zero, none of the rest can have weight.
    fn find_zero_mixes(&mut self, mut open: Vec<Sum>) {
        while !open.is_empty() {
            let Some(nearest) = self.zero_mix(&open) else {
                return;
            };
            // The others are described without the one with the largest weight, which is the shortest or close to it.
            let weight = |i: usize| nearest.of[open[i].donor].hi;
            let heaviest = (0..open.len()).max_by(|&a, &b| weight(a).total_cmp(&weight(b)));
            // Every positive donor in this exchange can trade with
            // other donors, including a twin with zero weight here.
            let participates: Vec<bool> = (0..open.len()).map(|i| weight(i) > 0.).collect();
            self.zeros.push(Sum {
                donor: heaviest.map_or(0, |i| open[i].donor),
                ..nearest
            });
            let mut inside = Vec::new();
            let mut rest = Vec::new();
            for (i, a) in open.into_iter().enumerate() {
                if Some(i) == heaviest {
                    continue;
                }
                if participates[i] {
                    &mut inside
                } else {
                    &mut rest
                }
                .push(a);
            }
            let part = self.extend(inside);
            open = self.across(&part, rest);
        }
    }
}

/// What the donors look like before treatment: `rows[j][m]` is the scaled difference of donor `j` from the treated unit
/// in period `m`, and `sizes[j][m]` the rounding allowance on that difference.
pub(super) struct Before<'a> {
    pub rows: &'a [Vec<Dd>],
    pub sizes: &'a [Vec<f64>],
    pub original: &'a [&'a [f64]],
    pub moves: &'a [bool],
}

/// Recovering the anchor's coefficient subtracts nearly equal terms.
/// Check the original observations, before centering can lose a small
/// separation. Keep a factor of ten over the cancellation threshold.
fn resolved(before: &Before<'_>, donors: &[usize]) -> bool {
    let mut values = Vec::with_capacity(donors.len());
    for (m, &moves) in before.moves.iter().enumerate() {
        if !moves {
            continue;
        }
        values.clear();
        values.extend(donors.iter().map(|&j| before.original[j][m]));
        values.sort_unstable_by(f64::total_cmp);
        let span = values[values.len() - 1] - values[0];
        if values
            .windows(2)
            .any(|p| p[0] != p[1] && p[1] - p[0] < 1e-26 * span)
        {
            return false;
        }
    }
    true
}

/// The most even of the mixes that fit as well as `closest`, or `None` when `closest` itself is the answer.
///
/// Refuses when the mixes predict different outcomes after treatment. `after[j]` holds the outcomes of donor `j`.
pub(super) fn most_even(
    before: &Before<'_>,
    after: &[&[f64]],
    closest: &[Dd],
    stored_sizes: impl FnOnce() -> Vec<Vec<f64>>,
) -> Result<Option<Vec<Dd>>, Error> {
    let (fitted, possible) = ways(before, closest);
    if possible.zeros.is_empty() {
        return Ok(None);
    }
    check_predictions(&possible, after)?;
    // A computed difference can leave a spurious identifying digit.
    // Once agreement is established, choose weights for the histories
    // actually supplied, without moving them by that allowance.
    let sizes;
    let stored;
    let (before, ways) = if before.sizes.iter().flatten().any(|&v| v != 0.) {
        sizes = stored_sizes();
        stored = Before {
            sizes: &sizes,
            ..*before
        };
        let (_, actual) = ways(&stored, closest);
        if !actual.zeros.is_empty() {
            check_predictions(&actual, after)?;
        }
        (&stored, actual)
    } else {
        (before, possible)
    };
    if ways.zeros.is_empty() {
        return Ok(None);
    }
    let taking_part = |j: usize| ways.zeros.iter().any(|sum| sum.of[j].hi != 0.0);
    let donors: Vec<usize> = (ways.donors.iter().enumerate())
        .filter(|&(i, &j)| closest[j].hi > 0.0 || taking_part(i))
        .map(|(_, &j)| j)
        .collect();
    if !resolved(before, &donors) {
        return Err(Error::not_identified(
            "The spread of tied donor histories is too large to verify agreement.",
        ));
    }
    // The mixes agree. Without an answer here the closest one is as good as any.
    Ok(evenest(before, &fitted, &donors, ways.zeros.len(), closest))
}

fn check_predictions(ways: &Ways, after: &[&[f64]]) -> Result<(), Error> {
    if differ_after(ways, after)? {
        return Err(Error::not_identified(
            "Several mixes of the donors fit the pre-treatment periods equally well, and they predict different outcomes afterwards.",
        ));
    }
    Ok(())
}

/// The mix with the smallest sum of squares of those that fit as well as `closest`.
fn evenest(
    before: &Before<'_>,
    fitted: &[Dd],
    donors: &[usize],
    freedom: usize,
    closest: &[Dd],
) -> Option<Vec<Dd>> {
    let n = donors.len();

    // A change of the weights keeps the fit when it is orthogonal to the ones and to the way from the fitted point to
    // the donors in each period.
    let ones = Measured {
        v: vec![dd::ONE; n],
        moved: vec![0.0; n],
    };
    let period = |m: usize| Measured {
        v: (donors.iter())
            .map(|&j| dd::sub(before.rows[j][m], fitted[m]))
            .collect(),
        // Even for exact inputs the projected point is a computed
        // sum. A last digit left by centering must not outrank a
        // genuine constraint when two periods are dependent.
        moved: donors
            .iter()
            .map(|&j| {
                before.sizes[j][m]
                    + 1e3 * ROUNDING * (before.rows[j][m].hi.abs() + fitted[m].hi.abs())
            })
            .collect(),
    };
    let periods = fitted.len();
    let mut constraints: Vec<Measured> = (0..periods).map(period).collect();
    constraints.push(ones);
    let space = basis(constraints.clone(), n - freedom);

    // Independent constraints that say the same: the weights sum to one, and the way from the fitted point is zero.
    let independent = (space.iter())
        .map(|&(m, _)| {
            let sum = if m == periods { dd::ONE } else { dd::ZERO };
            (constraints[m].clone(), sum)
        })
        .collect();
    let weights = donors.iter().map(|&j| closest[j]).collect();
    let even = smallest_norm(&space, independent, weights)?;
    let mut w = vec![dd::ZERO; closest.len()];
    for (&j, v) in donors.iter().zip(even) {
        w[j] = v;
    }
    Some(w)
}

/// The mix `w` without the small weights it can do without. `as_good` gives the mix of the donors it is asked about, if
/// that is as good as `w`.
fn without_small(w: &[Dd], as_good: &dyn Fn(&[usize]) -> Option<Vec<Dd>>) -> Vec<Dd> {
    let mut small: Vec<usize> = (0..w.len())
        .filter(|&j| w[j].hi > 0.0 && w[j].hi < SMALL)
        .collect();
    if small.is_empty() {
        return w.to_vec();
    }
    let without = |left_out: &[usize]| {
        let used = (0..w.len()).filter(|j| w[*j].hi > 0.0 && !left_out.contains(j));
        as_good(&used.collect::<Vec<_>>())
    };
    if let Some(mix) = without(&small) {
        return mix;
    }
    small.sort_by(|&a, &b| w[a].hi.total_cmp(&w[b].hi));
    let mut best = w.to_vec();
    let mut left_out = Vec::new();
    for j in small {
        left_out.push(j);
        match without(&left_out) {
            Some(mix) => best = mix,
            None => {
                left_out.pop();
            }
        }
    }
    best
}

/// Weights below this are looked at again. A smaller donor than that has no weight of its own in a mix that is known to
/// about 16 digits, unless the mix is far off without it.
const SMALL: f64 = 1e-6;

/// The mix `w` of the donors, and the size of the values it is a sum of.
fn fitted_point(before: &Before<'_>, w: &[Dd]) -> (Vec<Dd>, Vec<f64>) {
    let Before { rows, sizes, .. } = *before;
    let mut fitted = vec![dd::ZERO; rows[0].len()];
    let mut fitted_size = vec![0.0_f64; fitted.len()];
    for ((row, size), &w) in rows.iter().zip(sizes).zip(w).filter(|(_, w)| w.hi > 0.0) {
        for (m, (&u, &size)) in row.iter().zip(size).enumerate() {
            fitted[m] = dd::add(fitted[m], dd::mul(w, u));
            fitted_size[m] += w.hi * size;
        }
    }
    (fitted, fitted_size)
}

/// The fitted point of the mix `w`, and the directions that preserve the best fit.
fn ways(before: &Before<'_>, w: &[Dd]) -> (Vec<Dd>, Ways) {
    let Before { rows, sizes, .. } = *before;
    let periods = rows[0].len();
    let (fitted, fitted_size) = fitted_point(before, w);

    // Only the donors with the lowest slope can have weight. The fitted point is a nearest point, so rounding in one
    // period can move it in all of them.
    let fitted_most = fitted_size.iter().fold(0.0_f64, |l, &v| l.max(v));
    let mut parts = vec![0.0_f64; periods];
    for (row, &w) in rows.iter().zip(w).filter(|(_, w)| w.hi > 0.0) {
        (parts.iter_mut().zip(row)).for_each(|(sum, u)| *sum += w.hi * u.hi.abs());
    }
    let arithmetic = 2.0 * slope_rounding(rows.len(), periods);
    let slopes: Vec<(Dd, f64)> = (rows.iter().zip(sizes))
        .map(|(row, size)| {
            let moved: f64 = (0..periods)
                .map(|m| {
                    product(row[m].hi.abs(), fitted_most) + product(fitted[m].hi.abs(), size[m])
                })
                .sum();
            // The search for the mix leaves differences between the slopes.
            let products = row.iter().zip(&parts);
            let left: f64 = products.map(|(u, &part)| product(u.hi.abs(), part)).sum();
            (dot(row, &fitted), moved + arithmetic * left)
        })
        .collect();
    let (level, level_moved) = (slopes.iter().zip(w)).filter(|(_, w)| w.hi > 0.0).fold(
        (dd::ZERO, 0.0),
        |(level, moved), (&(slope, slope_moved), &w)| {
            (
                dd::add(level, dd::mul(w, slope)),
                moved + w.hi * slope_moved,
            )
        },
    );
    let is_lowest = |j: usize| {
        let (slope, moved) = slopes[j];
        dd::sub(slope, level).hi <= moved + level_moved || w[j].hi > 0.0
    };
    let lowest: Vec<usize> = (0..rows.len()).filter(|&j| is_lowest(j)).collect();

    // The donor with the largest weight comes first. Its difference from the anchor is zero.
    let mut donors = lowest;
    donors.sort_by(|&a, &b| w[b].hi.total_cmp(&w[a].hi));
    let mut ways = Ways {
        moved: vec![vec![0.0; periods]; donors.len()],
        donors,
        is_exact: sizes.iter().flatten().all(|&size| size == 0.0),
        zeros: Vec::new(),
    };
    // Differences from any donor in the support span the same space
    // as differences from the fitted point. Use the largest donor so
    // that no error in the fitted point enters these differences.
    let anchor = ways.donors[0];
    let mut sums: Vec<Sum> = (0..ways.donors.len())
        .map(|i| Sum {
            donor: i,
            v: (rows[ways.donors[i]].iter().zip(&rows[anchor]))
                .map(|(&u, &p)| dd::sub(u, p))
                .collect(),
            of: (0..ways.donors.len())
                .map(|j| if i == j { dd::ONE } else { dd::ZERO })
                .collect(),
        })
        .collect();
    // The search compares squared lengths. A residual that small
    // can be lost to rounding of the slopes. Bound that ambiguity by
    // the residual actually left in this period. In particular no
    // other period can erase an exact one-sided constraint at zero.
    let resolution = arithmetic.sqrt();
    let reach: Vec<_> = rows
        .iter()
        .map(|row| resolution * row.iter().fold(0.0_f64, |m, u| m.max(u.hi.abs())))
        .collect();
    // Rescale each constraint independently. A large value in a
    // different period cannot erase this one.
    for (m, &own_size) in sizes[anchor].iter().enumerate() {
        // The last term bounds the arithmetic in the differences.
        let moved = |j: usize| {
            sizes[j][m]
                + own_size
                + (reach[j] + reach[anchor]).min(2. * fitted[m].hi.abs())
                + 1e3 * ROUNDING * (rows[j][m].hi.abs() + rows[anchor][m].hi.abs())
        };
        let least = (ways.donors.iter().map(|&j| moved(j)))
            .filter(|&v| v > 0.0)
            .fold(f64::INFINITY, f64::min);
        let largest = sums.iter().fold(0.0_f64, |l, a| l.max(a.v[m].hi.abs()));
        if largest == 0.0 {
            continue;
        }
        let unit = power_of_two_below(least.max(largest * MOST_UNITS));
        for (i, a) in sums.iter_mut().enumerate() {
            a.v[m] = Dd {
                hi: a.v[m].hi / unit,
                lo: a.v[m].lo / unit,
            };
            ways.moved[i][m] = moved(ways.donors[i]) / unit;
        }
    }
    // Which donors can have weight, from the space of those in use and the mixes of the others that are zero.
    let is_needed = needed(before, w, &fitted, &fitted_size, fitted_most);
    sums.remove(0);
    // Keep direct exchanges with the anchor before eliminating any
    // coordinates. A pivot can carry the rounding of one period into
    // another and hide an agreement already visible in the inputs.
    let open = ways.across(&[], sums);
    let (sums, others) = open
        .into_iter()
        .partition(|sum| is_needed[ways.donors[sum.donor]]);
    let part = ways.extend(sums);
    let open = ways.across(&part, others);
    ways.find_zero_mixes(open);
    (fitted, ways)
}

/// A donor with a small weight can open an exchange only if leaving
/// it out moves the fitted point by more than rounding can explain.
fn needed(before: &Before<'_>, w: &[Dd], fitted: &[Dd], sizes: &[f64], most: f64) -> Vec<bool> {
    let mut support: Vec<bool> = w.iter().map(|w| w.hi > 0.0).collect();
    if most == 0.0 || !w.iter().any(|w| w.hi > 0. && w.hi < SMALL) {
        return support;
    }
    let used: Vec<_> = (0..w.len()).filter(|&j| support[j]).collect();
    let offsets: Vec<Vec<_>> = used
        .iter()
        .map(|&j| {
            before.rows[j]
                .iter()
                .zip(fitted)
                .map(|(&u, &p)| dd::sub(u, p))
                .collect()
        })
        .collect();
    // Try the original units and then the precision of each period.
    // Normalize once, even if several subsets need to be tried.
    let least = sizes
        .iter()
        .copied()
        .filter(|&v| v > 0.)
        .fold(f64::INFINITY, f64::min);
    let scaled = [false, true].map(|rescale| {
        offsets
            .iter()
            .map(|a| {
                let mut row: Vec<_> = a
                    .iter()
                    .zip(sizes)
                    .map(|(&v, &s)| {
                        if rescale && s > least {
                            dd::div(v, Dd::from_f64(s / least))
                        } else {
                            v
                        }
                    })
                    .collect();
                let length = if dot(&row, &row).hi > 0. {
                    normalize(&mut row)
                } else {
                    dd::ONE
                };
                (row, length)
            })
            .unzip::<_, _, Vec<_>, Vec<_>>()
    });
    let as_good = |kept: &[usize]| {
        scaled.iter().find_map(|(rows, lengths)| {
            let mix = nearest_of(rows, kept)?;
            let parts: Vec<_> = mix
                .iter()
                .zip(lengths)
                .map(|(&w, &l)| dd::div(w, l))
                .collect();
            let sum = parts.iter().copied().fold(dd::ZERO, dd::add);
            // Rounding in one period can move the nearest point in
            // all of them, including a period that contains only zeros
            // among the retained donors.
            let fits = (0..fitted.len()).all(|m| {
                let left = parts
                    .iter()
                    .zip(&offsets)
                    .filter(|(p, _)| p.hi > 0.)
                    .fold(dd::ZERO, |l, (&p, a)| dd::add(l, dd::mul(p, a[m])));
                dd::div(left, sum).hi.abs() <= most + 1e3 * ROUNDING * fitted[m].hi.abs()
            });
            fits.then_some(mix)
        })
    };
    let own: Vec<_> = used.iter().map(|&j| w[j]).collect();
    for (&j, v) in used.iter().zip(without_small(&own, &as_good)) {
        support[j] = w[j].hi >= SMALL || v.hi > 0.0;
    }
    support
}

/// The smallest unit of a period, as a share of its largest value. Squares then stay in range.
const MOST_UNITS: f64 = 1e-100;

/// Relative correction allowed to each participating donor's outcome.
const SAME_OUTCOME: f64 = 1e-13;

/// Correction allowed to every outcome on top of that, as a share of the largest one in its period. It covers what
/// rounding of the other values leaves where the outcome itself is zero.
const FROM_LARGEST: f64 = 1e-15;

fn pivot<T>(rows: &[T], values: impl Fn(&T) -> &[Dd]) -> Option<(usize, usize)> {
    rows.iter()
        .enumerate()
        .flat_map(|(r, row)| {
            values(row)
                .iter()
                .enumerate()
                .map(move |(j, v)| (r, j, v.hi.abs()))
        })
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(r, j, _)| (r, j))
}

/// Put the changes in reduced form. Each pivot donor occurs in just
/// one equation. Eliminating a large common contribution exposes small
/// discrepancies that a check of the original directions can miss.
fn reduce(changes: &mut [Vec<Dd>], columns: usize) -> Vec<usize> {
    let mut pivots = Vec::new();
    for i in 0..changes.len() {
        let (r, j) = pivot(&changes[i..], |v| &v[..columns]).unwrap();
        changes.swap(i, i + r);
        let pivot = changes[i][j];
        if pivot.hi == 0. {
            break;
        }
        let row: Vec<_> = changes[i].iter().map(|&v| dd::div(v, pivot)).collect();
        for (r, other) in changes.iter_mut().enumerate() {
            if r != i && other[j].hi != 0. {
                let by = other[j];
                for (v, &x) in other.iter_mut().zip(&row) {
                    *v = add_or_cancel(*v, dd::neg(dd::mul(by, x)));
                }
                other[j] = dd::ZERO;
            }
        }
        changes[i] = row;
        pivots.push(j);
    }
    pivots
}

/// For a post column y and every feasible change d we need
/// d' (y + delta) = 0 with |delta_j| <= SAME_OUTCOME |y_j| plus
/// FROM_LARGEST times the largest outcome, or CANCELLED times that
/// when the histories count as exact and the outcomes are whole.
/// The same delta has to work for *all* changes simultaneously. This
/// implies the bound for any linear combination, including one in which
/// a large outcome cancels.
fn differ_after(ways: &Ways, after: &[&[f64]]) -> Result<bool, Error> {
    // If every pair can trade weight directly, agreement amounts to
    // intersection of the outcome intervals. This also keeps long
    // panels with identical histories linear in their post data.
    if ways.zeros.len() + 1 == ways.donors.len() {
        return Ok((0..after[0].len()).any(|t| {
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            let mut exact = ways.is_exact;
            for &j in &ways.donors {
                let v = after[j][t];
                low = low.min(v);
                high = high.max(v);
                exact = exact && is_whole(v);
            }
            // Both interval endpoints increase with the outcome.
            // Compare the extremes in units of the largest magnitude.
            let scale = low.abs().max(high.abs());
            low != high
                && (high - low) / scale
                    > allowance(low / scale, 1., exact) + allowance(high / scale, 1., exact)
        }));
    }
    let mut changes = ways.changes();
    let pivots = reduce(&mut changes, ways.donors.len());
    changes.truncate(pivots.len());
    let terms: Vec<Vec<_>> = changes
        .iter()
        .map(|row| {
            row.iter()
                .copied()
                .enumerate()
                .filter(|(_, v)| v.hi != 0.)
                .collect()
        })
        .collect();
    // A donor with the same weight in every mix cancels from every
    // equation. Its outcome cannot set the scale of the others.
    let moving: Vec<_> = ways
        .donors
        .iter()
        .copied()
        .enumerate()
        .filter(|&(i, _)| changes.iter().any(|row| row[i].hi != 0.))
        .collect();
    let work_limit =
        || Error::work_limit("Checking tied synthetic predictions exceeds MAX_SYNTHETIC_WORK.");
    let entries: usize = terms.iter().map(Vec::len).sum();
    if entries.saturating_mul(after[0].len()) > MAX_SYNTHETIC_WORK {
        return Err(work_limit());
    }
    // Scale by a power of two. Ignore fixed donors even when their
    // outcomes are much larger than the ones in the equations.
    let prepare = |t: usize, y: &mut [f64], room: &mut [f64]| {
        let mut largest = 0.0_f64;
        let mut exact = ways.is_exact;
        for &(_, j) in &moving {
            let v = after[j][t];
            largest = largest.max(v.abs());
            exact = exact && is_whole(v);
        }
        let scale = power_of_two_below(largest);
        for &(i, j) in &moving {
            let v = after[j][t];
            y[i] = v / scale;
            if y[i] == 0. && v != 0. {
                return false;
            }
            room[i] = allowance(y[i], largest / scale, exact);
        }
        true
    };
    let mut y = vec![0.; ways.donors.len()];
    let mut room = vec![0.; y.len()];
    let mut unresolved = Vec::new();
    for t in 0..after[0].len() {
        if moving
            .iter()
            .all(|&(_, j)| after[j][t] == after[moving[0].1][t])
        {
            continue;
        }
        if !prepare(t, &mut y, &mut room) {
            return Ok(true);
        }
        let mut certified = true;
        for (d, &pivot) in terms.iter().zip(&pivots) {
            let mut sum = dd::ZERO;
            let mut most = 0.;
            for &(j, c) in d {
                sum = dd::add(sum, dd::mul_f64(c, y[j]));
                most += c.hi.abs() * room[j];
            }
            if !sum.hi.is_finite() || sum.hi.abs() > most {
                return Ok(true);
            }
            // Changing only the pivot outcomes is a simultaneous solution.
            certified &= sum.hi.abs() <= room[pivot];
        }
        // For one equation the interval for its sum is exact. Only
        // multiple equations can compete for the same correction.
        if !certified && changes.len() > 1 {
            unresolved.push(t);
        }
    }
    // A dense solve can cost as much as the fit. Always allow one,
    // then bound repeated solves, independently of period order.
    let per_solve = changes.len() * y.len() * (changes.len() + PASSES);
    if unresolved.len().saturating_sub(1).saturating_mul(per_solve) > MAX_SYNTHETIC_WORK {
        return Err(work_limit());
    }
    for t in unresolved {
        if !prepare(t, &mut y, &mut room) || !compatible(&changes, &y, &room) {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn is_whole(v: f64) -> bool {
    v == v.trunc() && v.abs() <= (1u64 << 53) as f64
}

fn allowance(value: f64, largest: f64, exact: bool) -> f64 {
    let share = if exact { CANCELLED } else { FROM_LARGEST };
    SAME_OUTCOME * value.abs() + share * largest
}

const PASSES: usize = 128;

/// In units of the allowed corrections the equations are A e = b,
/// A_ij = d_ij room_j and b_i = -sum_j d_ij y_j. Eliminate
/// again in these units. Each free donor correction lies in [-1,1]
/// and must keep every implied pivot correction inside that interval.
fn compatible(changes: &[Vec<Dd>], y: &[f64], room: &[f64]) -> bool {
    let mut rows: Vec<Vec<_>> = changes
        .iter()
        .map(|row| {
            let total = |s, (&c, &v)| dd::sub(s, dd::mul_f64(c, v));
            let target = row.iter().zip(y).fold(dd::ZERO, total);
            let in_units = row.iter().zip(room).map(|(&c, &r)| dd::mul_f64(c, r));
            in_units.chain([target]).collect()
        })
        .collect();
    let pivots = reduce(&mut rows, y.len());
    let mut constraints = Vec::new();
    for (row, j) in rows.iter().zip(pivots) {
        let target = row[y.len()].hi;
        let mut free: Vec<_> = row[..y.len()].iter().map(|v| v.hi).collect();
        free[j] = 0.;
        if !target.is_finite() || target.abs() > 1. + free.iter().map(|v| v.abs()).sum::<f64>() {
            return false;
        }
        constraints.push((free, target));
    }
    // Project onto the violated strips and the box. Accept only with
    // a witness. A boundary case that does not settle is refused.
    let mut e = vec![0.; y.len()];
    for _ in 0..PASSES {
        let mut ok = true;
        for (row, target) in &constraints {
            let left = target - row.iter().zip(&e).map(|(x, v)| x * v).sum::<f64>();
            if !left.is_finite() {
                return false;
            }
            if left.abs() > 1. + 1e-12 {
                // A correction already at its limit cannot move farther
                // out. Including it in the denominator can make the
                // other corrections stall near the edge of the box.
                let norm = row
                    .iter()
                    .zip(&e)
                    .filter(|&(&x, &v)| v * (left * x).signum() < 1.)
                    .map(|(x, _)| x * x)
                    .sum::<f64>();
                if norm == 0. {
                    return false;
                }
                // Overrelax the projection (factor between one and two)
                // to cross narrow angles faster. The acceptance check
                // still uses the original constraints.
                let step = 1.75 * (left - left.signum()) / norm;
                for (v, x) in e.iter_mut().zip(row) {
                    *v = (*v + step * x).clamp(-1., 1.);
                }
                ok = false;
            }
        }
        if ok {
            return true;
        }
    }
    false
}

/// A constraint `e' v = value` on the weights.
type Constraint = (Measured, Dd);

/// The combination `sum_e c_e e` of the constraints whose part on the `free` weights meets them. That part is the point
/// with the smallest sum of squares among those with weight on the free ones only. `None` when none of them meets the
/// constraints.
fn combination(constraints: &[Constraint], free: &[bool]) -> Option<Vec<Dd>> {
    let mut sum = vec![dd::ZERO; free.len()];
    let mut rest = constraints.to_vec();
    while !rest.is_empty() {
        let (clarity, i) = (rest.iter().enumerate())
            .map(|(i, (e, _))| (e.over(free).clarity(), i))
            .max_by(|a, b| a.0.total_cmp(&b.0))?;
        if clarity <= 1.0 {
            let met = |(e, value): &Constraint| {
                let size = e.v.iter().fold(0.0_f64, |m, v| m.max(v.hi.abs()));
                value.hi.abs() <= 1e-9 * size.max(f64::MIN_POSITIVE)
            };
            return rest.iter().all(met).then_some(sum);
        }
        let (mut e, value) = rest.swap_remove(i);
        let mut on_free = e.over(free);
        let by = normalize(&mut on_free.v);
        on_free.moved.iter_mut().for_each(|m| *m /= by.hi);
        e.divide(by);
        let value = dd::div(value, by);
        for (other, other_value) in &mut rest {
            let along = dot(&other.v, &on_free.v);
            let along_moved = other.along_moved(&on_free);
            other.remove_share(&e, along, along_moved);
            *other_value = dd::sub(*other_value, dd::mul(along, value));
        }
        subtract(&mut sum, dd::neg(value), &e.v);
    }
    Some(sum)
}

/// The weights `v >= 0` with the smallest sum of squares that meet the constraints, which `w` does.
///
/// They are the positive part of a combination of the constraints, and a combination whose positive part meets the
/// constraints gives them. `space` is an orthonormal basis of the space of the constraints.
fn smallest_norm(
    space: &[(usize, Measured)],
    constraints: Vec<Constraint>,
    mut w: Vec<Dd>,
) -> Option<Vec<Dd>> {
    // Far above what the arithmetic leaves of zero.
    const NONE: f64 = 1e-24;
    let n = w.len();
    let positive = |v: &[Dd]| -> Vec<bool> { v.iter().map(|v| v.hi > NONE).collect() };

    // The weights to set free, first from a search with a penalty, then from the combination itself.
    if let Some(near) = with_penalty(space, &w) {
        let mut free = positive(&near);
        for _ in 0..20 {
            let Some(sum) = combination(&constraints, &free) else {
                break;
            };
            let next = positive(&sum);
            if next == free {
                let kept = sum.iter().zip(&free);
                return Some(
                    kept.map(|(&v, &free)| if free { v } else { dd::ZERO })
                        .collect(),
                );
            }
            free = next;
        }
    }

    // Steps from `w` that keep every weight nonnegative.
    let mut free: Vec<bool> = w.iter().map(|w| w.hi > 0.0).collect();
    for _ in 0..(20 * n + 50) {
        let goal = combination(&constraints, &free)?;
        let mut step = dd::ONE;
        let mut leaves = None;
        for j in (0..n).filter(|&j| free[j] && goal[j].hi < 0.0) {
            if w[j].hi == 0.0 && goal[j].hi > -NONE {
                continue;
            }
            let s = dd::div(w[j], dd::sub(w[j], goal[j]));
            if leaves.is_none() || dd::sub(s, step).hi < 0.0 {
                (step, leaves) = (s, Some(j));
            }
        }
        for j in (0..n).filter(|&j| free[j]) {
            w[j] = if leaves.is_none() {
                goal[j]
            } else {
                dd::add(w[j], dd::mul(step, dd::sub(goal[j], w[j])))
            };
            if w[j].hi < 0.0 {
                w[j] = dd::ZERO;
            }
        }
        if let Some(j) = leaves {
            (free[j], w[j]) = (false, dd::ZERO);
            continue;
        }
        let grows = (0..n)
            .filter(|&j| !free[j] && goal[j].hi > NONE)
            .max_by(|&a, &b| goal[a].hi.total_cmp(&goal[b].hi));
        let Some(j) = grows else {
            return Some(w);
        };
        free[j] = true;
    }
    None
}

/// Weights close to the ones with the smallest sum of squares: a small penalty on them, next to the distance from the
/// constraints.
fn with_penalty(space: &[(usize, Measured)], w: &[Dd]) -> Option<Vec<Dd>> {
    const PENALTY: f64 = 1.0 / (1u64 << 40) as f64;
    let n = w.len();
    let from_goal: Vec<Vec<Dd>> = (0..n)
        .map(|j| {
            (space.iter())
                .map(|(_, e)| dd::sub(e.v[j], dot(&e.v, w)))
                .collect()
        })
        .collect();
    let mut q: Vec<Dd> = (from_goal.iter())
        .flat_map(|a| from_goal.iter().map(|b| dot(a, b)))
        .collect();
    for j in 0..n {
        q[j * (n + 1)] = dd::add_f64(q[j * (n + 1)], PENALTY);
    }
    let largest = q.iter().fold(0.0_f64, |l, v| l.max(v.hi.abs()));
    let unit = power_of_two_below(largest);
    active_set(n, |i, j| Dd {
        hi: q[i * n + j].hi / unit,
        lo: q[i * n + j].lo / unit,
    })
}
