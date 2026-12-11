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

//! Bounded simplex solver in log-parameter space. This is a Nelder–Mead simplex search, named
//! after J. A. Nelder and R. Mead (1965), "A Simplex Method for Function Minimization", *The
//! Computer Journal* 7(4), 308–313, DOI 10.1093/comjnl/7.4.308 (not opened). This solver uses the reflection,
//! expansion, contraction and shrink factors 1, 2, 0.5 and 0.5, accepts an expansion
//! only when it improves on reflection, and uses strict tie comparisons, a fixed `0.2` initial
//! step, a finite penalty for nonfinite objectives and box clamping. A search from one start
//! stops when every vertex lies less than `1e-6` from the best vertex in each coordinate and the
//! worst cost lies less than `1e-10 (1 + |c|)` from the best cost `c`, which counts as converged,
//! or after 3,000 iterations without meeting that test, which does not. An error from the
//! objective ends the whole minimization.
//! Scratch is allocated once per start.
#[derive(Clone, Copy)]
struct Point<const N: usize> {
    x: [f64; N],
    cost: f64,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Solution<const N: usize> {
    pub x: [f64; N],
    pub cost: f64,
    pub converged: bool,
}
/// Less than one doubling below the largest finite number.
const OVERFLOW_EDGE: f64 = f64::MAX / 2.0;
const SEARCH_ITERATIONS: usize = 3_000;

/// A search starts with `dimensions + 1` simplex evaluations. Each iteration
/// evaluates a reflection and can additionally evaluate a contraction followed
/// by `dimensions` shrink points. Expansion needs only one additional
/// evaluation, so `dimensions + 2` is the per-iteration maximum.
#[cfg(test)]
pub(crate) const fn max_objective_evaluations(dimensions: usize, starts: usize) -> u64 {
    let per_iteration = (dimensions as u64).saturating_add(2);
    let per_start = (dimensions as u64)
        .saturating_add(1)
        .saturating_add((SEARCH_ITERATIONS as u64).saturating_mul(per_iteration));
    (starts as u64).saturating_mul(per_start)
}

/// True when a fit cannot be told apart from one stopped at the overflow edge:
/// its search met at least one nonfinite objective value, and its weighted total
/// is within a factor of two of the largest finite number. Fits refuse it as
/// they refuse a nonfinite total. An admission check: it does not prove that
/// the optimum lies outside the finite range.
pub(crate) fn at_overflow_edge(penalised: usize, total: f64) -> bool {
    penalised > 0 && total.abs() >= OVERFLOW_EDGE
}

/// The largest power of two that is at most `v`, for a positive finite `v`. Dividing by it is exact for every
/// number that stays in the normal range, so it rescales weights without rounding them.
fn power_of_two_floor(v: f64) -> f64 {
    debug_assert!(v > 0. && v.is_finite());
    let bits = v.to_bits();
    if bits >> 52 != 0 {
        f64::from_bits(bits & 0xfff0_0000_0000_0000)
    } else {
        // Subnormal: keep the highest set bit of the significand.
        f64::from_bits(1u64 << (63 - bits.leading_zeros()))
    }
}

/// The weighted median of `values`, a list of (value, weight) pairs with finite nonnegative weights of which at
/// least one is positive. Pairs with zero weight are left out. With `W` the total weight, the median is the mean of
/// the smallest value whose cumulative weight reaches `W / 2` and the smallest whose cumulative weight exceeds it;
/// when the two are equal it is that value itself. For unit weights this is the ordinary median, the middle value
/// or the mean of the two middle values, and when every positive weight is the same it is computed as that
/// ordinary median, with no sum of weights. Otherwise, before the sums every weight is divided by the largest power
/// of two that
/// is at most the largest weight, which is exact, so integer weights below 2^53 in total give exact cumulative
/// sums: a weight of `w` then gives the median of `w` copies of weight one (the median only; a fit's sums still
/// round differently), and multiplying every weight by a power
/// of two changes nothing while no weight leaves the normal range.
pub(crate) fn weighted_median(values: &[(f64, f64)]) -> f64 {
    let positive: Vec<&(f64, f64)> = values.iter().filter(|v| v.1 > 0.).collect();
    // Equal weights, unit weights included: the ordinary median of the values, the middle value or the mean of
    // the two middle values, with no sum of weights that could round.
    if positive.iter().all(|v| v.1 == positive[0].1) {
        let mut v: Vec<f64> = positive.iter().map(|v| v.0).collect();
        v.sort_unstable_by(f64::total_cmp);
        let n = v.len();
        return if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.
        };
    }
    let largest = values.iter().map(|v| v.1).fold(0., f64::max);
    let scale = power_of_two_floor(largest);
    let mut pairs: Vec<(f64, f64)> = values
        .iter()
        .filter(|v| v.1 > 0.)
        .map(|&(value, weight)| (value, weight / scale))
        .collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = pairs.iter().map(|p| p.1).sum();
    let half = total / 2.;
    let (mut cumulative, mut lower, mut upper) = (0., None, None);
    for &(value, weight) in &pairs {
        cumulative += weight;
        if lower.is_none() && cumulative >= half {
            lower = Some(value);
        }
        if cumulative > half {
            upper = Some(value);
            break;
        }
    }
    let last = pairs.last().map_or(f64::NAN, |p| p.0);
    let (lower, upper) = (lower.unwrap_or(last), upper.unwrap_or(last));
    if lower == upper {
        lower
    } else {
        (lower + upper) / 2.
    }
}

// Cost assigned to a nonfinite objective value. The search keeps such a point
// in its simplex at this cost and continues from it. It does not abandon the
// start, and its stopping rule is the same as for finite values.
const PENALTY: f64 = 1e100;

/// Minimize over several starts and count, over all of them, the objective
/// values the search replaced with the penalty. The count is bookkeeping only.
/// A result whose best cost is not finite or is at least the penalty (1e100)
/// is treated as a search that found no usable objective value. It is reported
/// as the first start with an infinite cost and `converged = false`, so that no
/// caller can treat such a search as a converged fit.
pub(crate) fn minimize_counted<const N: usize>(
    starts: &[[f64; N]],
    bounds: (f64, f64),
    mut f: impl FnMut([f64; N]) -> f64,
) -> (Solution<N>, usize) {
    match try_minimize_counted(starts, bounds, |x| {
        Ok::<f64, std::convert::Infallible>(f(x))
    }) {
        Ok(result) => result,
        Err(never) => match never {},
    }
}

pub(crate) fn try_minimize_counted<const N: usize, E>(
    starts: &[[f64; N]],
    bounds: (f64, f64),
    mut f: impl FnMut([f64; N]) -> Result<f64, E>,
) -> Result<(Solution<N>, usize), E> {
    let mut penalised = 0;
    let solution = try_search(starts, bounds, |x| {
        let value = f(x)?;
        penalised += usize::from(!value.is_finite());
        Ok(value)
    })?;
    if solution.cost.is_finite() && solution.cost < PENALTY {
        Ok((solution, penalised))
    } else {
        let refused = Solution {
            x: starts[0],
            cost: f64::INFINITY,
            converged: false,
        };
        Ok((refused, penalised))
    }
}

#[cfg(test)]
fn minimize<const N: usize>(
    starts: &[[f64; N]],
    bounds: (f64, f64),
    f: impl FnMut([f64; N]) -> f64,
) -> Solution<N> {
    minimize_counted(starts, bounds, f).0
}

fn try_evaluate<const N: usize, E>(
    x: [f64; N],
    bounds: (f64, f64),
    f: &mut impl FnMut([f64; N]) -> Result<f64, E>,
) -> Result<Point<N>, E> {
    let x = x.map(|v| v.clamp(bounds.0, bounds.1));
    let value = f(x)?;
    Ok(Point {
        x,
        cost: if value.is_finite() { value } else { PENALTY },
    })
}

fn try_search<const N: usize, E>(
    starts: &[[f64; N]],
    bounds: (f64, f64),
    mut f: impl FnMut([f64; N]) -> Result<f64, E>,
) -> Result<Solution<N>, E> {
    let mut best = Solution {
        x: starts[0],
        cost: f64::INFINITY,
        converged: false,
    };
    for &start in starts {
        let mut simplex = Vec::with_capacity(N + 1);
        simplex.push(try_evaluate(start, bounds, &mut f)?);
        for axis in 0..N {
            let mut x = start;
            x[axis] += 0.2;
            simplex.push(try_evaluate(x, bounds, &mut f)?);
        }
        let mut converged = false;
        for _ in 0..SEARCH_ITERATIONS {
            simplex.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
            let spread = simplex
                .iter()
                .flat_map(|p| p.x.iter().zip(simplex[0].x))
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max);
            if spread < 1e-6
                && (simplex[N].cost - simplex[0].cost).abs() < 1e-10 * (1. + simplex[0].cost.abs())
            {
                converged = true;
                break;
            }
            let centroid: [f64; N] = std::array::from_fn(|axis| {
                simplex[..N].iter().map(|p| p.x[axis]).sum::<f64>() / N as f64
            });
            let reflection = try_evaluate(
                std::array::from_fn(|i| 2. * centroid[i] - simplex[N].x[i]),
                bounds,
                &mut f,
            )?;
            if reflection.cost < simplex[0].cost {
                let expansion = try_evaluate(
                    std::array::from_fn(|i| centroid[i] + 2. * (reflection.x[i] - centroid[i])),
                    bounds,
                    &mut f,
                )?;
                simplex[N] = if expansion.cost < reflection.cost {
                    expansion
                } else {
                    reflection
                };
            } else if reflection.cost < simplex[N - 1].cost {
                simplex[N] = reflection;
            } else {
                let outside = reflection.cost < simplex[N].cost;
                let target = if outside { reflection } else { simplex[N] };
                let contraction = try_evaluate(
                    std::array::from_fn(|i| centroid[i] + 0.5 * (target.x[i] - centroid[i])),
                    bounds,
                    &mut f,
                )?;
                if contraction.cost < target.cost {
                    simplex[N] = contraction;
                } else {
                    let first = simplex[0].x;
                    for point in simplex.iter_mut().skip(1) {
                        *point = try_evaluate(
                            std::array::from_fn(|i| first[i] + 0.5 * (point.x[i] - first[i])),
                            bounds,
                            &mut f,
                        )?;
                    }
                }
            }
        }
        simplex.sort_unstable_by(|a, b| a.cost.total_cmp(&b.cost));
        if simplex[0].cost < best.cost {
            best = Solution {
                x: simplex[0].x,
                cost: simplex[0].cost,
                converged,
            };
        }
    }
    Ok(best)
}

/// Inverse of the Hessian of `scale * objective` at `center`, from central
/// differences of `objective` with step `1e-3` in every coordinate.
///
/// The Hessian of `objective` is factorised by its own Cholesky loop, not by
/// `crate::cholesky`. A pivot `v` that is not finite, or whose product
/// `v * scale` is at most `1e-8`, returns `None`, and so does a Hessian that is
/// not positive definite in that sense. The inverse is formed column by column
/// with two triangular solves, and each entry is divided by `scale` last. With
/// `scale = 1` this is the inverse of the Hessian of `objective` itself. A
/// weighted fit passes its objective on the scale of weights divided by the
/// largest weight, and that largest weight as `scale`: multiplying every weight
/// by a power of two then changes no pivot decision and divides every entry by
/// that power exactly, as long as nothing overflows or becomes subnormal.
pub(crate) fn covariance<const N: usize>(
    center: [f64; N],
    mut objective: impl FnMut([f64; N]) -> f64,
    scale: f64,
) -> Option<[[f64; N]; N]> {
    let h = 1e-3;
    let base = objective(center);
    let mut matrix = [[0.; N]; N];
    for i in 0..N {
        let (mut plus, mut minus) = (center, center);
        plus[i] += h;
        minus[i] -= h;
        matrix[i][i] = (objective(plus) - 2. * base + objective(minus)) / (h * h);
        for j in 0..i {
            let (mut pp, mut pm, mut mp, mut mm) = (center, center, center, center);
            pp[i] += h;
            pp[j] += h;
            pm[i] += h;
            pm[j] -= h;
            mp[i] -= h;
            mp[j] += h;
            mm[i] -= h;
            mm[j] -= h;
            let v = (objective(pp) - objective(pm) - objective(mp) + objective(mm)) / (4. * h * h);
            matrix[i][j] = v;
            matrix[j][i] = v;
        }
    }
    let mut lower = [[0.; N]; N];
    for i in 0..N {
        for j in 0..=i {
            let v = matrix[i][j] - (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
            if i == j {
                if !v.is_finite() || v * scale <= 1e-8 {
                    return None;
                }
                lower[i][j] = v.sqrt();
            } else {
                lower[i][j] = v / lower[j][j];
            }
        }
    }
    let mut columns = [[0.; N]; N];
    for (col, column) in columns.iter_mut().enumerate() {
        let (mut y, mut x) = ([0.; N], [0.; N]);
        for i in 0..N {
            y[i] = (f64::from(i == col) - (0..i).map(|k| lower[i][k] * y[k]).sum::<f64>())
                / lower[i][i];
        }
        for i in (0..N).rev() {
            x[i] = (y[i] - (i + 1..N).map(|k| lower[k][i] * x[k]).sum::<f64>()) / lower[i][i];
        }
        *column = x;
    }
    Some(std::array::from_fn(|i| {
        std::array::from_fn(|j| columns[j][i] / scale)
    }))
}

#[cfg(test)]
mod tests {
    /// The ordinary median, as the BG/NBD fit computed it before weights entered its starting values.
    fn plain_median(values: &[f64]) -> f64 {
        let mut v = values.to_vec();
        v.sort_unstable_by(f64::total_cmp);
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            (v[n / 2 - 1] + v[n / 2]) / 2.
        }
    }

    #[test]
    fn the_weighted_median_of_unit_weights_is_the_ordinary_median() {
        let values = [52., 0.1, 13., 26., 26., 3.7, 1e300, 0.3];
        for n in 1..=values.len() {
            let unit: Vec<_> = values[..n].iter().map(|&v| (v, 1.)).collect();
            assert_eq!(
                super::weighted_median(&unit).to_bits(),
                plain_median(&values[..n]).to_bits(),
                "{n}"
            );
        }
    }

    // Equal weights that are not powers of two would make the cumulative sums round, and with 0.1 they decide a
    // tie wrongly for some counts. Equal weights give the ordinary median exactly, for every count up to 60.
    #[test]
    fn the_weighted_median_of_equal_weights_is_the_ordinary_median() {
        let values: Vec<f64> = (0..60).map(|i| f64::from((i * 37) % 61) + 0.5).collect();
        for w in [0.1, 3., std::f64::consts::FRAC_1_SQRT_2, 1e300, 5e-324] {
            for n in 1..=values.len() {
                let equal: Vec<_> = values[..n].iter().map(|&v| (v, w)).collect();
                assert_eq!(
                    super::weighted_median(&equal).to_bits(),
                    plain_median(&values[..n]).to_bits(),
                    "{w:e} {n}"
                );
            }
        }
    }

    // Only weights that are equal by bits take the ordinary median. Here the first weight is one half unit in
    // the last place below 1: the total 2 - 2^-53 rounds to 2, the first value's cumulative weight stays below
    // the half, and the weighted median is the second value. The ordinary median would be 15.
    #[test]
    fn nearly_equal_weights_take_the_weighted_median() {
        assert_eq!(
            super::weighted_median(&[(10., 1. - f64::EPSILON / 2.), (20., 1.)]),
            20.
        );
    }

    #[test]
    fn a_weight_of_w_gives_the_median_of_w_copies_and_zero_weights_are_left_out() {
        let pooled = [(13., 3.), (52., 1.), (26., 4.), (39., 0.), (0.5, 2.)];
        let copies: Vec<f64> = pooled
            .iter()
            .flat_map(|&(v, w)| std::iter::repeat_n(v, w as usize))
            .collect();
        assert_eq!(super::weighted_median(&pooled), plain_median(&copies));
        // An even total that lands exactly on a boundary between two values.
        let tie = [(10., 2.), (20., 2.)];
        assert_eq!(super::weighted_median(&tie), 15.);
        assert_eq!(
            super::weighted_median(&[(10., 3.), (20., 3.), (99., 0.)]),
            15.
        );
        // Integer counts with a largest weight that is not a power of two, and the same counts times 2^-1074.
        let counts = [(7., 5.), (8., 6.), (9., 11.)];
        let tiny: Vec<_> = counts.iter().map(|&(v, w)| (v, w * 5e-324)).collect();
        // 22 copies: the 11th is 8 and the 12th is 9.
        assert_eq!(super::weighted_median(&counts), 8.5);
        assert_eq!(super::weighted_median(&tiny), 8.5);
        let big: Vec<_> = counts
            .iter()
            .map(|&(v, w)| (v, w * 2f64.powi(1000)))
            .collect();
        assert_eq!(super::weighted_median(&big), 8.5);
        // A largest weight of 11: divided by 11 the cumulative weights round past the half at the second value,
        // and the median would be 2; scaled by a power of two they are exact, 13 of 26, and the median is 2.5.
        let rounding = [(1., 8.), (2., 5.), (3., 11.), (4., 1.), (5., 1.)];
        assert_eq!(super::weighted_median(&rounding), 2.5);
        // A largest weight of 3, not a power of two: the ratios 1/3 would round, the scaled weights do not.
        let thirds = [(1., 1.), (2., 1.), (3., 3.), (4., 1.)];
        assert_eq!(super::weighted_median(&thirds), 3.);
        assert_eq!(super::weighted_median(&[(1., 1.), (2., 2.), (3., 3.)]), 2.5);
    }

    #[test]
    fn the_power_of_two_floor_is_exact_from_subnormal_to_the_largest_number() {
        for (v, want) in [
            (1., 1.),
            (3., 2.),
            (0.75, 0.5),
            (f64::MAX, 2f64.powi(1023)),
            (5e-324, 5e-324),
            (1.5e-323, 1e-323),
        ] {
            assert_eq!(super::power_of_two_floor(v), want, "{v:e}");
        }
    }

    #[test]
    fn a_nonfinite_objective_cannot_converge() {
        for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let solution = super::minimize(&[[0., 0.]], (-12., 12.), |_| value);
            assert!(!solution.converged);
            assert!(!solution.cost.is_finite());
        }
    }

    // For a quadratic objective 0.5 z'Az the central differences equal A up to
    // rounding, so the covariance is the inverse of A.
    fn quadratic(a: [[f64; 2]; 2]) -> impl FnMut([f64; 2]) -> f64 {
        move |z| 0.5 * (a[0][0] * z[0] * z[0] + 2. * a[0][1] * z[0] * z[1] + a[1][1] * z[1] * z[1])
    }

    #[test]
    fn covariance_inverts_the_hessian_of_a_quadratic() {
        let a = [[4., 1.], [1., 3.]];
        let inverse = [[3. / 11., -1. / 11.], [-1. / 11., 4. / 11.]];
        let c = super::covariance([0.25, -0.5], quadratic(a), 1.).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!((c[i][j] - inverse[i][j]).abs() <= 1e-9, "{c:?}");
            }
        }
    }

    #[test]
    fn covariance_refuses_a_pivot_at_or_below_the_threshold() {
        // The second pivot of diag(1, s) is s; the threshold is 1e-8.
        assert!(super::covariance([0., 0.], quadratic([[1., 0.], [0., 2e-8]]), 1.).is_some());
        assert!(super::covariance([0., 0.], quadratic([[1., 0.], [0., 0.5e-8]]), 1.).is_none());
        // The first pivot.
        assert!(super::covariance([0., 0.], quadratic([[0.5e-8, 0.], [0., 1.]]), 1.).is_none());
        // Not positive definite: the second pivot is 1 - 4 < 0.
        assert!(super::covariance([0., 0.], quadratic([[1., 2.], [2., 1.]]), 1.).is_none());
        // A pivot of exactly 1e-8 refuses and the next number above answers. The
        // objective is 0 at the center and `x` one step away, so the pivot is
        // (x + x) / (h * h) with h = 1e-3, as the routine computes it.
        let h: f64 = 1e-3;
        let pivot = |x: f64| (x - 2. * 0. + x) / (h * h);
        let mut x = 0.5e-8 * (h * h);
        while pivot(x) < 1e-8 {
            x = f64::from_bits(x.to_bits() + 1);
        }
        while pivot(x) > 1e-8 {
            x = f64::from_bits(x.to_bits() - 1);
        }
        assert_eq!(pivot(x), 1e-8);
        let step = |x: f64| move |z: [f64; 1]| if z[0] == 0. { 0. } else { x };
        assert!(super::covariance([0.], step(x), 1.).is_none());
        let mut above = x;
        while pivot(above) == 1e-8 {
            above = f64::from_bits(above.to_bits() + 1);
        }
        assert!(super::covariance([0.], step(above), 1.).is_some());
        // A nonfinite objective value.
        assert!(
            super::covariance(
                [0., 0.],
                |z: [f64; 2]| if z[0] > 0. { f64::INFINITY } else { 0. },
                1.
            )
            .is_none()
        );
    }

    // The scale multiplies the Hessian: the pivot test applies to `v * scale`
    // and every entry is divided by the scale.
    #[test]
    fn covariance_applies_the_scale_to_the_pivot_test_and_the_entries() {
        let a = [[4., 1.], [1., 3.]];
        let unscaled = super::covariance([0.25, -0.5], quadratic(a), 1.).unwrap();
        for scale in [0.75, 3., 1e300] {
            let c = super::covariance([0.25, -0.5], quadratic(a), scale).unwrap();
            for i in 0..2 {
                for j in 0..2 {
                    assert_eq!(c[i][j].to_bits(), (unscaled[i][j] / scale).to_bits());
                }
            }
        }
        // diag(1, 2e-8) answers at scale 1. Its second pivot times 0.25 is
        // below 1e-8, and times 1e10 a pivot of 0.5e-8 is far above it.
        let thin = quadratic([[1., 0.], [0., 2e-8]]);
        assert!(super::covariance([0., 0.], thin, 0.25).is_none());
        let thinner = quadratic([[1., 0.], [0., 0.5e-8]]);
        assert!(super::covariance([0., 0.], thinner, 1e10).is_some());
        // A pivot whose product with the scale overflows is not refused.
        assert!(super::covariance([0., 0.], quadratic(a), f64::MAX).is_some());
    }

    #[test]
    fn search_evaluations_stay_within_max_objective_evaluations() {
        let starts = [[0.0, 0.0], [1.0, -1.0], [-2.0, 2.0]];
        let mut evaluations = 0_u64;
        // A non-improving objective exercises repeated contractions and shrinks;
        // verify the actual evaluation count stays within max_objective_evaluations.
        let _ = super::minimize_counted(&starts, (-12., 12.), |_| {
            evaluations += 1;
            f64::NAN
        });
        assert!(evaluations > 0);
        assert!(evaluations <= super::max_objective_evaluations(2, starts.len()));
    }

    #[test]
    fn try_minimize_counted_stops_at_first_error() {
        let starts = [[0.0, 0.0], [1.0, -1.0]];
        for limit in [0usize, 1, 3, 7, 25] {
            let mut evaluations = 0usize;
            let err = super::try_minimize_counted(&starts, (-12., 12.), |_| {
                if evaluations == limit {
                    Err(evaluations)
                } else {
                    evaluations += 1;
                    Ok(1.)
                }
            })
            .unwrap_err();
            assert_eq!(err, limit);
            assert_eq!(evaluations, limit);
        }
    }
}
