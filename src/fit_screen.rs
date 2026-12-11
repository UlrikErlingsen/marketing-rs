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

//! The Newton screen and the wall test of a fit's status, for a model with `N` log parameters searched in a box
//! that is the same in every coordinate. Both start from the score and the Hessian of the model's mean log
//! likelihood at the fit's point; the model computes those, and passes its box, its wall margin and its tolerance.
//! The steps themselves do not depend on the model. The BG/NBD fit uses them; "The status of a fit" and "The
//! Newton screen and the wall test" in the module documentation of [`crate::bgnbd`] say what they decide there.
//!
//! What a passing screen means is derived here: when minus the Hessian is positive definite, the quadratic model
//! `l(z + d) ~ l(z) + g'd + d'H d / 2` has its maximum at the Newton step `d = (-H)^-1 g`, where it predicts the
//! gain `g'd / 2`. A point passes when that maximum lies strictly inside the box and the predicted gain is at most
//! the tolerance.

use crate::cholesky;

/// The score and the Hessian of a mean log likelihood in `N` log parameters, at one point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Derivatives<const N: usize> {
    pub(crate) score: [f64; N],
    pub(crate) hessian: [[f64; N]; N],
}

/// The outcome of the Newton screen at a point, on the coordinates it was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Screen {
    /// `-H` is positive definite, the Newton point lies strictly inside the box and the predicted gain lies in
    /// `[0, tau]`.
    Pass,
    /// A score or Hessian entry is not finite.
    NotFinite,
    /// The crate's Cholesky solver refuses `-H` as too ill-conditioned to decide, by its pivot floor or its condition
    /// limit, or forms a pivot, an inverse or a step that is not finite.
    Unreliable,
    /// `-H` is not positive definite.
    Indefinite,
    /// The Newton point leaves the box, or the predicted gain is negative or above `tau`.
    Moves,
}

/// The Newton screen on the coordinates `free` of `z`: with `g` and `H` the score and Hessian restricted to them,
/// `-H` positive definite by the crate's Cholesky solver, the step `d = (-H)^-1 g` such that every free coordinate of
/// `z + d` lies strictly inside `search_box = (lo, hi)`, and the predicted gain `g'd / 2` in `[0, tau]`. Every entry
/// of the score and the Hessian must be finite, the free ones or not. With no free coordinate it passes.
///
/// `-H` goes to the solver in row-major order over `free` as given, and the gain is summed in that order.
///
/// The caller passes a finite `tau` that is not negative and a box with `lo < hi`; neither is checked. As the code
/// stands, with at least one free coordinate: a NaN or negative `tau` holds no gain, and an empty box (`lo >= hi`,
/// or an end that is NaN) holds no Newton point, so in place of [`Screen::Pass`] the screen gives [`Screen::Moves`];
/// an infinite `tau` passes a gain that overflows to infinity. [`Screen::NotFinite`], [`Screen::Unreliable`] and
/// [`Screen::Indefinite`] do not read `tau` or the box. With no free coordinate neither is read and the screen
/// passes.
pub(crate) fn newton<const N: usize>(
    z: [f64; N],
    d: &Derivatives<N>,
    free: &[usize],
    search_box: (f64, f64),
    tau: f64,
) -> Screen {
    if d.score
        .iter()
        .chain(d.hessian.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return Screen::NotFinite;
    }
    let n = free.len();
    if n == 0 {
        return Screen::Pass;
    }
    let information: Vec<f64> = free
        .iter()
        .flat_map(|&i| free.iter().map(move |&j| -d.hessian[i][j]))
        .collect();
    let g: Vec<f64> = free.iter().map(|&i| d.score[i]).collect();
    let step = match cholesky::solver(n, &information).and_then(|s| s.solve(&g)) {
        Ok(step) => step,
        Err(e) if e == cholesky::NOT_POSITIVE_DIAGONAL || e == cholesky::NOT_POSITIVE_DEFINITE => {
            return Screen::Indefinite;
        }
        // The floor, the condition limit, and a pivot, inverse or step that is not finite.
        Err(_) => return Screen::Unreliable,
    };
    let inside = free
        .iter()
        .zip(&step)
        .all(|(&i, s)| search_box.0 < z[i] + s && z[i] + s < search_box.1);
    let gain = g.iter().zip(&step).map(|(a, b)| a * b).sum::<f64>() / 2.;
    if inside && (0. ..=tau).contains(&gain) {
        Screen::Pass
    } else {
        Screen::Moves
    }
}

/// The wall test: some coordinate of `z` lies within `margin` of a wall of `search_box = (lo, hi)` (at or below
/// `lo + margin`, or at or above `hi - margin`), at each such coordinate the score points out of the box (strictly:
/// positive at the upper wall, negative at the lower; a NaN score fails), and the Newton screen of [`newton`] passes
/// on the other coordinates, in increasing order.
///
/// The caller passes a finite `margin` that is not negative, a box with `lo < hi`, and `tau` as for [`newton`]; none
/// is checked. As the code stands: a NaN `margin` puts no coordinate on a wall, so the test fails; a negative
/// `margin` puts a coordinate on a wall only outside the box, beyond `lo + margin` or `hi - margin`; and when
/// `lo + margin >= hi - margin` every coordinate of `z` that is not NaN is on a wall (the lower one where the two
/// bands overlap), so with no NaN coordinate only the signs of the score and the finiteness of the derivatives
/// decide. On the free coordinates `tau` and the box act as [`newton`] says.
pub(crate) fn on_a_wall<const N: usize>(
    z: [f64; N],
    d: &Derivatives<N>,
    search_box: (f64, f64),
    margin: f64,
    tau: f64,
) -> bool {
    let mut free = Vec::new();
    let mut walls = 0;
    for (i, &v) in z.iter().enumerate() {
        let g = d.score[i];
        if v <= search_box.0 + margin {
            if g.is_nan() || g >= 0. {
                return false;
            }
            walls += 1;
        } else if v >= search_box.1 - margin {
            if g.is_nan() || g <= 0. {
                return false;
            }
            walls += 1;
        } else {
            free.push(i);
        }
    }
    walls > 0 && newton(z, d, &free, search_box, tau) == Screen::Pass
}

/// Each answer below is worked out by hand on matrices whose Cholesky factor, both triangular solves and the gain are
/// exact in binary64: `-H = L L'` with a small integer `L` whose diagonal entries are powers of two, and a score
/// `g = (-H) d` built from a chosen dyadic step `d`. Since every operation on the way is exact, the box and the gain
/// bound are tested at the exact step and gain and one binary64 number away. The cases on the summation of the gain
/// keep the step and each product exact and say which addition rounds, or overflows, and how.
///
/// The exact gain `g'(-H)^-1 g / 2` is not negative for a positive definite `-H`, but the computed one can be: a
/// negative product that overflows to minus infinity ahead of the positive ones makes it minus infinity, and a case
/// below has it. One branch has no case of its own. A NaN score at a wall: it also fails the screen's finiteness
/// check over every entry, so no case can tell the two checks apart.
#[cfg(test)]
mod tests {
    use super::{Derivatives, Screen, newton, on_a_wall};
    use crate::cholesky;

    const WIDE: (f64, f64) = (-100., 100.);

    /// The derivatives with the score `g` and the Hessian `-a`; negation is exact, so the screen solves with `a`.
    fn info<const N: usize>(a: [[f64; N]; N], g: [f64; N]) -> Derivatives<N> {
        Derivatives {
            score: g,
            hessian: a.map(|row| row.map(|v| -v)),
        }
    }

    fn identity<const N: usize>() -> [[f64; N]; N] {
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1. } else { 0. }))
    }

    fn all<const N: usize>() -> [usize; N] {
        std::array::from_fn(|i| i)
    }

    /// The solver's own refusal of `a`, to show which path of the solver a case takes.
    fn refusal(n: usize, a: &[f64], g: &[f64]) -> Option<crate::Error> {
        cholesky::solver(n, a).and_then(|s| s.solve(g)).err()
    }

    /// `a = L L'` with `L = [[2, 0], [1, 1]]`; the step `(1, -1)` gives `g = (2, 0)` and the gain `1`.
    const A2: [[f64; 2]; 2] = [[4., 2.], [2., 2.]];
    const G2: [f64; 2] = [2., 0.];
    /// `a = L L'` with `L = [[2, 0, 0], [1, 1, 0], [1, 1, 2]]`; the step `(1, -2, 1/2)` gives `g = (1, -1, 1)` and the
    /// gain `7/4`.
    const A3: [[f64; 3]; 3] = [[4., 2., 2.], [2., 2., 2.], [2., 2., 6.]];
    const G3: [f64; 3] = [1., -1., 1.];
    /// `a = L L'` with `L = [[1, 0, 0, 0], [1, 2, 0, 0], [0, 1, 1, 0], [1, 0, 1, 2]]`; the step `(1, 1/2, -1, 1/4)` gives
    /// `g = (7/4, 7/4, -3/4, 2)` and the gain `31/16`.
    const A4: [[f64; 4]; 4] = [
        [1., 1., 0., 1.],
        [1., 5., 2., 1.],
        [0., 2., 2., 1.],
        [1., 1., 1., 6.],
    ];
    const G4: [f64; 4] = [1.75, 1.75, -0.75, 2.];

    /// At `z`, with the exact step `step` and the exact gain `gain`: the gain bound is inclusive, and the Newton point
    /// must lie strictly inside the box, tested at its largest coordinate against the upper wall and at its smallest
    /// against the lower wall.
    fn exact_case<const N: usize>(z: [f64; N], d: &Derivatives<N>, step: [f64; N], gain: f64) {
        let free = all::<N>();
        assert_eq!(newton(z, d, &free, WIDE, gain), Screen::Pass);
        assert_eq!(newton(z, d, &free, WIDE, f64::MAX), Screen::Pass);
        assert_eq!(newton(z, d, &free, WIDE, gain.next_down()), Screen::Moves);
        assert_eq!(newton(z, d, &free, WIDE, 0.), Screen::Moves);
        // Each sum is exact for the points used below.
        let landing: [f64; N] = std::array::from_fn(|i| z[i] + step[i]);
        let hi = landing.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lo = landing.iter().copied().fold(f64::INFINITY, f64::min);
        // Exactly on the upper wall fails; one binary64 number above it passes.
        assert_eq!(newton(z, d, &free, (-100., hi), gain), Screen::Moves);
        assert_eq!(
            newton(z, d, &free, (-100., hi.next_up()), gain),
            Screen::Pass
        );
        // Exactly on the lower wall fails; one binary64 number below it passes.
        assert_eq!(newton(z, d, &free, (lo, 100.), gain), Screen::Moves);
        assert_eq!(
            newton(z, d, &free, (lo.next_down(), 100.), gain),
            Screen::Pass
        );
    }

    /// The points with every coordinate 0 except one at 10 or at -10, so that each coordinate in turn lands
    /// highest and lowest.
    fn each_coordinate_extreme<const N: usize>() -> impl Iterator<Item = [f64; N]> {
        (0..N)
            .flat_map(|k| [10., -10.].map(|v| std::array::from_fn(|i| if i == k { v } else { 0. })))
    }

    #[test]
    fn exact_steps_and_gains_pass_on_two_three_and_four_coordinates() {
        for z in each_coordinate_extreme::<2>() {
            exact_case(z, &info(A2, G2), [1., -1.], 1.);
        }
        for z in each_coordinate_extreme::<3>() {
            exact_case(z, &info(A3, G3), [1., -2., 0.5], 1.75);
        }
        for z in each_coordinate_extreme::<4>() {
            exact_case(z, &info(A4, G4), [1., 0.5, -1., 0.25], 1.9375);
        }
    }

    #[test]
    fn only_the_free_coordinates_enter() {
        // On the free coordinates (0, 2) of this 4 x 4 matrix, `a` restricted is A2 and `g` restricted is G2, with
        // the step (1, -1) and the gain 1. The other entries are finite and would fail the screen if they entered:
        // the full matrix is not positive definite, and the score there is huge.
        let a = [
            [4., 9., 2., 9.],
            [9., 1., 9., -7.],
            [2., 9., 2., 9.],
            [9., -7., 9., 0.],
        ];
        let d = info(a, [2., 1e300, 0., -1e300]);
        let z = [0.5, 99., -0.5, -99.];
        assert_eq!(newton(z, &d, &[0, 2], (-2., 2.), 1.), Screen::Pass);
        assert_eq!(
            newton(z, &d, &[0, 2], (-2., 2.), 1f64.next_down()),
            Screen::Moves
        );
        // Coordinate 0 lands on 1.5 and coordinate 2 on -1.5; the walls are tested on the free coordinates only.
        assert_eq!(newton(z, &d, &[0, 2], (-2., 1.5), 1.), Screen::Moves);
        assert_eq!(newton(z, &d, &[0, 2], (-1.5, 2.), 1.), Screen::Moves);
        assert_eq!(
            newton(z, &d, &[0, 1, 2, 3], (-2., 2.), 1.),
            Screen::Indefinite
        );
        // One free coordinate: a = 4, g = 2, the step 1/2 and the gain 1/2.
        assert_eq!(newton(z, &d, &[0], (-2., 2.), 0.5), Screen::Pass);
        assert_eq!(newton(z, &d, &[0], (-2., 1.), 0.5), Screen::Moves);
        assert_eq!(
            newton(z, &d, &[0], (-2., 2.), 0.5f64.next_down()),
            Screen::Moves
        );
        // The solver reads the lower triangle of `-H` in the order of `free`, row by row: entry (i, j) of the
        // restricted matrix is `-H[free[i]][free[j]]`. An upper triangle that is not symmetric is not read; read in
        // its place, -H[0][1] = 100 would make the matrix indefinite.
        let mut d = info(A2, G2);
        d.hessian[0][1] = -100.;
        assert_eq!(newton([0.; 2], &d, &[0, 1], (-2., 2.), 1.), Screen::Pass);
        assert_eq!(
            newton([0.; 2], &d, &[0, 1], (-2., 2.), 1f64.next_down()),
            Screen::Moves
        );
    }

    #[test]
    fn a_zero_gain_passes_and_no_free_coordinate_passes() {
        // A zero score: the step and the gain are 0, which lies in [0, 0].
        let z = [1., 2., 3.];
        assert_eq!(
            newton(z, &info(A3, [0.; 3]), &all::<3>(), WIDE, 0.),
            Screen::Pass
        );
        assert_eq!(
            newton(z, &info(A3, [-0.; 3]), &all::<3>(), WIDE, 0.),
            Screen::Pass
        );
        // No free coordinate passes, whatever the matrix and the box, once every entry is finite.
        let bad = info([[1., 2.], [2., 1.]], [5., -5.]);
        assert_eq!(newton([0., 0.], &bad, &[], (1., 2.), 0.), Screen::Pass);
        assert_eq!(
            newton([7.; 4], &info(A4, G4), &[], (0., 1.), 0.),
            Screen::Pass
        );
    }

    #[test]
    fn an_entry_that_is_not_finite_fails_first() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for k in 0..2 {
                let mut d = info(A2, G2);
                d.score[k] = bad;
                assert_eq!(
                    newton([0.; 2], &d, &all::<2>(), WIDE, 1.),
                    Screen::NotFinite
                );
            }
            for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let mut d = info(A2, G2);
                d.hessian[i][j] = bad;
                assert_eq!(
                    newton([0.; 2], &d, &all::<2>(), WIDE, 1.),
                    Screen::NotFinite
                );
            }
            // Also outside the free coordinates, and with no free coordinate at all.
            let mut d = info(A4, G4);
            d.score[3] = bad;
            assert_eq!(newton([0.; 4], &d, &[0, 1], WIDE, 9.), Screen::NotFinite);
            assert_eq!(newton([0.; 4], &d, &[], WIDE, 9.), Screen::NotFinite);
            let mut d = info(A4, G4);
            d.hessian[3][2] = bad;
            assert_eq!(newton([0.; 4], &d, &[0, 1], WIDE, 9.), Screen::NotFinite);
            assert_eq!(newton([0.; 4], &d, &[], WIDE, 9.), Screen::NotFinite);
        }
    }

    #[test]
    fn a_matrix_that_is_not_positive_definite_is_indefinite() {
        let cases: [([[f64; 2]; 2], crate::Error); 5] = [
            // A diagonal entry that is zero or negative.
            ([[1., 0.], [0., 0.]], cholesky::NOT_POSITIVE_DIAGONAL),
            ([[-1., 0.], [0., 1.]], cholesky::NOT_POSITIVE_DIAGONAL),
            // A saddle: the second pivot is 1 - 4 = -3.
            ([[1., 2.], [2., 1.]], cholesky::NOT_POSITIVE_DEFINITE),
            // Exactly singular, positive semidefinite: the second pivot is exactly 0.
            ([[1., 1.], [1., 1.]], cholesky::NOT_POSITIVE_DEFINITE),
            // A minimum.
            ([[-2., 0.], [0., -3.]], cholesky::NOT_POSITIVE_DIAGONAL),
        ];
        for (a, why) in cases {
            assert_eq!(refusal(2, a.as_flattened(), &[0., 0.]), Some(why), "{a:?}");
            assert_eq!(
                newton([0.; 2], &info(a, [0.; 2]), &all::<2>(), WIDE, 1.),
                Screen::Indefinite
            );
        }
        // Exactly singular in another way: L = [[1, 0, 0], [1, 1, 0], [2, 1, 0]], so the third pivot is
        // 5 - 4 - 1 = 0.
        let a = [[1., 1., 2.], [1., 2., 3.], [2., 3., 5.]];
        assert_eq!(
            refusal(3, a.as_flattened(), &[0.; 3]),
            Some(cholesky::NOT_POSITIVE_DEFINITE)
        );
        assert_eq!(
            newton([0.; 3], &info(a, [0.; 3]), &all::<3>(), WIDE, 1.),
            Screen::Indefinite
        );
    }

    #[test]
    fn a_refusal_for_accuracy_is_unreliable() {
        let eps = f64::EPSILON;
        // The pivot floor: the second pivot is (1 + eps) - 1 = eps, at or below 2 eps (1 + eps).
        let floor = [[1., 1.], [1., 1. + eps]];
        // The condition limit: with rho = 1 - 2^-40 the scaled condition number (1 + rho) / (1 - rho) is about
        // 2^41 > 1e10, while the pivot 1 - rho^2, about 2^-39, clears the floor.
        let rho = 1. - 2f64.powi(-40);
        let condition = [[1., rho], [rho, 1.]];
        // A pivot that is not finite: l21 = 1e300 / 1e-150 overflows, and the second pivot is -inf.
        let pivot = [[1e-300, 1e300], [1e300, 1.]];
        // An inverse that is not finite: 1 / 2^-1030 overflows. 2^-1030 = 2^-1022 / 2^8 exactly (subnormal).
        let inverse = [[f64::MIN_POSITIVE / 256., 0.], [0., 1.]];
        // A step that is not finite: 2^500 / 2^-600 overflows.
        let step = [[2f64.powi(-600), 0.], [0., 1.]];
        let cases: [([[f64; 2]; 2], [f64; 2], String); 5] = [
            (floor, [0., 0.], cholesky::BELOW_FLOOR.to_string()),
            (
                condition,
                [0., 0.],
                cholesky::TOO_ILL_CONDITIONED.to_string(),
            ),
            (
                pivot,
                [0., 0.],
                "The matrix is not positive definite: a pivot is not finite.".into(),
            ),
            (inverse, [0., 0.], "The inverse is not finite.".into()),
            (
                step,
                [2f64.powi(500), 0.],
                "The solution is not finite.".into(),
            ),
        ];
        for (a, g, why) in cases {
            assert_eq!(
                refusal(2, a.as_flattened(), &g).map(|e| e.to_string()),
                Some(why)
            );
            assert_eq!(
                newton([0.; 2], &info(a, g), &all::<2>(), WIDE, 1.),
                Screen::Unreliable
            );
        }
        // Below the condition limit the same family is decided: rho = 1 - 2^-30 gives about 2^31 < 1e10.
        let rho = 1. - 2f64.powi(-30);
        assert_eq!(
            newton(
                [0.; 2],
                &info([[1., rho], [rho, 1.]], [0.; 2]),
                &all::<2>(),
                WIDE,
                1.
            ),
            Screen::Pass
        );
    }

    #[test]
    fn the_newton_point_must_stay_strictly_inside_the_box() {
        // With a = I the step is g itself, exactly. Each coordinate in turn steps to each wall of (-2, 2).
        let z = [0.; 4];
        for k in 0..4 {
            for wall in [-2., 2f64] {
                let mut g = [0.; 4];
                g[k] = wall;
                assert_eq!(
                    newton(z, &info(identity(), g), &all::<4>(), (-2., 2.), 9.),
                    Screen::Moves
                );
                g[k] = 2. * wall;
                assert_eq!(
                    newton(z, &info(identity(), g), &all::<4>(), (-2., 2.), 9.),
                    Screen::Moves
                );
                // Just inside: the gain wall^2 / 2 = 2, rounded, is within tau.
                g[k] = if wall > 0. {
                    wall.next_down()
                } else {
                    wall.next_up()
                };
                assert_eq!(
                    newton(z, &info(identity(), g), &all::<4>(), (-2., 2.), 9.),
                    Screen::Pass
                );
            }
        }
        // From a point that is not 0: 0.5 + 1.5 lands on 2.
        let z = [0.5, 0.];
        assert_eq!(
            newton(z, &info(identity(), [1.5, 0.]), &all::<2>(), (-2., 2.), 9.),
            Screen::Moves
        );
        assert_eq!(
            newton(z, &info(identity(), [1.25, 0.]), &all::<2>(), (-2., 2.), 9.),
            Screen::Pass
        );
        // A Newton point that is not a number fails the box test.
        let z = [f64::NAN, 0.];
        assert_eq!(
            newton(z, &info(identity(), [0., 0.]), &all::<2>(), WIDE, 9.),
            Screen::Moves
        );
        // A gain that overflows is above any finite tau.
        let g = [1e200, 1e200];
        assert_eq!(
            newton(
                [0.; 2],
                &info(identity(), g),
                &all::<2>(),
                (-1e300, 1e300),
                f64::MAX
            ),
            Screen::Moves
        );
    }

    #[test]
    fn the_gain_is_summed_in_the_order_of_the_free_coordinates() {
        // With a = I the step is g and each product g_i d_i = g_i^2 is exact: 1 once and 2^-54 four times. Summed
        // from the 1, each 2^-54 is below half a unit in the last place of 1 and is lost: the sum is 1 and the gain
        // 1/2. Summed from the small ones, they add up exactly to 2^-52 and the sum is 1 + 2^-52: the gain is the
        // binary64 number after 1/2.
        let small = 2f64.powi(-27);
        let up = 0.5f64.next_up();
        let big_first = info(identity(), [1., small, small, small, small]);
        assert_eq!(
            newton([0.; 5], &big_first, &all::<5>(), WIDE, 0.5),
            Screen::Pass
        );
        assert_eq!(
            newton([0.; 5], &big_first, &all::<5>(), WIDE, 0.5f64.next_down()),
            Screen::Moves
        );
        let big_last = info(identity(), [small, small, small, small, 1.]);
        assert_eq!(
            newton([0.; 5], &big_last, &all::<5>(), WIDE, 0.5),
            Screen::Moves
        );
        assert_eq!(
            newton([0.; 5], &big_last, &all::<5>(), WIDE, up),
            Screen::Pass
        );
        // The same derivatives with the free coordinates in the other order swap the two sums.
        assert_eq!(
            newton([0.; 5], &big_first, &[4, 3, 2, 1, 0], WIDE, 0.5),
            Screen::Moves
        );
        assert_eq!(
            newton([0.; 5], &big_first, &[4, 3, 2, 1, 0], WIDE, up),
            Screen::Pass
        );
        assert_eq!(
            newton([0.; 5], &big_last, &[4, 3, 2, 1, 0], WIDE, 0.5),
            Screen::Pass
        );
    }

    #[test]
    fn the_sum_is_halved_after_it_overflows() {
        // With a = I and g = (3 2^510, 3 2^510) the step is g, inside the box, and each product is
        // 9 2^1020 = 1.125 2^1023, finite. Their sum 1.125 2^1024 overflows, so the gain is infinite and above
        // f64::MAX, although half of each product, summed, would be finite. On one coordinate the gain is
        // 9 2^1019, exact.
        let big = 3. * 2f64.powi(510);
        let d = info(identity(), [big, big]);
        let wide = (-1e300, 1e300);
        assert_eq!(
            newton([0.; 2], &d, &all::<2>(), wide, f64::MAX),
            Screen::Moves
        );
        assert_eq!(
            newton([0.; 2], &d, &all::<2>(), wide, f64::INFINITY),
            Screen::Pass
        );
        let half = 9. * 2f64.powi(1019);
        assert_eq!(newton([0.; 2], &d, &[0], wide, half), Screen::Pass);
        assert_eq!(
            newton([0.; 2], &d, &[0], wide, half.next_down()),
            Screen::Moves
        );
    }

    #[test]
    fn a_gain_that_is_minus_infinity_moves() {
        // a = L L' with L = [[2, 0, 0], [-2, 1, 0], [-2, -1, 1]]; the step (2, 3/2, 1) gives g = (-2, 5/2, 5/2) and
        // the products (-4, 15/4, 5/2), whose sum 9/4 is positive. Step and score are scaled by 2^511, so the
        // products are scaled by 2^1022: the first is -2^1024 and overflows to minus infinity, the others are
        // 1.875 2^1023 and 1.25 2^1023, finite. Every operation of the factorization and of both triangular solves
        // is exact, and the step lands inside the box.
        let a = [[4., -4., -4.], [-4., 5., 3.], [-4., 3., 6.]];
        let s = 2f64.powi(511);
        let g = [-2. * s, 2.5 * s, 2.5 * s];
        assert_eq!(refusal(3, a.as_flattened(), &g), None);
        let solved = cholesky::solver(3, a.as_flattened())
            .and_then(|solver| solver.solve(&g))
            .unwrap();
        assert_eq!(solved, [2. * s, 1.5 * s, s]);
        let d = info(a, g);
        let wide = (-1e300, 1e300);
        // Summed from the first coordinate the sum stays at minus infinity, and the gain is minus infinity, below
        // 0. Summed from the last, the two positive products overflow first, and infinity minus infinity is NaN.
        // Neither lies in [0, tau], for any tau.
        for tau in [0., 1., f64::MAX, f64::INFINITY] {
            assert_eq!(newton([0.; 3], &d, &all::<3>(), wide, tau), Screen::Moves);
            assert_eq!(newton([0.; 3], &d, &[2, 1, 0], wide, tau), Screen::Moves);
        }
        // On the last two coordinates alone, a = [[5, 3], [3, 6]] is positive definite and the gain is finite and
        // positive: the screen passes with tau = f64::MAX.
        assert_eq!(newton([0.; 3], &d, &[1, 2], wide, f64::MAX), Screen::Pass);
    }

    /// Box (-2, 2) and margin 1/4: a coordinate is on a wall at or below -1.75 or at or above 1.75. With `a = I` the
    /// screen on the free coordinates passes when their score is zero.
    const BOX: (f64, f64) = (-2., 2.);
    const MARGIN: f64 = 0.25;

    fn wall<const N: usize>(z: [f64; N], g: [f64; N]) -> bool {
        on_a_wall(z, &info(identity(), g), BOX, MARGIN, 1e-10)
    }

    #[test]
    fn the_wall_test_on_two_coordinates() {
        let lo = -1.75;
        let hi = 1.75;
        // A lower wall with a negative score, an upper wall with a positive score, at the margin and at the wall.
        for v in [lo, -2., -3.] {
            assert!(wall([v, 0.], [-1., 0.]), "{v}");
            assert!(wall([0., v], [0., -1e-300]), "{v}");
        }
        for v in [hi, 2., 3.] {
            assert!(wall([v, 0.], [1., 0.]), "{v}");
            assert!(wall([0., v], [0., 1e-300]), "{v}");
        }
        // A score of the wrong sign, a zero of either sign, and a NaN score at a wall.
        for g in [1., 0., -0., f64::NAN] {
            assert!(!wall([lo, 0.], [g, 0.]), "{g}");
        }
        for g in [-1., 0., -0., f64::NAN] {
            assert!(!wall([hi, 0.], [g, 0.]), "{g}");
        }
        // One binary64 number inside the margin the coordinate is free, and with no wall the test fails, also where
        // the screen passes.
        assert!(!wall([lo.next_up(), 0.], [-1., 0.]));
        assert!(!wall([hi.next_down(), 0.], [1., 0.]));
        assert!(!wall([0., 0.], [0., 0.]));
        assert_eq!(
            newton([0., 0.], &info(identity(), [0., 0.]), &[0, 1], BOX, 1e-10),
            Screen::Pass
        );
        // The rest must pass the screen: a score on the free coordinate that moves, or that is NaN, fails.
        assert!(!wall([lo, 0.], [-1., 1e-3]));
        assert!(!wall([lo, 0.], [-1., f64::NAN]));
        // A Hessian that is not finite fails even when no coordinate is free.
        let mut d = info(identity(), [-1., 1.]);
        assert!(on_a_wall([lo, hi], &d, BOX, MARGIN, 1e-10));
        d.hessian[0][1] = f64::NAN;
        assert!(!on_a_wall([lo, hi], &d, BOX, MARGIN, 1e-10));
        // The box and the margin are the caller's.
        let d = info(identity(), [-1., 0.]);
        assert!(on_a_wall([lo, 0.], &d, BOX, MARGIN, 1e-10));
        assert!(!on_a_wall([lo, 0.], &d, BOX, MARGIN / 2., 1e-10));
        assert!(!on_a_wall([lo, 0.], &d, (-3., 2.), MARGIN, 1e-10));
    }

    #[test]
    fn the_wall_test_on_three_coordinates() {
        let (lo, hi) = (-1.75, 1.75);
        // Two walls, both scores outward, and the screen on the third coordinate.
        assert!(wall([lo, hi, 0.], [-1., 1., 0.]));
        assert!(wall([hi, 0., lo], [1., 0., -1.]));
        // One of the two points into the box.
        assert!(!wall([lo, hi, 0.], [-1., -1., 0.]));
        assert!(!wall([lo, hi, 0.], [1., 1., 0.]));
        // On the free coordinates the screen uses the restricted matrix: a = A2 on (1, 2) with g = G2 steps to
        // (z1 + 1, z2 - 1) with the gain 1, above the tolerance; with the score 0 there it passes.
        let mut a = [[0.; 3]; 3];
        a[0][0] = 1.;
        for i in 0..2 {
            for j in 0..2 {
                a[i + 1][j + 1] = A2[i][j];
            }
        }
        let z = [lo, 0., 0.];
        assert!(!on_a_wall(z, &info(a, [-1., 2., 0.]), BOX, MARGIN, 1e-10));
        assert!(on_a_wall(z, &info(a, [-1., 2., 0.]), BOX, MARGIN, 1.));
        assert!(!on_a_wall(
            z,
            &info(a, [-1., 2., 0.]),
            BOX,
            MARGIN,
            1f64.next_down()
        ));
        assert!(on_a_wall(z, &info(a, [-1., 0., 0.]), BOX, MARGIN, 1e-10));
        // The restricted matrix not positive definite fails.
        a[1][2] = 3.;
        a[2][1] = 3.;
        assert!(!on_a_wall(z, &info(a, [-1., 0., 0.]), BOX, MARGIN, 1e-10));
    }

    #[test]
    fn the_wall_test_on_four_coordinates() {
        let (lo, hi) = (-1.75, 1.75);
        for k in 0..4 {
            for (v, g) in [(lo, -1.), (-2., -1.), (hi, 1.), (2., 1.)] {
                let mut z = [0.5; 4];
                let mut score = [0.; 4];
                z[k] = v;
                score[k] = g;
                assert!(wall(z, score), "{k} {v}");
                score[k] = -g;
                assert!(!wall(z, score), "{k} {v}");
                score[k] = 0.;
                assert!(!wall(z, score), "{k} {v}");
                score[k] = f64::NAN;
                assert!(!wall(z, score), "{k} {v}");
                // The next coordinate is not stationary.
                score[k] = g;
                score[(k + 1) % 4] = 0.5;
                assert!(!wall(z, score), "{k} {v}");
            }
        }
        // Every coordinate on a wall: nothing is free and the screen passes.
        assert!(wall([lo, hi, -2., 2.], [-1., 1., -1., 1.]));
        assert!(!wall([lo, hi, -2., 2.], [-1., 1., -1., -1.]));
        // No wall at all.
        assert!(!wall([0.5; 4], [0.; 4]));
        // The last coordinate on the upper wall, and on the free coordinates (0, 1, 2) A4 restricted,
        // a = [[1, 1, 0], [1, 5, 2], [0, 2, 2]] = L L' with L = [[1, 0, 0], [1, 2, 0], [0, 1, 1]], with g = (1, 1, 0):
        // the step is (1, 0, 0) and the gain 1/2, both exact.
        let z = [0., 0., 0., hi];
        let d = info(A4, [1., 1., 0., 1.]);
        assert!(on_a_wall(z, &d, BOX, MARGIN, 0.5));
        assert!(!on_a_wall(z, &d, BOX, MARGIN, 0.5f64.next_down()));
        // The step lands exactly on 1 in coordinate 0: in the box (-2.5, 1) it is on the wall and fails, one binary64
        // number further out it passes. The last coordinate stays on the upper wall of both boxes.
        assert!(!on_a_wall(z, &d, (-2.5, 1.), MARGIN, 0.5));
        assert!(on_a_wall(z, &d, (-2.5, 1f64.next_up()), MARGIN, 0.5));
    }
}
