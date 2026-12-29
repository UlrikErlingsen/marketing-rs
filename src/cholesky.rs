//! Cholesky factorization and solution of symmetric positive definite linear systems of order 1 to 64, behind
//! one checked entry point.
//!
//! [`solver`] is the entry point for the callers in this crate: the Newton refinement of the gamma-gamma fit,
//! the logistic regression, the shared Newton fit screen (`crate::fit_screen`), and the BG/NBD covariance. It factors the matrix, forms the explicit inverse from the factor, and returns a
//! [`Solver`] only when the accuracy test below passes: the condition number of the matrix scaled to a unit
//! diagonal, computed from that inverse, is at most [`MAX_CONDITION`]. The factorization alone,
//! `factor_unchecked`, has only the floor [`LIMIT`] against pivots that rounding alone can produce, and is
//! private to this module.
//!
//! Matrices are `f64` slices in row-major order with an explicit order `n`. The factorization reads the lower
//! triangle only, the diagonal included, and computes `A = L L^T` without pivoting, a column at a time: for
//! column `j`, the pivot `d_j = a_jj - sum_{k<j} l_jk^2`, then `l_jj = sqrt(d_j)` and
//! `l_ij = (a_ij - sum_{k<j} l_ik l_jk) / l_jj` for `i > j`. Each sum is accumulated in increasing `k` by
//! subtraction from the matrix entry. A solve finds `L y = b` by forward substitution, with the same order, and
//! `L^T x = y` by backward substitution, where the products `l_ki x_k` for `k > i` are summed from zero in
//! increasing `k` and then subtracted from `y_i`. The inverse solves `A x = e_j` for each column `j`, keeps the
//! entries on and below the diagonal and mirrors them above it, so it is symmetric bit for bit.
//!
//! The entry formulas and the two triangular systems (`R^T y = b`, then `R x = y`) follow N. J. Higham (2009),
//! "Cholesky factorization", WIREs Computational Statistics 1(2), 251–254, DOI 10.1002/wics.18, section "Computation"
//! (read in the author's eprint, MIMS EPrint 2008.116 of 28 November 2008, using that section name; written there for
//! `A = R^T R` with `R = L^T`, while the explicit forward/backward substitution order here is standard). Higham's
//! displayed loop computes `R` a column at a time, which is `L` a row at a time. The loop order here, `L` a column at
//! a time, is Algorithm 2.1 of J. Demmel (October 1989), "On Floating Point Errors in Cholesky", LAPACK Working Note 14,
//! report UT-CS-89-87. Each entry is computed by the same formula in both orders, so the order of the loops changes no rounding.
//!
//! # Refusals
//!
//! [`solver`] returns an error, and never panics, when the order is 0 or above 64, the slice length is not
//! `n * n`, an entry of the lower triangle is not finite, a diagonal entry is not positive, a pivot is not
//! finite or not positive as computed (the matrix is not positive definite, or so close to it that rounding
//! decides), a pivot fails the floor [`LIMIT`], an entry of the inverse is not finite, or the scaled condition
//! number is above [`MAX_CONDITION`]. [`Solver::solve`] refuses a right-hand side of the wrong length or with
//! an entry that is not finite, and refuses when an entry of the solution is not finite.
//!
//! A returned result promises this much: every refusal listed above was checked before it was returned, the
//! factor is finite with a positive diagonal, and a returned solution or inverse is finite. The factor is finite
//! because each entry `l_ij` below the diagonal enters the later pivot `d_i` as `l_ij^2`, so an entry that is
//! not finite makes that pivot not finite, which is refused. What the accuracy test says about accuracy is in its
//! section below.
//!
//! # The accuracy test
//!
//! Write `A = D H D` with `D = diag(sqrt(a_jj))`, so that `H` has a unit diagonal. (Note: Demmel (1989) writes
//! the reverse symbol convention `H = D A D` with `A` unit-diagonal and `H` unscaled; Demmel's `kappa(A)` and
//! `H_ii H_jj` correspond to `kappa(H)` and `a_ii a_jj` in this module's notation.) [`solver`] computes
//! `c = ||H||_1 ||H^-1||_1` with `H^-1 = D A^-1 D` from the computed inverse, as `scaled_condition` documents, and
//! refuses when `c > MAX_CONDITION = 1e10`.
//!
//! Why the scaled matrix: in this module's notation, Demmel (1989), Theorem 2.1, bounds the error of a computed solution in the norm
//! `||D v||_2` by `phi kappa(H)`, with `kappa(H)` the 2-norm condition number of the unit-diagonal scaled matrix (the section
//! "Accuracy" below gives the statement). A test on the matrix as given would refuse systems that only have rows
//! and columns of very different sizes, which the factorization handles without loss: the sweep below shows it.
//! For a symmetric matrix `M`, `||M||_2 <= ||M||_1`, because `||M||_2^2 <= ||M||_1 ||M||_inf` and the two norms
//! on the right are equal for a symmetric matrix; so `kappa(H) <= ||H||_1 ||H^-1||_1` in exact arithmetic
//! (derived here).
//!
//! What the test guarantees, derived here. When `tau = phi kappa(H) <= 1/2`, the computed `c` lies within the
//! relative tolerance `r + (2 n + 10) f64::EPSILON (1 + r)`, `r = n tau / (1 - tau)`, of the exact one; the test
//! `conditions_match_the_solver_key` in the crate's repository gives the derivation and checks it on the cases of
//! the answer key. Then an accepted system has `kappa(H) <= 1e10 / (1 - tolerance)`, and Demmel's theorem bounds its
//! scaled error by about `phi 1e10`, which is 6.7e-5 at `n = 3` and 2.7e-2 at `n = 64`. That is a bound, not six
//! digits. When `tau > 1/2` the computed inverse can be inaccurate, and nothing then guarantees that the computed
//! `c` is large: the test rests on the observation that an ill-conditioned matrix gives a large computed inverse.
//!
//! What it does on the sweep of `tools/reference/cholesky/README.md` in the crate's repository (observations on
//! that sample, not bounds): of its 75,013 systems with an exact reference the floor
//! accepts 71,364 and the accuracy test 53,785. The accuracy test refuses each of the 133 matrices that the floor
//! accepts although they are exactly singular or indefinite, the Kahan-type ones among them. One accepted system
//! has fewer than six correct digits: a 3 by 3 information matrix of a logistic regression with a computed scaled
//! condition of 9.5e9 and a scaled error `||D (x^ - x)||_2 / ||D x||_2` of 1.15e-6. By band of the computed
//! condition, the largest scaled error of an accepted system was 2.6e-15 below 1e2, 8.1e-11 below 1e6, 7.5e-8
//! below 1e9 and 1.15e-6 from 1e9 to 1e10. In exchange the test refuses 6,064 positive definite systems that the
//! factorization without any limit solves to six digits, 5,958 more than the floor alone, and 16,247 that it
//! solves to two.
//!
//! The pivot-ratio test, a threshold on the smallest ratio `d_j / a_jj` above the floor, was compared with this
//! test on the same sweep by `tools/reference/cholesky/compare_tests.py`, with "wrong answer" and "well solved"
//! defined before the run. At the six-digit target over the whole sweep, the condition
//! test accepts 1 wrong answer and refuses 6,064 well-solved systems. The ratio test with the threshold
//! `1.26e6 n f64::EPSILON`, where it refuses as many, accepts 1,121 wrong answers, and it accepts only one at the
//! threshold `1.82e13 n f64::EPSILON`, where it refuses 52,509. On the Kahan-type matrices the condition test
//! accepts no wrong answer; the ratio test needs a threshold of `1.86e13 n f64::EPSILON` for that, because the
//! ratio bounds the condition number from below only. The same condition number of the matrix as given accepts
//! no wrong answer but refuses 30,562 well-solved systems, and it refuses systems whose rows and columns only
//! differ in size. So the module tests the scaled condition number. These counts are observations on the sweep.
//!
//! # The floor
//!
//! The following facts about the ratio `d_j / a_jj` hold in exact arithmetic and are derived here. Elimination
//! without pivoting carries the symmetric scaling through, so `d_j = a_jj h_j` with `h_j` the `j`-th pivot of
//! `H`, and the ratio is `h_j`. A pivot of a positive definite matrix is the quotient of two consecutive leading
//! principal minors, which by Cramer's rule is `1 / (H_j^-1)_jj` for the leading block `H_j` of order `j`. For a
//! positive definite `M`, `(M^-1)_jj >= 1 / m_jj` by the Cauchy-Schwarz inequality, and `(M^-1)_jj` is at most
//! the largest eigenvalue of `M^-1`. With a unit diagonal, and with the eigenvalues of `H_j` interlacing those of
//! `H`, the ratio lies in `(0, 1]` and is at least the smallest eigenvalue of `H`. A small ratio therefore proves
//! that `||H^-1||_2`, and with it the condition number `kappa(H)` (as `||H||_2 >= 1`), is at least its
//! reciprocal. A ratio near one proves nothing about the condition.
//!
//! In floating point, barring underflow and overflow, a symmetric scaling of rows and columns by powers of two
//! multiplies every operand of every operation by a power of two, and the two operands of every sum by the same
//! power, so it changes no rounding and leaves the computed ratio unchanged (derived here). The same holds for
//! the scaled condition number, whose terms are `(|a_ij| / d_i) / d_j` and `(|x_ij| d_i) d_j`. A scaling of the
//! whole matrix by an odd power of two is not of that kind, because the factor of `2 A` is `sqrt(2) L`.
//!
//! The factorization refuses when the computed pivot satisfies `d_j <= LIMIT * n * f64::EPSILON * a_jj` for any
//! column, with [`LIMIT`] = 1. The threshold is `2 n u a_jj`, with `u = 2^-53` the unit roundoff. Demmel (1989),
//! Lemma 2.1, states that the factor `L` computed by Algorithm 2.1 in arithmetic of precision `epsilon` satisfies
//! `L L^T = A + E` with `|E_ij| <= (n + 1) epsilon / (1 - (n + 1) epsilon) sqrt(a_ii a_jj)`. Its proof writes the
//! result of each operation as the exact result times `1 + delta` with `|delta| <= epsilon`. Binary64 arithmetic
//! with rounding to nearest gives results of that form with `epsilon = u` as long as no result underflows or
//! overflows, which is why `epsilon` is read as `u` here. The lemma therefore needs both. The note states the
//! absence of underflow as an assumption in its Theorem 3.2 and does not mention overflow; that an overflowing
//! result breaks the form as well is noted here.
//!
//! On the diagonal the lemma bounds the change that rounding makes in `a_jj` by `b_n a_jj`, with
//! `b_n = (n + 1) u / (1 - (n + 1) u)`. A computed pivot at or below `b_n a_jj` is no larger than that change, so
//! it cannot be told apart from rounding error. The lemma gives no more than that. For `n >= 2` the threshold
//! lies above `b_n a_jj` by the factor `2 n (1 - (n + 1) u) / (n + 1)`, which is between 1 and `2 n / (n + 1)`,
//! and between the bound and the threshold the refusal is a margin. At `n = 1` the pivot is `a_11` itself, its
//! ratio is 1, and nothing is refused.
//!
//! The floor is not an accuracy test. It refuses every pivot at or below the bound of Lemma 2.1, with the margin
//! above it, and no more. Rounding can leave a larger pivot where the exact one is zero or negative, so the floor
//! alone does not refuse every singular or indefinite matrix, and it accepts systems whose solution has no correct
//! digit. In the sweep the floor alone accepted 79 exactly singular and 54 exactly indefinite
//! matrices, with computed smallest ratios up to `782 n f64::EPSILON` and `7.0e12 n f64::EPSILON`, and 122 positive
//! definite systems whose computed solution had no correct digit; the accuracy test refuses every one of them.
//!
//! # Accuracy
//!
//! Demmel (1989), Theorem 2.1 with no initial error (`eta = 0`), bounds the error of a computed solution `x^` in
//! the scaled norm (`||D (x^ - x)||_2 / ||D x^||_2 <= phi kappa(H)` in this module's notation, where Demmel writes
//! `A` for the unit-diagonal scaled matrix and `H` for the unscaled matrix), with
//! `phi = (3 n^2 + n + n^3 epsilon) epsilon / (1 - (n + 1) epsilon)` and `kappa(H)` the 2-norm condition number
//! of the scaled matrix `H`. The theorem has no condition on `phi kappa(H)`; its bound is relative to the computed solution. The
//! proof of the theorem, not its statement, gives the backward error behind it: `(A + F) x^ = b` with
//! `||D^-1 F D^-1||_2 <= phi`. Since `b - A x^ = F x^`, the scaled residual satisfies
//! `||D^-1 (b - A x^)||_2 <= phi ||D x^||_2` (derived here).
//!
//! The answer-key tests use both with `epsilon = f64::EPSILON`, twice the unit roundoff, which also covers the
//! steps that the proof keeps to first order, because `k u / (1 - k u) <= 2 k u` whenever `k u <= 1/2` (derived
//! here). They check the scaled residual in exact arithmetic on every accepted case of the key. They check the
//! error relative to the key's exact solution only where `tau = phi kappa(H) < 1`, because the conversion from
//! `||D x^||_2` to `||D x||_2`, which gives the bound `tau / (1 - tau)`, needs it. The key holds examples of
//! systems that the floor accepts and the accuracy test refuses: the Hilbert matrix of order 12 has a smallest
//! ratio of `798 n f64::EPSILON`, a scaled 1-norm condition of 8.7e15 and an error of 4.1e-2, and that of order 13 a
//! smallest ratio of `96 n f64::EPSILON`, a scaled 2-norm condition of 7.7e17 and an error of 0.88.
//!
//! # Operation order and recorded bits
//!
//! The bits of the factor, the solution, the inverse and the scaled condition number of 512 random systems, eight
//! of each order from 1 to 64, are recorded in `tests/fixtures/cholesky_solver/bits.json` in the crate's
//! repository, from an emulation of the operation order above in Python's binary64 arithmetic; a test compares
//! them bit for bit. The solver uses only additions, subtractions, multiplications, divisions and square roots,
//! which IEEE 754 rounds correctly, so these bits are the same on every platform. Up to order 8 the operation order
//! matches `nalgebra` 0.33; from order 9 `nalgebra` sums the backward substitution in eight partial sums, so results
//! differ there by rounding.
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

use crate::Error;
use crate::bgbb::dd::Dd;
use crate::products;

/// The largest order the module accepts.
pub(crate) const MAX_ORDER: usize = 64;

/// The floor of the factorization. `factor_unchecked` refuses column `j` when its computed pivot satisfies
/// `d_j <= LIMIT * n * f64::EPSILON * a_jj`. It refuses every pivot at or below Demmel's bound on the rounding
/// error of `a_jj` (Lemma 2.1), with a margin of up to `2 n / (n + 1)`. It is not an accuracy test; [`solver`]
/// adds that. "The floor" in the module documentation gives the derivation.
pub(crate) const LIMIT: f64 = 1.;

const EPS: f64 = f64::EPSILON;

/// The accuracy limit of [`solver`]: the largest accepted condition number `||H||_1 ||H^-1||_1` of the scaled
/// matrix `H = D^-1 A D^-1`, `D = diag(sqrt(a_jj))`, computed from the explicit inverse. "The accuracy test" in
/// the module documentation says what it buys and what it does not.
pub(crate) const MAX_CONDITION: f64 = 1e10;

/// The refusal of the accuracy test of [`solver`], so that a caller can tell it from the other refusals and
/// name the cause in its own message.
pub(crate) const TOO_ILL_CONDITIONED: Error =
    crate::Error::precision("The matrix is too ill-conditioned for the accuracy limit.");

/// The refusal of the floor [`LIMIT`], so that a caller can tell it from a matrix that is not positive definite.
pub(crate) const BELOW_FLOOR: Error =
    crate::Error::precision("The matrix is too ill-conditioned for a reliable solution.");

/// The refusals of a matrix that is not positive definite: a diagonal entry that is not positive, and a pivot that
/// is finite and not positive.
pub(crate) const NOT_POSITIVE_DIAGONAL: Error =
    crate::Error::invalid("The diagonal of the matrix must be positive.");
pub(crate) const NOT_POSITIVE_DEFINITE: Error =
    crate::Error::precision("The matrix is not positive definite.");

/// A factorization that passed the accuracy test of [`solver`], with the explicit inverse it was tested on.
#[derive(Debug, Clone)]
pub(crate) struct Solver {
    factor: Factor,
    inverse: Vec<f64>,
    // Read by the logistic Firth line search and by tests.
    condition: f64,
    /// The factor with about 32 digits, where the matrix is known that well.
    precise: Option<products::Factor>,
}

/// The entry point for matrices of order up to 64: factors the symmetric matrix `a` of order `n`, given in
/// row-major order, as [`factor_unchecked`] does, forms the inverse, and returns a solver only when the scaled
/// condition number from that inverse is at most [`MAX_CONDITION`]. Only the lower triangle of `a` is read.
/// Every refusal of [`factor_unchecked`] and [`Factor::inverse`] is passed on; a condition number above the
/// limit, or one that overflows, is refused with its own message.
pub(crate) fn solver(n: usize, a: &[f64]) -> Result<Solver, Error> {
    checked_solver(factor_unchecked(n, a)?, a)
}

// Opt in only for callers with independent coverage above the ordinary
// order limit. The pivot floor and condition check use the actual order.
pub(crate) const MAX_WIDE_ORDER: usize = 128;

pub(crate) fn wide_solver(n: usize, a: &[f64]) -> Result<Solver, Error> {
    if n == 0 || n > MAX_WIDE_ORDER {
        return Err(Error::invalid(
            "The wide matrix order must be between 1 and 128.",
        ));
    }
    checked_solver(factor_at_order(n, a)?, a)
}

/// As [`solver`], for a matrix with about 32 digits. What [`solver`] refuses for the rounded matrix
/// is refused here. Below that limit rounding can still cost a double all but about six digits, so
/// the solutions, the inverse and the determinant come from a factor of the matrix as given.
pub(crate) fn precise_solver(n: usize, a: &[Dd]) -> Result<Solver, Error> {
    solver(n, &products::rounded(a))?.with_precise(a)
}

/// As [`precise_solver`], for orders up to [`MAX_WIDE_ORDER`].
pub(crate) fn precise_wide_solver(n: usize, a: &[Dd]) -> Result<Solver, Error> {
    wide_solver(n, &products::rounded(a))?.with_precise(a)
}

fn checked_solver(factor: Factor, a: &[f64]) -> Result<Solver, Error> {
    let n = factor.n;
    let inverse = factor.inverse()?;
    let condition = scaled_condition(n, a, &inverse);
    // The condition cannot be NaN: `||H||_1 >= 1` and every term is finite or infinite. It is refused anyway.
    if condition.is_nan() || condition > MAX_CONDITION {
        return Err(TOO_ILL_CONDITIONED);
    }
    Ok(Solver {
        factor,
        inverse,
        condition,
        precise: None,
    })
}

impl Solver {
    fn with_precise(mut self, a: &[Dd]) -> Result<Self, Error> {
        let precise = products::Factor::new(self.factor.n, a).ok_or(NOT_POSITIVE_DEFINITE)?;
        self.factor.l = precise.lower();
        self.inverse = precise.inverse()?;
        self.precise = Some(precise);
        Ok(self)
    }

    /// Solves `A x = b` with the factor, by the two triangular solves of [`Factor::solve`], and refuses as it
    /// does.
    pub(crate) fn solve(&self, b: &[f64]) -> Result<Vec<f64>, Error> {
        if self.precise.is_none() {
            return self.factor.solve(b);
        }
        let b: Vec<Dd> = b.iter().map(|&v| Dd::from_f64(v)).collect();
        Ok(products::rounded(&self.solve_double(&b)?))
    }

    /// As [`Solver::solve`], for a right side with about 32 digits. The solution has as many where the
    /// matrix has them.
    pub(crate) fn solve_double(&self, b: &[Dd]) -> Result<Vec<Dd>, Error> {
        let Some(precise) = &self.precise else {
            let x = self.factor.solve(&products::rounded(b))?;
            return Ok(x.into_iter().map(Dd::from_f64).collect());
        };
        if b.len() != self.factor.n || b.iter().any(|v| !v.hi.is_finite()) {
            return Err(Error::invalid(
                "The right-hand side must have n finite entries.",
            ));
        }
        let x = precise.solve(b);
        if x.iter().any(|v| !v.hi.is_finite()) {
            return Err(Error::out_of_range("The solution is not finite."));
        }
        Ok(x)
    }

    /// Solves `L y = b` into `out` without allocating, where `A = L L^T`.
    pub(crate) fn solve_lower_into(&self, b: &[f64], out: &mut [f64]) -> Result<(), Error> {
        self.factor.solve_lower_into(b, out)
    }

    /// Solves `L^T x = b`, with `L` the factor of the matrix.
    pub(crate) fn solve_upper(&self, b: &[f64]) -> Result<Vec<f64>, Error> {
        let mut x = b.to_vec();
        if x.len() != self.factor.n {
            return Err(crate::Error::invalid(
                "The right-hand side has the wrong length.",
            ));
        }
        self.factor.backward(&mut x, 0);
        Ok(x)
    }

    /// Returns `0.5 * ln det(A) = sum_j ln(L_jj)`.
    pub(crate) fn half_log_det(&self) -> f64 {
        if let Some(precise) = &self.precise {
            return precise.half_log_det();
        }
        let n = self.factor.n;
        (0..n).map(|j| self.factor.l[j * n + j].ln()).sum::<f64>()
    }

    /// The inverse of `A` in row-major order, as [`Factor::inverse`] returns it: symmetric bit for bit.
    pub(crate) fn inverse(&self) -> &[f64] {
        &self.inverse
    }

    /// The scaled condition number that the accuracy test accepted.
    pub(crate) fn condition(&self) -> f64 {
        self.condition
    }
}

/// The Cholesky factor `L` of a symmetric positive definite matrix, with `A = L L^T`, from [`factor_unchecked`].
#[derive(Debug, Clone)]
struct Factor {
    n: usize,
    /// `L` in row-major order. The entries above the diagonal are zero.
    l: Vec<f64>,
    // Read by the tests only.
    #[cfg_attr(not(test), allow(dead_code))]
    smallest_ratio: f64,
}

/// Factors the symmetric matrix `a` of order `n`, given in row-major order. Only the lower triangle, the
/// diagonal included, is read; the entries above the diagonal are ignored, even when they are not finite.
///
/// Its only accuracy check is the floor [`LIMIT`], so it is private: callers use [`solver`].
fn factor_unchecked(n: usize, a: &[f64]) -> Result<Factor, Error> {
    if n == 0 || n > MAX_ORDER {
        return Err(crate::Error::invalid(
            "The matrix order must be between 1 and 64.",
        ));
    }
    factor_at_order(n, a)
}

fn factor_at_order(n: usize, a: &[f64]) -> Result<Factor, Error> {
    if a.len() != n * n {
        return Err(crate::Error::invalid("The matrix must have n * n entries."));
    }
    for i in 0..n {
        if a[i * n..=i * n + i].iter().any(|v| !v.is_finite()) {
            return Err(crate::Error::invalid(
                "The lower triangle of the matrix must be finite.",
            ));
        }
        if a[i * n + i] <= 0. {
            return Err(NOT_POSITIVE_DIAGONAL);
        }
    }
    let threshold = LIMIT * n as f64 * EPS;
    let mut l = vec![0.; n * n];
    let mut smallest_ratio = 1_f64;
    for j in 0..n {
        let diagonal = a[j * n + j];
        let mut pivot = diagonal;
        for k in 0..j {
            pivot -= l[j * n + k] * l[j * n + k];
        }
        if !pivot.is_finite() {
            return Err(crate::Error::precision(
                "The matrix is not positive definite: a pivot is not finite.",
            ));
        }
        if pivot <= 0. {
            return Err(NOT_POSITIVE_DEFINITE);
        }
        if pivot <= threshold * diagonal {
            return Err(BELOW_FLOOR);
        }
        smallest_ratio = smallest_ratio.min(pivot / diagonal);
        let root = pivot.sqrt();
        l[j * n + j] = root;
        for i in j + 1..n {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = sum / root;
        }
    }
    Ok(Factor {
        n,
        l,
        smallest_ratio,
    })
}

impl Factor {
    /// `L` in row-major order, with zeros above the diagonal.
    #[cfg(test)]
    fn lower(&self) -> &[f64] {
        &self.l
    }

    /// The smallest ratio `d_j / a_jj` of a computed pivot to its diagonal entry, over all columns, each ratio
    /// rounded once. It lies in `[LIMIT * n * f64::EPSILON, 1]`, and the lower end can be met (derived here): an
    /// accepted pivot exceeds the rounded product `LIMIT * n * f64::EPSILON * a_jj`, so it is at least the next
    /// binary64 number and exceeds the exact product; the quotient then rounds to at least the threshold
    /// `LIMIT * n * f64::EPSILON`, a binary64 number, and can round to it. No pivot exceeds its diagonal entry,
    /// because each step subtracts a number that is not negative. In exact arithmetic the ratio is at least the
    /// smallest eigenvalue of the scaled matrix, so it bounds the condition number from below only and bounds no
    /// error. The accuracy test of [`solver`] is on the condition number instead.
    #[cfg(test)]
    fn smallest_ratio(&self) -> f64 {
        self.smallest_ratio
    }

    /// Solves `A x = b`.
    fn solve(&self, b: &[f64]) -> Result<Vec<f64>, Error> {
        if b.len() != self.n {
            return Err(crate::Error::invalid(
                "The right-hand side must have n entries.",
            ));
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(crate::Error::invalid("The right-hand side must be finite."));
        }
        let mut x = b.to_vec();
        self.forward(&mut x, 0);
        self.backward(&mut x, 0);
        if x.iter().any(|v| !v.is_finite()) {
            return Err(crate::Error::out_of_range("The solution is not finite."));
        }
        Ok(x)
    }

    /// Solves `L y = b` into `out` without allocating.
    fn solve_lower_into(&self, b: &[f64], out: &mut [f64]) -> Result<(), Error> {
        if b.len() != self.n || out.len() != self.n {
            return Err(crate::Error::invalid(
                "The right-hand side must have n entries.",
            ));
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err(crate::Error::invalid("The right-hand side must be finite."));
        }
        out.copy_from_slice(b);
        self.forward(out, 0);
        if out.iter().any(|v| !v.is_finite()) {
            return Err(crate::Error::out_of_range("The solution is not finite."));
        }
        Ok(())
    }

    /// The inverse of `A` in row-major order. Column `j` comes from solving `A x = e_j`; its entries on and
    /// below the diagonal are kept and mirrored above it, so the result is symmetric bit for bit.
    fn inverse(&self) -> Result<Vec<f64>, Error> {
        let n = self.n;
        let mut inverse = vec![0.; n * n];
        let mut x = vec![0.; n];
        for j in 0..n {
            x.iter_mut().for_each(|v| *v = 0.);
            x[j] = 1.;
            // Entries above `j` of `e_j` are zero and stay zero in the forward pass, and the backward pass
            // computes rows `n - 1` down to `j` without reading the rows above, so both passes start at `j`.
            self.forward(&mut x, j);
            self.backward(&mut x, j);
            for i in j..n {
                if !x[i].is_finite() {
                    return Err(crate::Error::out_of_range("The inverse is not finite."));
                }
                inverse[i * n + j] = x[i];
                inverse[j * n + i] = x[i];
            }
        }
        Ok(inverse)
    }

    /// Solves `L y = x` in place for rows `start..n`, where rows before `start` of `x` are zero.
    fn forward(&self, x: &mut [f64], start: usize) {
        let (n, l) = (self.n, &self.l);
        for i in start..n {
            let mut sum = x[i];
            for k in start..i {
                sum -= l[i * n + k] * x[k];
            }
            x[i] = sum / l[i * n + i];
        }
    }

    /// Solves `L^T x = y` in place for rows `n - 1` down to `stop`.
    fn backward(&self, x: &mut [f64], stop: usize) {
        let (n, l) = (self.n, &self.l);
        for i in (stop..n).rev() {
            let mut dot = 0.;
            for k in i + 1..n {
                dot += l[k * n + i] * x[k];
            }
            x[i] = (x[i] - dot) / l[i * n + i];
        }
    }
}

/// The condition number `||H||_1 ||H^-1||_1` of `H = D^-1 A D^-1`, `D = diag(sqrt(a_jj))`, from the lower
/// triangle of `a` and the computed inverse `inverse` of `A`, both of order `n` in row-major order. `H^-1` is
/// `D A^-1 D`. Column `j` of each norm is summed from zero in increasing `i`, with the terms
/// `(|a_ij| / d_i) / d_j` and `(|x_ij| d_i) d_j`; each norm is the largest column sum, and the result is their
/// product. It is infinite when a sum overflows.
fn scaled_condition(n: usize, a: &[f64], inverse: &[f64]) -> f64 {
    let d: Vec<f64> = (0..n).map(|i| a[i * n + i].sqrt()).collect();
    let (mut norm, mut norm_inverse) = (0_f64, 0_f64);
    for j in 0..n {
        let (mut column, mut column_inverse) = (0., 0.);
        for i in 0..n {
            let entry = if i >= j { a[i * n + j] } else { a[j * n + i] };
            column += entry.abs() / d[i] / d[j];
            column_inverse += inverse[i * n + j].abs() * d[i] * d[j];
        }
        norm = norm.max(column);
        norm_inverse = norm_inverse.max(column_inverse);
    }
    norm * norm_inverse
}

/// The condition number `||A||_1 ||A^-1||_1` of `A` itself, without the scaling of [`scaled_condition`], in the
/// same summation order. Only the comparison of the two accuracy tests in the sweep uses it.
#[cfg(test)]
fn unscaled_condition(n: usize, a: &[f64], inverse: &[f64]) -> f64 {
    let (mut norm, mut norm_inverse) = (0_f64, 0_f64);
    for j in 0..n {
        let (mut column, mut column_inverse) = (0., 0.);
        for i in 0..n {
            let entry = if i >= j { a[i * n + j] } else { a[j * n + i] };
            column += entry.abs();
            column_inverse += inverse[i * n + j].abs();
        }
        norm = norm.max(column);
        norm_inverse = norm_inverse.max(column_inverse);
    }
    norm * norm_inverse
}

#[cfg(all(test, repository_tests))]
#[path = "../tests/support/cholesky_checks.rs"]
mod internal;

#[cfg(test)]
mod helper_tests {
    use super::*;

    #[test]
    fn solve_lower_into_matches_inverse_quadratic_form_and_refuses_bad_inputs() {
        // 3x3 SPD matrix A = [[4, 2, 1], [2, 5, 3], [1, 3, 6]]
        let a = [4., 2., 1., 2., 5., 3., 1., 3., 6.];
        let s = solver(3, &a).unwrap();
        let x = [1.5, -2.0, 0.75];
        let mut y = [0.0; 3];
        s.solve_lower_into(&x, &mut y).unwrap();

        let quad_lower: f64 = y.iter().map(|v| v * v).sum();
        let inv = s.inverse();
        let mut quad_inv = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                quad_inv += x[i] * inv[i * 3 + j] * x[j];
            }
        }
        assert!(
            (quad_lower - quad_inv).abs() <= 1e-13 * quad_inv.abs(),
            "{quad_lower} vs {quad_inv}"
        );

        // Wrong lengths and non-finite inputs refuse.
        assert!(s.solve_lower_into(&[1.0, 2.0], &mut y).is_err());
        let mut short = [0.0; 2];
        assert!(s.solve_lower_into(&x, &mut short).is_err());
        assert!(s.solve_lower_into(&[1.0, f64::NAN, 0.0], &mut y).is_err());
        assert!(
            s.solve_lower_into(&[1.0, f64::INFINITY, 0.0], &mut y)
                .is_err()
        );
    }

    #[test]
    fn half_log_det_matches_exact_determinant_and_avoids_det_overflow() {
        // 1x1: A = [9], 0.5 ln det(A) = ln 3
        let s1 = solver(1, &[9.0]).unwrap();
        assert!((s1.half_log_det() - 3.0_f64.ln()).abs() <= 1e-15);

        // 2x2: A = [[4, 2], [2, 5]], det = 16, 0.5 ln det = ln 4
        let s2 = solver(2, &[4.0, 2.0, 2.0, 5.0]).unwrap();
        assert!((s2.half_log_det() - 4.0_f64.ln()).abs() <= 1e-15);

        // 3x3: A = [[4, 2, 1], [2, 5, 3], [1, 3, 6]], det = 4*(30-9) - 2*(12-3) + 1*(6-5) = 67
        let s3 = solver(3, &[4., 2., 1., 2., 5., 3., 1., 3., 6.]).unwrap();
        assert!((s3.half_log_det() - 0.5 * 67.0_f64.ln()).abs() <= 1e-14);

        // Diagonal 3x3 with 1e200 entries: det = 1e600 overflows f64, but half_log_det = 300 * ln(10).
        let big = 1e200;
        let sb = solver(3, &[big, 0., 0., 0., big, 0., 0., 0., big]).unwrap();
        let expected = 1.5 * big.ln(); // 3 * 0.5 * ln(1e200) = 300 * ln(10)
        assert!((sb.half_log_det() - expected).abs() <= 1e-12 * expected.abs());
    }
}
