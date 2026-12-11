# Cholesky answer key

This key checks the crate-private module `src/cholesky.rs`: the Cholesky factor of a symmetric positive definite
matrix of order 1 to 64, the solution of one system, the full inverse, and every refusal. The scripts in
`tools/reference/cholesky/` computed it with Python's integers and mpmath 1.3.0, and they never call the crate.

## Files

- `keys.json`: the cases and their answers, written by `generate.py` at 60 and 90 digits with identical bytes.
  `limit` is the ill-conditioning limit the straddle cases were built around.
- `manifest.json`: SHA-256 and byte size of every other file, the counts, the routes and the largest
  disagreement between them.
- `requirements.txt`, `runtime.json`: the pinned mpmath version and the Python build that ran the scripts.

## Cases

Matrices are row-major lists with the order `n`. Every input is a binary64 number, so the exact answer is a
rational number.

- `small` (18): orders 1 to 6, `A = L L^T` with a small integer `L` and an integer solution.
- `hilbert` (14): `a_ij = 1 / (i + j + 1)` rounded to binary64, orders 2 to 15, with `b` all ones. From order 14
  the rounded matrix is not positive definite.
- `gram` (26): `X^T X` for an intercept, an integer covariate `t` and `t 2^k + e` with `e` in {-1, 0, 1}, for
  `k` from 2 to 26, with three or five columns. This is the unweighted Gram matrix of a design whose covariates
  are nearly collinear. The information matrix of a logistic regression, `X^T W X` with the weights
  `p (1 - p)`, is not in the key; the sweep in `tools/reference/cholesky/` covers it. `expect` is "refuse" from
  `k = 22` (five columns) or `k = 24` (three), and "either" for `k = 18` and `20` (five) and `k = 20` and `22`
  (three); of these "either" cases the crate refuses `k = 20` (five) and `k = 22` (three).
- `straddle` (14): orders 2, 3, 4, 8, 16, 32 and 64. `L` is unit lower triangular with entries in
  {0, ±1/2, ±1/4}, and the last diagonal entry of `A` gets an extra `delta`, so that every operation of the
  factorization is exact. The last pivot ratio lies between 1.5 and 1.67 times the threshold (accepted) or between
  0.44 and 0.67 times it (refused as too ill-conditioned). At order 2 the threshold is two units in the last place
  of `a_nn`, so a finer margin cannot be represented. `exact_last_ratio` is that ratio.
- `random` (14): `G G^T + s I` with an integer `G`. "well" has `kappa` below 5; "moderate" has `kappa` between
  1.4e8 and 3.6e8.
- `upper` (1): `small_4_1` with NaN and infinities above the diagonal, which the factor must ignore.
- `factor_refusals` (17), `solve_refusals` (6), `inverse_refusals` (2): inputs that must be refused, with the
  reason. They cover an order of 0 and of 65, a wrong slice length, NaN and infinities in the lower triangle, a
  diagonal entry that is zero, negative or -0, two positive semidefinite matrices whose pivot is exactly zero,
  two indefinite matrices with a positive diagonal, a pivot that overflows, a right-hand side of the wrong length
  or with a NaN or an infinity, and a solution or an inverse that overflows.

## Decisions

`expect` is the decision the test requires of the crate. For `hilbert` and `gram` it follows from the exact
pivots `d_j` of `A = L D L^T` and the ratio `d_j / a_jj` against the threshold `limit * n * 2^-52`: "accept"
when the smallest ratio is at least 16 times the threshold, "refuse" (not positive definite or too
ill-conditioned) when the matrix is not positive definite or the ratio is at most 1/16 of it, and "either"
between. The factor 16 is a choice of the key, not a bound: no bound is known here on how far rounding moves
the computed ratio from the exact one, and the key's cases show moves of several times (for `hilbert_13` the
exact smallest ratio is 12.1 times the threshold and the computed one 96 times). An accepted "either" case must
meet the same checks as any other accepted case.

## Routes

`generate.py` computes every answer twice and stops unless both give the same binary64 number and agree to
`10^-(digits - 25)` relative to the largest entry of each vector or column.

- Route 1 is exact: fraction-free (Bareiss) elimination with Python integers on the rows of `[A | b | I]`, each
  scaled to integers. The pivot ratios come from the leading principal minors.
- Route 2 is mpmath at the stated precision: `lu_solve`, `inverse` and `cholesky`.

The key holds route 1 rounded to the nearest binary64 number, ties to even; route 2 converts mpmath's exact binary
value the same way, because mpmath's own conversion breaks ties differently. Four exact answers lie exactly
halfway between two binary64 numbers: two distinct entries of the inverse of `straddle_8_above` (rows 2 and 3 of
column 6, counting from 1, and their mirror images), and the first entry of the solution of `straddle_2_above` and
of `straddle_4_above`. The largest disagreements were 1.0e-45
(pivot ratios) at 60 digits and 6.9e-76 at 90 digits. `generate.py --mpmath-only` writes route 2 alone, with the
decisions from mpmath's pivots, and gives the same bytes at 80 digits.

`kappa` is the 2-norm condition number of `H = D^-1 A D^-1`, `D = diag(sqrt(a_jj))`, from mpmath's symmetric
eigenvalues. Where the exact inverse was computed, the script checks the smallest eigenvalue against the
Frobenius norm `F` of the exact `H^-1`: `F / sqrt(n) <= 1 / lambda_min <= F`.

## Tolerance

The tests state their tolerance before they compare. J. Demmel (October 1989), "On Floating Point Errors in
Cholesky", LAPACK Working Note 14, report UT-CS-89-87, Theorem 2.1, bounds the error of a solution computed by
Cholesky and two triangular solves in the scaled norm: `||D (x^ - x)||_2 / ||D x^||_2 <= phi kappa`, with
`phi = (3 n^2 + n + n^3 e) e / (1 - (n + 1) e)` and `e` the precision of the arithmetic. The theorem has no
condition on `phi kappa`. The tests use `e = 2^-52`, twice the unit roundoff, and allow `tau / (1 - tau) + 2^-53`
relative to `||D x||_2` with `tau = phi kappa`, where the `2^-53` covers the rounding of the key. This conversion
to an error relative to the exact solution `x` of the key needs `tau < 1`; when `tau >= 1` that test checks the
decision and prints the error. The entries on and below the diagonal of column `j` of the returned inverse come
from the computed solution of `A x = e_j`, and the entries above it are mirrored from row `j`; the test compares
rows `j` to `n` of each column with the key, so the same tolerance applies.

A second check needs no condition on `kappa`. The proof of Theorem 2.1, not its statement, shows that the
computed solution satisfies `(A + F) x^ = b` with `||D^-1 F D^-1||_2 <= phi`, so that
`||D^-1 (b - A x^)||_2 <= phi ||D x^||_2`. The test `residuals_are_within_the_backward_error_bound` checks this
in exact rational arithmetic for the solution and for each computed column of the inverse of every accepted case.
