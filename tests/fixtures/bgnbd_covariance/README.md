# BG/NBD covariance: the exact inverse of the observed information

The answer key of `tests/bgnbd_covariance.rs` and of the unit tests in `tests/support/bgnbd_covariance_checks.rs`
(included into `src/bgnbd.rs`). Made by `tools/reference/bgnbd_covariance/generate.py`, which calls nothing of the
crate; its docstring gives the likelihood and the two routes.

`inputs.json` holds 43 cases. Each has its rows `[x, tx, T, weight]`, a point `[r, alpha, a, b]` and, for a fit, the
fit's status:

- 37 fits (`"fit": true`). The point is the parameters that `bgnbd::fit` returned for the rows on Linux x86_64, and
  every one of these fits is `InteriorMaximum`. `earlier_covariance` holds, as the hex of each binary64 entry, the
  covariance that the crate returned at the same point before it formed the covariance from the exact Hessian: the
  inverse of central differences with step `1e-3` of the likelihood, with an absolute pivot test (`null` where that
  test refused). The cases:
  - the BG/NBD cases `bgnbd-A-counts`, `bgnbd-B-counts`, `bgnbd-A-tiny_scale`, `bgnbd-A-subnormal`,
    `bgnbd-A-mixed_scales` and `bgnbd-A-dominant` of `tests/fixtures/weighted_fits`, and the first two again as
    `...-expanded`: the pooled rows with `"expand": true`, which the tests read as each row repeated as many times as
    its integer weight, each copy of weight one (2,000 and 3,000 rows);
  - the 400 customers `BGNBD_400` of `tests/weighted_fits.rs`, the 1,000 histories of
    `tests/fixtures/lifetime/bgnbd.json`, and seven bases of `tests/fixtures/bgnbd_customer_bases`, weight one, one
    of them (`m19`) also with every weight times `2^-30`;
  - the first ten bases of seed 20261124 of `tools/reference/bgnbd_two_starts/generate.py` whose fit is
    `InteriorMaximum` (4 to 27 customers, unequal weights), and one more base of that seed, `03001` (29 customers,
    unequal weights, condition number 8.3e5), on which the earlier covariance was far from the exact one;
  - eight ridges: bases of 79 to 373 customers simulated from the BG/NBD model near one of its limits, with weight
    one. `R1-` bases have a nearly common purchase rate (`r` drawn log-uniformly from 5 to 200, `alpha = r / lambda`
    with `lambda` uniform in 0.05 to 0.5, `a = 0.8`, `b = 2.4`), `R2-` bases a nearly common dropout probability
    (`a + b` log-uniform in 50 to 2,000, `a / (a + b)` uniform in 0.05 to 0.4, `r = 0.5`, `alpha = 5`). Ages are
    whole weeks from 1 to 104, purchases follow at exponential gaps after a first purchase at time 0, and after each
    repeat purchase a customer leaves with its dropout probability; `tx` is rounded to two decimals. Each of the eight
    fits is `InteriorMaximum`, with a condition number of the scaled information (`condition` in `expected.json`) from
    3.1e5 to 3.1e7: five `R1-` bases (`R1-131` 3.1e7, `R1-090` 8.7e6, `R1-046` 7.8e5, `R1-116` 5.0e5 and `R1-164`
    3.1e5) and three `R2-` bases (`R2-146` 2.1e7, `R2-164` 6.4e6 and `R2-056` 1.1e6).
- 6 points that are not interior maxima (`"fit": false`): where the search stopped on bases `m01`, `r00`, `r03` and
  `l00` of `tests/fixtures/bgnbd_customer_bases` and on two small bases of seed 20261124 that are not identified. The
  tests evaluate the crate's covariance there without fitting.

`expected.json` holds, for each case at 60 digits written to 30: the total observed information over the weights as
given in `(ln r, ln alpha, ln a, ln b)` (`information`), how closely the two routes agreed relative to its largest
entry (`routes_agree_to`, at most 2.8e-55 here), the pivots of its Cholesky factorization without pivoting, whether
it is positive definite, and when it is, its condition number in the 1-norm after scaling to a unit diagonal
(`condition`) and its inverse (`covariance`). Two points are not positive definite (`point-l00` and one of the
unidentified small bases); the other four points have condition numbers from 8.2e7 to 1.0e56. Among the fits the
condition numbers run from 5.8 to 3.1e7, and the covariance of `bgnbd-A-subnormal` exceeds the largest binary64
number.

The bar the tests apply was stated before it was measured (the header of `tests/bgnbd_covariance.rs`): with `C*` the
key's covariance and `kappa*` its condition number, a returned covariance `C` has
`max_ij |C_ij - C*_ij| / sqrt(C*_ii C*_jj) <= 1e-12 kappa*`; no covariance where the information is not positive
definite, `kappa*` exceeds 1e11 or an entry exceeds the largest binary64 number.

The model is that of Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy
Way: An Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098 (with the
likelihood stated in the module documentation of `bgnbd`). All data are synthetic; no customer data and no published
observations.

`manifest.json` records the size and SHA-256 of every other file here and the SHA-256 of the generator, with the Python and
mpmath versions. mpmath is distributed under the BSD 3-clause licence (`LICENSE-mpmath`); this folder is licensed MIT
OR Apache-2.0 like the crate.

The generator SHA-256 in `manifest.json` is that of the generator that wrote `inputs.json` and `expected.json`. Since
then the generator has changed only in the wording of its docstring's citation of Fader, Hardie and Lee (2005), and
nothing was generated again.
