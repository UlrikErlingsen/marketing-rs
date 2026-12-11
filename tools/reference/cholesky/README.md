# Cholesky answer key generator and sweep

These scripts write the answer keys in `tests/fixtures/cholesky/` and `tests/fixtures/cholesky_solver/`, and run
the sweep behind the floor and the accuracy test of `src/cholesky.rs`. They use Python 3.13 and mpmath 1.3.0 only.
`generate.py` and `solver_keys.py` never call the crate; `sweep.py` runs one ignored unit test of the crate and
checks its answers, and `compare_tests.py` reads the sweep's results.

Run the commands from this folder. Every output goes to a new folder outside the repository, and Cargo builds into
a folder outside it too:

```sh
python -m pip install -r requirements.txt
export CARGO_TARGET_DIR="$HOME/cargo-target/cholesky"
OUT="$(mktemp -d)"
KEY=../../../tests/fixtures/cholesky
python3 -B generate.py 60 > "$OUT/keys-60.json" 2> "$OUT/log-60.txt"
python3 -B generate.py 90 > "$OUT/keys-90.json" 2> "$OUT/log-90.txt"
python3 -B generate.py 80 --mpmath-only > "$OUT/keys-route2.json"
cmp "$OUT/keys-60.json" "$KEY/keys.json"
cmp "$OUT/keys-90.json" "$KEY/keys.json"
cmp "$OUT/keys-route2.json" "$KEY/keys.json"
mkdir "$OUT/key" && cp "$KEY"/* "$OUT/key/"
python3 -B write_manifest.py "$OUT/key" "$OUT/log-60.txt" "$OUT/log-90.txt"
cmp "$OUT/key/manifest.json" "$KEY/manifest.json"
python3 -B solver_keys.py "$OUT/solver"
for f in bits.json condition.json manifest.json; do cmp "$OUT/solver/$f" ../../../tests/fixtures/cholesky_solver/$f; done
python3 -B sweep.py "$OUT/sweep.jsonl"
python3 -B compare_tests.py "$OUT/sweep.jsonl"
```

`write_manifest.py` prints the hash of the manifest it writes, which `MANIFEST_SHA256` in
`tests/support/cholesky_checks.rs` pins. After a change to a file of the key folder, such as its README, run it on
the key folder itself (`python3 -B write_manifest.py "$KEY" "$OUT/log-60.txt" "$OUT/log-90.txt"`) and put the
printed hash into the test.

- `exact.py`: exact rational elimination on binary64 inputs (route 1).
- `generate.py`: the cases, both routes, and the comparison between them. The key folder's README describes the
  cases, the routes and the tolerance.
- `write_manifest.py`: the manifest of the key folder.
- `solver_keys.py`: the key of the checked entry point `solver`, its routes and its manifest; the README of
  `tests/fixtures/cholesky_solver/` describes it.
- `sweep.py`: the sweep below. It runs `cargo test --release --locked --lib cholesky::internal::sweep -- --ignored`
  with `CHOLESKY_SWEEP_OUT` set, so it needs a Rust toolchain; `--debug` runs the same test in a debug build, and
  `--reuse` skips the test when its output exists and resumes the exact solutions of a stopped run. The exact
  solutions run in three worker processes, or `--workers N`; on a loaded machine they took two hours. It refuses
  to run when `CARGO_TARGET_DIR` is unset or lies inside the repository, or when the output file lies inside it.
- `compare_tests.py`: the comparison of the two accuracy tests below, from the sweep's results.

## The sweep

The ignored test `cholesky::internal::sweep` in `tests/support/cholesky_checks.rs` builds 240,000 systems of orders
1 to 64 in two parts, each from a fixed seed. Its generators use addition, subtraction, multiplication, division
and square roots, with rounding to an integer, clamping and an integer power in a few places, and call neither the
platform's `exp` nor its `powf`. In the run recorded here a debug and a release build wrote the same bytes.
`sweep.py` then solves every system that the test writes with its matrix exactly, classifies its matrix as positive
definite, exactly singular (determinant zero) or exactly indefinite (determinant not zero and not positive
definite), and prints the tables below. The error of a solution `x^` is the scaled error `||D (x^ - x)||_2 / ||D x||_2`,
`D = diag(sqrt(a_jj))`, formed exactly; it exists for positive definite matrices only. A scaled error below
`10^-k` is read as `k` correct digits. The solution is that of the factorization without any limit, which is the
solution of every limit and every test that accepts the system.

- Part "integer", 200,000 systems: `A = S (G G^T + s I) S` with an integer `G` of rank `r <= n`, a shift
  `s >= 0` and, in half of them, `S = diag(2^k_i)` with `|k_i| <= 30`. Every entry is exact in binary64, and
  `s = 0` with `r < n` gives an exactly singular matrix. The test writes the matrix of every system it accepts at
  the limit 0.5 whose index is a multiple of 50, whose smallest ratio is below `10^4 n EPS` or whose scaled
  condition number is at least 1e5, and of every system refused at the limit 128 whose pivots are all positive:
  49,862 systems. It writes the others without the matrix.
- Part "families", 40,000 systems, in turn: `logistic`, the information matrix `X^T W X` of a logistic regression
  with `W = diag(p (1 - p))`, an intercept and covariates of which some are an earlier covariate, or `1/2 + 2`
  times one, plus noise of a size from `2^-46` to just under `2^-2` (orders 1 to 64, small orders more often);
  `unweighted`, the same with `W = I`; `logistic_3`, the 3 by 3 information matrix whose third column is nearly
  collinear; `hilbert`, orders 1 to 64; `singular`, an integer `G G^T` that is exactly singular because `G` has
  fewer columns than rows, two equal rows, or a row that is an integer combination of others; `near_singular`, such
  a matrix plus, on the diagonal, from `2^-64` to just under `2^-19` times its mean diagonal; `condition`,
  `Q diag(lambda) Q` with a Householder reflection `Q` and a condition from 1 to `2^66.5`, about 1e20, before
  rounding; and `kahan`, `R^T R` with `R` unit upper triangular and entries `-c (0.9 + 0.1 u)` above the diagonal.
  Half of them are scaled by `diag(2^k_i)`, `|k_i| <= 20`. The test writes the matrix of every system that is
  accepted at the limit 0.5 or whose pivots are all positive: 25,151 systems.

Each written system carries the decisions at the limits 0.5, 1, 2, 4, 8, 16, 32, 64 and 128, the computed smallest
ratio, the solution, and the condition numbers `||H||_1 ||H^-1||_1` of the scaled matrix and `||A||_1 ||A^-1||_1`
of the matrix as given, both from the computed inverse. The decisions come from a copy of the factorization
without the limit; the test asserts that its decision, factor and smallest ratio at the limit 1 equal those of the
module, bit for bit, and that the entry point `solver` accepts a system exactly when the limit 1 does and the
scaled condition number is at most 1e10, with the same solution bits.

### Result of the run on 2026-11-19

At the limit 1 the module accepted 190,796 systems of the integer part (refused 5,152 as not positive definite,
3,857 as too ill-conditioned and 195 for another reason, such as a zero diagonal entry where a row of `G` is
zero) and 21,891 of the families part (refused 11,155, 6,871 and 83). `solver` accepted 182,422 and 12,686 of
them. 75,013 systems have an exact reference. `sha256` of the test's output:
`32c7d26be17bbe7b841765246301e36aa2d76a370bc3d5a568a6acee9a500a70`, identical in a debug and a release build.

#### The floor

What each limit does to the systems with an exact reference. "Refused, well solved" counts positive definite
systems that the limit refuses and that the factorization without a limit solved with a scaled error below 1e-2
(below 1e-6 in brackets). "No digit" counts accepted positive definite systems with a scaled error of 1 or more.

| limit | accepted, exactly singular | accepted, exactly indefinite | refused, well solved < 1e-2 (< 1e-6) | accepted, no digit | largest error accepted |
|---|---|---|---|---|---|
| 0.5 | 127 | 71 | 180 (90) | 124 | 3.07e+02 |
| 1 | 79 | 54 | 280 (106) | 122 | 3.07e+02 |
| 2 | 47 | 54 | 430 (129) | 121 | 3.07e+02 |
| 4 | 28 | 54 | 653 (138) | 121 | 3.07e+02 |
| 8 | 19 | 54 | 989 (157) | 121 | 3.07e+02 |
| 16 | 11 | 54 | 1442 (175) | 121 | 3.07e+02 |
| 32 | 7 | 54 | 1954 (187) | 121 | 3.07e+02 |
| 64 | 4 | 54 | 2547 (204) | 121 | 3.07e+02 |
| 128 | 3 | 54 | 3174 (226) | 121 | 3.07e+02 |

At the limit 1 the accepted exactly singular matrices are 65 of the integer part (64 built singular and one
whose square random `G` happened to be singular), 11 `singular` and 3 `near_singular` matrices, where the shift
was lost in rounding. Their computed smallest ratio reached `782 n EPS`. The 54 accepted exactly indefinite
matrices are all `kahan`: rounding the entries of `R^T R` made them indefinite, and their computed smallest
ratios reached `7.0e12 n EPS`. At the limit 0.5, 16 `logistic_3` and one `condition` matrix are added. Of the
122 accepted systems with no correct digit, 121 are `kahan` and one is `condition`. The 280 refused systems that
the factorization without a limit solved to two digits are 110 `logistic_3`, 103 `near_singular`, 45
`condition`, 13 `logistic` and 9 `unweighted`.

Largest and median scaled error of the positive definite systems accepted at the limit 1, by band of the
computed smallest ratio over `n EPS`, with the accepted matrices that are not positive definite:

| band | systems | largest error | median error | error >= 1e-6 | error >= 1e-2 | error >= 1 | exactly singular | exactly indefinite |
|---|---|---|---|---|---|---|---|---|
| [1, 2) | 610 | 1.86e+00 | 2.37e-02 | 587 | 460 | 1 | 32 | 0 |
| [2, 10) | 1094 | 3.60e-01 | 6.48e-03 | 1057 | 393 | 0 | 31 | 0 |
| [10, 100) | 1980 | 9.10e-01 | 9.58e-04 | 1923 | 155 | 0 | 13 | 0 |
| [100, 10^3) | 2379 | 1.85e-01 | 9.90e-05 | 2303 | 60 | 0 | 3 | 0 |
| [10^3, 10^4) | 2709 | 4.49e-03 | 9.89e-06 | 2591 | 0 | 0 | 0 | 0 |
| [10^4, 10^6) | 7223 | 9.08e-03 | 3.06e-07 | 1957 | 0 | 0 | 0 | 0 |
| [10^6, 10^9) | 15592 | 1.16e-04 | 7.95e-10 | 33 | 0 | 0 | 0 | 0 |
| [10^9, 10^12) | 27918 | 5.87e+01 | 1.67e-12 | 4 | 4 | 4 | 0 | 1 |
| [10^12, inf) | 11726 | 3.07e+02 | 2.01e-15 | 1034 | 407 | 117 | 0 | 53 |

Without the `kahan` family the last two bands hold 27,914 and 8,540 systems with largest errors 1.39e-07 and
4.12e-11, and nothing else changes. On the smallest ratio alone, a caller would have to refuse every ratio at or
below `797.9 n EPS` (two digits) or `9.674e8 n EPS` (six digits) without `kahan`, and `9.774e12 n EPS` or
`1.862e13 n EPS` with it, to keep every accepted system of this sweep positive definite with the stated digits.

#### The accuracy test, and the comparison of two tests

`compare_tests.py` compares two tests, each applied after the floor at the limit 1: the ratio test, which refuses
a computed smallest ratio at or below `t n EPS`, and the condition test, which refuses a condition number above
`c` computed from the explicit inverse, on the scaled matrix `H` and on the matrix `A` as given. Its docstring
holds the definitions, fixed before the first run: a wrong answer is an accepted system that is not positive
definite or whose scaled error is at least 1e-6; a well-solved system is positive definite with a scaled error
below 1e-6. The rule: the test that accepts fewer wrong answers while refusing the same number of well-solved
systems or fewer wins, with the condition test at `c = 1e10` and the ratio test at the threshold where it refuses
as many. "Refused, no reference" counts refused systems that were written without their matrix; for the tests
in the first table it equals the floor's, so no refusal escapes the count.

Every part, 75,013 systems with an exact reference, target 1e-6:

| test | accepted | wrong answers | refused, well solved | refused, no reference |
|---|---|---|---|---|
| floor only | 71,364 | 11,622 | 106 | 23,664 |
| condition of `H`, `c = 1e9` | 49,216 | 0 | 10,632 | 23,664 |
| condition of `H`, `c = 1e10` | 53,785 | 1 | 6,064 | 23,664 |
| condition of `H`, `c = 1e11` | 57,807 | 143 | 2,184 | 23,664 |
| condition of `A`, `c = 1e10` | 29,286 | 0 | 30,562 | 93,059 |
| ratio, `t = 1.26e6` (as many refusals as the condition of `H`) | - | 1,121 | 6,064 | - |
| ratio, `t = 9.674e8` | 39,793 | 1,092 | 21,147 | 23,664 |
| ratio, `t = 1.82e13` (as few wrong answers as the condition of `H`) | - | 1 | 52,509 | - |

The condition test on `H` wins in every group where the two differ: every part, the integer part (0 wrong answers
against 18 at 3,376 refusals), the families part (1 against 1,105 at 2,688) and the families part without `kahan`
(1 against 14 at 2,298). On `kahan` alone both reach 0 wrong answers; the condition test refuses 390 well-solved
systems, the ratio test 178 at `t = 1.86e13`. The condition of `A` as given accepts no wrong answer but refuses
30,562 well-solved systems and about 69,000 systems without an exact reference whose scaled condition number is
below 1e5; it refuses a matrix whose rows and columns only differ in size. At the target 1e-2 the condition of `H`
accepts no wrong answer at any `c` from 1e6 to 1e14, and refuses 16,247 well-solved systems at `c = 1e10`.

The one wrong answer at `c = 1e10` is the `logistic_3` system 20972 of order 3: a computed scaled condition of
9.5e9 and a scaled error of 1.15e-6. Largest and median scaled error of the systems the condition test would accept,
by band of the computed condition of `H`:

| band | positive definite | largest error | median error | not positive definite |
|---|---|---|---|---|
| [0, 1e2) | 4827 | 2.59e-15 | 1.5e-16 | 0 |
| [1e2, 1e4) | 2636 | 6.83e-13 | 3.37e-15 | 0 |
| [1e4, 1e6) | 19610 | 8.14e-11 | 6.98e-13 | 0 |
| [1e6, 1e8) | 16614 | 6.33e-09 | 2.24e-11 | 0 |
| [1e8, 1e9) | 5529 | 7.47e-08 | 1.1e-09 | 0 |
| [1e9, 1e10) | 4569 | 1.15e-06 | 1.09e-08 | 0 |
| [1e10, 1e12) | 7527 | 7.27e-05 | 2.91e-07 | 0 |
| [1e12, 1e14) | 5430 | 0.00533 | 2.72e-05 | 0 |
| [1e14, inf) | 4489 | 307 | 0.00317 | 133 |

These numbers hold for this sample only. The bound that holds for every matrix is Demmel's, `phi(n) kappa(H)`,
which at `kappa(H) = 1e10` is 6.7e-5 at order 3 and 2.7e-2 at order 64; `src/cholesky.rs` says what the computed
condition number guarantees and what it does not.
