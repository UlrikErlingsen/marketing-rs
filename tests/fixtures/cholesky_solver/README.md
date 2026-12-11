# Key of the checked Cholesky solver

This key checks the entry point `solver` of the crate-private module `src/cholesky.rs`: the condition number
that its accuracy test computes, its decision, and the bits of its factor, solution, inverse and condition number.
`tools/reference/cholesky/solver_keys.py` wrote the three JSON files with Python's integers, Python's binary64
arithmetic and mpmath 1.3.0, and never called the crate. The two licence files are copies of those at the
repository root; the key is available under MIT OR Apache-2.0, like the crate.

## Files

- `condition.json`: for each of the 79 cases of `tests/fixtures/cholesky/keys.json` that are positive definite
  in exact arithmetic, the exact condition number `||H||_1 ||H^-1||_1` of `H = D^-1 A D^-1`,
  `D = diag(sqrt(a_jj))`, with 25 significant digits. Route 1 forms the exact inverse of `A` by rational
  elimination and the norms at 60 digits; route 2 is mpmath's LU inverse at 90 digits. They agree to 2.8e-61
  relative; the script stops when they disagree by more than 1e-40.
- `bits.json`: SHA-256 hashes of the factor, the solution, the inverse and the scaled condition number of 512
  random systems, eight of each order from 1 to 64, from the generator `random_spd` of
  `tests/support/cholesky_checks.rs` with the seed in the file. The script computes them by emulating the operation
  order that the module documentation states, in binary64 arithmetic with rounding to nearest and no fused
  multiply-add. The value of each condition number is recorded beside its hash, for reading; the largest is
  1.8e7.
- `manifest.json`: SHA-256 and byte size of the two files above, the SHA-256 of the `keys.json` they were built
  from, and the routes. `SOLVER_MANIFEST_SHA256` in `tests/support/cholesky_checks.rs` pins its hash.

## Tests

- `bits_match_the_recorded_emulation` rebuilds the 512 systems and compares the four hashes of each.
- `conditions_match_the_solver_key` compares the computed condition number of each case with the exact one
  within a tolerance derived in the test from Demmel (1989), Theorem 2.1, for the cases with
  `phi(n) kappa(H) <= 1/2`, and checks the decision of `solver` wherever the tolerance decides it.
- `a_condition_equal_to_the_limit_is_accepted` uses a 3 by 3 matrix whose computed condition number is exactly
  the limit `1e10`, and the next matrix above it.

To rebuild: from `tools/reference/cholesky/`, run `python3 -B solver_keys.py OUT` for a new folder `OUT` outside
the repository and compare its three files with these byte for byte.
