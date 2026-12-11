# Logistic designs and their 50-digit fits

These scripts measure how close the crate's logistic fits come to the exact maximum-likelihood fit of the same
data. They use Python 3.13 and mpmath 1.3.0 only, and never call the crate; the crate's fits come from one
ignored test.

- `designs.py` writes 185 designs from fixed seeds: correlated predictors, rare levels, columns of very
  different sizes, Unix timestamps in seconds and milliseconds, order ids, day numbers, polynomials in age,
  income and year, strong effects, complete and quasi separation, one-row dummies, rare flags and many levels, at
  200, 1,000 and 10,000 rows, and four designs of 5,000 and 20,000 rows.
- The ignored test `record_logistic_designs` of `tests/logistic_designs.rs` fits every design with the crate and
  writes the prepared designs and the bits of every coefficient and standard error.
- `reference.py` fits every answered design at 50 digits (Newton steps until a step is below 1e-40 relative)
  and prints the error of each coefficient in standard errors and of each standard error relative.

Run from this folder, with every output and the build outside the repository:

```sh
python -m pip install -r requirements.txt
OUT="$(mktemp -d)"
python3 -B designs.py > "$OUT/designs.txt"
LOGISTIC_DESIGNS="$OUT/designs.txt" LOGISTIC_EXPORT="$OUT/export.jsonl" LOGISTIC_RECORD="$OUT/record.jsonl" \
  CARGO_TARGET_DIR="$HOME/cargo-target/logistic-designs" \
  cargo test --release --locked --test logistic_designs -- --ignored
python3 -B reference.py "$OUT/export.jsonl" "$OUT/record.jsonl" "$OUT/record.jsonl" --all --condition
```

## Result

On the run of 2026-11-24 on Linux x86_64, 142 of the 185 designs answer. Every coefficient is within 2.2e-12
standard errors (3.4e-12 on macOS arm64) of the 50-digit fit (two predictors with correlation 0.999999 on 10,000 rows), and every standard
error within 2.6e-9 relative (a year beside its square on 200 rows). The largest condition number of the
standardised information scaled to a unit diagonal is 1.1e7, for that year beside its square. With `kappa` that
condition number, `n` the rows and `u = 2^-53`, the largest ratio of the error of a standard error to
`(kappa + n) u` is 5.8 (two predictors correlated 0.9999 on 10,000 rows); this ratio holds for this sample only. Of
the 43 refusals, 41 get the separation message: rare levels with one outcome only, complete and quasi separation
and one-row dummies. The other 2 are a flag that is 0 on every row of 200 and 1,000 rows, which is collinear with
the intercept; they get the solver's message. These numbers hold for this sample only.

## The designs at the edge of the solver's refusal

The ignored test `record_the_refusal_edge` of `tests/solver_refusals.rs` writes the 62 designs that the bisection
of `where_the_refusal_starts` fits (two predictors on 1,000 rows, correlations from `1 - 1e-6` to about
`1 - 2.06e-10`) in the same format:

```sh
LOGISTIC_EXPORT="$OUT/edge-export.jsonl" LOGISTIC_RECORD="$OUT/edge-record.jsonl" \
  CARGO_TARGET_DIR="$HOME/cargo-target/logistic-designs" \
  cargo test --release --locked --test solver_refusals -- --ignored record_the_refusal_edge
python3 -B reference.py "$OUT/edge-export.jsonl" "$OUT/edge-record.jsonl" "$OUT/edge-record.jsonl" --all --condition
```

On the run of 2026-11-24 the fit answers 27. Every coefficient is within 4.0e-11 standard errors. 26 have a
condition number from 1.8e9 to 8.6e9, and their standard errors are within 4.9e-6 relative, within
`5.2 kappa u`: near the refusal the error of a standard error is the rounding that the conditioning magnifies.
These numbers hold for this sample only.
