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

## Version 0.4.0 on Linux x86_64

The optimized build used Rust 1.100.0. The comparison used mpmath 1.3.0 at 50 digits.
The table gives rounded maxima over distinct designs that returned a fit. The coefficient
column divides each absolute difference by the corresponding reference standard error.
The last column measures the relative error of the standard error itself.

| Sample | Calls | Distinct designs | Distinct fits | Largest coefficient error (SE) | Largest relative SE error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generated designs | 185 | 185 | 142 | 1.133e-12 | 2.113e-8 |
| Search near refusal | 62 | 59 | 27 | 4.037e-11 | 3.067e-6 |

In the first sample, `year_year2_n10000` produced both maxima. A separate 78-digit decimal
fit starting at zero, using the year centred at 2020 and its square, gave the same rounded
errors after transforming the estimates and covariance back to the original coordinates.
Of the 43 refusals, 41 reported separation and two reported a precision problem.

Let `kappa` be the condition number of the standardized information scaled to a unit
diagonal, `n` the row count and `u = 2^-53`. In the first sample the maximum `kappa` was
about `1.11e7`. The largest ratio of the relative SE error to `(kappa + n) u` was about
18.7. The second sample reached about `8.62e9` among fits. Its largest ratio to `kappa u`
was about 4.26. In both samples the relative SE errors stayed below `0.1 kappa n u`.
These ratios describe the observed designs only.

The search below revisited one design four times. Its inputs and output bits were identical
on all four visits. The 62 rows therefore contain 30 successful calls and 27 distinct fits.
The reference script indexes results by design identifier.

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

The row "Search near refusal" of the table above, and the paragraph on `kappa` below it, give the result of
this search for version 0.4.0.
