# Geometric carryover (adstock) answer keys

Original synthetic inputs and independently computed answers for `marketing::adstock`:
`geometric_adstock`, `adstock_rows` and `adstock_half_life`. No customer data, published example data or
output of the Rust crate supplies a value. The carryover is `A[t] = x[t] + r * A[t-1]` with `A[-1] = 0`, which
equation (1) of D. G. Clarke (1976), "Econometric measurement of the duration of advertising effect on sales",
Journal of Marketing Research 13(4), 345-357, DOI 10.1177/002224377601300404, gives with the lag weights
`b_j = r^j`. The half-life is `ln(1/2) / ln(r)`. The module documentation of `src/adstock.rs` gives the
derivations and the conventions.

`tools/reference/adstock/generate.py` writes every file here except `inputs.tsv`, `README.md` and the two licence
files. It refuses to overwrite without `--overwrite`. `manifest.json` records the Python and mpmath versions, the
mpmath backend, the SHA-256 of the generator and the SHA-256 of every other file. `tests/adstock_keys.rs` reads
every file and checks those hashes. Expected values must not be changed to make a test pass.

## Files

`inputs.tsv` holds synthetic inputs written for these tests. No generator or seed for it is kept. Most rows follow
the rule their name gives: zero, impulse, step, alternating and mixed series, subnormal and very large values,
overflow, long series at retentions near one, invalid inputs and small batches, each over the same grid of
retentions (0, a subnormal, neighbours of 0.5 and 0.95, and others up to 1). The 80 `constructed_*` rows hold
random-looking binary64 values at scales from about 1e-58 to 1e62. They are nobody's data. Every answer for every
row comes from `tools/reference/adstock/generate.py`. `limits.tsv` holds the cases nearest the limits, which the
generator builds from exact operations: powers of two, neighbours of binary64 numbers and correctly rounded
decimal conversion. Both have one case per line with four tab-separated fields: kind (`recurrence`, `half` or `batch`),
name, retention and series. A number is the 16 hexadecimal digits of its binary64 bits. A series separates values
with commas. A batch separates retentions with commas and rows with semicolons. An empty field is an empty list,
so an empty batch series is one row with no periods, and the series `none` is a batch with no rows. `half` lines
have `-` as the series.

`recurrence.tsv` has one line per `recurrence` case: name, status, `two_step`, `lower` and `upper`.
`half_life.tsv` has one line per `half` case: name, status, the binary64 value and the decimal value at 220
significant digits, rounded to 50. `batch.tsv` has one line per `batch` case: name, status and the rows. Value fields are `-`
unless the status is `ok`.

The status names the answer or the refusal that the crate must return:

- `ok`: the values follow.
- `retention`: the retention is not a number from 0 through 1.
- `input`: the series is empty, or an input is a NaN, an infinity or negative.
- `overflow`: a carried value exceeds the largest finite number.
- `infinite_half_life`: the half-life at retention 1.
- `no_rows`: a batch with no rows.
- `shape`: a batch whose number of retentions differs from its number of rows, whose first row is empty, or
  whose rows differ in length.

A batch row that `geometric_adstock` would refuse gives the batch that row's status. Rows are checked in order,
the retention of a row before its inputs, and every row before any arithmetic.

## What each value is and how it is tested

- `two_step` is the two-step binary64 recurrence, bit for bit: the exact product `r * B[t-1]` rounded once to
  binary64, then the exact sum with `x[t]` rounded once, round to nearest even, with gradual underflow. Python's
  `fractions` module gives the exact values and CPython's correctly rounded integer division gives each
  rounding, and every value is also compared with CPython's own float multiply and add. The test requires every
  bit, the sign of zero included.
- `lower` and `upper` give the check within the stated bound of the exact recurrence. The generator
  computes the exact value `A` of the recurrence as a rational number, and the bound
  `E = ((1 + u)^(2n) - 1) * A + k * (1 + u)^(2n) * 2^-1075`, with `u = 2^-53`, `n` the period counted from 1 and
  `k` the number of the first `n` periods whose exact product `r * B[t-1]` is positive and below 2^-1022.
  `lower` is the smallest binary64 number not below `max(0, A - E)` and `upper` the largest not above `A + E`,
  both found by exact comparison, so a binary64 value lies within the bound exactly when it lies from `lower` to
  `upper`. The test requires every returned value to lie there.
- The half-life is computed by two routes that must give the same binary64 number: Python's `decimal` module at
  220 significant digits (checked against 160), and mpmath at 800 bits, whose exact binary value is rounded once
  by integer division. The half-life at retention 0 is 0 by the crate's convention. The key shows the decimal value rounded to 50
  significant digits. The test requires the crate within 4 units in the last place of this value, a tolerance
  chosen for the platform logarithm, and requires the decimal field to round to the binary64 field.
- A batch value is the `two_step` value of its row.

`manifest.json` holds the number of cases of each status and the number of returned values that the bound
check covers.
