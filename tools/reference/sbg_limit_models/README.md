# sBG limit models and the exact rule for cohorts with two periods at risk

The answer key `tests/fixtures/sbg_limit_models` and its generator. The derivation is in `DERIVATION.md` beside
this file.

- `generate.py` writes the key: for each cohort the limit models' fits, the kept limit model, the head-rate
  condition, the one-sided derivatives along the paths into common and polarized churn, and the decision of the
  rules, each by two routes that it compares while it writes (its docstring).
- `recheck.py` recomputes the key from its inputs in fractions and 80-digit period sums, sharing no code with
  `generate.py`.
- `sweep.py two` compares the exact rule for cohorts with two periods at risk with a brute-force search of the full
  likelihood; `sweep.py gap` searches the cohorts that the rules leave open for a beta law above common churn.
- `requirements.txt` pins mpmath and numpy (numpy for the binary64 grid evidence and the sweeps).

The unit tests are in `tests/support/sbg_limit_checks.rs`; the crate's repository includes them into
`src/sbg/limits.rs`.

## The bars the tests hold

Stated before any measurement against the key. Each test compares the crate's binary64 result with the key's value
at 50 digits or more.

| Quantity | Bar |
|---|---|
| The fitted parameter of a limit model (the common churn probability, the polarized share) and the shapes `alpha`, `beta` of an interior maximum of the exact rule | relative error at most `1e-15` |
| The total log likelihood of a fitted limit model and of the interior maximum of the exact rule | relative error at most `1e-14`; exactly `0` where the key is `0`, and minus infinity where the key says the model gives the cohort probability zero |
| Every decision: the number of periods with anyone at risk, which limit models give the cohort a positive likelihood, the kept limit model, the decision of the rule (which limit, interior inside or outside the search box `(-12, 12)` in `ln alpha` and `ln beta`, a finite maximum that exists, not identified, or not decided), the sign of each one-sided derivative and the head-rate condition | exact equality |
| The crate's fit, `sbg::fit`, on a cohort whose supremum the rule decides | its total log likelihood is at most the rule's total plus `1e-12 (1 + |total|)` |
| The best mean churn `d_1 / s_0` of a cohort with one period with anyone at risk, which the rule reports as not identified | relative error at most `1e-15` |
| The crate's `sbg::log_likelihood` at the interior maximum of the exact rule | within `1e-12 (1 + |total|)` of the rule's total |
| Every cohort of three counts with `s_0 <= 40` (all of them) | the rule decides it, as a limit model or an interior maximum; the fit's total is at most the rule's total plus `1e-12 (1 + |total|)`; and where the maximum lies inside the box, `sbg::log_likelihood` at it is at least the fit's total less `1e-12 (1 + |total|)` |
| The crate's `sbg::log_likelihood` at a point of the path into a finite limit model, at `1 / (alpha + beta) = 1e-12` for common churn and `alpha + beta = 1e-12` for polarized churn, on cohorts of at most 10 periods | within `1e-6 (1 + |total|)` of the limit model's total |

Derived bounds behind the first two rows (derived here, `u = 2^-53`): a fitted parameter is a ratio of two integer
counts, each rounded once to binary64 and then divided, at most `3u`, about `3.3e-16`, from the exact ratio. A total
is a sum of at most four terms `-a ln(1 + b / a)`, all of one sign, each formed from two rounded counts, one division,
one `ln_1p` and one product; with `ln_1p` within two units in the last place of the exact value (an assumption about
the platform's library, not proven here) each term is within `7u` and the total within `9u`, about `1e-15`. The bars
leave a factor of about three and ten.

The check script `sweep.py` compares the exact rule for cohorts with two periods at risk with a brute-force search of
the full likelihood; its bars: the search's highest total never exceeds the rule's total by more than
`1e-12 (1 + |total|)`, and where the rule names an interior maximum inside the box, the search reaches the rule's total
within `1e-9 (1 + |total|)`.

## Commands

```sh
python3 tools/reference/sbg_limit_models/generate.py generate DIR
python3 tools/reference/sbg_limit_models/generate.py seal DIR
python3 tools/reference/sbg_limit_models/recheck.py tests/fixtures/sbg_limit_models
python3 tools/reference/sbg_limit_models/sweep.py two 20261205 4000
python3 tools/reference/sbg_limit_models/sweep.py gap 20261205 1000
cargo test --release --locked --lib errors_against_the_key -- --ignored --nocapture
```

## Recorded runs, 2026-12-05

Linux x86-64, Python 3.13.18, mpmath 1.4.1, numpy 2.5.3.

`generate.py` wrote the key of 83 cohorts in 60 to 80 seconds with three worker processes; a second run reproduced
`inputs.json` and `expected.json` byte for byte. The decisions: no churn 3, churn at once 4, polarized churn 5,
common churn 16, an interior maximum of a two-period cohort 8 (3 inside the box, 5 outside: 1 with only `ln beta`
outside, 2 with only `ln alpha` outside, 2 with both), a finite maximum that exists 33, not identified 1 (two
counts), not decided 13. On 3 of the 13 cohorts not decided a beta law is higher than common churn (`DERIVATION.md`,
4.6); the generator records that local maximum.

`recheck.py` agreed with every decision of the key, the box flags included; the largest relative differences were
4.5e-40 for a parameter, 4.0e-40 for a total and 4.2e-40 for a derivative.

The crate against the key, release build, printed by the ignored test `errors_against_the_key` (command above):
all 113 fitted parameters, interior shapes and mean churns equal to the key's value rounded to binary64; the largest
relative error of a total `2.5e-16` against the key's value rounded to binary64, as the tests' bars measure it
(common churn of `[100, 80, 40]`), and `2.4e-16` against the key's decimal value (common churn of
`polarized-one-stays`), against the bar `1e-14`.

`sweep.py two 20261205 4000`: 4,000 cohorts with two periods at risk; the rule named common churn 2,566 times,
polarized churn 533, no churn 81 and an interior maximum inside the box 820 (none outside the box in this sample).
The search never exceeded the rule's total by more than `2.9e-16 (1 + |total|)` (bar `1e-12`); at every interior
maximum inside the box it fell short of the rule's total by at most `5.3e-16 (1 + |total|)` (bar `1e-9`), and the
likelihood at the rule's shapes was its total within the bar; no breach. It ran in about 25 minutes with other work
running.

`sweep.py gap 20261205 1000`: of 2,959 cohorts drawn, the rules left 1,000 open; on none did the search find a point
above common churn's total by more than `1e-9 (1 + |total|)`; the largest difference was `3.8e-16 (1 + |total|)`, at
the level of rounding. This sample holds no cohort like the three of the key on which a beta law is higher; it does
not show that common churn is the supremum of the cohorts the rules leave open.

These are observations on these samples.
