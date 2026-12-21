# Gamma-gamma means at a model limit

`generate.py` builds the answer key in `tests/fixtures/gamma_gamma_limit_forecasts`: the means of the two limit models
of gamma-gamma at given parameters, and the fits of both limit models on synthetic bases with the means of each at
its fit. Its docstring describes the bases, the two parts and their two routes; the key's README gives the counts and
the tolerances of the tests. It uses mpmath 1.4.1 (BSD-3-Clause) with its Python backend; nothing of it is copied into
the key.

The folder also holds the measurement scripts for gamma-gamma fit status and limit means on an unseen sample:

- `unseen_bases.py`: generates 1,200 synthetic customer bases (200 each across six families: ordinary interior draws,
  small weighted interior draws, common spend rate, subscription plans, heavy-tail fixed prices, and near-boundary
  draws; seed `20261206`) and four timing bases of 100, 1,000, 10,000 and 100,000 rows.
- `study.rs` and `build.py`: compile against a checkout whose gamma-gamma fit reports a status or one whose fit
  reports none, fit every base (`fit` mode) and time `gamma_gamma::fit` in release mode (`time` mode, median of five runs after one warmup).
- `distance.py`: compares the checked means of a fit without a status and of a fit with one, and measures the relative distance between
  limit-model means and search-point means (`population_mean(fit.parameters())` and
  `conditional_mean(fit.parameters(), x, m)`) on every `AtModelLimit` base.
- `oracle.py`: an independent 24-start bounded Nelder-Mead search with 40-digit mpmath Newton polish, Hessian
  eigenvalue verification and 40-digit closed-form limit-model checks on a subset of the unseen sample.

## Recorded run, 2026-12-06

Linux x86_64, rustc 1.100.0, release builds, Python 3.14.4, mpmath 1.4.1 (Python backend). "Before" is a gamma-gamma
fit that reports no status; "after" reports the status. These are observations on the sample generated with seed
`20261206`.

- **Unseen sample (1,200 bases, 63,732 histories):**
  - Statuses: 567 `InteriorMaximum`, 212 `AtModelLimit(CommonSpendRate)`, 421 `AtModelLimit(NoSpendVariation)`.
  - Checked `population_mean` before -> after: 532 answered -> answered at `InteriorMaximum` (exact same bits), 1
    answered -> answered at `AtModelLimit(CommonSpendRate)` (`u0619`, moved by 0.545 relative), 570 refused ->
    answered with a warning (211 `CommonSpendRate`, 359 `NoSpendVariation`), 97 refused -> refused (35 interior and
    62 `NoSpendVariation` with `q <= 1`), 0 answered -> refused.
  - Checked `conditional_mean` before -> after: 33,855 answered -> answered at `InteriorMaximum` (exact same bits),
    76 answered -> answered at `AtModelLimit(CommonSpendRate)` (median 0.503, max 0.927 relative at `u0693`), 29,801
    refused -> answered with a warning (9,861 `CommonSpendRate`, 19,940 `NoSpendVariation`), 0 answered -> refused.
- **Distance between limit-model means and search-point means on `AtModelLimit` bases:**
  - `CommonSpendRate` (212 bases, 9,937 histories): `population_mean` (211 both finite; 1 limit-only where search
    `q <= 1`) median `1.51e-6`, 95th percentile `7.01e-6`, max `0.545` (`u0619`, 1 above `1e-3`); `conditional_mean`
    (9,937 both finite) median `1.73e-5`, 95th percentile `8.46e-5`, max `0.927` (`u0693`, 76 above `1e-3`).
  - `NoSpendVariation` (421 bases, 19,940 histories): `population_mean` (359 both finite, 62 neither with `q <= 1`)
    median `7.56e-7`, 95th percentile `1.33e-5`, max `7.31e-5` (`u0600`, 0 above `1e-3`); `conditional_mean` (19,940
    both finite) median `9.69e-7`, 95th percentile `8.38e-6`, max `8.70e-5` (`u0836`, 0 above `1e-3`).
- **Multi-start high-precision oracle (every 4th base: 300 of 1,200 bases):** 0 of 300 wrong statuses (0 of 44
  `AtModelLimit(CommonSpendRate)`, 0 of 115 `AtModelLimit(NoSpendVariation)`, 0 of 141 `InteriorMaximum`). A sample
  is a lower bound on the wrong-status rate.
- **Release-mode fit time (median of 5 runs after 1 warmup, before -> after):**
  - 100 rows: `10.31 ms` -> `14.25 ms`
  - 1,000 rows: `115.24 ms` -> `128.60 ms`
  - 10,000 rows: `1,131.74 ms` -> `1,135.24 ms`
  - 100,000 rows: `12,356.48 ms` -> `11,641.33 ms`

## Commands

```sh
python3 tools/reference/gamma_gamma_limit_forecasts/generate.py generate DIR
python3 tools/reference/gamma_gamma_limit_forecasts/generate.py seal DIR
python3 tools/reference/gamma_gamma_limit_forecasts/unseen_bases.py study 20261206 STUDY/unseen.tsv
python3 tools/reference/gamma_gamma_limit_forecasts/unseen_bases.py timing 20261206 STUDY/timing.tsv
CARGO_TARGET_DIR=BUILD_BEFORE python3 tools/reference/gamma_gamma_limit_forecasts/build.py CHECKOUT_BEFORE STUDY/before
CARGO_TARGET_DIR=BUILD_AFTER python3 tools/reference/gamma_gamma_limit_forecasts/build.py CHECKOUT_AFTER STUDY/after
STUDY/before fit STUDY/unseen.tsv > STUDY/unseen-before.txt
STUDY/after fit STUDY/unseen.tsv > STUDY/unseen-after.txt
python3 tools/reference/gamma_gamma_limit_forecasts/distance.py STUDY/unseen-before.txt STUDY/unseen-after.txt
python3 tools/reference/gamma_gamma_limit_forecasts/oracle.py STUDY/unseen.tsv STUDY/unseen-after.txt 4
STUDY/before time STUDY/timing.tsv
STUDY/after time STUDY/timing.tsv
```

Original code and prose are MIT OR Apache-2.0.
