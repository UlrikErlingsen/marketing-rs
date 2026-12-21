# Exponential-gamma fit status: the ridge bases and the status measurement

`generate.py` writes `tests/fixtures/exponential_gamma_fit_status`: two synthetic customer bases on which the
exponential-gamma likelihood rises toward the common-dropout limit by less than the fit's search resolves, with the
values of that limit and of the profile likelihood at 60 digits. Its docstring gives the recipe and what it checks;
the key's README says what the test `tests/exponential_gamma_fit_status.rs` checks against it. The script uses Python
and mpmath only and never calls the crate.

```sh
python -m pip install -r requirements.txt
python3 -B generate.py OUT
```

Copy the README and the licence files of the key into `OUT` first, so that the manifest it writes covers them, and
compare `ridge_bases.json` and `manifest.json` with the files in the key. The generator stops when a replay draws
rows whose SHA-256 differs from the recorded one. It takes about 15 seconds.

## The status measurement

The programs that measure how often `exponential_gamma::fit` reports a status that a high-precision oracle
contradicts, and how its fit compares with a fit of the same search that reports no status. Python 3 with numpy and mpmath
(`requirements.txt` names mpmath; numpy 2.5.3 was used); `status_measure.rs` is the only part that calls the crate.

- `status_sample.py OUT`: 2,400 synthetic bases, 300 in each of eight families, each base from its own generator
  `random.Random("20261206-<family>-<index>")`. A base has `n = round(20 * 100^u)` customers (20 to 2,000); each
  customer's rate is gamma with shape `r` and mean `mu`, the lifetime exponential with that rate, the time observed
  uniform on `(0, H]`, and `mu H` log-uniform on `[0.05, 3]`. A: continuous times, `r` log-uniform on `[0.2, 20]`,
  `H` on `[1, 1000]`. B: as A with `r` on `[50, 1e6]`, near one common rate. C: whole days rounded up, `r` on
  `[0.3, 1e4]`, `H` uniform on `[30, 730]` days. D: whole weeks or months of 30.4375 days rounded up, `H` on
  `[60, 1095]`. E: whole days rounded down (cancellations on the first day are at `t = 0`), `r` on `[0.3, 50]`. F:
  whole months rounded down, `H` on `[90, 1095]`. G: `mu H` on `[1e-4, 0.02]`, and every third base with every customer
  active. H: whole days pooled into distinct rows with whole weights, or continuous times with weights uniform on
  `[0.5, 4]`. The draws use the platform's `ln` and `exp`, so the file records the SHA-256 of each base's rows.
- `status_measure.rs` (built against a checkout by `build.py CHECKOUT OUTPUT`): reads `bases.lines` and prints each
  fit's `Debug` form with its time, so it builds against any version of `exponential_gamma::Fit`. `fit_lines.py` reads
  that output.
- `status_oracle.py OUT`: the oracle and the grading (its docstring gives the routes). On the exact shares of the
  weights, with `D` the cancelled share, `D0` the share of cancellations at `t = 0` and `m` the mean time served, it
  computes at 50 digits the common-dropout mean `D (ln D - ln m - 1)`, the mean `W` maximised over `r` at the lower
  wall of the fit's search box (`alpha = m e^-12`), and the highest interior local maximum `M*` found by a profile scan
  over `ln(alpha / m)` and by a 25-start Newton search, each refined at 50 digits. With `eps = 1e-9 (1 + |l|)`:
  without a cancellation the class is `no_cancellation` (expected `AtModelLimit(NoDropout)`); with cancellations at
  one time only, `flat` (expected `AtModelLimit(CommonDropout)`); with `D0 = 0`, `interior` when `M*` exceeds the
  common-dropout mean by more than `eps` (expected `InteriorMaximum` at `M*`), `limit` when no `M*` exists or the
  common-dropout mean exceeds it by more than `eps` (expected `AtModelLimit(CommonDropout)`), and `tie` otherwise
  (either); with `D0 > 0`, the higher of `M*` and the common-dropout mean is expected when it exceeds `W` by more than
  `eps`, `BoxLimited` when `W` exceeds it by more than `eps`, and either within `eps`. A qualified status
  (`InteriorMaximum` or `AtModelLimit`) that the class does not expect, or an `InteriorMaximum` more than `eps` below
  `M*`, is **wrong**; an unqualified status where a qualified one is expected is **lost**.

```sh
python3 -B tools/reference/exponential_gamma_fit_status/status_sample.py OUT
CARGO_TARGET_DIR=BUILD_DIR python3 tools/reference/exponential_gamma_fit_status/build.py CHECKOUT OUT/measure
OUT/measure < OUT/bases.lines > OUT/head.out
CARGO_TARGET_DIR=OTHER_BUILD_DIR python3 tools/reference/exponential_gamma_fit_status/build.py OLD_CHECKOUT OUT/measure_old
OUT/measure_old < OUT/bases.lines > OUT/base.out
python3 -B tools/reference/exponential_gamma_fit_status/status_oracle.py OUT --workers 3
```

Recorded run (Linux x86-64, rustc 1.100.1, Python 3.13.18, numpy 2.5.3, mpmath 1.3.0; 47 minutes for the oracle with
three workers), a fit with the status against a fit of the same search without one: none of the 2,400 bases was refused.
The oracle's classes and the fit's statuses: `interior` 891, all `InteriorMaximum`; `limit` 818, all
`AtModelLimit(CommonDropout)`; `no_cancellation` 289, all `AtModelLimit(NoDropout)`; with `D0 > 0`, 218 interior maxima,
70 common-dropout limits and 113 `BoxLimited`, each with the expected status, and 1 tie reported as `InteriorMaximum`. 0
wrong and 0 lost (a sample is a lower bound on the rate). On the 2,111 bases with a cancellation
both routes of the oracle found the same maxima; the 289 bases without a cancellation are classified before either route
runs. Against the fit without the status: `parameters` and the search's total have the same bits on all 2,400; 1,183 fits
keep a limit model (894 common dropout, whose mean log likelihood per unit weight is higher by 4.9e-11 to 1.09e-6, median
5.4e-8; 289 no dropout, whose mean is 0 and higher than the search's by 3.775e-11 to 3.776e-11); 50 fits that the fit
without the status reports as `converged` are `BoxLimited` (family F, with cancellations at `t = 0`); no fit that it
reports as not converged is `converged` here.
