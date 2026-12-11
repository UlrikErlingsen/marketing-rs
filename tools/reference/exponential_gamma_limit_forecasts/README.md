# Exponential-gamma forecasts at a model limit

`generate.py` writes the answer key in `tests/fixtures/exponential_gamma_limit_forecasts`: the forecasts of the two
limit models of the exponential-gamma fit (no dropout, and common dropout with one rate), as closed forms at 50
digits, each checked against the full model's forecast at two points on the path to its limit model. Its docstring
describes the two routes and the checks; the key's README gives the cases, the counts and the bars of the test. The
script uses Python and mpmath only and never calls the crate.

```sh
python -m pip install -r requirements.txt
python3 -B generate.py generate OUT
python3 -B generate.py seal OUT
```

Neither command replaces an existing file. Copy the README and the licence files of the key into `OUT` before
`seal`, so that the manifest covers them, and compare `inputs.json` and `expected.json` with the files in the key. It
takes about 3 minutes.

## How far a limit forecast lies from the forecast of the search's point

`forecast_measure.rs` (built against a checkout by `build.py CHECKOUT OUTPUT`, as `status_measure.rs` of
`tools/reference/exponential_gamma_fit_status`) fits each base of a `bases.lines` file and prints, per fit, its
status, its kept limit model, `m` (the weighted mean time served) and `T` (the largest time served), and for each of
survival at `m`, `T` and `4T`, retention at `(m, m)` and `(T, T)`, and the expected, median and discounted
(`delta = 0.1 / m`) remaining lifetimes at `0` and `T`, the checked forecast and the free function at the fit's
returned parameters. `distance.py` summarises the fits at a model limit: per limit and forecast, the relative
difference between the two (and the absolute one for survival and retention), and the pairs where one side answers
and the other does not.

```sh
python3 -B tools/reference/exponential_gamma_fit_status/status_sample.py OUT
CARGO_TARGET_DIR=BUILD_DIR python3 tools/reference/exponential_gamma_limit_forecasts/build.py CHECKOUT OUT/measure
OUT/measure < OUT/bases.lines > OUT/forecasts.jsonl
python3 -B tools/reference/exponential_gamma_limit_forecasts/distance.py OUT/forecasts.jsonl
```

Recorded run (Linux x86-64, rustc 1.100.1, Python 3.13.18), on the 2,400 bases of `status_sample.py`: 888 fits at
the common-dropout limit and 289 at the no-dropout limit (and 1,110 interior maxima and 113 box-limited fits, not
measured). At the common-dropout limit the forecasts differ, relative to the limit forecast, by at most `1.9e-6`
(survival at `m`; median `1.7e-7`), `2.3e-5` (survival at `T`), `5.4e-4` (survival at `4T`; absolute at most
`9.4e-6`), `9.8e-5` (retention), `1.1e-2` (expected remaining lifetime; 99th percentile `2.8e-3`, median `3.9e-5`),
`3.8e-3` (median remaining lifetime; 99th percentile `9.6e-4`) and `2.5e-5` (discounted). At the no-dropout limit the
search's point gives survival and retention within `4.2e-10` of one and the discounted lifetime within `3.8e-10` of
`1 / delta`, and, like the limit model, an unbounded mean (`r` is below one) and a refused median (it exceeds the
binary64 range). These are observations on this sample, not bounds.

## The documentation examples

- `half_period.py OUT` writes the three bases `whole_days_0`, `whole_days_1` and `whole_days_2` of the key
  `tests/fixtures/exponential_gamma_limits` (whole days rounded down; 7, 4 and 24 cancellations at `t = 0`) as they
  are and with each cancellation at `t = 0` moved to `t = 0.5`, as `bases.lines` and `bases.jsonl`. Fitted with
  `status_measure.rs` and graded with `status_oracle.py` of `tools/reference/exponential_gamma_fit_status` (copy
  `head.out` to `base.out`): the first two are `BoxLimited` as they are and `InteriorMaximum` at half a day
  (`r = 0.833`, `alpha = 4.16` and `r = 1.09`, `alpha = 7.38`), the third is at the common-dropout limit in both
  (rate `0.1067` and `0.1060` per day); the oracle grades all six right. The test
  `a_same_day_cancellation_at_half_a_day_gives_a_maximum` checks the statuses.
- `two_maxima.py` finds, at 50 digits, the two isolated local maxima of the likelihood of three histories, with
  weights `1`, `45` and `50` (means `-2.5280744646918619914` and `-2.5283867793025488507` per unit weight) and with
  weights that make the two means agree to 17 digits. The test
  `of_two_local_maxima_the_fit_reports_the_higher_one_its_starts_reach` checks the fit's answer on the first.
