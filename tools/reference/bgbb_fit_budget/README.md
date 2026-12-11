# BG/BB fit budget synthetic customer bases

`generate.py` builds and seals the answer key in `tests/fixtures/bgbb_fit_budget`:
six synthetic realistic BG/BB customer bases covering single-cohort and
multi-cohort daily and weekly horizons up to 100,000 customers × 365 periods
and 10,000 customers × 1,095 periods (`n > 1024`), each paired with a 50-digit
maximum likelihood estimate located by one route and re-evaluated by a second under the model
of Fader, Hardie and Shang (2010), Marketing Science 29(6), 1086-1108,
DOI 10.1287/mksc.1100.0580 (including baseline parameters `(1.204, 0.750,
0.657, 2.783)` from Table 4, p. 1093).

## Independent verification routes

- **Route 1** (locates the maximum): 65-digit (`mp.dps = 65`, rounded to 50
  digits) suffix-sum evaluation of Fader, Hardie and Shang (2010), equation (5), with
  Newton–Raphson optimization in log parameters `(ln alpha, ln beta, ln gamma,
  ln delta)` to `||grad||_inf < 1e-25` and negative-definite Hessian.
- **Route 2** (re-evaluates the likelihood at the point Route 1 found): direct
  2D Beta-mixing numerical integration (`mp.quad` in logit coordinates) of the
  `O(1)` geometric-series individual likelihood (equation (3) summed closed
  form) on one sample row per base
  (`rel diff < 1e-25`), plus an independent direct `n - tx` recurrence
  cross-check (without suffix sums) of the total log likelihood at the MLE
  (`rel diff < 1e-45`).

## Commands

```sh
python3 tools/reference/bgbb_fit_budget/generate.py generate tests/fixtures/bgbb_fit_budget
python3 tools/reference/bgbb_fit_budget/generate.py seal tests/fixtures/bgbb_fit_budget
python3 tools/reference/bgbb_fit_budget/validate.py tests/fixtures/bgbb_fit_budget
python3 -O tools/reference/bgbb_fit_budget/validate.py tests/fixtures/bgbb_fit_budget
```

Original code and prose are MIT OR Apache-2.0.
