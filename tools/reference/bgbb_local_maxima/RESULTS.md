<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# BG/BB fits on realistic data: is there a second, higher maximum?

Results of `check.py` on 196 unweighted customer bases simulated from the BG/BB model (master seed 20261120). Each base was fitted with `bgbb::fit` and searched independently from 64 starts per base. The rules are fixed in the docstring of `check.py`. The two tables below were recorded on 2026-11-20 during development (under an earlier API where `at_bound` was a field on `Fit`); `check.py` and `recorder/` have since been updated to build against the shipped `0.3.0` crate (`fit.converged()` and `fit.diagnostics().bounds`). The simulation, the search and the crate's fits call the platform's mathematical functions, so the two runs differ: 25 of the 196 crate fits differ in their bits, and 3 change `converged` (`a052` converged only on Linux x86_64, `a058` and `c017` only on macOS).

## Linux x86_64

Python 3.14.4, NumPy 2.3.5, SciPy 1.17.1 (the versions in `requirements.txt`), rustc 1.100.0. Per-base rows are in `results-linux.csv`. The last table comes from the evaluation of each base's best end at the edge of the box (stages `eval` and `report`), which was added after the macOS run; it changes no rule.

| group | bases | crate converged | second max, rule 1 by the letter | same, stationary and not beaten by an edge end | edge best | crate at bound | crate converged with a parameter beyond 1e4 or below 1e-4 | flat ridge | largest gap | largest forecast diff (gap >= -1e-8) |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) ordinary | 88 | 84 | 1 | 0 | 17 | 1 | 13 | 0 | 5.184e-04 | 1.000e+00 |
| (b) many non-buyers | 36 | 36 | 0 | 0 | 5 | 0 | 5 | 0 | 2.092e-11 | 1.014e-05 |
| (c) small cohorts | 36 | 31 | 0 | 0 | 17 | 4 | 12 | 0 | 2.785e-12 | 3.243e-06 |
| (d) short histories | 36 | 34 | 0 | 0 | 4 | 2 | 2 | 0 | -9.209e-12 | 1.416e-05 |
| all | 196 | 185 | 1 | 0 | 43 | 7 | 32 | 0 | 5.184e-04 | 1.000e+00 |

Clean subset (crate converged and no parameter beyond 1e4 or below 1e-4):
| group | bases | with an interior end | largest gap | largest forecast diff | largest forecast diff where gap >= -1e-8 |
|---|---|---|---|---|---|
| (a) ordinary | 71 | 71 | -4.547e-13 | 8.575e-05 | 8.575e-05 |
| (b) many non-buyers | 31 | 31 | 2.092e-11 | 1.014e-05 | 1.014e-05 |
| (c) small cohorts | 19 | 19 | 2.785e-12 | 3.243e-06 | 3.243e-06 |
| (d) short histories | 32 | 32 | -9.209e-12 | 1.416e-05 | 1.416e-05 |
| all | 153 | 153 | 2.092e-11 | 8.575e-05 | 8.575e-05 |

One base, `a074` (737 customers, 10 opportunities, 3 distinct histories, 711 customers without a purchase), matches rule 1 by its letter. It is not counted as a second maximum: the crate's fit there is converged far out (alpha 1.6e5, beta 1.5e-5), the higher point of the search inside the box is stationary, and a still higher end runs off to the edge of the parameter box (rule 2). Every forecast at these points is below 1e-17.

Converged fits whose best edge end has a higher log likelihood by the crate's own likelihood: 7

| id | gain in total log likelihood | largest relative forecast difference | relative difference of the base's expected purchases over 52 opportunities |
|---|---|---|---|
| a031 | 3.329e-08 | 3.538e-04 | 9.034e-05 |
| a045 | 3.391e-07 | 2.887e-03 | 2.027e-03 |
| a049 | 3.054e-08 | 4.265e-04 | 2.661e-04 |
| a074 | 1.093e-03 | 1.000e+00 | 1.000e+00 |
| a083 | 3.701e-09 | 4.272e-04 | 4.621e-05 |
| b60_11 | 5.641e-08 | 9.135e-05 | 4.826e-05 |
| c014 | 3.543e-07 | 6.927e-03 | 5.232e-03 |

## macOS

Package versions were not recorded. Per-base rows are in `results.csv`.

| group | bases | crate converged | second max, rule 1 by the letter | same, stationary and not beaten by an edge end | edge best | crate at bound | crate converged with a parameter beyond 1e4 or below 1e-4 | flat ridge | largest gap | largest forecast diff (gap >= -1e-8) |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) ordinary | 88 | 84 | 0 | 0 | 17 | 1 | 13 | 0 | 2.146e-10 | 8.763e-05 |
| (b) many non-buyers | 36 | 36 | 0 | 0 | 5 | 0 | 5 | 0 | -1.023e-11 | 1.013e-05 |
| (c) small cohorts | 36 | 32 | 0 | 0 | 17 | 4 | 13 | 0 | 9.777e-12 | 2.577e-06 |
| (d) short histories | 36 | 34 | 1 | 0 | 4 | 2 | 2 | 0 | 5.963e-01 | 1.000e+00 |
| all | 196 | 186 | 1 | 0 | 43 | 7 | 33 | 0 | 5.963e-01 | 1.000e+00 |

Clean subset (crate converged and no parameter beyond 1e4 or below 1e-4):
| group | bases | with an interior end | largest gap | largest forecast diff | largest forecast diff where gap >= -1e-8 |
|---|---|---|---|---|---|
| (a) ordinary | 71 | 71 | 2.146e-10 | 8.763e-05 | 8.763e-05 |
| (b) many non-buyers | 31 | 31 | -1.023e-11 | 1.013e-05 | 1.013e-05 |
| (c) small cohorts | 19 | 19 | 9.777e-12 | 2.577e-06 | 2.577e-06 |
| (d) short histories | 32 | 32 | 5.093e-11 | 1.415e-05 | 1.415e-05 |
| all | 153 | 153 | 2.146e-10 | 8.763e-05 | 8.763e-05 |

One base, `d034` (1,274 customers, 4 opportunities, 95% non-buyers), matches rule 1 by its letter. It is not a second maximum: the crate reports `converged = false` at a bound there, the higher point of the search is not stationary, and a still higher end runs off to the edge of the parameter box. Per-base rows are in `results.csv`.
