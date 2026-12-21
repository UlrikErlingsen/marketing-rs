# The status of an sBG fit: rules, sample and bars

<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->

This folder holds the programs that measure the status that `sbg::fit` reports: a generator of simulated cohorts, a
study program that fits them, a comparison of two runs of it, and an independent check of each status at high
precision. The rules and bars below were written before any measurement against them.

## The decision procedure that is measured

The search of the fit is unchanged: the same four starts, the box `(-12, 12)` in `ln alpha` and `ln beta`, the same
stopping rule. Its point and its total log likelihood `t_s` are returned as they are. Write `s_0` for the cohort size
and `m(t) = 1e-10 (s_0 + |t|)` for the search's stopping tolerance, `1e-10 (1 + |c|)` on a mean cost `c`, on the scale
of a total `t`. The status is decided in this order.

1. The exact rules of the limit models (`src/sbg/limits.rs`, derived in `tools/reference/sbg_limit_models`), from
   the counts alone:
   - a limit model is the highest point: `AtModelLimit` with that limit, and the fit keeps that limit model; no
     comparison of totals, because the rules decide it in integers;
   - exactly two periods with anyone at risk and the maximum at finite shapes inside the box: `InteriorMaximum` when
     the search met its stopping rule and `|t_s - t*| <= m(t*)`, with `t*` the exact maximum's total; otherwise the
     screen of step 3;
   - exactly two periods with anyone at risk and the maximum outside the box: `BoxLimited`;
   - a finite maximum exists: step 3;
   - one period with anyone at risk (`NotIdentified`) cannot reach the fit, which needs three counts.
2. Where the rules do not decide: every limit model that gives the cohort a positive likelihood is fitted in closed
   form, and the one with the highest total `t_l` (fewer parameters, then the order no churn, common, polarized,
   churn at once, on equal totals) is kept when `t_l > t_s`, strictly. A limit model nested in it (no churn or churn
   at once inside common or polarized churn) whose total is at least `t_l - m(t_l)` and strictly above `t_s` is kept
   in its place (the tie rule of the BG/NBD fit). A kept model gives `AtModelLimit`.
3. The Newton screen and the wall test of the crate's shared screen, at the search's point with the tolerance
   `1e-10 (1 + |c|)` on the search's mean cost `c`: `InteriorMaximum` when the search met its stopping rule and the
   screen passes; `BoxLimited` when the wall test passes; otherwise `Stalled` with `SolverExhausted` when the search
   did not meet its stopping rule, `UnstableScore` when the screen meets a score or Hessian entry that is not finite or
   a matrix that the crate's Cholesky solver refuses (`NotFinite`, `Unreliable`), and `Nonstationary` otherwise
   (`Indefinite`, `Moves`).

`converged` is true exactly at `InteriorMaximum`; a covariance (from finite differences, formed as in the "before"
fit of the run below) is formed only there; `log_likelihood` is the kept limit model's total when the fit keeps one,
and `t_s` otherwise.

## The sample

`generate.py cohorts SEED COUNT OUT` draws `COUNT` cohorts with numpy's `default_rng(SEED)`, one third of each
family, in a fixed order:

- the unit: monthly with probability 2/3, with `n` observed periods uniform on 3 to 120; otherwise yearly, with `n`
  uniform on 3 to 20;
- the cohort size `s_0`: `10^u` rounded down, `u` uniform on `[1, 6]`, so 10 to 1,000,000 customers;
- the churn pattern, as churn probabilities `theta` per customer and renewal:
  - `beta` (falling hazard): `theta ~ Beta(m k, (1 - m) k)`, with the mean `m` log-uniform on `[0.01, 0.15]` monthly
    and `[0.05, 0.5]` yearly and the concentration `k` log-uniform on `[0.3, 3000]`, from strong to weak
    heterogeneity;
  - `flat` (flat hazard): `theta = m` for every customer, `m` as above;
  - `mixture` (two segments): a share `w` uniform on `[0.1, 0.9]` with churn `p_1`, the rest with `p_2`, both
    log-uniform on `[0.005, 0.3]` monthly and `[0.02, 0.8]` yearly;
- each customer's lifetime is geometric in `theta` (the renewal at which the customer leaves), and `s_t` counts the
  customers whose lifetime exceeds `t`, for `t = 0, ..., n`.

The run recorded below uses `SEED = 20261205` and `COUNT = 3000`.

A second sample aims at the cohorts where the shared screen can refuse an interior maximum, those whose customers
differ little in their churn: `generate.py weak SEED COUNT OUT` draws `COUNT` cohorts of the `beta` family only, with
the unit and `n` as above, `s_0 = 10^u` with `u` uniform on `[4, 6]` (10,000 to 1,000,000 customers) and the
concentration `k` log-uniform on `[100, 100000]`. It is not a sample of realistic cohorts as a whole; its counts are
reported apart. The run recorded below uses `SEED = 20261207` and `COUNT = 1000`. `generate.py timing OUT` writes the cohorts of the
timing: for each of 100, 1,000, 10,000 and 100,000 periods, one cohort of each family with 1,000,000 customers, seed
20261206.

## What is counted, and the bars

- **Before and after.** `status_study.rs` fits every cohort and prints the fit; it builds against a checkout with each
  of the two fits (`build.py`), and `compare.py` counts, cohort by cohort, the status before (the "before" fit has
  none; `compare.py` names it `converged`, `not converged`) against the status after, the fits whose
  `converged`, covariance, parameters or `log_likelihood` changed, and how much. The search's point and its total must
  keep their bits on every cohort (the search is unchanged): any difference is a failure.
- **The independent check of a status.** `oracle.py` recomputes, at 60 digits with mpmath, the score and Hessian of
  the mean log likelihood in `(ln alpha, ln beta)` at the search's point, by a route that shares no formula with the
  crate: the likelihood written with beta functions and differentiated through digamma and trigamma functions. It
  then applies the Newton screen in exact arithmetic (no condition limit): minus the Hessian positive definite, the
  Newton point strictly inside the box, the predicted gain in `[0, tau]` with `tau = 1e-10 (1 + |c|)`. From the point
  it also runs Newton's method at 60 digits to a stationary point, to see whether a maximum inside the box lies
  there.
- **The shared-screen count.** A fit counts as lost to the shared screen when its status is not `InteriorMaximum`, the
  exact rules did not decide it, the crate's screen returned `Unreliable` (status `Stalled(UnstableScore)`, the search
  having met its stopping rule), and the exact screen of `oracle.py` passes at the same point; the Newton iteration
  then names the maximum it reaches. The count is reported with its sample and the smallest such cohort (fewest
  customers, then fewest periods).
- **Agreement of the screen.** For every fit decided by the screen, the crate's verdict (`InteriorMaximum` or not)
  against the exact screen's. Every `InteriorMaximum` that the exact screen rejects is a wrong status and is reported
  with its cohort; there is no allowance for it.
- **Fit time.** Release builds, the two fits built side by side, each fit timed as the median of five runs on the
  cohorts of `generate.py timing`. Cohorts of 100,000 periods must be refused by both fits, by the limit of 10,000
  periods, before any search. The machine is shared, so the times are observations, not
  bars.

Every count is an observation on this sample, not a property of every cohort.

## Commands

```sh
python3 generate.py cohorts 20261205 3000 cohorts.tsv
python3 generate.py weak 20261207 1000 weak.tsv
python3 generate.py timing timing.tsv
CARGO_TARGET_DIR=DIR_BEFORE python3 build.py CHECKOUT_BEFORE study-before
CARGO_TARGET_DIR=DIR_AFTER python3 build.py CHECKOUT_AFTER study-after
./study-before cohorts.tsv 1 > before.out
./study-after cohorts.tsv 1 > after.out
python3 compare.py before.out after.out
python3 oracle.py cohorts.tsv after.out 2
./study-before timing.tsv 5; ./study-after timing.tsv 5
```

## Recorded run, 2026-12-05

Linux x86-64, rustc 1.100.1, release builds, Python 3.13 with numpy 2.5.3 and mpmath 1.4.1. "Before" is an sBG fit
with the same search and no status: it reports `converged`, forms a covariance from finite differences and refuses
more than 10,000 observed periods. "After" decides the status by the rules above.

The 3,000 cohorts of seed 20261205:

| Before | After | Fits |
|---|---|---|
| `converged` | `InteriorMaximum` | 2,207 |
| `not converged` | `AtModelLimit(CommonDropout)` | 784 |
| `not converged` | `AtModelLimit(NoDropout)` | 4 |
| `not converged` | `AtModelLimit(PolarizedDropout)` | 3 |
| `not converged` | `Stalled(Nonstationary)` | 2 |

The search's point and its total kept their bits on every cohort, and so did every covariance; `converged` changed on
none. The kept total was higher on the 791 limit fits, by 1.81e-9 to 0.174, and by more than 1e-3 on 291.
`oracle.py` checked the 2,209 fits that are not `AtModelLimit`: on each of the 2,207 `InteriorMaximum` fits the exact
screen passes and Newton's method from the point reaches a maximum inside the box; on the 2 `Stalled(Nonstationary)`
fits (c01246, c01678; 48,010 and 46,198 customers, 86 and 85 monthly periods, one churn probability for everyone)
the exact screen also finds a step that moves, and the maximum lies beyond the upper wall of `ln beta`, at 12.87 and
13.76. Lost to the shared screen: 0 of 3,000.

The 1,000 cohorts of weak heterogeneity of seed 20261207:

| Before | After | Fits |
|---|---|---|
| `converged` | `InteriorMaximum` | 778 |
| `not converged` | `AtModelLimit(CommonDropout)` | 220 |
| `converged` | `Stalled(UnstableScore)` | 1 |
| `not converged` | `Stalled(Nonstationary)` | 1 |

The search's point, its total and every covariance kept their bits; `converged` changed from true to false on 1 fit,
which lost its covariance. The kept total was higher on the 220 limit fits, by 3.73e-6 to 0.17. `oracle.py`: every
`InteriorMaximum` passes the exact screen and Newton's method reaches a maximum inside the box; the
`Stalled(Nonstationary)` fit (w00919, 360,106 customers, 68 monthly periods) has its maximum beyond the upper wall of
`ln beta`, at 12.82. Lost to the shared screen: 1 of 1,000, w00642, the cohort
`[18272, 11413, 7164, 4496, 2796, 1735, 1089, 677, 415, 256, 163, 113]` (11 yearly periods, drawn with a
concentration of about 48,900): the exact screen passes at its point, Newton's method moves the point by 2.9e-4 in the
log parameters and the total by 2.4e-13, and the scaled condition number of minus the Hessian is 1.19e10, above the
limit `1e10` of the crate's Cholesky solver.

Fit time, median of five runs of each fit, two rounds with the two programs alternating, other work running (load
average 6 to 10 on four cores), in milliseconds:

| Periods | Family | Before | After |
|---|---|---|---|
| 100 | beta | 9.9, 8.5 | 12.4, 10.5 |
| 100 | flat | 17.1, 15.0 | 15.0, 20.0 |
| 100 | mixture | 14.7, 12.6 | 13.8, 19.9 |
| 1,000 | beta | 105.8, 105.0 | 106.4, 111.4 |
| 1,000 | flat | 26.3, 26.8 | 27.1, 28.2 |
| 1,000 | mixture | 123.7, 96.4 | 95.0, 121.4 |
| 10,000 | beta | 983, 1,142 | 993, 1,153 |
| 10,000 | flat | 162, 181 | 165, 181 |
| 10,000 | mixture | 195, 242 | 196, 208 |

The cohorts of 100,000 periods were refused before and after with "sBG likelihood exceeds 10000 observed periods.",
in 30 to 50 microseconds. The differences lie within the spread between rounds.

These are observations on these samples.
