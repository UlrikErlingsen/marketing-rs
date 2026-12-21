# sBG forecasts at a model limit: rules and bars

<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->

This folder holds the generator of the answer key in `tests/fixtures/sbg_limit_forecasts` and the programs that
measure the checked forecasts of an sBG fit at a model limit. The rules and the bars below were written before any
measurement against them.

Model: Peter S. Fader and Bruce G. S. Hardie (2007), "How to Project Customer Retention", *Journal of Interactive
Marketing* 21(1), 76-90, <https://doi.org/10.1002/dir.20074> (read in the authors' May 2006 working paper). Each customer leaves at each renewal with a constant
probability `theta`, and `theta` has a beta law with shapes `alpha` and `beta`. The survivor function `S(t)`, the
retention rate `r(t) = S(t) / S(t - 1)`, the duration `T` (counting the initial period, so `T = 1` is a departure at
the first renewal), the discounted lifetime (timing case (i)) and the discounted residual lifetime before renewal `n`
(timing case (iii)) are those of the functions of `marketing::sbg` with the same names.

## What a checked forecast returns

The checked forecasts of `sbg::Fit` are `survival`, `retention`, `expected_lifetime`, `duration_probability`,
`discounted_lifetime`, `discounted_remaining` and `discounted_series`. Each returns the value with a warning,
`Option<ModelLimit>`:

- `InteriorMaximum` (with `converged` true and a finite total): the free function at `Fit::parameters`, with the same
  bits and the same errors as before, and no warning.
- `AtModelLimit(limit)` (with `converged` false, a finite total, and `Fit::limit_model` a model of that `limit`): the
  forecast of the kept limit model from its own parameter, and the warning `Some(limit)`. A fit whose `limit_model` is
  absent or names another limit refuses.
- `BoxLimited`, `NotIdentified` and every `Stalled`: a refusal with the message of version 0.2.2, "The model fit
  failed or reached a parameter bound; no forecast is available.".

## The forecasts of the four limit models (derived here)

A limit model is a law of `theta` that is a limit of beta laws. For a law `G` of `theta`,
`S(t) = E[(1 - theta)^t]`, `P(T = t) = E[theta (1 - theta)^(t - 1)]`, case (i) is `E[(1 + d) / (d + theta)]` and
case (iii) before renewal `n` is `E[(1 - theta)^n (1 + d) / (d + theta)] / S(n - 1)`, from the sum of a geometric
series for a known `theta` (Fader and Hardie 2010, "Customer-Base Valuation in a Contractual Setting: The Perils of
Ignoring Heterogeneity", *Marketing Science* 29(1), 85-93, technical appendix, equation (B1) for case (i); the other
case is derived here in the same way). With `d = 0` the two are `E[T]` and the expected remaining renewals.

| Limit model | `S(t)`, `t >= 1` | `r(t)` | `E[T]` | `P(T = t)` | Case (i) | Case (iii), renewal `n` |
|---|---|---|---|---|---|---|
| `Common { p }`: `theta = p` | `(1 - p)^t` | `1 - p` | `1 / p` | `p (1 - p)^(t - 1)` | `(1 + d) / (d + p)` | `(1 - p)(1 + d) / (d + p)` |
| `Never`: `theta = 0` | `1` | `1` | unbounded | `0` | `(1 + d) / d` | `(1 + d) / d` |
| `Polarized { share: m }`: `theta = 1` with probability `m`, else `0` | `1 - m` | `1 - m` at `t = 1`, `1` after | unbounded | `m` at `t = 1`, `0` after | `1 + (1 - m) / d` | `(1 - m)(1 + d) / d` at `n = 1`, `(1 + d) / d` after |
| `Immediate`: `theta = 1` | `0` | `0` at `t = 1`; refused after | refused | `1` at `t = 1`, `0` after | `1` for `d > 0`; refused at `d = 0` | `0` at `n = 1` for `d > 0`; refused at `d = 0` and for `n >= 2` |

`S(0) = 1` for every model. An unbounded `E[T]` is `None`, as `sbg::expected_lifetime` answers for `alpha <= 1`. A
case (i) or (iii) value at `d = 0` that is unbounded (no churn, polarized churn) is refused, as `sbg::discounted_series`
refuses `d = 0` for `alpha <= 1`.

Every entry that is not refused is the limit of the full model's forecast along every path of beta laws into the model
(derived here): `S(t)`, `P(T = t)` and the discounted values for `d > 0` are means of bounded continuous functions of
`theta`, so they converge with the law; `r(t)` and case (iii) divide by `S(t - 1)` or `S(n - 1)`, which converges to a
positive number except under churn at once; `E[T] = E[1 / theta]` tends to `1 / p` along the paths into common churn,
where `alpha` and `beta` grow without bound with `alpha / (alpha + beta) -> p`, and grows without bound toward no churn
and toward polarized churn: toward no churn `E[theta]` tends to 0 and `E[1 / theta] >= 1 / E[theta]` (`1 / theta` is
convex); toward polarized churn with share `m` the mass below any `eps > 0` tends to at least `1 - m` (the law
converges weakly, and `[0, eps)` is open in `[0, 1]`), so that `E[1 / theta]` is at least about `(1 - m) / eps` for
every `eps`. A beta law close to one of these limits can still have a finite `E[T]`: `Beta(2, 10^40)` is close to no
churn, with `E[T]` about `10^40`. The refusals under churn at once are the cases without such a limit: after the
first renewal nobody is left at risk, and the full model's `r(t)` for `t >= 2` tends to `(t - 1) / (alpha + t - 1)`
along `beta -> 0`, which depends on `alpha`, as does case (iii) for `n >= 2`; and `E[T] = (alpha + beta - 1) /
(alpha - 1)` takes every value from 1 to infinity along paths into churn at once (infinite for `alpha <= 1` at every
`beta`, and `1 + beta / (alpha - 1)` otherwise), as does the undiscounted case (iii) at `n = 1`, `beta / (alpha - 1)`,
from 0. A cohort that gives this limit, everyone leaving at the first renewal, does not fix `alpha`.

Exact zeros and ones of a limit model (the zeros of `S`, `r` and `P(T = t)` above, and the values `0` and `1` of the
discounted cases under churn at once) are returned as they are. A value formed in floating point is refused, as by
`sbg::survival`, when it is zero or a subnormal number that cannot be resolved within a relative error of `2e-12`; at
a limit this applies to `(1 - p)^t` and `p (1 - p)^(t - 1)` of common churn. A value that is not finite is refused.
A parameter outside `(0, 1)` (or not a number) is refused; `sbg::fit` can return `p = 1` only on a cohort of more
than `2^53` customers, such as `[u64::MAX, 1, 0]`, where `D / X = 1 - 2^-64` rounds to 1. The argument checks of
the free functions (a period or renewal of zero, a negative or nonfinite discount, a tolerance outside `(0, 0.001]`,
a term cap outside `1..=1,000,000`) keep their order and their messages.

`discounted_series` at a limit answers with the closed form above, `series_terms` 0 and `remaining_upper_bound` 0,
and refuses when its relative tolerance is below `2^-50`, the bound below being at most `6 u` for every closed form
of the discounted cases.

## How each value is formed, and the bars

`u = 2^-53`. Assumed: binary64 arithmetic with rounding to nearest, and the platform's `ln_1p` and `exp` within four
machine epsilons (`8 u`) relative, as in the BG/NBD documentation. Each bar is the relative error of the crate's value
against the exact value of the limit model at the binary64 parameter and discount, derived here by counting the
roundings:

| Value | Formed as | Bar |
|---|---|---|
| `(1 - p)^t` | `exp(t * ln_1p(-p))` | `16 u (1 + abs(t ln(1 - p)))` |
| `p (1 - p)^(t - 1)` | `p * exp((t - 1) * ln_1p(-p))` | `17 u (1 + abs((t - 1) ln(1 - p)))` |
| `1 - p`, `1 - m` | one subtraction | `2 u` |
| `1 / p` | one division | `2 u` |
| `(1 + d) / (d + p)` | three roundings | `4 u` |
| `(1 - p)(1 + d) / (d + p)` | five roundings | `6 u` |
| `(1 + d) / d` | two roundings | `3 u` |
| `1 + (1 - m) / d` | three roundings of positive terms | `4 u` |
| `(1 - m)(1 + d) / d` | four roundings | `5 u` |
| exact `0`, `1`, `m` | no rounding | equal bits |

Where the exact value is below `2^-1022`, the bar adds `4 * 2^-1074` absolutely. The key's test applies these bars
case by case, and requires every refusal of the table and of the argument checks with its message. A value that the
key places below `2^-1022` may be refused by the resolution rule; one at or above `2^-1022` must answer.

## The answer key and its two routes

`generate.py` writes every case at 60 significant digits from the binary64 inputs:

- route one: the closed forms of the table, in mpmath;
- route two: the full model's own formulas, at a beta law on the path into the limit model, with mpmath:
  `S(t) = B(alpha, beta + t) / B(alpha, beta)` from log-gamma functions at 220 digits, `r(t) = (beta + t - 1) /
  (alpha + beta + t - 1)`, `P(T = t) = S(t - 1) alpha / (alpha + beta + t - 1)`, `E[T] = (alpha + beta - 1) /
  (alpha - 1)` (unbounded for `alpha <= 1`), and for the discounted cases the series whose closed forms are (B2) and
  (B8) of the technical appendix of Fader and Hardie (2010), summed term by term at 70 digits until a geometric
  bound on the rest is below `10^-45` of the sum (at `d = 0`, `(alpha + beta - 1) / (alpha - 1)` and
  `(beta + n - 1) / (alpha - 1)`, unbounded for `alpha <= 1`), at `alpha = p c, beta = (1 - p) c` (common churn),
  `alpha = m / c, beta = (1 - m) / c` (polarized churn), `alpha = 1 / c, beta = 1` (no churn) and
  `alpha = 1, beta = 1 / c` (churn at once), with `c = 10^80`. Where the sum would need too many terms (a discount
  below `10^-3`), route two is the mean over the limit model's atoms of the known-`theta` value (B1) instead.

The two routes must agree within `10^-40` relative, or absolutely where the value is `0`. For every refusal under
churn at once that no limit allows, the generator shows that the full model has no limit there: at two paths into
churn at once (`alpha = 1/2` and `alpha = 10^6`, `beta = 10^-80`) it gives values that differ by more than `10^-6`
relative, or one bounded and one not (for case (iii) at a renewal `n >= 2`, the retention `r(n)` and, for a discount
of at least `10^-3`, the sum itself).

Cases: common churn with `p` from `5e-24` (the smallest `D / X` a fit can return is about `1 / (10^4 2^64)`) through
`0.01`, `0.05`, `0.25`, `0.5`, `0.9`, `0.99` to `1 - 2^-40`; polarized churn with `m` from `1e-9` to `1 - 2^-50`; no
churn; churn at once. Periods 0 to 3, the monthly horizons 12, 24, 36, 60 and 120, the yearly horizons 5, 10, 20 and
30, and the long horizons 1,000, 10,000, 1,000,000, 10^9 and `u32::MAX`, the largest period the functions accept.
Discounts 0, `10^-12`, `10^-3`, `0.0079741404` (10% a year in monthly periods), `0.01`, `0.1`, `1`, `10^-300` and
`5e-324`, with case (iii) at renewals 1, 2, 3, 12, 120 and `u32::MAX`; the argument checks of `discounted_series`
in their order, and tolerances at and just below `2^-50`. Invalid parameters: `p` and `m` equal to 0, 1, `-0.5`,
`1.5`, not a number and infinity.

## The study of fitted cohorts

`forecast_study.rs` fits every cohort of a study input (the output of `tools/reference/sbg_fit_status/generate.py`)
and prints twelve checked forecasts of each fit as `{:?}` prints them, so that the same program builds against the
library before and after the change of the type that they return; with `time` and cohort ids it times four checked
forecasts of those fits instead. `build.py` compiles it against one checkout, and `compare.py` compares two of its
outputs forecast by forecast: a fit's status must not change, and an answer without a warning must keep its value.

```sh
python3 tools/reference/sbg_fit_status/generate.py cohorts 20261205 3000 STUDY/cohorts.tsv
CARGO_TARGET_DIR=BUILD python3 tools/reference/sbg_limit_forecasts/build.py CHECKOUT_BEFORE STUDY/before
CARGO_TARGET_DIR=BUILD python3 tools/reference/sbg_limit_forecasts/build.py CHECKOUT_AFTER STUDY/after
STUDY/before STUDY/cohorts.tsv > STUDY/before.out
STUDY/after STUDY/cohorts.tsv > STUDY/after.out
python3 tools/reference/sbg_limit_forecasts/compare.py STUDY/before.out STUDY/after.out
STUDY/before STUDY/cohorts.tsv time c00000 c00001 c00002 c00003 c00005 c00007 c00281 c00828 c01246 c02367
STUDY/after STUDY/cohorts.tsv time c00000 c00001 c00002 c00003 c00005 c00007 c00281 c00828 c01246 c02367
```

## Recorded run, 2026-12-05

Linux x86-64, rustc 1.100.1, release builds. "Before" is a set of checked forecasts that refuse every fit at a
model limit; "after" answers from the kept limit model with a warning. The 3,000 cohorts of seed 20261205, twelve
forecasts each (survival at periods 1, 12 and 120, retention at 1, 2 and 12, the expected lifetime, the duration
probability at 1 and 12, the discounted lifetime at `d = 0.01`, the residual value at `d = 0.01` before renewal 12, and
`discounted_series(0.01, Some(3), 1e-12, 100000)`):

| Before -> after | Forecasts |
|---|---|
| answer -> the same value, no warning (2,207 `InteriorMaximum` fits) | 26,484 |
| refusal -> answer, warning `CommonDropout` | 9,408 |
| refusal -> answer, warning `NoDropout` | 48 |
| refusal -> answer, warning `PolarizedDropout` | 36 |
| refusal in both (2 `Stalled(Nonstationary)` fits) | 24 |
| answer -> refusal | 0 |

Every status kept its value; the forecasts that "before" refuses and "after" answers belong to the 791 fits at a
model limit.

Times of a checked forecast (`time` mode, median of five runs, two rounds with the two programs alternating, other
work running), in nanoseconds per call, before and after:

| Fits | `survival(12)` | `retention(12)` | `expected_lifetime` | `discounted_lifetime(0.01)` |
|---|---|---|---|---|
| `CommonDropout` (c00000, c00005, c00007) | 1.5 to 2.0, 14.5 to 22.0 | 1.8 to 2.5, 4.0 to 4.2 | 1.8 to 2.2, 2.8 to 3.0 | 1.8 to 2.2, 7.2 to 7.5 |
| `PolarizedDropout`, `NoDropout` (c00281, c02367, c00828) | 1.4 to 1.5, 3.8 to 4.5 | 1.7 to 1.8, 3.1 to 3.9 | 1.7 to 1.8, 2.3 to 2.4 | 1.7 to 1.8, 7.2 to 8.0 |
| `Stalled(Nonstationary)` (c01246) | 1.4 to 1.5, 2.1 to 2.3 | 1.7 to 1.8, 1.7 to 1.8 | 1.7 to 1.8, 1.7 to 1.8 | 1.7 to 1.8, 1.9 to 2.0 |
| `InteriorMaximum` (c00001, c00002, c00003) | 139.5 to 299.1, 139.0 to 147.4 | 12.0 to 25.0, 11.7 to 12.9 | 4.8 to 16.0, 4.7 to 8.2 | 2.43 to 4.19 ms, 2.53 to 4.41 ms |

Before, a forecast of a fit at a limit refuses in about 2 ns; after, it answers in 2 to 22 ns. At an interior
maximum the forecast is the same call in both; the spread comes from the first round, which ran while other work was starting.

These are observations on this sample and this machine.

## Not measured here

The fits do not test how well a forecast at a limit predicts later renewals, and nothing here states that; the
forecast assumes that the limit model holds.

Original code and prose are MIT OR Apache-2.0.
