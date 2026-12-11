# How often the sBG fit status is wrong: a multi-start oracle

This folder measures how often the status of `sbg::fit` is wrong on simulated subscription cohorts. Each cohort's
status is graded against an oracle: a multi-start maximisation of the sBG likelihood at 50 digits over a range much
wider than the fit's box, and the four limit models in closed form. A sample finds wrong answers; it cannot show that
there are none. The rate below is a lower bound for these generating processes, and says nothing about others.

## Files

- `generate.py`: draws the sample.
- `fit_print.rs` and `build.py`: a small program that fits every cohort with the library of one checkout and
  prints each fit as `{:?}` prints it; it runs unchanged against a library whose `sbg::Fit` has other fields.
- `oracle.py`: the oracle, one JSON line per cohort.
- `fits.py`: reads the sample and the printed fits.
- `grade.py`: applies the grading rule and prints the tables.
- `plant.py`: plants wrong statuses into a copy of the printed fits, to show that `grade.py` catches them.
- `requirements.txt`: the Python packages.

## The sample

4,000 cohorts, drawn by `python3 generate.py 6105294837 4000 sample.tsv`: numpy's `PCG64` generator, a child of
`SeedSequence(6105294837)` for each cohort. No other folder of this repository uses this seed. For each cohort, in this order:

- the family, with the weights in percent below;
- the unit: monthly with probability 0.6, otherwise yearly;
- the number of observed periods `n`: uniform on 3 to 120 for a monthly cohort, 3 to 30 for a yearly one;
- the number of customers `s_0`: log-uniform on 10 to 1,000,000, rounded;
- the counts `s_0, ..., s_n` from the family's process.

A "churn rate" below is the probability that a customer leaves at a renewal, given that the customer is still
there. The average churn `m` is log-uniform on 0.003 to 0.25 for a monthly cohort and on 0.02 to 0.7 for a yearly
one. Log-uniform on `[a, b]` means `exp` of uniform on `[ln a, ln b]`.

| family | weight | process |
|---|---:|---|
| `beta_wide` | 20 | sBG: each customer's rate from Beta(alpha, beta), alpha log-uniform on 0.05 to 20, beta = alpha (1 - m) / m |
| `beta_large_shapes` | 12 | sBG near common churn: alpha + beta log-uniform on 30 to 3,000,000, mean `m` |
| `geometric` | 10 | one churn rate `m` for every customer (binomial draws per period) |
| `two_segments` | 14 | two segments with one rate each: a share uniform on 0.05 to 0.95 with a fast rate (monthly log-uniform 0.03 to 0.5, yearly 0.1 to 0.8), the rest with a slow rate (monthly 0.001 to 0.05, yearly 0.01 to 0.15) |
| `rising_hazard` | 10 | each customer's rate theta from Beta(alpha, beta) with alpha log-uniform 0.3 to 5 and mean `m / 2`; in period `t` the rate is `min(1, theta rho^(t-1))`, rho log-uniform on 1.005 to 1.1 (monthly) or 1.02 to 1.3 (yearly) |
| `renewal_spikes` | 10 | as `rising_hazard` without the rise, and with the rate multiplied by a factor uniform on 3 to 10 (capped at 1) in period 1 and in every 12th period (monthly) or every 3rd (yearly) |
| `emptying` | 8 | sBG with alpha log-uniform on 0.5 to 20 and mean uniform on 0.3 to 0.9: cohorts that often empty |
| `few_leave` | 6 | one rate, log-uniform on 0.00001 to 0.01: few or no departures |
| `nobody_leaves` | 4 | every count equal to `s_0` |
| `all_at_once` | 3 | `s_1 = ... = s_n = 0` |
| `one_drop` | 3 | a share uniform on 0.02 to 0.98 leaves in period 1 (binomial, at least 1 and at most `s_0 - 1`), nobody later |

The rates of the beta families are drawn customer by customer, and each period removes each remaining customer
with that customer's probability. The SHA-256 of the generated sample is recorded in "Results".

### The second sample: maxima near the walls of the box

In the first sample no fit is `BoxLimited` or `Stalled`, so those statuses go ungraded there. A second sample of
1,000 cohorts targets them: `python3 generate.py 7302958416 1000 walls.tsv walls`. No other folder of this repository
uses this seed; unit and periods are as above; 1,000 to 1,000,000 customers (log-uniform); one family, `beta_walls`:
sBG with `alpha + beta` log-uniform on 10,000 to 10,000,000 and mean `m` as above, so that many maxima lie at large
shapes, near or beyond the upper walls of the box, where the fit's screen also meets large condition numbers. These
are customers that differ little in their churn; the cohorts are realistic but the mix is not, so the second sample is
reported by itself and does not enter the rate of the first. The oracle, the grading rule and the resolution are
those of the first sample.

## The likelihood and the limit models

The sBG law of Fader and Hardie (2007), "How to Project Customer Retention", *Journal of Interactive Marketing*
21(1), 76–90, <https://doi.org/10.1002/dir.20074> (read in the authors' May 2006 working paper): each customer has a constant churn probability `theta` at each
renewal, and `theta` follows a Beta(alpha, beta) law across customers. Then `S(t) = B(alpha, beta + t) / B(alpha,
beta)` and `P(T = t) = B(alpha + 1, beta + t - 1) / B(alpha, beta)`. Write `d_t = s_(t-1) - s_t`, `D = s_0 - s_n`
and `X = s_0 + ... + s_(n-1)`.

The total log likelihood of a cohort. From `S(t) / S(t - 1) = (beta + t - 1) / (alpha + beta + t - 1)` and
`P(T = t) = S(t - 1) alpha / (alpha + beta + t - 1)`,

    LL = sum_t d_t ln P(T = t) + s_n ln S(n)
       = D ln alpha + sum_{i=0}^{n-1} [ s_(i+1) ln(beta + i) - s_i ln(alpha + beta + i) ].

The term `ln(beta + i) - ln(alpha + beta + i)` of `ln S` enters for each customer still there after period
`i + 1`: `s_(i+1)` of them. The term `ln alpha - ln(alpha + beta + i)` enters for each customer who leaves in period
`i + 1`, `d_(i+1)` of them; with `s_(i+1) + d_(i+1) = s_i` the two sums combine as shown. The score and Hessian in
`(ln alpha, ln beta)` follow by differentiating each term; `oracle.py` uses them in that form.

The limits. `LL` is a sum of logarithms of `P(T = t) = E[theta (1 - theta)^(t-1)]` and `S(n) = E[(1 - theta)^n]`,
expectations of continuous bounded functions of `theta` on `[0, 1]`, so each converges when the Beta law converges
weakly. Write the law by its mean `m = alpha / (alpha + beta)` and concentration `c = alpha + beta`; its variance is
`m (1 - m) / (c + 1)`. Along any sequence of shapes that leaves every compact set of `(0, inf)^2`, a subsequence
has `m -> m0` and `c -> c0` in `[0, inf]`; then the law converges to

- the point mass at `m0` when `c0 = inf` (the variance goes to 0), or when `0 < c0 < inf` and `m0` is 0 or 1;
- the two-point law with mass `m0` at 1 and `1 - m0` at 0 when `c0 = 0` (the variance tends to `m0 (1 - m0)`, the
  largest possible for a law on `[0, 1]` with that mean).

So the supremum of `LL` over all Beta laws is the larger of its highest value at finite shapes, if there is one,
and its highest value over these limit laws, and it is attained. The limit models:

- **common churn** (`CommonDropout`), the point mass at `p`: `LL = D ln p + (X - D) ln(1 - p)`, since the
  customers that stay contribute one factor `1 - p` for each renewal they survive, `s_1 + ... + s_n = X - D` in all.
  Highest at `p = D / X`.
- **polarized churn** (`PolarizedDropout`), mass `q` at 1 and `1 - q` at 0: `P(T = 1) = q`, `P(T = t) = 0` for
  `t >= 2`, `S(n) = 1 - q`. Positive only when nobody leaves after period 1 (`s_1 = s_n`); then
  `LL = d_1 ln q + s_1 ln(1 - q)`, highest at `q = d_1 / s_0`.
- **no churn** (`NoDropout`), the point mass at 0: positive only when `D = 0`; then `LL = 0`, the largest value any
  law can give.
- **churn at once** (`ImmediateDropout`), the point mass at 1: positive only when `s_1 = 0`; then `LL = 0`.

No churn and churn at once are common churn at `p = 0` or 1 and polarized churn at `q = 0` or 1. `oracle.py` checks
each closed form on every cohort: it evaluates `LL` at 50 digits far along the path into each limit (common:
`alpha + beta = 1e40` at `p = D / X`; polarized: `alpha + beta = 1e-40` at `q = d_1 / s_0`; no churn: `alpha =
1e-40`, `beta = 1`; churn at once: `beta = 1e-40`, `alpha = 1`) and records the difference from the closed form.
"Results" gives the largest difference relative to `1 + |total|`; it must be below `1e-30`.

## The oracle

For each cohort, independently of the library's rules:

1. **Search in binary64** from 100 starts at once (plus the fit's returned point, when there is one): a 9 by 9 grid
   on `[-28, 38]` in `ln alpha` and `ln beta`; seven starts on the path into common churn
   (`alpha + beta = 1e2, 1e4, ..., 1e14` at `p = D / X`); four on the path into polarized churn
   (`alpha + beta = 1e-2, ..., 1e-8` at `q = d_1 / s_0`); two into no churn and two into churn at once; the four
   starts of the fit's own search. Each start runs a saddle-free Newton method (the exact Hessian with each
   eigenvalue replaced by the larger of its absolute value and `1e-12` times their sum, the step's component along
   each eigenvector capped at 2, backtracking until the total rises) inside the range `[-30, 40]` in each log
   parameter, which contains the fit's box `(-12, 12)` with room on each side. The likelihood is evaluated with `log1p` forms that
   keep binary64 accuracy.
2. **Polish at 50 digits** (`mpmath`): the same method, at most 100 iterations, from up to six distinct end points
   of step 1 (distinct by `1e-3`) that lie at least 2 inside the range's edge and whose binary64 Newton step is
   shorter than `1e-3` (or where minus the binary64 Hessian is not positive definite); from the point at `alpha + beta = 1e6` on the path into common churn, where binary64 cannot
   resolve the flat ridge; and from the fit's returned point. A run ends at a **stationary maximum** when minus the
   Hessian is positive definite at 50 digits and the Newton decrement `g' (-H)^(-1) g / 2` is below
   `1e-40 (1 + |LL|)`. A run stops early, as on the way to a limit, when it lies beyond 34 in a log parameter
   (shapes above 5.8e14) with a total at most the highest limit total. Each step's component along each
   eigenvector of the Hessian is capped at 2, so that a long step along a flat ridge keeps its Newton correction
   across it. The other end points of step 1 (up to three) are only evaluated at 50 digits.
3. **The limit models** in closed form at 50 digits, as above.
4. **The verdict**: `S`, the supremum, is the largest of the best stationary maximum `I*`, the best limit total
   `L*`, and the totals of every other end point (each a lower bound of the supremum). The supremum is

   - an **interior maximum inside the box** when `I* > L*` (by more than `1e-35 (1 + |S|)`, the resolution of 50
     digits) and its `|ln alpha|` and `|ln beta|` are below 12; **outside the box** otherwise;
   - **a limit** when `L* >= I*`: the one with the highest total, and among equal totals the first of no churn, churn
     at once, common churn, polarized churn (fewer parameters first);
   - **unresolved** when an end point that is not a stationary maximum lies above both `I*` and `L*`; such a
     cohort is listed by itself.

   The oracle reports every distinct stationary maximum it found, so a cohort with two local maxima is visible.

## The grading rule

The resolution is `r = 1e-10 (s_0 + |S|)` on the total log likelihood. Reason: the fit's search stops when the mean
costs of its simplex differ by less than `1e-10 (1 + |c|)` for the mean cost `c = -LL / s_0`; times `s_0`, that is
`r`. The Newton screen accepts a point whose predicted gain is at most the same tolerance, and the exact rule for two
periods at risk uses it too. So `r` is the accuracy that the status itself claims for a total; a smaller difference
is a tie.

The claimed total `C` of a fit:

- `InteriorMaximum`, `BoxLimited`, `Stalled`: the total at the returned parameters (the binary64 numbers taken as
  exact), computed at 50 digits by `grade.py`;
- `AtModelLimit(L)`: the total of the limit model `L` at the parameter the fit returns for it (`p` or the share),
  at 50 digits.

The kinds within `r`: an interior maximum inside the box when `S - I* <= r` and its point lies inside the box; one
outside the box when `S - I* <= r` and its point lies outside, and also when it lies inside within `1e-4` (the wall
margin of the fit) of a wall; each limit model `L` whose closed-form total is at least `S - r`.

A status is **wrong** when either holds:

- **higher**: `S - C > r`: the oracle has a point or a limit higher than what the status keeps by more than the
  resolution. For `InteriorMaximum` this is the test that the returned point is near the oracle's maximum, measured
  in the likelihood.
- **kind**: the status names a kind that is not within `r` of the supremum: `InteriorMaximum` without an interior
  maximum inside the box within `r`; `BoxLimited` without one outside the box (or at the wall margin) within `r`;
  `AtModelLimit(L)` when `L` is not within `r`.

`Stalled` is a refusal: it is not counted as wrong but as a lost answer, by the oracle's verdict, and with the count
of those where an interior maximum inside the box is within `r` of the supremum. A fit that returns an error is
counted by itself. A cohort with an unresolved verdict is listed by itself and not graded as right.

Reported: the table of status against verdict; the wrong ones by status, verdict and reason, each with its smallest
input (fewest periods, then fewest customers); the number wrong with the resolution at `0.1 r`, `r`, `10 r` and
`1000 r` (the headline is `r`); the rate at `r` with the sample size; the `Stalled` fits by verdict.

Version 0.2.2 comparison. The same sample is also fitted with version 0.2.2 of the crate (the fit's search
is the same, so the returned points should agree bit for bit; the count is reported). Its `converged` flag is
compared with the verdict: how many cohorts whose supremum is a limit (no interior maximum within `r`) it called
converged, how many whose supremum is an interior maximum inside the box it did not, and how many whose supremum is
an interior maximum outside the box it called converged.

## Running it

From the repository root, on one machine, with Python and the packages of `requirements.txt`:

```sh
python3 tools/reference/sbg_status_oracle/generate.py 6105294837 4000 sample.tsv
CARGO_TARGET_DIR=DIR_NEW python3 tools/reference/sbg_status_oracle/build.py . fit_print_new
CARGO_TARGET_DIR=DIR_OLD python3 tools/reference/sbg_status_oracle/build.py OLD_CHECKOUT fit_print_old
./fit_print_new sample.tsv > fits_new.txt
./fit_print_old sample.tsv > fits_old.txt
python3 tools/reference/sbg_status_oracle/oracle.py sample.tsv fits_new.txt oracle_0.jsonl 0 2   # and worker 1 of 2
python3 tools/reference/sbg_status_oracle/grade.py sample.tsv fits_new.txt fits_old.txt results.tsv oracle_*.jsonl
python3 tools/reference/sbg_status_oracle/plant.py fits_new.txt fits_planted.txt
python3 tools/reference/sbg_status_oracle/grade.py sample.tsv fits_planted.txt fits_old.txt planted.tsv oracle_*.jsonl
```

The second sample runs the same way from `generate.py 7302958416 1000 walls.tsv walls`. The oracle without the
fit's returned point as a start (section "Results") is `oracle.py` with `/dev/null` in place of the fits.

## Results

Run on Linux x86-64 (4 cores, two oracle workers), Python 3.13, mpmath 1.4.1, numpy 2.5.3, Rust 1.100.1, comparing
the crate's fit status (its search, rules and screen) with version 0.2.2. `results.tsv` and `walls_results.tsv`
beside this file are the per-cohort lines that `grade.py` wrote: the
exact rule that applies to the counts (recomputed from the documentation), the status, 0.2.2's flag, the oracle's
verdict, the kinds within `r`, `(S - C) / r`, the reason a status is wrong, the location of the oracle's best
stationary maximum and the supremum. The oracle's own output is not kept (6 MB); the programs reproduce it.

SHA-256 of the samples: `sample.tsv` 8f58a290336b4383ca2cf44ad32f95d7198dc26213bffea04065e4143a0ea74e,
`walls.tsv` 5dad68a2a26956c1fd56324346228c2ddd85754273a8283fa5608c00c375e3c7.

The closed forms of the limit models: the largest path difference relative to `1 + |total|` is 4.7e-34 on the first
sample and 3.0e-41 on the second, below the bar of `1e-30`.

### The first sample: 4,000 cohorts

| status | common churn | churn at once | no churn | polarized churn | interior, inside the box | total |
|---|---:|---:|---:|---:|---:|---:|
| `AtModelLimit(CommonDropout)` | 892 | 0 | 0 | 0 | 0 | 892 |
| `AtModelLimit(ImmediateDropout)` | 0 | 127 | 0 | 0 | 0 | 127 |
| `AtModelLimit(NoDropout)` | 0 | 0 | 224 | 0 | 0 | 224 |
| `AtModelLimit(PolarizedDropout)` | 0 | 0 | 0 | 128 | 0 | 128 |
| `InteriorMaximum` | 0 | 0 | 0 | 0 | 2,629 | 2,629 |
| total | 892 | 127 | 224 | 128 | 2,629 | 4,000 |

Columns are the oracle's verdicts; no cohort has its supremum at an interior maximum outside the box, none is
unresolved, no fit is `BoxLimited` or `Stalled`, and no fit returns an error.

**Wrong: 0 of 4,000**, at every resolution from `0.1 r` to `1000 r`. With no wrong status in 4,000 independent
cohorts, the rate on these processes is below 7.5e-4 with 95 % confidence (one-sided, `1 - 0.05^(1/4000)`); the
sample cannot show a smaller rate. No status is right only within `r`: each names the kind of the verdict itself.
The largest `(S - C) / r` is 4.5e-5 for `InteriorMaximum` (the returned point's total lies within `4.5e-5 r` of the
oracle's maximum), and below 1e-21 for the limit models (rounding of the binary64 parameter `p` or share).

Which exact rule of the fit's documentation applies (recomputed from the counts by `grade.py`): 127 everyone leaves
in period 1, 224 nobody leaves, 128 nobody leaves after period 1, 276 the condition on the shares (common churn),
2,629 the likelihood rises from common churn into the beta laws (all of them interior maxima inside the box), and
616 where the rules are silent (all with common churn as the supremum, kept by the comparison of totals). No cohort
has exactly two periods with anyone at risk. The oracle found no cohort with two stationary maxima.

Status by family:

| family | common | at once | no churn | polarized | interior |
|---|---:|---:|---:|---:|---:|
| `all_at_once` | 0 | 126 | 0 | 0 | 0 |
| `beta_large_shapes` | 184 | 0 | 1 | 1 | 290 |
| `beta_wide` | 60 | 0 | 4 | 1 | 733 |
| `emptying` | 26 | 0 | 0 | 0 | 294 |
| `few_leave` | 96 | 0 | 53 | 2 | 106 |
| `geometric` | 227 | 0 | 0 | 0 | 217 |
| `nobody_leaves` | 0 | 0 | 163 | 0 | 0 |
| `one_drop` | 0 | 0 | 0 | 122 | 0 |
| `renewal_spikes` | 10 | 1 | 1 | 2 | 371 |
| `rising_hazard` | 257 | 0 | 1 | 0 | 110 |
| `two_segments` | 32 | 0 | 1 | 0 | 508 |

Version 0.2.2 on the same sample: every returned point is the same, bit for bit (4,000). Its `converged` flag is
true on exactly the 2,629 cohorts whose supremum is an interior maximum inside the box and false on the 1,371 whose
supremum is a limit model: on this sample it called no limit fit converged and missed no interior fit. Here the
status adds which limit and the limit model's own total and parameter.

### The second sample: 1,000 cohorts with maxima near the walls

| status | common churn | interior, inside the box | interior, outside the box | total |
|---|---:|---:|---:|---:|
| `AtModelLimit(CommonDropout)` | 454 | 0 | 0 | 454 |
| `InteriorMaximum` | 0 | 535 | 0 | 535 |
| `BoxLimited` | 0 | 0 | 7 | 7 |
| `Stalled(Nonstationary)` | 0 | 0 | 2 | 2 |
| `Stalled(UnstableScore)` | 0 | 2 | 0 | 2 |
| total | 454 | 537 | 9 | 1,000 |

**Wrong by the rule as stated: 2 of 1,000**, both `BoxLimited` with the verdict an interior maximum outside the
box (the right kind), marked "higher": `(S - C) / r` is 5.7 and 7.5. The smallest is `o00275` (92 monthly periods,
10,549 customers; maximum at `ln alpha` 9.08, `ln beta` 12.83). This is a fault of the rule, not of the status:
`BoxLimited` says that the maximum lies beyond the box and claims no total, so the test "higher" should not apply to
it; its returned point lies on the wall, and the maximum beyond the wall is higher by construction. The rule is left
as it was stated. Every other status is right: `InteriorMaximum` within `4.9e-6 r`, `AtModelLimit(CommonDropout)`
within `5e-23 r`, and the other five `BoxLimited` within `0.78 r`. At `0.1 r` the count is 5 (all `BoxLimited`), at
`10 r` and `1000 r` it is 0.

**Lost answers (`Stalled`): 4.** Two `Stalled(UnstableScore)` have an interior maximum inside the box:

- `o00886`: 26 yearly periods, 268,101 customers, maximum at `ln alpha` 11.258, `ln beta` 11.093; the returned
  point lies within `2.2e-7 r` of it; minus the Hessian there has a condition number, scaled to a unit diagonal, of
  1.1e10;
- `o00916`: 28 yearly periods, 175,457 customers, maximum at 11.694, 11.596; returned point within `6.1e-8 r`;
  scaled condition number 2.7e10.

Both lie above the crate's Cholesky limit of `1e10` that the fit's documentation names. On both, common churn is
within `r` of the maximum too (the interior maximum is higher by `0.36 r` and `0.15 r`), so common churn would also
have been a right answer at this resolution. Version 0.2.2 called both converged. The two `Stalled(Nonstationary)`
fits (`o00112`, 49 monthly periods, 274,073 customers; `o00764`, 57 monthly periods, 103,758 customers) stopped on
the wall `ln beta = 12` with the maximum beyond it (at `ln beta` 12.55 and 12.81); they are the case the
documentation describes, where the search stops on a wall before it has converged in the other parameter.

Version 0.2.2 on the second sample: the same returned points (1,000); `converged` true on 537 cohorts, the 535 now
`InteriorMaximum` and the two now `Stalled(UnstableScore)`; it called no limit fit and none of the nine fits with
their maximum beyond the box converged.

### The oracle without the fit's point

The fit's returned point is one of the oracle's starts, so a check is needed that the oracle does not only confirm
the fit. Running the oracle on both samples with no fit's point as a start (`/dev/null` in place of the fits) gives
the same verdict, the same kinds within `r` and the same grade on all 5,000 cohorts, and the supremum agrees in all 20
digits that `results.tsv` records; `grade.py` prints the same tables.

### Planted faults

`plant.py` relabels or moves 25 fits of the first sample (five of each of its kinds); `grade.py` reports all 25 as
wrong, each in its kind, and nothing else.
