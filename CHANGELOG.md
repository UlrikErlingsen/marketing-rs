# Changelog

## 0.4.1

The first release of the 0.4 line on crates.io. Version 0.4.0 was not published
there. The library code is unchanged from 0.4.0, so the 0.4.0 section below
applies in full, including its notes on upgrading from 0.3.0.

- One test in `tests/pareto_nbd_fit_status.rs` compares a Pareto/NBD forecast
  in which `alpha + last_repeat_age` and `alpha + observed_age` both overflow
  with the same forecast in a time unit 2^1000 times larger, where neither sum
  overflows. It allowed a difference of about 2e-12 in the activity
  probability. When the sums overflow, the forecast writes its logarithm terms
  in a second form that gives the same probability in exact arithmetic, and
  the two forms round differently: over 200,000 parameter sets close to the
  fit the probabilities were equal for about half and differed by at most
  1.7e-11 relative for the rest. The test passed on Linux x86_64 and macOS
  arm64 and failed on Windows x86_64, where the fitted parameters differ from
  those on Linux by about two parts in a billion and the difference was
  8.4e-12 relative. The test now allows about 1e-10.

## 0.4.0

### Upgrading from 0.3.0

The only two changed signatures are the checked Pareto/NBD forecasts.
No public item was removed. Rust 1.88 and the default features are unchanged.
The [25 new modules](#new-modules) are additions. In particular,
`bgcnbdk::fit_selecting_k` needs the per-customer sums of log gaps for
the observed-path likelihood, AIC and BIC. There was no 0.3.0 selector.

- `pareto_nbd::Fit::predict` and `pareto_nbd::Fit::discounted_expected_purchases`
  return `pareto_nbd::FitForecast<Prediction>` and `pareto_nbd::FitForecast<f64>`
  on success. Previously they returned the `Prediction` or `f64` directly. Read
  `.value` for the answer and `.warning` (`Option<ModelLimit>`) for the kept
  limiting model, if any (`None` at an interior maximum). Checked limit fits
  are qualified under `Fit::is_qualified()`, while `Fit::converged()` remains
  `true` only at `FitStatus::InteriorMaximum`. The free functions
  `pareto_nbd::predict` and `pareto_nbd::discounted_expected_purchases` still
  return the supplied-parameter forecast values directly.

```rust
// 0.3.0
use marketing::pareto_nbd::{self, History};

let histories = [
    History::new(0, 0.0, 12.0).with_weight(40.0),
    History::new(1, 2.0, 12.0).with_weight(15.0),
    History::new(1, 9.0, 12.0).with_weight(10.0),
    History::new(2, 4.0, 12.0).with_weight(8.0),
    History::new(3, 10.5, 12.0).with_weight(6.0),
    History::new(5, 11.0, 12.0).with_weight(3.0),
];
let fit = pareto_nbd::fit(&histories)?;
if fit.is_qualified() {
    let pred = fit.predict(histories[3], 4.0)?;
    let det = fit.discounted_expected_purchases(histories[3], 0.02)?;
    println!(
        "active={} expected={} discounted={}",
        pred.probability_active, pred.expected_purchases, det
    );
}
```

```rust
// 0.4.0
use marketing::pareto_nbd::{self, History};

let histories = [
    History::new(0, 0.0, 12.0).with_weight(40.0),
    History::new(1, 2.0, 12.0).with_weight(15.0),
    History::new(1, 9.0, 12.0).with_weight(10.0),
    History::new(2, 4.0, 12.0).with_weight(8.0),
    History::new(3, 10.5, 12.0).with_weight(6.0),
    History::new(5, 11.0, 12.0).with_weight(3.0),
];
let fit = pareto_nbd::fit(&histories)?;
if fit.is_qualified() {
    let pred = fit.predict(histories[3], 4.0)?;
    if let Some(limit) = pred.warning {
        eprintln!("limit model: {limit}");
    }
    let det = fit.discounted_expected_purchases(histories[3], 0.02)?;
    println!(
        "active={} expected={} discounted={}",
        pred.value.probability_active, pred.value.expected_purchases, det.value
    );
}
```

- In `pareto_nbd`, inspect `Fit::limit_model` for the selected `LimitModel`
  and `Fit::search_log_likelihood` for the full search. With `serde`,
  serialized fits now include `limit_model` and `search_log_likelihood`.
  Allow both new fields in strict readers. `FitForecast` and `LimitModel`
  support `Serialize` only.
- In `logistic`, `Fit::event_counts` and the standalone `event_counts`
  report an `EventCountDiagnostic`, including `BinaryPredictorCounts`
  and flags based on `SPARSE_CELL_THRESHOLD`. Use `check_separation` for a
  `SeparationDiagnostic`, `fit_firth` for a `FirthFit` and `firth_profile_lr`
  for a `ProfileLrTest`. All five new types and the existing `Definition`
  support `Serialize` and `Deserialize` with `serde`. The ordinary `Fit`
  remains non-exhaustive and has neither trait.
- In `sbg`, `Parameters` now implements `PartialEq`. To include constant churn,
  use `MeanPolarization`, `fit_mean_polarization`, `MeanPolarizationFit`,
  `HeterogeneityTest` and `boundary_lrt_p_value`. The three new types support
  both `serde` traits. The new evaluators are `mean_polarization_log_likelihood`,
  `mean_polarization_survival`, `mean_polarization_retention`,
  `mean_polarization_duration_probability` and `mean_polarization_expected_lifetime`.

Outputs and refusals that change against 0.3.0 (details follow):

- `pareto_nbd::fit`, `pareto_nbd::validate_histories`,
  `pareto_nbd::Fit::{log_likelihood, predict, discounted_expected_purchases}`:
  widened `[-16, 8.5]` box, analytic-derivative search, five competing limit models
  (`AtModelLimit`), `Fit::log_likelihood` returning the kept limit total
  alongside new `Fit::search_log_likelihood` and `Fit::limit_model`,
  `InsufficientPrecision` in `validate_histories` when any positive-weight
  row has `repeat_purchases >= 10_000` or a positive scaled observation age
  below `1e-150`, `NotIdentified` in both
  `validate_histories` and `fit` when all positive-weight repeats are at age
  zero, and stabilized limit forecasts on extreme inputs. Check the new
  work budget after pooling and the revised `StallReason` values below.
- `bgnbd::log_likelihood` and `total_log_likelihood` preserve small terms at
  extreme shapes and short ages. `bgnbd::fit` refines the search and limit
  fits. Recheck parameters, likelihoods, evaluation counts, qualification,
  covariance availability and forecasts, especially near ties and bounds.
- `bgnbd::Fit::predict`: at a gamma-purchase model limit, preserves both terms
  of `alpha + last_repeat_age` and `alpha + observed_age` when either sum
  overflows (bit-identical when both sums are finite).
- `bgbb::discounted_expected_purchases`,
  `bgbb::Fit::discounted_expected_purchases`, `bgbb::predict`,
  `bgbb::Fit::predict`, `bgbb::log_likelihood`, `bgbb::total_log_likelihood`,
  `bgbb::fit`, `bgbb::fit_with_options`: 106-bit extended-precision evaluation
  of likelihoods, posterior predictions, and free or interior discounted series
  (Euler-Maclaurin log-beta, batched rational recurrences, and zero-purchase
  complement, solving precision loss and 6 former wide-range refusals on
  `predict`, with a `1e-17` finite series tail tolerance; `Dropout::Beta` limit
  fits evaluate the finite series in binary64 to `2e-14`); adaptive 106-bit
  integral evaluation for slow series (`2e-17` target, `<= 1e-11` admission ceiling,
  `series_terms == 0`, recovering 151 capped small-discount cases and returning
  `InsufficientPrecision` when `1 / (1 + rate_per_period)` rounds to one or the
  quadrature error estimate exceeds `1e-11`, or `OutOfRange` if nonfinite) and
  direct closed-form evaluation at `Dropout::Never`, `Dropout::Polarized`,
  `Dropout::Common`, or zero-activity histories (`series_terms == 0`,
  `remaining_upper_bound == 0.0`); and 28 fixed and Halton Newton starts (up from 16) in `fit`
  and `fit_with_options` (possible trailing-bit shifts on tied limit fits or
  higher likelihoods on wide/reweighted inputs).
- `beta_binomial::Predictive::log_pmf`, `beta_binomial::Predictive::pmf`:
  shape-paired log-gamma differences above 128 future trials (answering formerly
  refused inputs and improving precision), and `InsufficientPrecision` on
  four degenerate test inputs with a shape of `1e-300`.
- `sbg::survival`, `sbg::duration_probability`, `sbg::Fit::survival`,
  `sbg::Fit::duration_probability`: closed-form evaluation from period 129
  (survival) and period 130 (duration).
- `sbg::discounted_series`, `sbg::discounted_lifetime`,
  `sbg::discounted_remaining_lifetime`, `sbg::Fit::discounted_series`,
  `sbg::Fit::discounted_lifetime`, `sbg::Fit::discounted_remaining_lifetime`:
  running rounding-error tracking (values, tail bounds, and term counts can
  shift within tolerance; newly answered cases and `InsufficientPrecision` ->
  `WorkLimit` at exhausted term budget).
- `logistic::fit`: separation screening with exact verification of proposed
  directions before Newton steps classifies
  more separated designs as `NotIdentified` instead of solver failures;
  shifted/max-scaled standardization and compensated back-transformation can
  shift `coefficients` (including `std_error`, `wald`, `p_value`, `odds_ratio`),
  `predictions`, `log_likelihood`, `minus_two_log_likelihood`, `lr_statistic`,
  and `lr_p_value` in trailing bits on ordinary designs.

- `logistic::predict` compensates for cancellation in the linear predictor.
  Probabilities can change when large terms nearly cancel.
- `sbg::fit` can return different shapes for two observed periods, changing
  fitted forecasts and whether `Fit::expected_lifetime` gives a finite mean.
  The discounted sums above can finish within the cap using a bounded tail.
- `exponential_gamma::fit` can refine a converged solution near shape one.
  The parameters, likelihood, evaluation count and fitted forecasts can
  change, including whether `Fit::expected_remaining_lifetime` gives a mean.
- `ets::fit_smoothing` can select a qualified centred fit at a numerical tie
  when the raw objective fails. Check the returned parameters, filter,
  diagnostics, status and `Fit::forecast` availability and values.
- `networks::modularity`, `greedy` and `louvain` normalize weights more
  accurately. Scores can move in the last bits. A changed tie can also
  change the partition and the levels and moves reported by Louvain.

### Performance

The sBG, BG/NBD, Pareto/NBD, gamma-gamma and BG/BB fitters reuse repeated
likelihood terms and intermediate results. BG/NBD with complaints reuses
identical quadrature inputs within a forecast. The changes to searches and forecast eligibility are detailed below.

### Changes to existing answers

- For concentrated BG/NBD shapes and very small `b` at the first repeat,
  `log_likelihood` evaluates ratios to avoid subtracting large log gamma terms.
  The no-dropout limit with gamma purchase rates can take a final local Newton
  step. Compare `Fit::log_likelihood` with the selected model and
  `Fit::search_log_likelihood` with the four search parameters.
- For a qualified two-period sBG fit, the exact interior shapes keep the
  lifetime decision consistent when counts are replicated. Subnormal churn
  products in the mean-polarization likelihood use sums of logs. Discounted
  duration can use one bounded geometric contribution within the term cap.
  This covers the daily discount equivalent of 1% a year at shapes 0.704 and 1.182.
- Near the finite-mean threshold, exponential-gamma fits can refine the score
  to reduce sensitivity to time units. ETS can keep a qualified
  centred fit when the raw objective fails and the likelihoods tie.
- Logistic prediction compensates for cancelling products. Community detection
  normalizes edge weights with a compensated total. Ties can depend on rounding.

**Pareto/NBD.** `pareto_nbd::fit` changes the full-model search box
from `[-9, 9]` to `[-16, 8.5]` in log parameters and compares five limiting
models. `Fit::status` can now report `AtModelLimit`. These fits pass
`is_qualified`. The checked forecasts also enforce their numerical limits. Against 0.3.0 in ten interior
comparisons, the largest relative parameter and prediction differences were
2.49e-6 and 8.57e-6.

- `fit` and `pareto_nbd::total_log_likelihood` sum in history and weight order.
  This can change rounding compared with summing in input order. The total
  now sorts a copy of the rows.
- The identical-repeat and final-age-repeat examples went from `BoxLimited`
  to qualified limits. A single repeat at age 0.5 observed until age 1 also
  went from `BoxLimited` to a qualified no-dropout model.
- A single repeat at age 1 observed until age 10 and a sample with a count of
  9,997 both gave `InsufficientPrecision`. Both qualify with common dropout.
- `validate_histories` used to admit positive-weight rows with 10,000 or more
  repeats. It now returns the same `InsufficientPrecision` as `fit` before
  the search. If there are repeats and all positive-weight repeats are at
  age zero, both functions now give `NotIdentified`. Previously validation
  passed and a one-repeat example gave `InsufficientPrecision` in the fit.
  A base without repeats still gives `InvalidInput` if it passes the
  preceding checks. In particular, both functions now return
  `InsufficientPrecision` for a positive-weight observation age that
  remains positive but falls below `1e-150` after scaling by the largest
  positive-weight age. Scaling an observation age to zero is still invalid.
- The 20,000-row cap still includes zero weights. For the search budget,
  `fit` counts distinct scaled histories with positive weights in place of
  input rows. The cap is the smaller of 40,000 evaluations and 100 million
  divided by that count. The fit sorts by history and then weight before
  summing. Pooling and summation order can affect parameters, model choice,
  both reported likelihoods, forecasts and `WorkLimit`.
- `Diagnostics::score_max` now uses analytic derivatives. The Newton check
  replaces the old solver and finite-difference tests. A stalled fit can
  report `NonfiniteObjective`, `UnstableScore` or `Nonstationary`.
  `SolverExhausted` is no longer a Pareto/NBD outcome. A winning limit
  outside the positive finite range in caller units gives `OutOfRange`.
- At a limit, `Fit::log_likelihood` gives the winning model's total.
  `search_log_likelihood`, `parameters` and `diagnostics` describe the full-model
  search point. Use `limit_model` to see the winning parameters.

**Numerical limits of the new forecasts.** Version 0.3.0 did not qualify
these limiting models. The examples below show how their forecasts treat
extreme inputs.

For common dropout, `Fit::predict` keeps a small positive
mean even when multiplying by the dropout probability first would round it
to zero. Two short-horizon examples give 1.0411e-208 and 1.6958e-208
purchases.

At very large time scales, `Fit::predict` and
`Fit::discounted_expected_purchases` preserve both terms of the purchase-rate
denominators (`alpha + observed_age`, and `alpha + last_repeat_age` in the
common-dropout activity integral) and of the common-purchase-rate dropout
denominators (`beta + observed_age` and `beta + last_repeat_age`). They do
the same for the sum of discount and dropout rates in the discounted forecast
and for `purchase_rate + dropout_rate` in the common-rate activity
probability. A no-dropout example gives about 0.682186 for both forecasts
and a common-rate discounted example gives 9.72787e-13. With common dropout
and varying purchase rates, examples with `last_repeat_age == observed_age`
give 2.09029e-11 undiscounted and 1.04514e-11 or 1.58451e-12 discounted, and
an example with `last_repeat_age < observed_age` and overflowing
`alpha + observed_age` gives activity probability about 0.864023,
undiscounted mean about 2.06508e-12, and discounted mean about 9.03028e-12.

For a common purchase rate, `Fit::predict` also keeps the horizon when
dividing by a very large age would round it to zero. A short forecast
gives about 7.58447e-31 purchases.

When inactivity odds overflow, `Fit::predict` at a limit can still return
a positive subnormal activity probability. In one example the probability
and mean are about 3.55205e-309 and 1.52109e-309. At a continuous discount
rate of 0.1, `Fit::discounted_expected_purchases` gives about 3.37880e-309.

**BG/BB.**

- `bgbb::log_likelihood`, `bgbb::total_log_likelihood`, `bgbb::predict`,
  `bgbb::discounted_expected_purchases`, and interior `bgbb::Fit::predict` and
  `bgbb::Fit::discounted_expected_purchases` compute log-beta ratios, stay/drop
  recurrences, zero-purchase complements, survival ratios, and finite series
  sums in 106-bit double-double arithmetic, avoiding catastrophic cancellation on
  extreme shapes, high-frequency cohorts, and rare-purchase histories and
  resolving 6 wide-range refusals on `predict` to finite answers.
  Across 50,237 shape-suite calls compared against 0.3.0, 3,228 `log_likelihood`
  and 5,930 `predict` calls stay bit-identical while 47,009 `log_likelihood`
  and 44,304 `predict` calls (including the 6 former refusals) match
  the independent 106-bit evaluator (`0.00` ULP max) and 80-digit `mpmath`
  (`<= 0.586` ULP on audited sets; `<= 0.958` ULP across `synthetic` diffs).
- `bgbb::discounted_expected_purchases` and interior
  `bgbb::Fit::discounted_expected_purchases` evaluate the finite hypergeometric
  series in 106-bit double-double arithmetic stopping at `<= 1e-17` times the
  sum. They can switch to Euler integration early or after 20,000 terms beyond the first.
  For concentrated Beta distributions, a bound on the error can allow the
  mean or a short central-moment expansion. Otherwise the evaluator uses
  adaptive Gauss-Kronrod quadrature (targeting `2e-17` relative error, admitting error estimates up to
  `1e-11` times the value), where `series_terms == 0` and
  `remaining_upper_bound` reports the integral error estimate. For a checked
  `Dropout::Beta` limit fit, `bgbb::Fit::discounted_expected_purchases`
  evaluates the finite series in binary64 (`f64`) stopping at `<= 2e-14` times
  the sum and delegates after 20,000 terms beyond the first to the same double-double
  integral evaluator (targeting `2e-17` relative error, admitting up to
  `1e-11`). At a checked limit fit with `Dropout::Never`, `Dropout::Polarized`,
  or `Dropout::Common`, or for a history with zero activity probability or zero
  posterior purchase mean, `Fit::discounted_expected_purchases` evaluates a
  closed form directly without quadrature and returns `series_terms == 0` with
  `remaining_upper_bound == 0.0`. On 51,022 test inputs compared with 0.3.0,
  151 calls that reached the old cap of one million terms after the first now return values, 3,314
  calls use quadrature, 3,639 recover a small leading factor in logarithms, 140
  match non-cap refusals, 11 match bit for bit, and all 50,871 changed answers
  match the independent 106-bit evaluator within 1 ULP (`<= 0.586` ULP on
  80-digit `mpmath` samples). A discount for which `1 / (1 + rate_per_period)`
  rounds to one or an integral error estimate above `1e-11` times the value
  returns `ErrorKind::InsufficientPrecision`, and a nonfinite forecast or
  quadrature step returns `ErrorKind::OutOfRange`.
- `fit` and `fit_with_options` use 28 fixed and Halton starting points for Newton searches, up from 16, with 106-bit
  batched objective/prefix evaluation for large cohorts. The search combines
  eight fixed starts and two sets of 12 and eight Halton points, recovering
  higher likelihoods on wide and reweighted examples. On 300 model-drawn
  bases, no total was lower (`231` same maximum, `2` higher total; `232`
  interior fits, `67` limit fits, `1` `NotIdentified`). Parameters can change
  in their last bits on tied limit fits. The default budget remains four
  billion steps. On Linux x86-64, `sim_100000_365` used 2,780,515,485 steps
  in 0.3.0 and 3,022,055,214 across 1,614 evaluations in 0.4.0. For
  `sim_10000_1095` the counts were 2,651,189,502 and 2,810,008,206 across
  1,557 evaluations.

**Beta-binomial.** For more than 128 future trials,
`beta_binomial::Predictive::log_pmf` and `pmf` pair log-gamma differences by
shape. Compared with 0.3.0 on test inputs, 933 former refusals now return
probabilities. On 320 changed answers the largest absolute log difference was
4.32e-12 and the largest relative probability difference was 3.87e-12. Four
degenerate cases with a shape of 1e-300 gave log probabilities near -7e-13
and now return `InsufficientPrecision`.

**Shifted beta-geometric.** These changes also apply to the corresponding
checked `sbg::Fit` methods.

- `sbg::survival` from period 129 and `duration_probability` from period 130
  use a closed form. Compared with 0.3.0, 16 checked survival values and
  288 duration probabilities changed, with a maximum relative difference
  of 1.79e-12 for duration.
- `discounted_series`, `discounted_lifetime` and `discounted_remaining_lifetime`
  track rounding error as they sum. Values, tail bounds and term counts can
  change. At the original tolerances, 161 of the 200 successful recorded values, all 200
  tail bounds and 120 term counts change. The three refusals keep their text. Across
  synthetic duration and discount sweeps compared with 0.3.0, 5,040 certified
  results changed within tolerance. Seven former refusals now give values. Six
  cases with tiny discounts now exhaust the term budget and return `WorkLimit`
  instead of `InsufficientPrecision`.
- `fit_mean_polarization` adds a fit in mean churn and polarization, including
  constant churn and a boundary likelihood-ratio test.

**Logistic regression.** `logistic::fit` now detects more separated designs.
Across two synthetic separation sets compared with 0.3.0, separation refusals
rose from 28 to 34 and from 5 to 7. Corresponding solver refusals fell from
8 to 2 and from 148 to 146. A detected separation gives `NotIdentified` in the
unpenalized fit. `check_separation` reports a diagnostic.
`logistic::fit` also uses shifted-anchor column means, max-scaled RMS
standardization (including column 0 on no-intercept designs), compensated
intercept back-transformation, and `||L^-1 t||_2` intercept standard errors,
which can shift coefficients, standard errors, Wald statistics, p-values,
predictions, and log likelihoods in their trailing bits on ordinary designs.
Across 450 synthetic ordinary fits compared with 0.3.0 (300 unit-scale
intercept, 100 shifted-scale intercept, and 50 no-intercept designs), 449
differed in trailing bits; the largest relative differences were 1.19e-13 for
coefficients, 2.04e-15 for standard errors, 2.37e-13 for Wald statistics,
1.57e-14 for p-values, 1.78e-14 for predictions, and 4.03e-16 for log
likelihoods.
`fit_firth` and `firth_profile_lr` add bias-reduced fits and profile tests.
Separation alone does not disqualify a Firth fit.

**BG/NBD.** `bgnbd::Predictor` reuses per-history calculations across forecast
horizons. The scalar and batch forecasts retain the same rounding order.
At a gamma-purchase model limit, `bgnbd::Fit::predict` preserves both terms of
`alpha + last_repeat_age` and `alpha + observed_age` when either sum overflows;
forecasts where both sums are finite keep the same bits as in 0.3.0.

### New modules

The following 25 modules are new in 0.4.0. Their limits apply to this release.

#### Customer histories and valuation

- `clv_prep` builds customer histories and holdouts from transaction logs and checks timing regularity.
  `assess_cbs_regularity` computes its gap moments in days and reports the pooled mean and
  standard deviation in the chosen unit. Equal positive gaps within each contributing customer
  give zero within-customer variation and no `k`. Guidance compares the computed
  `1.0 / k.sqrt()` with 0.85 and 1.25.
- `bgnbd_complaints` models repeat buying with same-day and lagged complaints, including modified BG/NBD.
- `bgcnbdk` fits and forecasts repeat purchases with Erlang waiting times and a choice of regularity parameter.
- `clv_extended` combines discounted purchases with expected spend and handles time-varying schedules.
- `markov` estimates transitions, stationary shares and finite or infinite customer values.
- `customer_equity` allocates acquisition and retention spending. The finite-horizon and constrained searches sample a grid and can miss a peak narrower than its spacing. Some stopping and comparison rules have an absolute part. The infinite-horizon solver can reach its iteration cap. Boundary flags refer to the reported spends. A positive budget that rounds to zero spending despite a positive marginal return gives `InsufficientPrecision`.
- `projections` values cohorts and computes net present value, payback, internal rates of return and unit economics.

#### Products, prices and channels

- `pricing` estimates demand elasticities for up to 128 products, survey price ranges and demand curves.
- `bundling` compares component, bundle and mixed offers for two goods. The mixed search allows up to 200 distinct valuation triples after pooling, counting both signs of zero together. Zero buyer surplus is eligible.
  - The three price searches can miss a better menu; the module notes say how candidates are formed and compared. Mixed menus can lose the explicit bundle before scoring. Strategy selection compares profit differences with `1e-11` times the largest absolute profit.
  - First-best welfare, deadweight loss and exclusion account for buying both goods separately. Inclusion applies when the effective bundle value and cost equal their component sums. Both diagnostics compare binary64 amounts without a tolerance.
  - Individual-item savings sum the per-item price gaps, and the other savings use compensated sums, so a small gap beside a large price is usually kept. The sums are not exact.
- `conjoint` fits part-worths from ratings, simulates shares and searches up to 200,000 combinations by default. First choices split tied votes. See `fit_conjoint` for the rounding limits.
- `bass` fits diffusion curves and forecasts adoption. A search can return parameters with `converged = false` when the lower innovation bound admits a better curve.
- `reach` estimates trade areas and market shares for up to 200,000 Huff origins and measures duplication across brands.
- `allocation` calibrates response curves and optimizes budgets. The Hill and ADBUDG least-squares fits refuse unresolved half-efforts at a search boundary.
- `attribution` assigns conversion credit by touch, time, Shapley value or Markov removal. It accepts up to two million journeys and 640 observed Markov states.

#### Measurement and decisions

- `experiment` supplies proportion, mean and variance tests, covariate adjustment, multiple comparisons and difference-in-differences estimates.
- `decision` compares actions and the value of sampling. The binomial sample size search covers sizes up to 100,000. Pruning and rounding can affect close decisions.
- `funnel` measures stage conversion and survival. Kaplan-Meier and log-rank calculations accept up to two million observations.
- `targeting` evaluates rankings, calibration, response, profit and uplift and fits binary classification trees. `qini_curve` estimates each point by Radcliffe (2007), equation (6), with the treated-to-control ratio of the targeted prefix, reports no value for a prefix without a control observation together with the share of the ranking left unmeasured, and gives the area above random targeting with its ratio to the same area of scikit-uplift's perfect curve. The ratio can exceed 1 and can differ from scikit-uplift's `qini_auc_score` when the highest-scored group lacks controls.
  - `targeting_profit_curve` compares incremental revenue and cost before rounding, keeping the fewest contacts on a tie. It uses the sign of the fused net profit for the theoretical cutoff. Reported profits and ROI are rounded.
- `tracking` estimates weighted survey results, trends and wave differences with optional panel overlap.
- `measure` estimates scale reliability and factor structure. Reliability accepts 128 items and omits both omega estimates above 64.
- `driver` fits driver regressions and decomposes explained variance. All-subsets Shapley analysis accepts 17 predictors. `importance_performance` returns `BelowNormal` if a cutoff needs a mean and the corresponding input has a nonzero subnormal span.
- `recommend` mines pair rules for up to 2,048 observed items, measures item similarity and scores recommendations.
- `clustering` standardizes features, clusters by k-means or Ward linkage and measures silhouettes.
- `positioning` builds perceptual maps and preference vectors. Adjacent floating-point coordinates count as distinct.
- `panel` fits pooled, fixed-effects and random-effects models and compares estimates with a Hausman test.

The repository adds 15 runnable examples alongside module, CLV pipeline, and source guides (`docs/MODULE_GUIDE.md`, `docs/CLV_PIPELINE.md`, `docs/SOURCES.md`). The package keeps
the same Rust requirement and runtime dependencies.

## 0.3.0

Version 0.3.0 expands `marketing` from five modules (`rfm`, `clv`, `bgnbd`, `sbg`, `bgbb`) to fifteen
(adding `adstock`, `beta_binomial`, `cost_metrics`, `ets`, `exponential_gamma`, `gamma_gamma`,
`logistic`, `networks`, `pareto_nbd` and `tsb`), introduces typed errors (`ErrorKind`) and unified
fit statuses (`FitStatus`) with checked limit-model forecasts across fitted models, adds an optional
`serde` feature, and keeps `statrs` (with default features disabled) as the only default runtime
dependency. The crate description is `"Marketing methods, tested against independent answer keys"`,
and the crate version is the version of every method.

**Bits and platforms.** A result that goes through the platform's maths library (`exp`, `ln`, `powf`
and the functions built on them) can differ in its last bits from one platform to another, and on
Linux from one version of the system's maths library to another. Where this changelog says that an
output keeps its bits, returns the same bits as before or equals an earlier version bit for bit, it
compares the two versions on the same platform. The tests in the crate's repository require recorded
bits only on macOS arm64 and Linux x86_64, and on any other platform check the stated accuracy
against the answer key where there is one.

**Work limits and free functions.** The work limits that have public `MAX_*` constants (`ets` and
`networks`) may rise in any release and fall only in a minor release. Free functions at explicitly
supplied parameters document that they do not check a fit.

### Upgrading from 0.2.2

0.3.0 changes names and types that a 0.2.2 program uses. This table lists each breaking change with
the 0.2.2 and 0.3.0 forms, followed by before-and-after examples. New modules, functions and features
are listed under "New in 0.3.0".

| 0.2.2 | 0.3.0 |
|---|---|
| `marketing::Error("message")`, `err.0` | `err.kind()` (`ErrorKind`), `err.to_string()`, `err.value()`, `err.fit_status()`; `Error` no longer implements `Eq` and cannot be constructed outside the crate |
| `bgnbd::History { x, tx, t, weight }` | `bgnbd::History { repeat_purchases, last_repeat_age, observed_age, weight }`, `History::new(x, tx, t)`, or `History::new(x, tx, t).with_weight(w)` |
| `bgbb::History { n, tx, x, weight }` | `bgbb::History { opportunities, last_repeat_opportunity, repeat_purchases, weight }`, `History::new(n, tx, x)`, or `History::new(n, tx, x).with_weight(w)` |
| `fit.parameters`, `fit.log_likelihood`, `fit.converged` (BG/NBD, BG/BB, sBG) | `fit.parameters()`, `fit.log_likelihood()`, `fit.converged()`, `fit.status()`, `fit.is_qualified()`, `fit.diagnostics()`, `fit.limit_model()`, `fit.search_log_likelihood()`, `fit.log_covariance()` (BG/NBD, sBG) |
| `fit.at_bound`, `fit.distinct_histories` (BG/BB) | `fit.status() == FitStatus::BoxLimited`, `fit.diagnostics().bounds`, `fit.distinct_histories()` (with all-phase `diagnostics().evaluations` and `diagnostics().work_steps`) |
| `bgbb::fit_problem(&fit)` | removed; use `fit.status()` (`FitStatus`) and `fit.is_qualified()` |
| `bgbb::fit(histories)` (no historical recurrence work limit in 0.2.2) | `bgbb::fit(histories)` counts visited `n - tx` recurrence steps up to `4_000_000_000` (internal `DEFAULT_FIT_WORK_STEPS`, `FitOptions::default()`, `ErrorKind::WorkLimit`), admitting realistic synthetic bases while `sum(n - tx)` over distinct histories stays below about `2.7` million (0.2.2 fitted larger bases such as a synthetic `100,000 × 730` base, which refuses here after about 2 minutes for that base, once the budget is spent); pool periods or pass `bgbb::fit_with_options(histories, bgbb::FitOptions::new(max_work_steps))` |
| `bgnbd::Fit::predict` -> `Result<Prediction, Error>` | `Result<bgnbd::FitPrediction, Error>` (`.prediction` and `.warning`) |
| `bgbb::Fit::predict` -> `Result<Prediction, Error>` | `Result<bgbb::FitForecast<Prediction>, Error>` (`.value` and `.warning`) |
| `sbg::Fit::survival`, `retention`, `expected_lifetime` -> `Result<T, Error>` | `Result<sbg::FitForecast<T>, Error>` (`.value` and `.warning`) |
| `bgnbd::Fit { .. }`, `bgbb::Fit { .. }`, `sbg::Fit { .. }` struct literals | not possible: fields are private; fits come from `fit` only |
| `bgbb::Prediction { probability_alive, expected_future_purchases }` | `probability_active_next_opportunity`, `expected_purchases` |
| `bgbb::probability_alive_no_heterogeneity` | `bgbb::probability_active_next_opportunity_no_heterogeneity` |
| `bgnbd::Prediction { .. }`, `bgbb::Prediction { .. }` struct literals | not possible (`#[non_exhaustive]`): predictions come from the forecast functions |
| `rfm::scores(r, f, m, groups, false)` / `true` | `rfm::scores(r, f, m, groups, Scoring::Independent)` / `Scoring::Nested` |
| `RfmScore::total() -> Option<u8>` | `RfmScore::total() -> Option<u16>` |

**New refusals where 0.2.2 answered.** Six classes of previously accepted inputs now refuse: sBG
cohorts above 10,000 periods, BG/BB above 1,000,000 recurrence steps, the BG/BB fit work limit,
the two BG/NBD forecast errors, a CLV discount lost to rounding, and sBG values below the normal
range.

**Fit speed against 0.2.2.** `bgnbd::fit` takes `6` to `7.5` times 0.2.2, `sbg::fit` takes about
`4` to `10` times, and `bgbb::fit` takes `0.91` to `1.72` times on the six bases of
`tests/fixtures/bgbb_fit_budget`; see `Changed outputs and behavior against 0.2.2`
below for measured cases.

**Errors.** Match a refusal by `Error::kind()` (an `ErrorKind`, `#[non_exhaustive]`); the `Display`
message may change in any release. `Error::value()` returns the computed value for
`ErrorKind::BelowNormal` refusals, and `Error::fit_status()` returns the fit's status for
`ErrorKind::FitNotQualified` refusals of checked methods.

```rust
// 0.2.2
match bgnbd::predict(p, h, 6.0) {
    Err(e) if e.0.contains("time combination") => fallback(),
    other => other?,
}
```

```rust
// 0.3.0
match bgnbd::predict(p, h, 6.0) {
    Err(e) if e.kind() == ErrorKind::OutOfRange => fallback(),
    other => other?,
}
```

**Fits.** The fields of the BG/NBD, BG/BB, sBG, exponential-gamma, gamma-gamma and Pareto/NBD fit
types are private (as are those of `ets::Fit`), so a fit cannot be edited into one whose checked
methods answer. Read them with the getter methods (`parameters()`, `log_likelihood()`, and the like;
`ets::Fit` provides `parameters()`, `filter()`, and `diagnostics()`).

```rust
// 0.2.2
let fit = bgnbd::fit(&histories)?;
if fit.converged {
    println!("{:?} {}", fit.parameters, fit.log_likelihood);
}
```

```rust
// 0.3.0
let fit = bgnbd::fit(&histories)?;
if fit.converged() {
    println!("{:?} {}", fit.parameters(), fit.log_likelihood());
}
```

**Fit status and `converged()`.** Every fitted model except `logistic` (`bgnbd`, `bgbb`, `sbg`,
`exponential_gamma`, `gamma_gamma`, `pareto_nbd` and `ets`) reports the shared `marketing::FitStatus`
through `fit.status()` (`InteriorMaximum`, `AtModelLimit(ModelLimit)`, `BoxLimited`, `NotIdentified`,
or `Stalled(StallReason)`; `ets::Fit` does not use `AtModelLimit`); `logistic::Fit` keeps public
fields including `converged: bool` and has no `status()`. `bgbb::fit_problem` is removed.
`fit.converged()` returns `true` **only** for `FitStatus::InteriorMaximum`, never for `AtModelLimit`.
A 0.2.2 caller that checked `if fit.converged` before forecasting should switch to
`if fit.is_qualified()` (or match `fit.status()`) if it also wants forecasts from a kept limit model
(`AtModelLimit`, returned with a `Some(ModelLimit)` warning in `FitPrediction`, `FitForecast`, or
`FitMean`), or keep `if fit.converged()` if it wants interior-maximum fits only (for example when it
requires `log_covariance()`, which is present only at `InteriorMaximum`). For the lifetime and
spending models, when a limit model is kept, `fit.log_likelihood()` is the limit model's total,
`fit.limit_model()` holds its estimates, and `fit.search_log_likelihood()` holds the total at
`fit.parameters()`.

```rust
// 0.2.2
let fit = bgnbd::fit(&histories)?;
if fit.converged {
    let p = fit.predict(customer, 12.0)?;
    println!("{}", p.expected_purchases);
}
```

```rust
// 0.3.0
let fit = bgnbd::fit(&histories)?;
if fit.is_qualified() {
    let f = fit.predict(customer, 12.0)?;
    if let Some(limit) = f.warning { eprintln!("limit model: {limit}"); }
    println!("{}", f.prediction.expected_purchases);
}
```

**Answer names.** BG/BB answers match the naming of the other purchase models, with the timing in
the name where it differs.

```rust
// 0.2.2
let a = bgbb::predict(p, h, 5)?;
let alive = a.probability_alive;
let more = a.expected_future_purchases;
```

```rust
// 0.3.0
let a = bgbb::predict(p, h, 5)?;
let alive = a.probability_active_next_opportunity;
let more = a.expected_purchases;
```

**History fields.** The fields say what they hold. `last_repeat_age` is the age at the last repeat
purchase, measured from acquisition, not the time since that purchase; a history built with the time
since the purchase is still valid input and gives a wrong answer without an error.

```rust
// 0.2.2
let h = bgnbd::History { x: 3, tx: 8.0, t: 12.0, weight: 1.0 };
let g = bgbb::History { n: 6, tx: 4, x: 2, weight: 1.0 };
```

```rust
// 0.3.0
let h = bgnbd::History::new(3, 8.0, 12.0);
let g = bgbb::History::new(6, 4, 2);
```

**RFM.** The scoring mode is an enum (`Scoring::Independent` or `Scoring::Nested`), and the total is
wide enough for any three bands.

```rust
// 0.2.2
let s = rfm::scores(&r, &f, &m, 5, true)?;
let total: Option<u8> = s[0].total();
```

```rust
// 0.3.0
let s = rfm::scores(&r, &f, &m, 5, rfm::Scoring::Nested)?;
let total: Option<u16> = s[0].total();
```

**Non-exhaustive types.** Results, diagnostics, status/reason enums and settings carry
`#[non_exhaustive]`: `ErrorKind`, `Bound`, `FitStatus`, `ModelLimit`, `StallReason`; BG/NBD, BG/BB
and Pareto/NBD `Prediction`, every `Fit`, `FitPrediction`, `FitForecast`, `FitMean`, `LimitModel`,
`PurchaseRates`/`Purchase`/`Dropout`, `bgbb::DiscountedTransactions` and `sbg::DiscountedLifetime`;
BG/NBD, BG/BB, sBG, Pareto/NBD, exponential-gamma, gamma-gamma and ETS `Diagnostics`;
`rfm::Scoring`; `ets::FitReason`, `Termination` and `FitOptions`; `bgbb::FitOptions` (constructed with
`FitOptions::new`); `networks::BuildSettings`,
`GreedySettings`, `LouvainSettings`, `VisitOrder`, `Coverage`, `Network`, `Level`, `LouvainResult`
and `Communities`; `tsb::OutputBudget` (constructed with `OutputBudget::new`), `Estimate`, `Step`
and `Filter`; and `logistic::Data`. Match on these enums with a wildcard arm, and build settings
structs from `Default::default()`.

### Changed outputs and behavior against 0.2.2

Every output or refusal of a 0.2.2 function that changes in 0.3.0 is listed below with the function
name. All comparisons against 0.2.2 compare the same platform (Linux x86_64 or macOS arm64);
transcendental functions (`exp`, `ln`, `powf`) may differ in their last bits across platforms or C
math library versions.

#### Shared error types, fit status and bounded optimizer

- **Typed errors (`marketing::Error`, `ErrorKind`, `Bound`).** `Error` now exposes `kind() ->
  ErrorKind`, `value() -> Option<f64>` and `fit_status() -> Option<FitStatus>`, implements
  `PartialEq` without `Eq` (because it can carry `f64`), and cannot be constructed outside the
  crate. Messages of existing refusals stay those of 0.2.2 unless a new text is noted below.
  Specific kind assignments include: `cost_metrics` `OutOfRange` apart from `InvalidInput`;
  `clv::finite_multiple` and `clv::window_multiple` `BelowNormal` (with the computed value) apart
  from `OutOfRange`; `clv::infinite_multiple` `InvalidInput`, `NotConvergent`,
  `InsufficientPrecision` and `OutOfRange`; `sbg::survival`, `retention`, `duration_probability` and
  `mean_churn` `BelowNormal` (with the computed probability); the BG/BB work budgets `WorkLimit`;
  and sBG parameters with a nonfinite sum `InvalidInput`.
- **Bounded search penalty and overflow edge (`bgnbd::fit`, `bgbb::fit`, `sbg::fit`).** When an
  objective value is not finite, the bounded Nelder–Mead search now scores that point with a fixed
  large penalty (`1e100`) and keeps searching from that start instead of abandoning the start. A
  search that never finds a finite value still refuses. Fitted parameters, log likelihood and
  convergence flags change from this rule only for data whose likelihood is nonfinite at starting
  points (for example pooling weights near `f64::MAX`). For `sbg::fit` (and `gamma_gamma::fit`), a
  search that met a nonfinite objective value and ended with a total weighted log likelihood within
  a factor of two of `f64::MAX` (`at_overflow_edge`) is refused because it cannot be told apart
  from one stopped at the overflow edge. `bgnbd::fit` and `bgbb::fit` divide every weight by the
  largest weight before summing, so weight scale cannot make their search sum overflow; they drop
  the earlier refusal on nonfinite sum-of-weights alone and still refuse when the total log
  likelihood on the caller's weight scale is not finite.

#### RFM (`rfm`)

- **`rfm::scores`:** empty columns now return `Ok(Vec::new())` and a column whose values are all
  `NaN` now returns `None` bands on that dimension; 0.2.2 refused both.
- **`rfm::RfmScore::total`:** now returns `Option<u16>`. Three bands whose sum exceeds 255 (for
  example `100-100-100`) now return that sum (`Some(300)`) where 0.2.2 returned `None` (`397` of
  `11,090` rows in `tests/fixtures/rfm/cases.json`).

#### Constant-margin CLV (`clv`)

- **`clv::infinite_multiple` and `clv::constant_margin_value`:** now refuse (`ErrorKind::InsufficientPrecision`)
  when the exact rounding error of `1 + d` (computed with two-sum) exceeds `1e-9` of the computed
  denominator `1 + d - r` while exact `1 + d - r > 0`, with `"The discount rate is too small for the infinite-horizon CLV:
  rounding one plus the discount would move the value by more than 1e-9 relative. Use
  clv::finite_multiple over a stated horizon, or longer periods."` In 0.2.2, with retention one step
  below one (`0.9999999999999999`), `d = 1e-17` returned `9007199254740991` (9% above exact) and
  `d = 1e-16` returned the same value (90% above exact). A refusal requires a multiple above about
  nine million periods; at `r = 1`, every discount from `1.12e-7` per period up still answers. Where
  `r = 1` and a positive discount rounds away in `1 + d`, 0.2.2 returned the divergence error; 0.3.0
  returns this precision error. Where the exact denominator is zero or negative, the divergence error
  stays. Ordinary valid calls keep 0.2.2 bits. Discount arguments are named `rate_per_period` and
  margin arguments `margin_per_period`.

#### BG/NBD (`bgnbd`)

- **`bgnbd::predict` and `bgnbd::Fit::predict` (certified ordinary forecasts outside
  `|a - 1| <= 1/64`):** outside the near-one band, a positive-horizon forecast now returns a value
  only when an outward-rounded enclosure of the model's exact value shows it within `1e-9` relative
  (below `2^-1022`, within `1e-9 * 2^-1022` absolute), assuming the platform's `exp` and `ln_1p` are
  accurate to four machine epsilons. Where the conditional mean of 0.2.2 passes the enclosure it is
  kept bit for bit; where it is proved more than `1e-9` off it is replaced; where the error sits
  within about `1e-5` of `1e-9` and cannot be decided, the forecast returns the midpoint of an
  enclosure narrow enough to lie within `2.5e-10` of the exact conditional mean (after checking all
  three fields against `1e-9`); otherwise it refuses with `"unqualified BG/NBD original-parameter
  enclosure"` or `"unqualified BG/NBD active-posterior enclosure"`.
  - Observed on the answer keys and samples in the crate's repository: 0.2.2 missed 71 of 103 keys
    of `tests/fixtures/bgnbd_accuracy` by more than `1e-9` (the shortest horizons with no correct
    digit) and all 25 keys of `tests/fixtures/bgnbd_earlier_errors` by `1.1e-9` to `2.3e-6`. On a
    300,000-forecast sample (parameters `1e-12` to `2e12`, `x` up to `u32::MAX`, horizons `8e-22` to
    `5e15`), 60,693 conditional means change (on 357 of 365 resolved at 110 digits, 0.2.2 was
    `1.01e-9` to `7.1e6` relative off and every 0.3.0 value is within `5.6e-10`; near the corner of
    the fit box, 14,327 of 37,500 change, 0.2.2 up to `1.1e-7` off, 0.3.0 within `8.6e-12`), 11,467
    values of 0.2.2 refuse (all with `x >= 8.4e6`, `x >= 1,000` or a parameter outside `1e-4..1e4`,
    or horizon `>= 1e5`), and 282 zero-repeat refusals (`"unstable BG/NBD hypergeometric series"`)
    now answer through a short posterior series (within `6.3e-12` on 113 resolved). The undecided-
    forecast midpoint answers 2 refusals in 340,000 forecasts and all 13 such cases of
    `tests/fixtures/bgnbd_boundary_fits` (within `1.2e-10` of the key).
  - Cost on one Linux x86_64 server: an ordinary forecast took 161 ns in 0.2.2 and a fit-box corner
    forecast 107 ns. In 0.3.0 an interior forecast on the fixture base `m03` took 479 ns.
- **`bgnbd::predict`, `bgnbd::Fit::predict`, `bgnbd::Predictor::probability_active`, `predict` and
  `predict_lanes` (probability of being active, at every horizon including 0 and inside the near-one
  band):** log odds are now formed with `b + (x - 1)` (exact at `x = 1`) and
  `ln_1p((T - tx) / (alpha + tx))` in place of `ln((alpha + T) / (alpha + tx))`. Only the
  probability (and `expected_purchases` through it) changes; the conditional mean keeps its bits.
  - Observed on the samples in the crate's repository (`tools/reference/bgnbd_boundary_fits/measure.py`):
    on the twelve regular-buyer bases of `tests/fixtures/bgnbd_customer_bases`, the largest error in
    `probability_active` fell from `1.84e-9` to `1.7e-14`; on `tests/fixtures/bgnbd_boundary_fits`
    (297 forecasts), the largest error fell from `1.84e-9` (and 100% at `b = 1e-17`, where 0.2.2
    returned 0 for an exact `6.3e-18`, so positive-horizon forecasts that refused or returned 0 in
    0.2.2 now answer) to `1.4e-14`; at `x = 1, b = 1e-8`, error fell from `6.1e-9` to `2.3e-15`. In
    the 300,000-forecast sample, 68,146 probabilities change, 3,311 refusals now answer, and every
    new probability is within `2.7e-13` of exact. Where both 0.2.2 and 0.3.0 check against `1e-9`,
    `expected_purchases` differ by at most `2e-9` (at most `9.985e-10` observed) and can move
    slightly farther when the old probability error had partially cancelled the conditional-mean
    error (at most `9.9e-16` at seven horizons up to 104 weeks and `2.9e-12` on 30,000 monthly-walk
    draws on the regular-buyer bases).
  - New refusal inside `|a - 1| <= 1/64`: a forecast now refuses when a positive probability times
    the conditional mean falls below the normal range (20 forecasts in a 40,000-input whole-range
    block with `x = 1` and `b` from `4e-323` to `2.7e-64` where 0.2.2 returned `0.0`: 18 were wrong
    and 2 lay below `1e-9 * 2^-1022`).
- **`bgnbd::predict` inside `|a - 1| <= 1/64` (zero-repeat long-horizon recovery and known
  large-`r` refusals):** for a history with `x = 0, tx = 0`, `0 < r <= 1` and `|a - 1| <= 1/64`, a
  forecast that the near-one series refuses is now tried with a positive purchase-count mixture and
  returns a value when tail plus rounding stays within `1e-11`. No 0.2.2 answer changes a bit. In a
  25,000-input sample aimed at this region, 11,708 refusals became answers with errors up to
  `9.66e-12`. Inside the same band (`|a - 1| <= 1/64`), `bgnbd::predict` and `bgnbd::Fit::predict`
  still refuse ordinary `r > 1` inputs (including moderate `r` around `15..=25` over multi-month to
  yearly horizons) or very long horizons with `"unstable BG/NBD near-one series or numerical range"`
  even where just outside the band (`|a - 1| > 1/64`) answers: for example `(0, 0, 13)` with
  `b = 0.76, a = 1.0` refuses at `r = alpha = 50` for `h = 13, 26, 52` (and at band endpoints
  `a = 63/64`, `65/64` for `h = 52`), while `a = 0.98` and `1.02` answer (`3.720122398365241` and
  `3.5273631619523016`); `r = alpha = 25` answers `2.397528977952734` at `h = 13` and refuses at
  `h = 26, 52`; `r = alpha = 15` answers through `h = 52` and refuses at `h = 104`; and
  `r = alpha = 1000` on `(3, 10, 13)` refuses at `h = 13`.
- **`bgnbd::fit` (weight normalization, two-median starts, time-unit rescaling, 9 limit models,
  second search from limit starts, exact Newton screen and `FitStatus`):**
  - **Weights and starts:** weights are divided by the largest weight before summing, and the search
    minimizes minus the weighted mean log likelihood. Validated rows with zero weight or
    a ratio rounded to zero contribute nothing to the objective. Equal positive weights
    give unit ratios. The total and covariance still depend on the weight scale. When weights are unequal and the weighted median observation age differs from the
    plain median, the fit searches from both medians and keeps the higher total (ties keep the
    first). Row order can still move a BG/NBD fit (and on a flat ridge near a status edge, its
    status); sort the rows before fitting for an order-independent result.
  - **Time-unit rescaling:** before searching, `bgnbd::fit` divides times by the pooled repeat gap
    `c = sum(w tx) / sum(w x)` (clamped so `ln alpha` starts stay at least 1 log unit inside
    `[-12, 16]`) and returns `alpha * c` and the caller-unit total. When `c != 1`, it also searches
    on the times as given and keeps that run only if its mean total exceeds the rescaled run's `l`
    by more than `1e-10 (1 + |l|)`. On 2,000 small bases fitted in weeks, days, seconds and
    milliseconds (`tools/reference/bgnbd_time_scale/units.py` in the crate's repository), converged
    fits changed from 220, 207, 197 and 0 to 181 in all four units, with 1,935 identical across all
    four units (none before).
  - **Identification, 9 limit models, second search and exact screen:** on data with no counted
    history having `x >= 3` or (`x == 2` and `tx < T`), only `a / b` is identified and the fit
    reports `FitStatus::NotIdentified` (`converged() == false`, no covariance, checked forecast
    refuses). Otherwise the fit fits nine limit models (`PurchaseRates::{Gamma, Common}` paired with
    `Dropout::{Beta, Common, Polarized, Never, Immediate}`, excluding `(Gamma, Beta)`), compares
    them with the first search's end, and runs one second search of the full model from seven starts
    placed 3 log units inside `[-12, 16]` along the fitted non-immediate limit paths, replacing the
    first end only when mean cost falls by more than `1e-10 (1 + |m|)` (and, when a limit model won
    first, changes the comparison outcome). A strictly higher limit model (or a simpler nested limit
    within `1e-10 (W + |t|)` and still strictly above the search's point) gives
    `FitStatus::AtModelLimit(limit)` (`NoDropout`, `CommonDropout`, `PolarizedDropout`, or
    `CommonPurchaseRate`) with `limit_model()` set and `log_likelihood()` equal to the limit model's
    total. Otherwise the exact score and Hessian in `(ln r, ln alpha, ln a, ln b)` are tested by the
    Newton screen and wall test (`1e-4`), giving `InteriorMaximum`, `BoxLimited`, or
    `Stalled(SolverExhausted | UnstableScore | Nonstationary)`.
  - **Changed outputs and refusals:** `parameters()`, `log_likelihood()`, `converged()`,
    `status()`, `limit_model()`, `search_log_likelihood()`, `log_covariance()` and `Fit::predict()`.
    Checked `Fit::predict()` answers under `InteriorMaximum` (`warning: None`) and under
    `AtModelLimit` from `limit_model()` (`warning: Some(limit)`, accurate within `1e-10` relative
    in the normal range and `1e-9 * 2^-1022` below it), and refuses under `NotIdentified`
    (`"The BG/NBD fit is not identified: ..."`), `BoxLimited`, `Stalled`, nonfinite total,
    `> 65,536` expected purchase events under `(Common, Beta)` dropout, or nonfinite limit forecast.
    At extreme weights near `f64::MAX`, discovering a higher interior maximum with a larger positive
    log likelihood can now overflow the caller-scale total and refuse where a lower limit model
    stayed finite (for example small base 4556 of seed 20261124 scaled by `2^1023`).
  - **Observed sizes (Linux x86_64, release, tools under `tools/reference/` in the crate's
    repository):** on 20,000 small bases (`tools/reference/bgnbd_two_starts/generate.py`, seed
    20261124), after the second search 1,973 are `InteriorMaximum` (including all 77 bases previously
    missed against the 192-Halton multi-start 50-digit oracle, leaving 0 of 20,000 small bases and
    0 of 35 large bases missed against that oracle), 17,536 are `AtModelLimit` and 491 are
    `NotIdentified`; `575,542` previously refused forecasts now answer from a limit model, while
    1,418 forecasts on 187 `NotIdentified` bases now refuse. On the 52 simulated bases of
    `tests/fixtures/bgnbd_customer_bases`, 21 are `InteriorMaximum`, 30 `AtModelLimit` (all 12
    regular-buyer bases `r00`..`r11` at `CommonPurchaseRate`, 8 `CommonDropout`, 6 `NoDropout`, 4
    `PolarizedDropout`), and `m01` is `NotIdentified`; 7,320 previously refused forecasts now answer
    and the 268 forecasts of `m01` now refuse. Fit times on bases of 1,000 to 100,000 customers are
    `0.30 s` vs `0.044 s` in 0.2.2 at `1,000`, `3.6 s` vs `0.50 s` at `10,000`, and `34 s` vs
    `5.2 s` at `100,000` (`6` to `7.5` times 0.2.2; that time buys the limit models and the second
    search, which is how the fit reports its status); checked forecasts at a limit take `16–261 ns`.
- **New BG/NBD items in 0.3.0:** `Fit::log_covariance()` (inverse of minus the exact Hessian
  `((-H)^-1 / W) / w_max` via the crate's Cholesky solver with relative pivot floor and scaled
  condition limit `1e10`, independent of uniform positive weight scaling and present under
  `InteriorMaximum` unless an entry overflows at weights far below one such as `1e-321`; meets
  `1e-12 * kappa` on all 34 fits of `tests/fixtures/bgnbd_covariance` in the crate's repository),
  `Fit::purchase_rate_spread_not_identified()` (`r >= e^12`), `bgnbd::Predictor` (`LANES = 8`,
  `Predictor::predict(&mut self, horizon)`, `Predictor::predict_lanes`,
  `Predictor::probability_active`), `bgnbd::total_log_likelihood`, `bgnbd::validate_histories`,
  `bgnbd::LimitModel`, `bgnbd::PurchaseRates`, `bgnbd::Dropout`, `bgnbd::FitPrediction`.

#### Shifted beta-geometric (`sbg`)

- **`sbg::survival`, `sbg::retention`, `sbg::expected_lifetime`, `sbg::log_likelihood` (extreme-input
  accuracy and new refusals):** renewal indices are added to the shapes without losing a tiny `beta`
  or `alpha + beta`, and `log_likelihood` uses a compensated sum of `log1p` losses keeping subnormal
  ratios with an error bound of one subnormal unit per count.
  - **Corrected values and recovered refusals:** ordinary inputs are unchanged or differ in the last
    digits; extreme inputs where 0.2.2 lost digits or rounded to zero can change substantially (for
    example `expected_lifetime(1 + 2^-52, 8.653705170743493e-17)`: `1.0` -> `1.3897282338233454`;
    `log_likelihood(1.857511516760579e-42, 370.66925903684233, &[839; 13])`: `0.0` -> `-4.97e-41`).
    In a 22,000-input sweep per function, `survival`, `retention` and `expected_lifetime` changed
    only where `beta` or `alpha + beta` was below `1/16` (392 checked values at 2,600 bits have
    largest error `1.14e-11`). Smallest normal shapes (`alpha = beta = 2^-1022` giving `0.5` at
    period 1) and tiny negative likelihoods now answer where 0.2.2 refused; in a 24,000-input
    extreme likelihood sweep, 14,546 refusals of 0.2.2 plus 651 subnormal-ratio cases now answer
    within `1.5e-15` relative of 100-digit log-beta (258 of those 651 had been answered by 0.2.2 up
    to `8.7e-4` off).
  - **New refusals:** `survival` and `retention` refuse (`ErrorKind::BelowNormal`, carrying the
    value) when the value is zero or a subnormal unresolvable within `2e-12` relative (0.2.2
    returned `0.0`, e.g., `alpha = 6.890238879584286e199, beta = 3.4680247676941105e145`, period 32;
    3,169/22,000 survival and 10 retention inputs in the sweep). `log_likelihood` refuses when the
    compensated sum cannot resolve within `2e-14` (2/24,000 extreme all-surviving cohorts where
    0.2.2 returned `0.0`). Both `log_likelihood` and `fit` now refuse cohorts with more than 10,000
    observed periods (the fit before any optimization).
- **`sbg::fit` and checked `sbg::Fit` forecasts (`survival`, `retention`, `expected_lifetime` and
  new methods):**
  - Fitted parameters and curves move where the search passes through changed likelihoods (249/306
    in the extreme sweep, parameters up to `1.8e-4`, curves up to `2.5e-5`).
  - **Fit status, 4 limit models and exact rules:** after the unchanged 4-start search in
    `[-12, 12]^2`, `sbg::fit` decides `FitStatus` using exact integer rules (`NoDropout`,
    `ImmediateDropout`, `PolarizedDropout`, head-rate `CommonDropout`, and closed-form two-period
    maximum), limit-model comparison (`sbg::LimitModel::{Never, Common, Polarized, Immediate}`), and
    the exact Newton screen and wall test (`1e-4`). `converged()` is `status() == InteriorMaximum`
    (so some fits that 0.2.2 called converged become `AtModelLimit(CommonDropout)`, `BoxLimited`, or
    `Stalled`).
  - **Checked forecasts at a model limit:** `sbg::Fit::survival`, `retention`, `expected_lifetime`,
    `duration_probability`, `discounted_lifetime`, `discounted_remaining_lifetime` and
    `discounted_series` return `Result<sbg::FitForecast<T>, Error>`, keeping the free function's
    bits (`warning: None`) at `InteriorMaximum` and answering from the closed-form limit model
    (`warning: Some(limit)`) at `AtModelLimit`. Small cohorts that 0.2.2 called converged but whose
    exact maximum is common churn now forecast from common churn (for example `[29, 15, 7, 3, 2]`
    and `[7, 4, 1, 1]`: period-1 retention `0.499999089...`/`0.499999490...` -> `0.5`, survival at
    120 `7.703e-37`/`7.701e-37` -> `7.523e-37`, expected lifetime `2.000003`/`2.0000045` -> `2.0`).
  - **New refusals at a model limit:** under `ImmediateDropout`, retention after period 1, residual
    values after period 1, `expected_lifetime` and undiscounted values refuse; under `NoDropout` and
    `PolarizedDropout`, undiscounted values refuse; `discounted_series` refuses relative tolerance
    below `2^-50`; cohorts of `>= 2^53` customers whose ratio rounds to 1 refuse checked forecasts.
  - **Observed sizes (Linux x86_64, release, `tools/reference/sbg_fit_status` and
    `sbg_limit_forecasts` in the crate's repository):** on 3,000 simulated cohorts (seed 20261205),
    2,207 are `InteriorMaximum` (26,484 forecasts keep their values, `warning: None`), 791 are
    `AtModelLimit` (9,492 forecasts answer from the limit model with a warning; totals are higher by
    `1.8e-9` to `0.174`), and 2 are `Stalled(Nonstationary)`; on 1,000 weak-heterogeneity cohorts
    (seed 20261207), 1 fit is `Stalled(UnstableScore)` (condition number `1.2e10`). Fit times for 1,000,000-customer cohorts were 10–20 ms at 100 periods and 0.17–1.15 s at
    10,000 periods; `sbg::fit` takes about `4` to `10` times 0.2.2 (`2.1 ms` vs `0.3 ms` at `1,000`
    customers × `52` periods, and `0.27 s` vs `0.069 s` at `100,000` customers × `10,000` periods).
- **New sBG items in 0.3.0:** `sbg::Parameters::validate`, `sbg::Fit::log_covariance()` (central-
  difference `1e-3` Hessian inverted via Cholesky with pivot floor `1e-8`, present only at
  `InteriorMaximum`), `sbg::duration_probability`, `sbg::discounted_lifetime`,
  `sbg::discounted_remaining_lifetime`, `sbg::discounted_series` (with `DiscountedLifetime`,
  1,000,000-term cap, and fast tail-bound skipping: returning identical bits on all 203
  `tests/fixtures/sbg_series_bits` cases in `0.44 ms`, `4.5 ms` and `46 ms`
  at `d = 0.1, 0.01, 0.001` for Regular segment `alpha = 0.704, beta = 1.182` from Fader & Hardie
  2007, and about `0.06 s` on
  `1,000,000`-term cap refusals), `sbg::mean_churn`, `sbg::geometric_log_likelihood`,
  `sbg::geometric_baseline` (`sbg::Geometric`), `sbg::mean_churn_discounted_lifetime`,
  `sbg::LimitModel`, `sbg::FitForecast`.

#### BG/BB (`bgbb`)

- **`bgbb::log_likelihood`, `bgbb::predict`, `bgbb::fit`, `bgbb::Fit::predict` (exact integer beta
  shapes):** each second beta shape is now formed as `beta + (n - x)`, `beta + (tx - x)` and
  `beta + ((tx - x) + j)` instead of left-to-right `beta + n - x`, preserving a small `beta` against
  long histories.
  - **Corrected values and recovered refusals:** at `beta = 1e-12, n = x = tx = 100`, log-likelihood
    error fell from `5.3e-3` to `7.4e-14`; at `n = 10,010, tx = x = 10,000`, `probability_active_next_opportunity`
    error fell from `0.82` to `1.2e-13`. On a 25,000-input extreme sweep (`1e-300` to `1e6`, up to
    `1,000,000` opportunities), 9,396 log likelihoods and 9,467 forecasts that 0.2.2 refused now
    answer (e.g., `alpha = 1, beta = 1e-300, gamma = 1, delta = 3, n = tx = x = 1` gives
    `ln(3/4)`, `0.8` and `0.8`). On a 25,000-input ordinary sweep (`0.05` to `20`, up to `520`
    opportunities), 7,240 log likelihoods and 7,092 forecasts move in their last digits (by at most
    `6.8e-13` and `1.4e-12` relative). Parameters below about `1e-300` or above `1e6` still carry no
    accuracy claim.
- **`bgbb::probability_active_next_opportunity_no_heterogeneity` (renamed from
  `probability_alive_no_heterogeneity`):** when the history probability falls below `2^-970` or the
  alive path below `2^-1022`, the ratio is now computed in logarithms after cancelling the common
  factor, answering where 0.2.2 refused or lost subnormal digits (for example `n = 1963, tx = 1960,
  x = 1301, p = 0.72, q = 0.07` now returns `0.14843142151820405`; 313 cases in
  `tests/fixtures/prediction_corners/`). Exact zero-probability histories still refuse.
- **Work budgets (new refusals, `ErrorKind::WorkLimit`):**
  - `bgbb::log_likelihood`, `bgbb::history_probability_no_heterogeneity`, and
    `bgbb::probability_active_next_opportunity_no_heterogeneity` refuse histories with
    `n - tx > 1,000,000` (`ErrorKind::WorkLimit`) before any step. For extreme histories near
    `u32::MAX` (`~4.29e9`) with `n - tx <= 1,000,000`, `ln_beta` subtracts log-gamma terms near
    `n ln n` (`~9e10`), leaving roughly seven significant digits (documented in `bgbb`).
  - `bgbb::predict`, `bgbb::Fit::predict`, `bgbb::discounted_expected_purchases`, and
    `bgbb::Fit::discounted_expected_purchases` refuse `future_periods + 2 * (n - tx) > 1,000,000`
    (with `future_periods = 0` for the discounted functions) before any step, with no partial
    prediction.
  - **`bgbb::fit` and `bgbb::fit_with_options` (runtime recurrence budget, `ErrorKind::WorkLimit`):**
    `0.2.2` had no work limit on `bgbb::fit`. Version 0.3.0 counts the historical
    recurrence steps (`n - tx` over visited distinct counted histories with a nonzero pooled
    relative weight) actually performed across every phase of the fit—Nelder–Mead search,
    limit-model searches, multi-start trust-region Newton search, winner re-evaluation, limit
    refinement, kept-limit check, and exact-derivative screen (with `O(1)` `ln_beta` and
    Euler–Maclaurin fallback for `n > 1,024`)—and stops immediately with `ErrorKind::WorkLimit` if
    a step or evaluation would exceed the default `4,000,000,000`-step budget
    (`FitOptions::default()`, backed by internal `DEFAULT_FIT_WORK_STEPS = 4_000_000_000`).
    `bgbb::fit_with_options` lets callers supply a custom `FitOptions` (`max_work_steps: u64`).
    Callers that hit the default ceiling can pool observation periods (for example daily into
    weekly) or pass a larger ceiling through `fit_with_options`. `Diagnostics::work_steps` records
    the counted recurrence steps and `Diagnostics::evaluations` counts likelihood and
    derivative-kernel evaluations across all fit phases. Both fields are new in 0.3.0.
    Under this 4,000,000,000-step ceiling, realistic synthetic multi-year bases stay admitted
    while `sum(n - tx)` over distinct histories stays below about 2.7 million. Measured on
    separate synthetic bases generated for this measurement, not the fixture bases:
    `10,000 × 365` with `sum(n - tx) = 460,784`, `100,000 × 156` with `402,201`, `100,000 × 365`
    with `1,863,518` using `2.63e9` steps, and `10,000 × 1,095` with `1,760,183` using `2.52e9`
    steps fit, whereas `100,000 × 730` (`sum(n - tx) = 5,065,752`) refuses `ErrorKind::WorkLimit`
    after about 2 minutes for that base, once all 4,000,000,000 steps are spent (pass
    `FitOptions::new(16_000_000_000)`, which finishes in `7.58e9` steps, or pool observation
    periods), while compact extreme histories such as
    `n = u32::MAX, tx = 0` refuse on evaluation 1 before entering their loop. Histories with zero
    weight or an underflowing pooled relative weight remain excluded from a fit and its work count;
    the count does not change the arithmetic or summation order of an admitted calculation. Answer key:
    `tests/fixtures/bgbb_fit_budget` (6 synthetic realistic bases verified by two independent
    high-precision routes in `tools/reference/bgbb_fit_budget/generate.py`); tests:
    `tests/bgbb_forecast_budget.rs` and `tests/bgbb_fit_budget.rs`.
- **`bgbb::fit`, `bgbb::Fit::predict`, `bgbb::Fit::discounted_expected_purchases` (weighted fits,
  identification, 15 limit models, multi-start Newton search and `FitStatus`):**
  - **Weights and row order:** weights are divided by the largest weight and pooled ratios of
    identical histories are added in ascending order, making BG/BB fits independent of row order.
    Valid histories whose ratios are zero are excluded from `distinct_histories()`.
    Equal positive weights yield unit ratios. Pooling integer counts can change
    rounding compared with repeating unit rows. For example, on a 22-history cohort of `3,000` synthetic customers (`n = 6`, maximum count
    `1,266`) against `3,000` expanded unit rows,
    log likelihood differs by `2.163e-16` relative (`-8410.539593917894` vs. `-8410.539593917896`,
    1 ULP) and fitted parameters by up to `4.997e-7` relative (`alpha`: `1.4773151833761065` vs.
    `1.4773147627329997`, `2.847e-7`; `beta`: `1.6495285478526078` vs. `1.6495285193855960`,
    `1.726e-8`; `gamma`: `0.5634129846585980` vs. `0.5634129012724580`, `1.480e-7`; `delta`:
    `1.6958901364782204` vs. `1.6958892890089732`, `4.997e-7`).
  - **Identification, 15 limit models, multi-start Newton search and exact screen:** `bgbb::fit`
    reports `FitStatus::NotIdentified` when no counted history has `opportunities >= 3` or none has
    `repeat_purchases >= 1`. On identified data, it runs the 4-start Nelder–Mead search in
    `[-12, 12]^4`, fits the 15 limit models (`Purchase::{Beta, Common, Polarized, Certain}` paired
    with `Dropout::{Beta, Common, Polarized, Never}`, excluding `(Beta, Beta)`), and runs a bounded
    trust-region Newton search (`limits+newton16`) from the Nelder–Mead end, starts at log-parameter
    depth 3 along each fitted limit path, four fixed starts and 12 Halton starts, replacing the
    Nelder–Mead end only on weighted mean log-likelihood gain `> 1e-10 * (1 + |f0|)`. On
    `bgbb-A-many_tiny` in `tests/fixtures/weighted_fits` of the crate's repository (where 0.2.2 stops
    at a lower local maximum), `bgbb::fit` now reaches the global
    maximum (within `3.54e-8` in log parameters and `-5.329e-15` in log likelihood). A strictly
    higher limit model (or nested simpler limit within `1e-10 * (1 + |best|)` and strictly above the
    search's point) sets `FitStatus::AtModelLimit(limit)` (`NoDropout`, `CommonDropout`,
    `PolarizedDropout`, `CommonPurchaseRate`, `PolarizedPurchase`, or `CertainPurchase`),
    `limit_model()` and `log_likelihood()`; otherwise the exact Newton screen and wall test (`1e-4`)
    assign `InteriorMaximum`, `BoxLimited`, or `Stalled`.
  - **Checked forecasts at a model limit:** `Fit::predict` and `Fit::discounted_expected_purchases`
    return `Result<bgbb::FitForecast<T>, Error>`, keeping the free function's bits (`warning: None`)
    at `InteriorMaximum`, answering from `limit_model()` (`warning: Some(limit)`, using log-space
    precision when active probability underflows) at `AtModelLimit`
    (refusing histories with probability zero under that limit model with `"The BG/BB limit model
    gives this history probability zero; no forecast is available."`), and refusing under
    `NotIdentified`, `BoxLimited`, or `Stalled`.
  - **Measured fit cost and worst-case budget runtime (`opt-level = 3`, Linux x86_64):**
    On the six sealed synthetic bases in `tests/fixtures/bgbb_fit_budget`, release fit times against
    `0.2.2` and consumed `work_steps` vs. the `4,000,000,000`-step default budget are:
    - `sim_10000_365` (`10,000` customers, `365` periods, `1,976` distinct): `40.203s` vs.
      `26.890s` in `0.2.2` (`1,424` evals, `656,156,416` steps, `6.10x` margin; `15.00` equal LL
      digits vs. `0.2.2`, `0.000` rel diff vs. 50-digit key)
    - `sim_100000_156` (`100,000` customers, `156` periods, `6,260` distinct): `40.125s` vs.
      `29.751s` in `0.2.2` (`1,461` evals, `590,416,398` steps, `6.77x` margin; `14.94` equal LL
      digits vs. `0.2.2`, `1.658e-15` rel diff vs. key)
    - `sim_100000_104_cohorts` (`99,944` customers, `104` cohorts, `23,712` distinct): `82.611s`
      vs. `63.871s` in `0.2.2` (`1,449` evals, `1,076,511,366` steps, `3.72x` margin; `14.46`
      equal LL digits vs. `0.2.2`, `8.233e-15` rel diff vs. key)
    - `sim_10000_365_low` (`10,000` customers, `365` periods, low-activity/high-dropout, `3,856`
      distinct): `51.848s` vs. `57.178s` in `0.2.2` (`1,787` evals, `762,772,015` steps, `5.24x`
      margin; `14.63` equal LL digits vs. `0.2.2`, `9.760e-15` rel diff vs. key)
    - `sim_100000_365` (`100,000` customers, `365` periods, `9,338` distinct): `194.330s` vs.
      `113.078s` in `0.2.2` (`1,485` evals, `2,780,515,485` steps, `1.44x` margin; `14.87` equal
      LL digits vs. `0.2.2`, `2.927e-15` rel diff vs. key)
    - `sim_10000_1095` (`10,000` customers, `1,095` periods, `2,102` distinct): `158.594s` vs.
      `100.461s` in `0.2.2` (`1,469` evals, `2,651,189,502` steps, `1.51x` margin; `15.11` equal
      LL digits vs. `0.2.2`, `1.922e-16` rel diff vs. key)
    - **Worst-case runtime before the default limit refuses:** the hostile two-row input
      `(347124, 0, 0), (3, 2, 1)` reaches `4,000,000,000` steps and returns `ErrorKind::WorkLimit`
      in **`164.208s`** (`41.05 ns/step`); across measured step rates (`41.05–69.89 ns/step`), a fit
      consuming all `4,000,000,000` counted steps runs for **about `164s–280s` (`~2.7–4.7 minutes`)**
      in release before stopping, while compact `u32::MAX` inputs refuse before step 1 in under 1 ms. Inputs with millions of
      distinct `n == tx` rows perform zero recurrence steps per evaluation and remain governed by
      distinct-row `ln_beta` cost.
- **New BG/BB items in 0.3.0:** `bgbb::FitOptions` (`#[non_exhaustive]`, `FitOptions::new`,
  `max_work_steps: u64`, default `4_000_000_000` via crate-private `DEFAULT_FIT_WORK_STEPS`),
  `bgbb::fit_with_options`, `bgbb::Diagnostics::work_steps` (alongside all-phase
  `Diagnostics::evaluations` and `Diagnostics::bounds`), `bgbb::discounted_expected_purchases` and
  `bgbb::Fit::discounted_expected_purchases` (`DiscountedTransactions`, equation (14) of Fader,
  Hardie and Shang 2010; 1,000,000-term cap with explanatory refusal `"BG/BB discounted-series
  precision was not reached within 1000000 terms because the per-period discount is small; ..."`),
  `bgbb::total_log_likelihood`, `bgbb::validate_histories`,
  `bgbb::Fit::purchase_heterogeneity_not_identified()`,
  `bgbb::Fit::dropout_heterogeneity_not_identified()` (`>= e^11`), `bgbb::LimitModel`,
  `bgbb::Purchase`, `bgbb::Dropout`, `bgbb::FitForecast`.

### New in 0.3.0

- **Optional `serde` feature:** off by default; derives `Serialize` and `Deserialize` on the
  parameters, histories and predictions of BG/NBD, BG/BB, Pareto/NBD, sBG, exponential-gamma and
  gamma-gamma and on a few other plain results, and `Serialize` only on those models' fits, limit
  models and fit-forecast wrappers so a saved fit cannot be deserialized into a qualified one
  without checking. `licenses/README.md` records the crates enabled by the feature.
- **Additional `clv` functions:**
  - `clv::finite_multiple(r, rate_per_period, periods)` and `clv::window_multiple(r, rate_per_period,
    Window)` sum `(r / (1 + d))^t` over finite horizons or inclusive windows (optionally starting at
    period 0), answer where the infinite sum diverges, return `0.0` for an empty sum, and refuse
    overflow (`OutOfRange`) or positive sums below the normal range (`BelowNormal`, carrying the
    value).
  - `clv::per_period_discount(Discount)` (with `clv::DiscountConvention`) converts annual discount
    rates effectively (`(1 + a)^(1/k) - 1`) or nominally (`a / k`), refusing nonzero results outside
    the normal range.
  - `clv::per_period_retention(annual_retention, periods_per_year)` converts annual survival under
    constant conditional survival (`p^k = a`), preserving exact `0.0` and `1.0`.
  - `clv::discounted_transactions_value(margin_fraction, expected_spend, discounted_transactions)`
    computes equation (1) of Fader, Hardie and Lee (2005, "RFM and CLV", *Journal of Marketing
    Research* 42(4)) as the exact triple product (from exact integer significands) rounded once to
    binary64, independent of multiplication order; accepts negative margins, refuses
    `margin_fraction > 1` (`InvalidInput`), nonfinite inputs, negative spend or discounted
    transactions, overflow and nonzero results below `f64::MIN_POSITIVE`.
- **`adstock`:** `geometric_adstock(input, retention)`, `adstock_rows(rows, retentions)` and
  `adstock_half_life(retention)` (Clarke 1976). Two-step binary64 recurrence `A[t] = x[t] + r * A[t-1]`
  with `A[-1] = 0`, no fused multiply-add, gradual subnormal underflow preserved, `half_life(0) = 0`,
  refusals for out-of-range retentions (`retention = 1` refused in `adstock_half_life`), empty or
  jagged inputs, negative/nonfinite values, overflow and allocation failure, with no partial results.
- **`cost_metrics`:** `safe_ratio`, `cpm`, `cpc`, `cost_per_redemption` and `roas`. Divides before
  scaling, preserves exact signed zero, and refuses nonfinite inputs, nonpositive denominators,
  overflow, underflow of nonzero values and subnormal intermediates or results (relative error at
  most `2^-50` for admitted nonzero results).
- **`exponential_gamma`:** continuous-time contractual lifetimes (`survival`, `retention`,
  `expected_remaining_lifetime`, `median_remaining_lifetime`, `discounted_remaining_lifetime`,
  `log_likelihood`, `validate_histories`, `total_log_likelihood`, `fit`, `History::{new, with_weight}`,
  `Parameters`, `Fit`, `Diagnostics`, `LimitModel::{NoDropout, CommonDropout}`, `FitForecast`). Note
  `alpha` is the gamma rate parameter; `fit` refuses weighted mean time served outside about
  `3.6e-303..1.1e303`, normalizes weight ratios, reports unified `FitStatus`,
  exposes `Fit::cancellation_at_zero()` (checking the lower wall when a counted cancellation occurs
  at `t = 0`), and provides checked `Fit` forecast methods returning `FitForecast<T>` at both
  `InteriorMaximum` and `AtModelLimit` (closed forms `exp(-lambda t)`, `1 / lambda`,
  `ln 2 / lambda`, `1 / (lambda + delta)`, refusing unbounded `median_remaining_lifetime` at
  `lambda = 0`).
  - `discounted_remaining_lifetime` certifies a `1e-12` relative error bound (derived for shapes
    `r >= 2^-969`, about `2e-292`; the answer key's smallest shape is `1e-12`). `median_remaining_lifetime`
    refuses values outside the normal binary64 range or overflowing `alpha + t`.
- **`gamma_gamma`:** repeat-purchase spending (`log_likelihood`, `population_mean`,
  `conditional_mean`, `validate_histories`, `total_log_likelihood`, `fit`, `History`, `Parameters`,
  `Fit`, `Diagnostics`, `LimitModel::{CommonSpendRate, NoSpendVariation}`, `FitMean`).
  - `log_likelihood` uses a cancellation-free formulation that stays accurate at large `p * x` and
    `q` (within `11 * 2^-53 * (1 + |l| + |ln m| + |ln v|)` across all 7,773 representable cases up to
    `p * x = 4e13` of the 8,113-case `tests/fixtures/gamma_gamma_precision` key in the crate's
    repository).
  - `conditional_mean` decides `p * x + q > 1` in exact arithmetic and avoids cancellation near 1.
  - `fit` uses the crate's own Cholesky solver for Newton polishing, refuses nonfinite/underflowing
    `v` or limit-model rate/scale in the caller's amount units, reports unified `FitStatus`
    (`NotIdentified` when all counted averages are equal, `AtModelLimit(CommonSpendRate |
    NoSpendVariation)` when a limit model beats the search and is a local maximum with `T < 0`,
    `InteriorMaximum`, `BoxLimited`, or `Stalled`), and provides checked `Fit::population_mean()`
    and `Fit::conditional_mean()` returning `FitMean` (refusing `population_mean` under
    `NoSpendVariation` when `q <= 1`).
- **`pareto_nbd`:** continuous-time noncontractual repeat purchases (`log_likelihood`, `predict`,
  `discounted_expected_purchases`, `validate_histories`, `total_log_likelihood`, and experimental
  `fit`, with `History`, `Parameters`, `Prediction`, `Fit`, `Diagnostics`).
  - `discounted_expected_purchases` computes equation (2) of Fader, Hardie and Lee (2005, "RFM and
    CLV", *Journal of Marketing Research* 42(4)) at a continuous discount rate, certifying `1e-9`
    relative accuracy or refusing.
  - Distinct refusal texts for the three numerical support limits (`r < 1e-8`, `s < 1e-8`, and
    `r + x + s > 10,000`), with fit-specific texts for `fit` (`x >= 10,000`, central-difference) and
    checked `Fit` methods.
  - `fit` is marked experimental in 0.3.0; it admits at most 20,000 rows, refuses before searching
    when no positive-weight row has a repeat purchase (`"Pareto/NBD fit needs at least one customer
    with a repeat purchase: ..."`), uses relative weights, reports unified `FitStatus` (`InteriorMaximum`, `BoxLimited`, `Stalled`), and guards
    checked `Fit::predict` and `Fit::discounted_expected_purchases` on `InteriorMaximum`.
- **`logistic`:** unpenalized binary logistic regression (`prepare`, `Prepared::from_design`, `fit`,
  `predict`, `classify`, `Column`, `Data::{Numeric, Categorical}`, `Definition`, `Prepared`, `Fit`,
  `Term`, `Coefficient`, `Prediction`).
  - Deterministic preparation (numeric missing values imputed to median; categorical levels sorted in
    Unicode scalar order with first level baseline and missing entries encoded as all-zero dummies;
    64-term cap checked before allocation).
  - Standardises non-intercept columns before solving and maps coefficients and standard errors back
    to the caller's scale; checks for separation with a linear program confirmed in exact arithmetic
    before Newton steps (`"The predictors separate the outcomes: ..."` and refusal on outcome-less
    levels); solves Newton steps and observed information with the crate's Cholesky solver
    (refusing scaled condition number `> 1e10`, e.g., two predictors of correlation above about
    `0.9999999998` at 1,000 rows); stops only after a full Newton step below `1e-8` on the
    standardised scale (cap `1e4`, at most 500 iterations refusing `"The logistic model did not
    converge."`); computes the null log likelihood in closed form; documents `Coefficient::wald` as
    `(coefficient / std_error)^2`; `Fit::converged` is always `true` (non-convergent fits return an
    error).
- **`ets`:** six additive-error ETS forms with caller-supplied initial states (`filter`, `forecast`,
  `fit_smoothing`, `Model`, `Trend`, `Parameters`, `State`, `Filter`, `Update`, `Fit`, `FitOptions`,
  `Diagnostics`, `Termination`, `FitReason`, `ObjectiveCheck`, `MAX_OBSERVATIONS = 1_000_000`,
  `MAX_PERIOD = 10_000`, `MAX_HORIZON = 1_000_000`).
  - Immediate damping (Gardner & McKenzie 1985); `fit_smoothing` runs bounded Nelder–Mead on both
    the series as given and a level-centred power-of-two-scaled copy (combined 400M observation-visit
    ceiling, preferring the centred fit when its log likelihood exceeds
    `l_A + 4 * n * f64::EPSILON * max(|l_A|, n)`, recovering offset series such as `120..=190`
    shifted by one million), enforces outward-rounded Schur–Cohn stability for AAA and AAdA
    (`FitReason::StabilityLimited`, refusing `"ets: the fitted AAA or AAdA coefficients are within
    the score step of the boundary..."`), refuses flat histories whose earlier errors all lie within
    `8 * n * f64::EPSILON * scale` (`FitReason::Unidentified`, e.g., eleven zeros followed by `5`),
    and maps diagnostics to unified `FitStatus` via `Fit::status()`.
- **`tsb`:** fixed-coefficient Teunter–Syntetos–Babai intermittent-demand smoothing (`filter`,
  `filter_from_state`, `Filter`, `Parameters`, `State::{new, from_known, from_zero_history}`,
  `Estimate`, `Step`, `OutputBudget::new`). Causal initialization, flat multi-step forecasts without
  advancing state, state preserved on refusal, and explicit step and byte output budgets.
- **`beta_binomial`:** supplied-prior beta-binomial response counts (`Prior`, `Posterior`,
  `RateMoments`, `CredibleInterval`, `Predictive`, `CountMoments`, `MAX_EXACT_COUNT = 2^53 - 1`).
  Predictive `pmf` and `log_pmf` refuse when a worst-case rounding bound on their log-scale sum
  exceeds `1e-8` (which can occur above 128 future trials after a large observed sample).
- **`networks`:** sparse prepared-token co-occurrence graphs, weighted modularity (`modularity(graph,
  partition, resolution)`), greedy communities (`greedy`) and scoped Louvain (`louvain`), with
  `Graph::new`, `build`, `Network::term(node)`, `Edge`, `Neighbor`, `Term`, `PairCount`,
  `Isolates`, `Coverage`, deterministic tie/visit-order conventions and public `MAX_*` work-limit
  constants.

## 0.2.2

The calculation code carries over from 0.2.1. No public item is added, removed or renamed.

- The source, the tests and the answer keys are in a public repository,
  <https://github.com/UlrikErlingsen/marketing-rs>. `Cargo.toml` and the README link to it.
- RFM has a new answer key. A standalone generator applies the documented banding rules with exact
  integer arithmetic to new synthetic inputs, and the tests compare every row.
- Tidy the source comments, the README and the licence notes. Every file under `src/` and the example
  carry the MIT notice.
- The README says that the crate was written with AI assistance.

## 0.2.1

Fixes only. No public item is added, removed or renamed.

- Fix BG/NBD forecasts at large `r`. When `r` is much larger than `a + b + x - 1`, the
  forecast series cancelled and `predict` could return a wrong number without an
  error. For `r = 200`, `alpha = 200`, `a = 0.8`, `b = 2.5`, `x = 0`, `T = 52`, version
  0.2.0 returned 19.89 at horizon 104 and 2.0e14 at horizon 260. The model gives
  12.977 and 17.836. The series now carries a rounding bound. When the bound is
  within 1e-9, the forecast keeps every bit of 0.2.0. Otherwise the untransformed
  series of the cited paper answers, and returns an error unless its own rounding bound
  is within 1e-9 of the result. Some inputs that 0.2.0 refused for overflow now
  answer. Some extreme inputs that 0.2.0 answered now return an error, because
  neither series can bound their rounding within 100,000 terms.
- Fix BG/NBD forecasts with dropout shape `a` at or near one. Within
  `|a - 1| <= 1/64` the forecast uses a series with the factor `a - 1` removed.
  On 600 pseudo-random inputs at ordinary magnitudes, the largest relative error
  of 0.2.0 was 2e-4 at `|a - 1| = 1e-8` and larger than the forecast itself at
  `1e-12`. `a = 1` now answers with the continuous limit, where 0.2.0 returned an
  error.
- New errors inside that band. The new series returns an error when its rounding
  estimate exceeds 1e-11 of the expected purchases if active. That happens at
  large `r`, and at long horizons that bring `horizon / (alpha + T + horizon)`
  close to one, where 0.2.0 answered and was sometimes right. Example:
  `r = 0.1704`, `alpha = 5.92`, `a = 1.012`, `b = 7.727`, `x = 0`, `T = 2.383`
  answers at horizon 100 and returns an error from horizon 108. At horizon 200,
  0.2.0 returned 2.14676511, a relative error of 1.4e-11. In an independent
  sample of 34,400 inputs in the band with `r` up to 20, 309 changed from an
  answer to an error.
- BG/BB returns an error where 0.2.0 panicked: a `beta` below about 1.1e-16 times
  `n`, with a purchase at every opportunity up to the last purchase.
- Documentation: state the numerical limits of the BG/NBD forecast with measured
  figures; describe `Prediction::expected_purchases` as the product of the other
  two fields; note that RFM bands follow sorted position and so can differ from
  value-quantile binning on tied data, and that a nested cell can hold one row;
  remove README text and a link about repository files that are not in the
  package; use straight quotes.
- Likelihoods, fits, RFM scores, constant-margin values, sBG and every BG/BB
  answer are unchanged. BG/NBD forecasts outside the two repaired regions keep
  every bit. The repaired forecasts are checked against independent high-precision answer keys.
- Add two BG/NBD answer keys from high-precision posterior integrals, each
  confirmed by an independent closed-form evaluation: 22 histories near `a = 1`
  and 87 histories at large `r`.

## 0.2.0

- Add a CLV answer key of 93 synthetic cases checked by an exact rational
  geometric-series closed form. Existing public CLV behavior is preserved.

- Add the pure BG/NBD, shifted beta-geometric and BG/BB lifetime-model cores,
  including likelihoods, bounded multistart fits and model-specific predictions.
  Fitted forecast methods refuse unsuccessful or bounded fit attempts. BG/NBD
  retains fit diagnostics. Parameter-uncertainty interfaces and discounted
  extensions are deferred.
- Refuse overflowing BG/NBD time combinations, overflowing parameter sums and
  nonfinite BG/NBD likelihood or sBG results. These range refusals are admission
  checks around the model equations; recorded finite answers stay unchanged.
- Return an error for fixed-p/q conditional activity when the history has zero
  probability, where that conditional probability is undefined.
- Refuse inconsistent zero-purchase BG/NBD and BG/BB histories, nonfinite fitted likelihoods
  and penalty-only optimizer convergence. Checked forecasts also inspect the
  fitted likelihood before returning values.
- Document primary academic sources, input requirements, assumptions, limits,
  examples and the provenance of synthetic reference inputs. Preserve existing
  RFM and constant-margin APIs.
- Add frozen lifetime-model answer keys. Expected numbers and comparison
  tolerances are declared with their independent generators.
- Include source and dependency notices. Keep repository-only fixtures,
  tests and tools out of the crate package.

## 0.1.0 (not published)

Independent and nested RFM scores, and constant-margin customer lifetime value with a margin multiple.
