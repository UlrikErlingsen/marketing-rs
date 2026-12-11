# Changelog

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
    minimizes minus the weighted mean log likelihood. Histories with weight zero or underflowing
    weight ratios are ignored; multiplying every weight by a power of two gives the same fit bit for
    bit while weights stay normal and totals stay finite; equal positive weights of any size give the
    unit-weight fit. When weights are unequal and the weighted median observation age differs from the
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
    `AtModelLimit` (9,492 previously refused forecasts now answer with a warning; totals rise by
    `1.8e-9` to `0.174`), and 2 are `Stalled(Nonstationary)`; on 1,000 weak-heterogeneity cohorts
    (seed 20261207), 1 fit loses `converged()` (`Stalled(UnstableScore)`, condition number `1.2e10`).
    Fit times for 1,000,000-customer cohorts stayed 10–20 ms at 100 periods and 0.17–1.15 s at
    10,000 periods; `sbg::fit` takes about `4` to `10` times 0.2.2 (`2.1 ms` vs `0.3 ms` at `1,000`
    customers × `52` periods, and `0.27 s` vs `0.069 s` at `100,000` customers × `10,000` periods).
- **New sBG items in 0.3.0:** `sbg::Parameters::validate`, `sbg::Fit::log_covariance()` (central-
  difference `1e-3` Hessian inverted via Cholesky with pivot floor `1e-8`, present only at
  `InteriorMaximum`), `sbg::duration_probability`, `sbg::discounted_lifetime`,
  `sbg::discounted_remaining_lifetime`, `sbg::discounted_series` (with `DiscountedLifetime`,
  1,000,000-term cap, and fast tail-bound skipping: returning identical bits on all 203
  `tests/fixtures/sbg_series_bits` cases in `0.44 ms`, `4.5 ms` and `46 ms`
  at `d = 0.1, 0.01, 0.001` for Regular segment `alpha = 0.704, beta = 1.182` from Fader & Hardie
  2007 / Fader et al. 2018 Table 2, eight-year calibration period, and about `0.06 s` on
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
    Zero-weight and underflowing-ratio histories change nothing and are excluded from
    `distinct_histories()`; scaling all weights by a factor whose ratios stay exact (such as a power
    of two or uniform positive weights) keeps parameter bits identical; equal weights match unit
    weights. Because dividing by a largest count that is not a power of two rounds the ratios,
    grouped histories and the same cohort expanded to unit-weight rows give the same log likelihood
    to about 15 significant digits while fitted parameters can differ from about the seventh
    significant digit: on a 22-history cohort of `3,000` synthetic customers (`n = 6`, maximum count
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
    `bgbb-A-many_tiny` in `tests/fixtures/weighted_fits` of the crate's repository (which previously
    stopped at a local maximum with up to 92% forecast error), `bgbb::fit` now reaches the global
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

- **Optional `serde` feature:** off by default; derives `Serialize` and `Deserialize` on parameters,
  histories and plain results, and `Serialize` only on fits, limit models and fit-forecast wrappers
  so a saved fit cannot be deserialized into a qualified one without checking. `licenses/README.md`
  records the crates enabled by the feature.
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
  `3.6e-303..1.1e303`, keeps power-of-two weight scaling bit-invariant, reports unified `FitStatus`,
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
    with a repeat purchase: ..."`), keeps power-of-two weight scaling within normal range
    invariant, reports unified `FitStatus` (`InteriorMaximum`, `BoxLimited`, `Stalled`), and guards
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

No result changes. Every likelihood, fit, score and forecast equals 0.2.1 bit for bit, and no public item
is added, removed or renamed.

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
  two fields; note that RFM bands follow sorted position and so differ from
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
