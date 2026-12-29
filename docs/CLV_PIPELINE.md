# Customer Lifetime Value Pipeline

This guide explains how the crate's data-preparation, purchase/retention, spending, discounted CLV, and corporate-valuation modules fit together into one end-to-end workflow.

<details>
<summary>Module map for purchases and subscriptions</summary>

```text
Raw transactions / subscriptions
        │
        ▼
   [clv_prep] ──► CBS / BG-BB / sBG cohort / RFM summaries
        │
        ├──► Noncontractual continuous time: bgnbd, pareto_nbd, bgcnbdk  (+ gamma_gamma)
        ├──► Noncontractual discrete time:   bgbb                        (+ gamma_gamma)
        ├──► Contractual discrete time:      sbg
        ├──► Contractual continuous time:    exponential_gamma
        └──► State-migration dynamics:       markov
        │
        ▼
  [clv_extended] ──► Unified discounted residual CLV, growing-margin CLV, analytical elasticities
        │
        ▼
  [projections] ──► Multi-cohort P&L, Customer Equity NPV, Enterprise Value, Unit Economics
```

</details>

## Step 1: Prepare Histories (`clv_prep`)

Raw event tables rarely match the sufficient statistics required by buy-till-you-die and contractual models. `clv_prep` handles civil-calendar arithmetic (`CivilDate`), same-window transaction aggregation, refund netting (`NegativeAmountPolicy`), and zero-tenure handling (`ZeroTenurePolicy`):

- **Continuous-time noncontractual (`prepare_cbs`, `prepare_cbs_split`):** Aggregates raw `Transaction` rows into `(x, t_x, T)` sufficient statistics in a chosen `TimeUnit` (`Days`, `Weeks`, `Months30`, `Years365`, `Years36525`, or `CustomDays`). Conversion helpers `.to_bgnbd_histories()`, `.to_pareto_nbd_histories()`, `.to_bgcnbdk_histories()`, and `.to_gamma_gamma_histories()` use the repeat counts and amounts from the prepared summaries. Acquisition is excluded from the repeat count and repeat spend.
- **Discrete-opportunity noncontractual (`prepare_bgbb_summaries`):** Maps transactions onto explicit or uniform purchase opportunities (`BgBbConfig`) and converts directly via `.to_bgbb_histories()` and `.to_gamma_gamma_histories()`.
- **Contractual subscription cohorts (`prepare_sbg_cohort`, `prepare_sbg_cohort_matrix`):** Builds nonincreasing cohort survivor vectors `[N_0, N_1, ..., N_T]` from the first day with service and the first day without (`Subscription`) and exposes `.fit()` and `.fit_mean_polarization()`.
- **Descriptive RFM (`prepare_rfm_inputs`):** Computes recency (time since last order), frequency, and monetary aggregates and connects directly to `rfm::scores` via `.score(...)`.

> **Convention check:** The field `last_repeat_age` in `bgnbd` and `pareto_nbd`, and the field `tx` in `bgcnbdk`, hold `t_x`: the customer's age at their last repeat purchase **measured from acquisition**, not time since last purchase (recency). The continuous-time history converters use age from acquisition.

## Step 2: Fit Lifetime and Spending Models

Choose the behavioral model matching the business setting:

| Setting | Time | Inter-Purchase Timing | Module |
| --- | --- | --- | --- |
| Noncontractual | Continuous | Memoryless (Poisson); dropout after purchase | `bgnbd` |
| Noncontractual | Continuous | Memoryless (Poisson); dropout at any time | `pareto_nbd` |
| Noncontractual | Continuous | Regular / Erlang-`k` (`k >= 1`); dropout after purchase | `bgcnbdk` |
| Noncontractual | Discrete opportunities | Binary incidence per opportunity | `bgbb` |
| Contractual | Discrete renewals | Constant individual churn, Beta-heterogeneous | `sbg` |
| Contractual | Continuous cancellation | Constant individual hazard, Gamma-heterogeneous | `exponential_gamma` |
| Multi-state | Discrete transitions | Finite state transition matrix `P` | `markov` |

For noncontractual models with variable basket sizes, fit `gamma_gamma::fit` on repeat-purchase summaries (`x >= 1`, average repeat spend `m`).

### Checking `FitStatus`

The fitted models of `bgnbd`, `pareto_nbd`, `bgbb`, `sbg`, `exponential_gamma` and `gamma_gamma` expose `status() -> FitStatus`, `converged() -> bool`, and `is_qualified() -> bool`. A `bgcnbdk` fit has no `FitStatus` and none of these methods: its `converged` field says only whether the optimizer met its stopping tolerance.

- `FitStatus::InteriorMaximum`: The tests that the fit's documentation names find the returned point to be, to the search's tolerance, a local maximum strictly inside the search box (`converged() == true`, `is_qualified() == true`). The status is only as strong as those tests, and nothing proves that the maximum is the highest one. Covariance matrices (where provided) are available only here.
- `FitStatus::AtModelLimit(ModelLimit)`: The fit selected a limit model under its own status rules (`converged() == false`, `is_qualified() == true`). Successful checked forecasts use that limit model and return a `Some(ModelLimit)` warning alongside the value.
- `FitStatus::BoxLimited`, `FitStatus::NotIdentified`, `FitStatus::Stalled(_)`: Not qualified (`is_qualified() == false`); checked forecast methods refuse with `ErrorKind::FitNotQualified`.

Free functions (`bgnbd::predict`, `bgbb::predict`, etc.) evaluate explicitly supplied parameters without checking a fit.

## Step 3: Compute Unified Discounted CLV (`clv_extended`)

`clv_extended` bridges purchase/retention models and `gamma_gamma` spending into discounted present values:

- **Discount-rate conversion:** Convert an annual discount rate `r_annual` with `m` periods per year via `effective_period_discount_rate(r_annual, m)` (`(1 + r_annual)^(1/m) - 1`, implemented with `ln_1p` / `exp_m1`) for discrete discounting, or `continuous_discount_rate(r_annual, m)` (`ln(1 + r_annual) / m`) for continuous discounting.
- **Spend and zero-repeat policy (`SpendMarginSpec`):** For repeat buyers (`x >= 1`), `resolve_expected_spend` uses `gamma_gamma::conditional_mean`. For zero-repeat customers (`x == 0`, `observed_mean_spend: None`), `ZeroRepeatFallback::PriorMean` uses `gamma_gamma::population_mean` while `ZeroRepeatFallback::FixedSpend(amount)` applies a caller-supplied baseline.
- **Noncontractual residual CLV:** `bgnbd_clv`, `pareto_nbd_clv`, `bgcnbdk_clv`, and `bgbb_clv` return `ResidualClv { discounted_transactions, expected_spend, spend_source, clv }`.
- **Contractual CLV & cash flows:** `sbg_clv` evaluates all four Fader–Hardie (2010) valuation points (`BeforeAcquisition`, `AfterAcquisition`, `BeforeRenewal(n)`, `AfterRenewal(n)`); `sbg_cohort_value` scales to a cohort; `sbg_cohort_cashflows` produces a period-by-period cash-flow table.
- **Schedule and growing-margin CLV:** `schedule_clv` supports period-varying margins, retention rates, retention costs, discount rates, and an optional perpetuity terminal rule; `growing_margin_clv` and `clv_elasticities` provide closed-form sensitivities with respect to margin, retention, discount rate, growth rate, retention cost, and acquisition cost.

## Step 4: Project Multi-Cohort P&L and Enterprise Value (`projections`)

`projections` connects customer-level retention curves directly to financial statements and valuation:

1. Construct one `CohortPlan` per existing or planned acquisition cohort using `SurvivalModel::ConstantRetention`, `SurvivalModel::ShiftedBetaGeometric { alpha, beta }` (the parameters of an `sbg::fit` whose status is `InteriorMaximum`; for a fit at a model limit the search parameters do not describe the limit model, so pass the values of the checked `Fit::survival` as an `ExplicitCurve` instead), or `SurvivalModel::ExplicitCurve`.
2. Call `project_cohorts(&cohorts, &config)` to generate period-by-period active customers, churn, gross revenue, variable costs, gross profit, retention spend, acquisition spend, fixed overhead, operating cash flow, taxes, free cash flow, Customer Equity NPV, Operating NPV, Gordon-growth Terminal Value PV, and Enterprise Value.
3. Call `unit_economics(&cohort, horizon, discount_rate, periods_per_year)` for Gross LTV, Net LTV, LTV/CAC, undiscounted and discounted CAC payback periods, first-year gross margin, and Cohort IRR.
4. Use standalone capital-budgeting kernels (`npv`, `irr`, `irr_in_bracket`, `payback_period`, `profitability_index`) on finite cash flows within the length limit. For `irr`, the nonzero flows must change sign once.

For a complete runnable walkthrough of all four steps, see `examples/clv_pipeline.rs` (`cargo run --example clv_pipeline`).
