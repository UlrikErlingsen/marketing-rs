# Module Guide

`marketing` provides 40 pure-Rust modules organized across eight domains. The crate forbids unsafe code and depends on `statrs`, with optional `serde` support. See the individual functions for their validation rules and `ErrorKind` values. The tests include independent answer keys. [Checks](CHECKS.md) lists the parts of the new methods compared with published work or other implementations.

## 1. Data Preparation & Descriptive Segmentation

| Module | Primary Purpose | Key Entry Points |
| --- | --- | --- |
| `clv_prep` | Convert raw transaction logs, subscription records, and Gregorian civil dates into model-ready customer tables and timing-regularity diagnostics. | `CivilDate`, `prepare_cbs`, `prepare_cbs_split`, `assess_cbs_regularity`, `prepare_bgbb_summaries`, `prepare_sbg_cohort`, `prepare_sbg_cohort_matrix`, `prepare_rfm_inputs` |
| `rfm` | Descriptive Recency, Frequency, and Monetary bands (independent or nested; `1` = best). | `scores`, `Scoring`, `RfmScore` |
| `clustering` | Standardization, K-means++ clustering, Ward's hierarchical linkage, silhouette validation, and cluster profiling. | `standardize`, `kmeans`, `ward_linkage`, `cut_tree`, `mean_silhouette`, `profile_clusters`, `classify_nearest_centroid` |
| `positioning` | PCA perceptual maps (Gabriel biplots) and external preference vector mapping (PREFMAP). | `perceptual_map`, `fit_preference_vectors` |

## 2. Customer Lifetime Value & Retention Models

| Module | Primary Purpose | Key Entry Points |
| --- | --- | --- |
| `clv` | Constant-margin infinite, finite, and window CLV multiples; annual-to-period retention and discount conversion; `DET × spend × margin`. | `constant_margin_value`, `infinite_multiple`, `finite_multiple`, `window_multiple`, `per_period_retention`, `per_period_discount`, `discounted_transactions_value` |
| `clv_extended` | Time-varying schedule CLV, growing-margin CLV with analytical elasticities, and unified discounted residual CLV across BG/NBD, Pareto/NBD, BG/CNBD-k, BG/BB, and sBG. | `effective_period_discount_rate`, `continuous_discount_rate`, `schedule_clv`, `growing_margin_clv`, `clv_elasticities`, `bgnbd_clv`, `pareto_nbd_clv`, `bgcnbdk_clv`, `bgbb_clv`, `sbg_clv`, `sbg_cohort_value`, `sbg_cohort_cashflows` |
| `bgnbd` | Continuous-time noncontractual purchasing (BG/NBD) with multi-start MLE, 9 limit models, a large-sample log-parameter covariance from the analytical Hessian, and enclosed forecasts. | `fit`, `predict`, `Predictor`, `log_likelihood`, `total_log_likelihood` |
| `bgnbd_complaints` | BG/NBD extended with same-day and lagged customer complaints (Van Oest & Knox 2011) and the Modified BG/NBD special case (Batislam et al. 2007, not opened; Wagner & Hoppe 2008, not opened). | `log_likelihood`, `probability_active`, `expected_purchases`, `discounted_expected_purchases`, `predict`, `fit`, `mbgnbd_log_likelihood`, `mbgnbd_predict`, `fit_mbgnbd` |
| `pareto_nbd` | Continuous-time noncontractual purchasing with purchase-independent dropout (Pareto/NBD) and continuous-time DERT. | `fit`, `predict`, `discounted_expected_purchases`, `log_likelihood` |
| `bgcnbdk` | Continuous-time noncontractual purchasing with Erlang-`k` inter-purchase regularity (BG/CNBD-k) and AIC/BIC `k` selection. | `fit`, `fit_selecting_k`, `p_alive`, `expected_purchases`, `log_likelihood` |
| `bgbb` | Discrete-opportunity binary noncontractual purchasing (BG/BB) with 15 limit models, multi-start Newton search, and DERT. | `fit`, `predict`, `discounted_expected_purchases`, `log_likelihood` |
| `sbg` | Discrete-time contractual retention (shifted beta-geometric) with `O(1)` long-horizon survival, certified discounted series, and mean-polarization boundary fit. | `fit`, `fit_mean_polarization`, `survival`, `retention`, `expected_lifetime`, `discounted_lifetime`, `discounted_remaining_lifetime`, `geometric_baseline` |
| `exponential_gamma` | Continuous-time contractual cancellation durations with survival, retention, median, and discounted remaining lifetime. | `fit`, `survival`, `retention`, `expected_remaining_lifetime`, `median_remaining_lifetime`, `discounted_remaining_lifetime` |
| `gamma_gamma` | Repeat-purchase transaction spending (gamma-gamma) with population and customer conditional means and limit models. | `fit`, `population_mean`, `conditional_mean`, `log_likelihood` |
| `markov` | Markov-chain customer migration CLV (finite and infinite horizon), state and stationary distributions, transition estimation, and multi-cohort customer equity. | `clv_infinite`, `clv_horizon`, `state_distribution`, `stationary_distribution`, `estimate_transition_matrix`, `customer_equity`, `customer_equity_markov` |

## 3. Financial Valuation & Campaign Efficiency

| Module | Primary Purpose | Key Entry Points |
| --- | --- | --- |
| `customer_equity` | Acquisition-versus-retention ceiling curves, unconstrained and budget-constrained customer equity optimization, Pfeifer cost ratios, imbalance diagnostics, and ROMI. | `CeilingCurve`, `optimal_acquisition_spend`, `optimal_retention_spend`, `optimize_unconstrained`, `optimize_constrained_budget`, `diagnose_allocation_imbalance`, `return_on_marketing` |
| `projections` | Capital budgeting (NPV, IRR, payback, profitability index), multi-cohort P&L cash-flow projections, customer equity, enterprise valuation, and cohort unit economics. | `npv`, `irr`, `irr_in_bracket`, `payback_period`, `profitability_index`, `project_cohorts`, `unit_economics` |
| `cost_metrics` | Descriptive campaign cost ratios with range and subnormal checks. | `cpm`, `cpc`, `cost_per_redemption`, `roas` |

## 4. Pricing, Product Design, Diffusion & Spatial Competition

| Module | Primary Purpose | Key Entry Points |
| --- | --- | --- |
| `pricing` | Constant-elasticity and linear demand estimation, Lerner optimal pricing, cross-price elasticity, Van Westendorp PSM, and Gabor-Granger ladders. | `lerner_optimal_price`, `constant_elasticity_fit`, `linear_demand_fit`, `cross_price_elasticity`, `van_westendorp`, `gabor_granger`, `gabor_granger_from_counts` |
| `bundling` | Two-good commodity bundling (Pure Components, Pure Bundling, Mixed Bundling by switching-price sweeps), monopoly welfare and deadweight-loss diagnostics, and reference-price behavioral utility. | `evaluate_bundling`, `optimize_pure_components`, `optimize_pure_bundling`, `optimize_mixed_bundling`, `compare_bundling_strategies`, `reference_price_utility`, `bundle_perceived_savings` |
| `conjoint` | Ratings-based full-profile conjoint part-worths, choice simulation (first-choice, BTL, logit), source-of-volume cannibalization, and optimal product search. | `fit_conjoint`, `simulate_shares`, `source_of_volume`, `optimize_product` |
| `bass` | Bass new-product diffusion curves, nonlinear least-squares estimation with asymptotic standard errors, peak timing, and purchase-intent adjustment. | `fit`, `cumulative`, `rate`, `incremental`, `forecast`, `peak_time`, `adjust_purchase_intent`, `estimate_trial_potential` |
| `reach` | Huff spatial trade areas and new-store cannibalization, Multiplicative Competitive Interaction (MCI) market-share competition, and Duplication of Purchase brand switching. | `huff_trade_area`, `huff_new_store_impact`, `fit_huff`, `fit_mci`, `predict_mci`, `mci_elasticities`, `duplication_of_purchase` |

## 5. Attribution, Media Response & Budget Allocation

| Module | Primary Purpose | Key Entry Points |
| --- | --- | --- |
| `adstock` | Geometric advertising carryover and half-life computation. | `geometric_adstock`, `adstock_rows`, `adstock_half_life` |
| `allocation` | Parametric market response curves (ADBUDG, exponential, logistic, Hill), anchor/least-squares calibration, and multi-channel profit or fixed-budget optimization. | `calibrate_adbudg`, `calibrate_exponential`, `calibrate_hill`, `calibrate_adbudg_least_squares`, `calibrate_hill_least_squares`, `optimize_profit`, `optimize_fixed_budget` |
| `attribution` | Multi-touch marketing attribution: first-touch, last-touch, linear, position-based, time-decay, Markov removal effects, and Shapley values. | `first_touch`, `last_touch`, `linear`, `position_based`, `time_decay`, `markov_attribution`, `shapley_attribution`, `shapley_from_journeys` |

## 6. Experimentation, Decision Analysis, Funnels & Targeting

| Module | Primary Purpose | Key Entry Points |
| --- | --- | --- |
| `experiment` | A/B and multi-arm testing: Wilson and Newcombe intervals, z/chi-square/G-tests, SRM, Welch t-test, CUPED, Lin (2013) HC2/HC3 ANCOVA, classical & Welch one-way ANOVA, canonical 2x2 difference-in-differences (HC2/HC3/CR1), multiplicity adjustments, and power/MDE sizing. | `two_proportion_test`, `sample_ratio_mismatch`, `welch_t_test`, `cuped_test`, `lin_ancova_test`, `anova_one_way`, `welch_anova`, `difference_in_differences`, `bonferroni_adjust`, `holm_bonferroni_adjust`, `benjamini_hochberg_adjust`, `sample_size_proportions` |
| `decision` | Finite-state Bayesian decision analysis and Value of Information: prior EMV/EOL analysis, EVPI, discrete Bayes updating, EVSI, ENGS, binomial test-market EVSI, and a test-market sample size search. | `DecisionProblem`, `prior_analysis`, `evpi`, `bayes_update`, `evsi`, `binomial_evsi`, `optimal_test_sample_size` |
| `funnel` | Multi-step conversion funnels with Wilson score intervals, right-censored Kaplan-Meier survival curves (median, RMST, Greenwood SE), and two-sample Mantel-Haenszel log-rank test. | `conversion_funnel`, `kaplan_meier`, `log_rank_test`, `wilson_interval` |
| `targeting` | Binary response and uplift scoring diagnostics, RFM segment response tables, and pure-`std` CART classification trees. | `lift_table`, `auroc_and_gini`, `minimum_profitable_probability`, `targeting_profit_curve`, `qini_curve`, `calibration_diagnostics`, `rfm_cell_response`, `fit_classification_tree` |
| `beta_binomial` | Conjugate Beta-Binomial posterior rate intervals and predictive count distributions with high-precision count-paired and shape-paired log-PMF routes. | `Prior`, `Posterior`, `Predictive` |

## 7. Survey Research, Recommendations & Econometrics

| Module | Primary Purpose | Key Entry Points |
| --- | --- | --- |
| `tracking` | Weighted survey inference (Kish `n_eff`/`deff`), two-wave proportion/mean comparisons with optional panel overlap, Cochran-Armitage linear trend tests, and NPS inference. | `kish_summary`, `weighted_proportion`, `weighted_mean`, `compare_waves_proportion`, `compare_waves_mean`, `cochran_armitage_trend`, `nps_from_counts`, `nps_from_scores`, `compare_nps_waves` |
| `measure` | Psychometrics: Cronbach's alpha, McDonald's omega total, KMO and Bartlett factorability tests, exploratory factor analysis (PCA/PAF + Varimax), and Thomson factor scores. | `scale_reliability`, `factor_adequacy`, `exploratory_factor_analysis`, `factor_scores` |
| `driver` | Standardized OLS key driver regression with VIF diagnostics, Johnson relative weights, all-subsets Shapley/LMG `R^2` decomposition, and Importance-Performance Analysis. | `driver_regression`, `johnson_relative_weights`, `shapley_r_squared`, `importance_performance` |
| `recommend` | Pairwise market basket association rules (Fisher's exact test and chi-square tests) and item-item collaborative filtering (Jaccard, Cosine, Adjusted Cosine). | `evaluate_rule`, `mine_pair_rules`, `item_similarity_matrix`, `score_items_for_user` |
| `logistic` | Binary logistic regression with separation screening with exact verification of candidate directions, hardened standardization, event-count diagnostics, Firth-type penalized MLE, and profile penalized LR tests. | `prepare`, `check_separation`, `fit`, `fit_firth`, `firth_profile_lr`, `event_counts`, `predict` |
| `panel` | One-way panel regression (pooled OLS, entity fixed effects, Swamy-Arora random effects) with entity-clustered standard errors and Hausman specification test. | `PanelData`, `pooled_ols`, `fixed_effects`, `random_effects`, `hausman_test`, `hausman_test_panel` |
| `networks` | Term co-occurrence networks, weighted modularity, and greedy/Louvain community detection. | `build`, `greedy`, `louvain`, `modularity` |

## 8. Time-Series Demand Forecasting

| Module | Primary Purpose | Key Entry Points |
| --- | --- | --- |
| `ets` | Additive-error exponential smoothing (optional trend, damping, additive seasons) with filter traces, forecasts, and smoothing parameter fits. | `filter`, `forecast`, `fit_smoothing` |
| `tsb` | Teunter-Syntetos-Babai intermittent demand filtering and constant-rate forecasting separating demand incidence from size. | `Parameters`, `State`, `filter` |

## Common Cross-Module Workflows

- **End-to-end Customer Valuation:** `clv_prep` → (`bgnbd` / `pareto_nbd` / `bgcnbdk` / `bgbb` / `sbg` + `gamma_gamma`) → `clv_extended` → `projections` + `customer_equity` (see [CLV_PIPELINE.md](CLV_PIPELINE.md)).
- **Segmentation, Positioning & Product Launch:** `clustering` → `positioning` → `conjoint` → `pricing` + `bundling` → `decision` → `bass`.
- **Campaign Measurement & Budget Optimization:** `experiment` + `attribution` + `adstock` → `allocation` → `cost_metrics`.
- **Scoring & Conversion Optimization:** `logistic` → `targeting` + `funnel` + `beta_binomial`.
- **Voice of Customer & Merchandising:** `measure` → `driver` and `networks` + `recommend`.
