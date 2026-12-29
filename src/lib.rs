//! Marketing analytics, customer lifetime value, and econometric models in Rust, tested against
//! independent answer keys.
//!
//! # Modules
//!
//! ## Data preparation and descriptive segmentation
//! - [`clv_prep`]: Prepare raw transaction logs, subscription histories, and Gregorian civil dates
//!   into CBS, BG/BB, sBG cohort survivor, and RFM inputs.
//! - [`rfm`]: Descriptive Recency, Frequency, and Monetary bands (independent or nested; `1` = best).
//! - [`clustering`]: Feature standardization, K-means++ clustering, Ward's hierarchical linkage,
//!   silhouette validation, and cluster profiling.
//! - [`positioning`]: PCA perceptual maps (Gabriel biplots) and external preference vectors
//!   (PREFMAP).
//!
//! ## Customer lifetime value and retention models
//! - [`clv`]: Constant-margin infinite, finite, and window CLV multiples, annual-to-period
//!   retention and discount conversion, and `DET × spend × margin`.
//! - [`clv_extended`]: Time-varying schedule CLV, growing-margin CLV with analytical elasticities, and
//!   unified discounted residual CLV across BG/NBD, Pareto/NBD, BG/CNBD-k, BG/BB, and sBG.
//! - [`bgnbd`]: Continuous-time noncontractual purchasing (BG/NBD) with multi-start fits, nine
//!   limit models, a large-sample log-parameter covariance from the analytical Hessian, and enclosed forecasts.
//! - [`bgnbd_complaints`]: BG/NBD extended with same-day and lagged customer complaints (Van Oest
//!   and Knox 2011) and the Modified BG/NBD (Batislam, Denizel, and Filiztekin 2007; Wagner and
//!   Hoppe 2008), with closed-form likelihoods, deterministic quadrature forecasts, discounted
//!   expected residual purchases, and multi-start MLE fits.
//! - [`pareto_nbd`]: Continuous-time noncontractual purchasing with purchase-independent dropout
//!   (Pareto/NBD) and discounted expected transactions.
//! - [`bgcnbdk`]: Continuous-time noncontractual purchasing with Erlang-`k` inter-purchase
//!   regularity (BG/CNBD-k) and AIC/BIC `k` selection.
//! - [`bgbb`]: Discrete-opportunity binary noncontractual purchasing (BG/BB) with fifteen limit
//!   models, multi-start Newton search, and discounted expected residual transactions.
//! - [`sbg`]: Discrete-time contractual retention (shifted beta-geometric) with `O(1)`
//!   long-horizon survival, certified discounted series, and mean-polarization boundary fits.
//! - [`exponential_gamma`]: Continuous-time contractual cancellation durations with survival,
//!   retention, median, and discounted remaining lifetime.
//! - [`gamma_gamma`]: Repeat-purchase spending (gamma-gamma) with population/conditional means and
//!   limit models.
//! - [`markov`]: Markov-chain customer migration CLV, state and stationary distributions,
//!   transition estimation, and multi-cohort customer equity.
//!
//! ## Financial valuation and campaign efficiency
//! - [`customer_equity`]: Exponential-ceiling acquisition and retention response curves,
//!   unconstrained and budget-constrained customer equity optimization, Pfeifer cost ratios,
//!   Return on Marketing Investment (ROMI), and allocation imbalance diagnostics.
//! - [`projections`]: Capital budgeting (NPV, IRR, payback, profitability index), multi-cohort
//!   accounting and P&L cash-flow projections with customer equity and enterprise valuation, and
//!   cohort unit economics.
//! - [`cost_metrics`]: Descriptive campaign cost ratios (CPM, CPC, cost per redemption, ROAS) with
//!   explicit numerical range checks.
//! - [`costing`]: Time-Driven Activity-Based Costing (TDABC) capacity cost rates, per-case driver
//!   time and cost assignments, and unused capacity reporting (Kaplan & Anderson 2003).
//!
//! ## Pricing, product design, diffusion, price indexes, and spatial competition
//! - [`pricing`]: Constant-elasticity, linear, and cross-price demand estimation, Lerner optimal
//!   pricing, multi-product linear cross-demand OLS and Bertrand-Nash equilibrium (Conlon &
//!   Gortmaker 2020), B2B logistic bid-response pricing (Agrawal & Ferguson 2007), Van
//!   Westendorp Price Sensitivity Meter, and Gabor-Granger price-demand ladders.
//! - [`discrete_choice`]: Conditional logit discrete-choice MLE, marginal willingness to pay
//!   (WTP), Good/Better/Best price-tier evaluation, and aggregate Choice-Based Conjoint (CBC;
//!   McFadden 1974).
//! - [`assortment`]: Shelf-limited multinomial logit (MNL) assortment optimization via
//!   StaticMNL intersection-point search (Rusmevichientong, Shen & Shmoys 2010).
//! - [`stockout`]: Demand estimation under incomplete product availability: empirical two-regime
//!   diversion, perpetual-inventory availability MNL MLE, and periodic-inventory latent
//!   stockout-time EM estimation (Conlon & Mortimer 2013).
//! - [`price_index`]: Matched-assortment bilateral Laspeyres, Paasche, and Fisher price and volume
//!   indexes with entrant and exit product turnover diagnostics (SNA 2008 Ch. 15).
//! - [`bundling`]: Two-good commodity bundling (Pure Components, Pure Bundling, Mixed Bundling by
//!   vertex search) with monopoly welfare and deadweight-loss diagnostics, plus reference-dependent
//!   transaction utility, loss aversion, and bundle perceived-savings decomposition.
//! - [`conjoint`]: Ratings-based full-profile conjoint part-worths, choice simulation,
//!   source-of-volume cannibalization, and optimal product design search.
//! - [`bass`]: Bass new-product diffusion curves, nonlinear least-squares estimation with
//!   asymptotic standard errors, peak timing, and purchase-intent adjustment.
//! - [`reach`]: Huff spatial trade areas and new-store cannibalization, Multiplicative Competitive
//!   Interaction (MCI) market-share competition and elasticities, and Duplication of Purchase brand
//!   switching.
//!
//! ## Attribution, media response, and budget allocation
//! - [`adstock`]: Geometric advertising carryover and half-life.
//! - [`allocation`]: Parametric market response curves (ADBUDG, exponential, logistic, Hill),
//!   anchor and least-squares calibration, and multi-channel profit or fixed-budget optimization.
//! - [`attribution`]: Rule-based (first-touch, last-touch, linear, position-based, time-decay),
//!   Markov-chain removal-effect, and Shapley multi-touch marketing attribution.
//!
//! ## Experimentation, sensitivity, conformal intervals, decision analysis, and targeting
//! - [`experiment`]: A/B testing with Wilson and Newcombe intervals, z/chi-square/G-tests, sample
//!   ratio mismatch (SRM), Welch t-test, CUPED and Lin (2013) HC2/HC3 ANCOVA variance reduction,
//!   incremental return on ad spend (`iROAS`), zero-carryover Horvitz-Thompson switchback designs,
//!   Lee selective-response bounds, always-valid sequential A/B inference (`mSPRT`, Johari et al.
//!   2022; conjugate-mixture normal and bounded Hoeffding confidence sequences, Howard et al. 2021),
//!   classical and Welch one-way ANOVA, canonical 2x2
//!   difference-in-differences (HC2, HC3, and one-way CR1 cluster-robust standard errors),
//!   staggered-adoption group-time ATT (Callaway & Sant'Anna 2021) and interaction-weighted
//!   event studies (Sun & Abraham 2021),
//!   Bonferroni/Holm/Benjamini-Hochberg multiplicity adjustments, and power/MDE sizing.
//! - [`geo_experiment`]: Geographic and panel incrementality experiments: Time-Based Regression
//!   (`TBR`, Kerman, Wang & Vaver 2017),
//!   Synthetic Control and Ridge Augmented SCM (Abadie, Diamond & Hainmueller 2010; Ben-Michael,
//!   Feller & Rothstein 2021), and Synthetic Difference-in-Differences (Arkhangelsky et al. 2021).
//! - [`sensitivity`]: E-value unmeasured confounding sensitivity analysis for point estimates and
//!   confidence-limit-nearest-one on both harmful and protective risk-ratio scales (Ding &
//!   VanderWeele 2016; VanderWeele & Ding 2017).
//! - [`conformal`]: Finite-sample distribution-free split conformal intervals, Conformalized Quantile
//!   Regression (CQR), and Adaptive Conformal Inference (ACI) trajectories (Romano, Patterson &
//!   Candès 2019; Lei et al. 2018; Gibbs & Candès 2021).
//! - [`decision`]: Finite-state Bayesian decision analysis and Value of Information (Raiffa &
//!   Schlaifer 1961; Howard 1966): prior EMV/EOL analysis, EVPI, discrete Bayes updating, EVSI,
//!   ENGS, binomial test-market EVSI, and optimal test-market sample sizing.
//! - [`risk`]: Value-at-Risk (VaR) and Conditional Value-at-Risk (CVaR / Expected Shortfall) of
//!   equal-weight and weighted scenario losses, with tied losses split at the quantile
//!   (Rockafellar & Uryasev 2000).
//! - [`funnel`]: Multi-step conversion funnels with Wilson score intervals, right-censored
//!   Kaplan-Meier survival curves (Greenwood SE, Nelson-Aalen cumulative hazard, median survival,
//!   and restricted mean survival time), Mantel-Haenszel log-rank test, and nonparametric
//!   Aalen-Johansen competing-risks cumulative incidence curves.
//! - [`targeting`]: Lift and gains tables, tie-aware AUROC, Gini, and KS separation,
//!   profit-driven cutoff curves, Qini uplift curves, Brier/Murphy calibration diagnostics,
//!   budgeted uplift 0–1 knapsack and fractional allocation (Luedtke & van der Laan 2016), and
//!   holdout IPS / Doubly Robust off-policy evaluation (Dudík, Langford & Li 2011).
//! - [`beta_binomial`]: Conjugate Beta-Binomial posterior rate intervals and predictive
//!   response-count distributions.
//!
//! ## Survey research, recommendations, and econometrics
//! - [`tracking`]: Weighted survey inference, Kish effective sample size and design effect,
//!   two-wave proportion and mean change tests with optional panel overlap, Cochran-Armitage
//!   multi-wave linear trend test, Net Promoter Score (NPS) inference, prediction-powered
//!   mean estimation (`PPI`, Angelopoulos et al. 2023), and randomized response prevalence
//!   estimation and power analysis (Blair, Imai & Zhou 2015).
//! - [`measure`]: Psychometric scale reliability (Cronbach's alpha, McDonald's omega total),
//!   factorability tests (KMO, Bartlett's test of sphericity), exploratory factor analysis with
//!   Varimax rotation, and Thomson regression factor scores.
//! - [`driver`]: Standardized OLS key driver regression with VIF multicollinearity diagnostics,
//!   Johnson relative weights, full-subset LMG/Shapley `R^2` decomposition, and Importance-Performance
//!   Analysis.
//! - [`recommend`]: Pairwise market basket association rules (exact Fisher and Pearson chi-square
//!   tests), Apriori frequent itemsets of up to 16 items and rules from sets of two or more,
//!   item-item collaborative filtering similarities and top-K recommendations, and
//!   inverse propensity scored (IPS / CIPS) ranking evaluation under position bias.
//! - [`logistic`]: Binary logistic regression with separation screening and exact verification of
//!   candidate directions (`check_separation`), fits on standardized predictors, event-count diagnostics, Firth
//!   (1993, not opened) Jeffreys-prior penalized MLE, and profile penalized likelihood-ratio tests.
//! - [`panel`]: One-way panel regressions (pooled OLS, entity fixed effects, Swamy-Arora random
//!   effects) with entity-clustered standard errors and the Hausman specification test.
//! - [`networks`]: Term co-occurrence networks, weighted modularity, and greedy/Louvain community
//!   detection.
//!
//! ## Time-series demand forecasting
//! - [`ets`]: Additive-error exponential smoothing (optional trend, damping, additive seasons) and
//!   coefficient fits.
//! - [`tsb`]: Teunter-Syntetos-Babai intermittent demand filtering and constant-rate forecasting.
//! - [`forecast_accuracy`]: Scale-dependent, percentage, relative, and scaled forecast accuracy
//!   (MAE, RMSE, MdAE, MAPE, MASE, RMSSE, MdASE) and rolling-origin seasonal naive
//!   comparison (Hyndman & Koehler 2006).
//! - [`reconciliation`]: Hierarchical and grouped forecast reconciliation (OLS,
//!   structural/variance WLS, MinT sample, and Schäfer-Strimmer MinT shrinkage; Hyndman
//!   et al. 2011; Wickramasuriya, Athanasopoulos & Hyndman 2019).
//! - [`changepoint`]: Multiple changepoint segmentation via Pruned Exact Linear Time
//!   (`PELT`, Killick, Fearnhead & Eckley 2012) under quadratic mean-shift and Gaussian
//!   mean-variance likelihood costs.
//!
//! # Numbers as stored
//!
//! Ranks, groups, counts, ties, limits and choices follow the numbers as they are stored. Two numbers that are equal on
//! paper can be stored differently when one of them was calculated, and then they are two numbers:
//!
//! ```
//! assert_eq!(9.95 - 8.45, 1.5);
//! assert_eq!(128.02 - 126.52, 1.5000000000000142);
//! // In whole cents both are 150.
//! assert_eq!((100.0_f64 * (128.02 - 126.52)).round() / 100.0, 1.5);
//! ```
//!
//! Round calculated numbers to the unit you mean first: amounts to cents, times to days, and shares and probabilities
//! to a number of decimals you choose. The [`funnel`] module shows a survival curve that depends on it.
//!
//! Rounding is allowed for in two places:
//!
//! - Where a function divides by the spread of a column, a column that varies [by rounding alone](panel#predictor-precision)
//!   counts as constant.
//! - Where the text of a function says that typed numbers add up as on paper, it allows for the rounding of its own steps
//!   and for the last digit of each decimal in them. Cash flows of -0.40, 0.10 and 0.30
//!   [pay back](projections::payback_period).
//!
//! [`forecast_accuracy::rolling_seasonal_naive_comparison`] compares two errors at each origin, without any
//! allowance. The smaller error wins: typed decimals are compared exactly, and all other numbers as they are stored.
//!
//! Functions with a rule of their own for ties, such as those of [`bundling`] and [`assortment`], describe it.
//!
//! ## Large amounts with small differences
//!
//! [K-means](clustering::kmeans) sums the coordinates of each group exactly. A column with
//! the same value in every row adds nothing to the distances. Each center still has to fit in a double.
//!
//! [Channel budgets](allocation::optimize_fixed_budget) use exact sums of the stored costs,
//! and finished plans are compared before rounding their total profits. The sums for
//! [demand](pricing::linear_demand_fit), [survey reliability](measure::scale_reliability)
//! and [response curves](allocation::calibrate_adbudg_least_squares) keep rounding remainders.
//! Each price, logarithm and channel profit still rounds on its own.
//!
//! A plain sum of `n` terms can lose about `n * 1.2e-16` times the sum of their magnitudes.
//! The paired calculation of a [silhouette](clustering::silhouette_samples) uses plain
//! sums of distances. When the two means are within one part in 10,000 of the larger one,
//! it recomputes them with rounding remainders before taking the difference.
//!
//! Some customer models use plain sums for log likelihoods, and logistic fits use them
//! for column means and scales. In tests with up to 200,000 customers, keeping the remainders
//! changed each estimate by less than one thousandth of its standard error.
//!
//! [Exponential smoothing](ets::filter) rounds its level at every step so it can restart from that level.
//! A saved [standardization](clustering::StandardizedData) stores only the rounded mean of each feature.
//! When differences are about a millionth of the level or smaller, subtract the common level first
//! where it cancels, as in a difference of means, a spread or a distance. Add it back to a mean.
//! Keep the original values for shares, ratios, graph weights and products.
//!
//! # How far to trust a small sample
//!
//! A 95% interval should miss the true value in 5 samples of 100, and a p-value should be below 0.05 in 5 of 100 when
//! there is no effect. The formulas come close to that with many independent rows. With few rows, or a few very large
//! ones, they mostly miss more often, nearly always because the error is too small. This is how often they missed in
//! simulated samples whose truth was known:
//!
//! | Function | Data | Misses in 100 |
//! |---|---|---|
//! | [`tracking::weighted_mean`] | Spending, where a few customers buy most: 10, 30, 100 and 1,000 customers | 28, 21, 15, 8 |
//! | [`tracking::weighted_mean`] | 30 answers, 3 of which count ten times | 9 |
//! | [`tracking::nps_from_scores`] | 10, 30 and 100 answers | 10, 6, 6 |
//! | [`tracking::compare_nps_waves`] | Two waves of 10 and of 30 answers | 8, 6 |
//! | [`tracking::compare_waves_mean`] | Two waves of 3, 10 and 30 answers | 12, 7, 5 |
//! | [`tracking::ppi_mean`] | 3, 10 and 30 checked rows | 24, 9, 6 |
//! | [`tracking::ppi_mean`] | A model that always says no, when 10% say yes: 30 checked rows | 15 |
//! | [`experiment::welch_t_test`] | Spending: 10 customers against 10, and 100 against 10 | 2, 17 |
//! | [`experiment::lin_ancova_test`] | 100 customers against 10, with `Hc2` and with `Hc3` | 8, 6 |
//! | [`experiment::welch_anova`] | Ten groups of 3, 10 and 30 | 14, 6, 5 |
//! | [`experiment::callaway_santanna_att`] | 3, 10 and 30 units on each side, `att` give or take 1.96 errors | 12, 7, 5 |
//! | [`experiment::two_proportion_test`] | 1% buy, 100 customers against 10: `p_value` and `g_p_value` | 7, 4 |
//! | [`experiment::two_proportion_test`] | 2% buy, 1,000 customers against 100: `p_value` and `g_p_value` | 4, 9 |
//! | [`experiment::sample_ratio_mismatch`] | A planned split of 99 to 1 with 10, 100 and 500 customers | 10, 8, 4 |
//! | [`geo_experiment::time_based_regression`] | Uneven weeks: 10 and 30 before the start, 10 after it | 18, 12 |
//! | [`measure::factor_adequacy`] | Five unrelated amounts of 10, 30 and 100 customers | 17, 16, 13 |
//!
//! A test whose p-value comes from a formula for many rows can also stand a little above its level. For a level of 5%
//! it was 6.6% for the classical error of [`panel::random_effects`] with 3 stores over four periods. At shares of one
//! half, the most was 7.7% for [`tracking::cochran_armitage_trend`], with three waves of 8 people, and 7.1% for the
//! chi-square test of [`recommend::evaluate_rule`], with 16 baskets. That is a count of every size from 5 to 100 people
//! in each wave and from 8 to 200 baskets. From 53 people and from 20 baskets on, all were below 6%.
//!
//! What helps: more rows, arms of the same size, and for spending a second look without the largest customers. An
//! interval that a function does not give is an answer too: the data then do not show how far the estimate can be off.
//!
//! Counts are whole numbers, so a 95% interval for a share can miss more or less often than 5%. A Wilson interval
//! misses a true share of 1% in 7.9% of samples of 100 and in 15.7% of samples of 17, and one of 5% in 6.1% of samples of
//! 30. So does the interval of [`beta_binomial`] after a flat prior.
//!
//! Few rows also fit perfectly by chance. Two unrelated answers, each from 1 to 5 with equal chances, both vary and
//! lie exactly on a line in 10% of samples of three rows, 1.3% of four and 0.2% of five. The error of the slope is
//! then zero or made of rounding, and neither is evidence.
//!
//! # Rows that belong together
//!
//! Every error, interval and p-value of this crate takes the rows as independent, unless its function has clusters or
//! entities, or asks for the overlap of two waves. The intervals of [`conformal`] need rows that could have come in
//! any order. Twenty orders of one customer are not twenty customers. When rows belong together, the error can be far
//! too small, and more rows do not help:
//!
//! | Function | Data | Misses in 100 |
//! |---|---|---|
//! | [`tracking::weighted_mean`], [`experiment::welch_t_test`] | 20 rows of each customer, half of the variance between customers | 55 |
//! | [`experiment::msprt_normal_trajectory`] | The same rows of 5 customers, looked at after every row | 71 |
//! | [`logistic::fit`], [`logistic::fit_firth`] | 20 rows of each account, which share a predictor and a level: 6, 20 and 200 accounts | 36, 35, 35 |
//! | [`discrete_choice::fit_conditional_logit`] | Ten choices of each person, who all have a taste of their own: 10 persons | 28 |
//! | [`geo_experiment::time_based_regression`] | Weeks like the week before (0.7): 8 before the start, and 1, 4 and 8 after it | 8, 24, 31 |
//! | [`pricing::linear_demand_fit`] | Weeks like the week before (0.5), 10 weeks and 100 | 9, 12 |
//! | [`reach::fit_mci`] | Weeks like the week before (0.7), 10 weeks and 100 | 15, 24 |
//! | [`reach::fit_huff`] | Stores with an appeal of their own, 4 stores and 5 | 52, 77 |
//! | [`experiment::difference_in_differences`] with `ClusterCr1` | 2, 3, 5 and 10 treated stores of 20 | 25, 14, 8, 5 |
//! | [`panel::fixed_effects`], clustered error | A predictor in 1, 2, 5 and 10 stores of 20, next to one for the weeks after the start | 66, 26, 9, 6 |
//!
//! Make one row of each customer, account or person first, for example their mean. For stores over time use
//! [`experiment::DidSeMethod::ClusterCr1`] or the clustered errors of [`panel`], with about ten stores or more on each
//! side.
//!
//! # Many tests at once
//!
//! Each p-value speaks for one question that was chosen before the data. With five drivers that have no effect,
//! [`driver::driver_regression`] gives at least one of them a p-value below 0.05 in 21 samples of 100 with 30 rows.
//! With the nine prices and quantities of three products in [`pricing::linear_cross_demand_fit`] it is 36. Correct
//! for it with [`experiment::holm_bonferroni_adjust`] or [`experiment::benjamini_hochberg_adjust`].
//!
//! A rule, a segment, a cutoff or a price that is picked because it did best in the data often looks better there
//! than it is. Check it on data that did not pick it.
//!
//! # A method that picks always picks something
//!
//! A search returns the best that it finds, also when there is nothing to find. This is what came out of simulated
//! data without any group, better forecast or better choice:
//!
//! | Function | Data | What it found |
//! |---|---|---|
//! | [`networks::greedy`], [`networks::louvain`] | 24 nodes, any two joined with a chance of 20% | More than one community, with a modularity of about 0.3, in 100 of 100 |
//! | [`clustering::ward_linkage`] with [`clustering::cut_tree`] | 40 points of one round cloud, cut into three | A positive silhouette in 100 of 100 |
//! | [`forecast_accuracy::rolling_seasonal_naive_comparison`] | Noise, and a forecast as good as the naive one, at 10 origins | The forecast is better at most origins in 38 of 100 |
//! | [`pricing::gabor_granger`] | Three prices that all earn 6, with 30 answers for each | Each price is the best in about a third, and seems to earn 7.1 on average |
//! | [`conjoint::optimize_product`] | 10 respondents who rate at random | The best design has a share more than 10 points too high in 26 of 100 |
//! | [`bundling::compare_bundling_strategies`] | 10 buyers to whom each product is worth the same, asked with an error of 10% | A bundle is best in 93 of 100, where all strategies earn the same |
//!
//! [`clustering::kmeans`] finds its clusters in such a cloud as well.
//!
//! # Fitted models and qualification
//!
//! The six core lifetime and spending models ([`bgnbd`], [`bgbb`], [`pareto_nbd`], [`sbg`],
//! [`exponential_gamma`], and [`gamma_gamma`]) have free functions that evaluate explicitly supplied
//! parameters, and a `Fit` whose methods of the same names check the fit's [`FitStatus`], answering
//! from the fit or its kept limit model when qualified and refusing otherwise. Free functions check
//! parameter validity rather than fit quality: given parameters from an unqualified fit, they still
//! evaluate the formula. Newer extensions in [`bgcnbdk`] and [`bgnbd_complaints`] return fit structs
//! with a `converged: bool` diagnostic instead of [`FitStatus`].
//!
//! # Optional feature `parallel`
//!
//! The feature `parallel`, off by default, lets the fits of the customer models ([`bgnbd`], [`pareto_nbd`],
//! [`bgbb`], [`bgcnbdk`], [`bgnbd_complaints`], [`exponential_gamma`] and [`gamma_gamma`]) and the purchase
//! forecasts of [`bgnbd_complaints`] use several processor cores, up to all that the system offers. Small fits stay on
//! one core. In the tests, teams of two, three and eight threads gave the same results and refusals
//! as one thread. The feature adds no dependency. When no thread can start, one core does the work.
//!
//! # Optional feature `serde`
//!
//! The feature `serde`, off by default, derives `serde::Serialize` and `serde::Deserialize` on the
//! parameters and histories of the lifetime and spending models ([`bgnbd`], [`bgbb`],
//! [`pareto_nbd`], [`sbg`], [`exponential_gamma`], and [`gamma_gamma`]), on their predictions, on
//! `bgbb::DiscountedTransactions`, `sbg::DiscountedLifetime`, `sbg::MeanPolarization`,
//! `sbg::HeterogeneityTest`, `sbg::MeanPolarizationFit`, `rfm::RfmScore`, `logistic::Coefficient`,
//! `logistic::Definition`, `logistic::BinaryPredictorCounts`, `logistic::EventCountDiagnostic`,
//! `logistic::SeparationDiagnostic`, `logistic::FirthFit`, `logistic::ProfileLrTest`, the data
//! types of [`allocation`] (`allocation::ResponseCurve`, `allocation::ChannelSpec`,
//! `allocation::AllocationResult`), the [`bass`] data types (`bass::BassParams`,
//! `bass::BassStdErrors`, `bass::BassFit`, and `bass::IntentAdjustment`), and the public
//! configuration and result types of [`assortment`], [`attribution`],
//! [`bgcnbdk`], [`bgnbd_complaints`], [`bundling`], [`changepoint`], [`clustering`], [`clv_extended`], [`clv_prep`],
//! [`conformal`], [`conjoint`], [`costing`],
//! [`customer_equity`], [`decision`], [`discrete_choice`], [`driver`], [`experiment`], [`forecast_accuracy`], [`funnel`], [`geo_experiment`], [`markov`],
//! [`measure`], [`panel`], [`positioning`], [`price_index`], [`pricing`], [`projections`],
//! [`reach`], [`recommend`], [`reconciliation`], [`risk`], [`sensitivity`], [`stockout`], [`targeting`], and [`tracking`]. A history read without a `weight`
//! gets weight 1. The BG/NBD, BG/BB, Pareto/NBD, sBG, exponential-gamma, and gamma-gamma fits
//! derive `Serialize` only, so that a fit read from a file cannot pass the checks of the methods
//! that require a qualified fit. The types that describe those six fits, such as their limit
//! models, diagnostics and fit statuses, also derive `Serialize` only. An input struct that borrows
//! its data, such as `risk::CvarInput` or `conformal::CqrInput`, derives neither trait. The other public types, such
//! as `ets::Parameters`, `tsb::Estimate`, `beta_binomial::Posterior` and `bgbb::FitOptions`,
//! derive neither trait. Errors are not serialized. Field names match the documentation; a
//! change to the format comes only in a minor release, with a changelog entry.
//!
//! A result that is read from a file, or changed after it was calculated, is only as good as its
//! source. The methods that calculate further from such a result check the limits and the
//! contradictions that their documentation names, and refuse what fails. They cannot tell that a
//! result was changed when its numbers still fit each other.
//!
//! For demand, choice, stockout and competing risks, checks of lengths,
//! counts and probability ranges use no rounding allowance. A comparison
//! of calculated values allows one part in a billion on the scale named
//! for the result. See [demand](pricing::LinearCrossDemandFit),
//! [choice](discrete_choice::ConditionalLogitFit),
//! [availability](stockout::AvailabilityMnlFit),
//! [latent stockouts](stockout::LatentStockoutFit) and
//! [competing risks](funnel::CompetingRisksResult) for the fields checked.
//!
//! A finite `f64` comes back unchanged if the writer prints its shortest round-trip decimal
//! and the reader rounds correctly to the nearest `f64`. Longer decimals can also round to
//! the same value. `serde_json` writes the short form. Enable its `float_roundtrip` feature
//! for correctly rounded reads. Without it a value can come back as a different `f64`, usually
//! the neighbouring one, and that can change a comparison or a decision.
// SPDX-License-Identifier: MIT OR Apache-2.0
// MIT License
//
// Copyright (c) 2026 Ulrik Øhrn Erlingsen
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]
pub mod adstock;
pub mod allocation;
pub mod assortment;
pub mod attribution;
pub mod bass;
pub mod beta_binomial;
pub mod bgbb;
pub mod bgcnbdk;
pub mod bgnbd;
pub mod bgnbd_complaints;
pub mod bundling;
pub mod changepoint;
mod cholesky;
mod close_fit;
pub mod clustering;
pub mod clv;
pub mod clv_extended;
pub mod clv_prep;
pub mod conformal;
pub mod conjoint;
pub mod cost_metrics;
pub mod costing;
pub mod customer_equity;
pub mod decision;
pub mod discrete_choice;
pub mod driver;
pub mod ets;
pub(crate) mod exact_sum;
pub mod experiment;
pub mod exponential_gamma;
mod exponential_integral;
mod fit_screen;
mod fit_status;
mod plane;
pub use fit_status::{FitStatus, ModelLimit, StallReason};
pub mod forecast_accuracy;
pub mod funnel;
pub mod gamma_gamma;
pub mod geo_experiment;
pub mod logistic;
pub mod markov;
pub mod measure;
pub mod networks;
mod optimizer;
pub mod panel;
mod parallel;
pub mod pareto_nbd;
pub mod positioning;
pub mod price_index;
pub mod pricing;
mod products;
pub mod projections;
// The fixed proptest configuration of the repository's property tests.
#[cfg(all(test, repository_tests))]
#[path = "../tests/support/property_config.rs"]
mod property_config;
pub mod reach;
pub mod recommend;
pub mod reconciliation;
pub mod rfm;
pub mod risk;
mod saved;
#[cfg(feature = "serde")]
mod saved_infinity;
pub mod sbg;
pub mod sensitivity;
mod separation;
pub mod stockout;
pub mod targeting;
pub mod tracking;
pub mod tsb;
mod whole;

/// Why a call refused. Read it with [`Error::kind`].
///
/// The kind is the stable part of an [`Error`]: a refusal keeps its kind between releases, and a
/// change of kind is named in the changelog. The message text may change in any release. New kinds
/// may be added in a minor release, so a `match` on a kind needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// An argument is outside the domain the function admits: not finite, negative where it must
    /// not be, of the wrong length, inconsistent with another argument, or empty where a value is
    /// needed.
    InvalidInput,
    /// A result or a step on the way to it lies outside the range of finite binary64 numbers the
    /// method supports, for example an overflow.
    OutOfRange,
    /// The exact result is not zero, but its magnitude lies below the range where the crate vouches
    /// for its accuracy: below `f64::MIN_POSITIVE`, or a subnormal number with too few bits for the
    /// stated tolerance. Where the function's documentation says so, [`Error::value`] gives the
    /// computed value, which can be a subnormal number or zero.
    BelowNormal,
    /// The crate cannot compute the value to the accuracy it states for these inputs.
    InsufficientPrecision,
    /// A sum of the model diverges for these inputs, or they do not meet the condition under which
    /// the method can work it out.
    NotConvergent,
    /// The input exceeds a work, memory, term or size limit of the function. The limits that have a
    /// public constant may rise in any release and fall only in a minor release.
    WorkLimit,
    /// A fit could not calculate the likelihood of the supplied histories at a point it needed.
    LikelihoodNotComputable,
    /// A checked method was called on a fit that did not qualify for it.
    FitNotQualified,
    /// The data do not determine the answer, or not well enough for the method to report it. A
    /// likelihood without a maximum at finite coefficients is one case, and an effect whose sign is
    /// not known is another.
    NotIdentified,
    /// An iterative search stopped without meeting its stopping rule, and the function refuses
    /// instead of returning the point it reached.
    SearchFailed,
}

/// Where a fitted parameter lies in the search box, as a fit's `diagnostics()` reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub enum Bound {
    /// More than the model's margin inside both bounds.
    Interior,
    /// Within the margin of the lower bound.
    Lower,
    /// Within the margin of the upper bound.
    Upper,
}
impl Bound {
    /// The side of each coordinate of `x` in the box `bounds`, with `margin` the distance that counts as
    /// at a bound; `inclusive` says whether a coordinate exactly at the margin counts.
    pub(crate) fn of<const N: usize>(
        x: [f64; N],
        bounds: (f64, f64),
        margin: f64,
        inclusive: bool,
    ) -> [Self; N] {
        x.map(|v| {
            let (low, high) = if inclusive {
                (v <= bounds.0 + margin, v >= bounds.1 - margin)
            } else {
                (v < bounds.0 + margin, v > bounds.1 - margin)
            };
            if low {
                Self::Lower
            } else if high {
                Self::Upper
            } else {
                Self::Interior
            }
        })
    }
}

/// A refusal: its [`ErrorKind`], a readable message and, for some kinds, the computed value.
///
/// `Display` gives the message. The message text may change in any release; match on
/// [`Error::kind`] instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Error {
    kind: ErrorKind,
    message: &'static str,
    value: Option<f64>,
    status: Option<FitStatus>,
}
impl Error {
    /// Why the call refused.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }
    /// The computed value that the function did not return, where its documentation names one.
    /// In this version, many [`ErrorKind::BelowNormal`] refusals carry a value, and so do the
    /// [`ErrorKind::NotIdentified`] refusals of a mean or a score whose data show no spread:
    /// the estimate, which has no known error.
    pub fn value(&self) -> Option<f64> {
        self.value
    }
    /// The status of the fit, for an [`ErrorKind::FitNotQualified`] refusal of a checked method.
    pub fn fit_status(&self) -> Option<FitStatus> {
        self.status
    }
    pub(crate) const fn new(kind: ErrorKind, message: &'static str) -> Self {
        Self {
            kind,
            message,
            value: None,
            status: None,
        }
    }
    pub(crate) const fn not_qualified_with(message: &'static str, status: FitStatus) -> Self {
        Self {
            kind: ErrorKind::FitNotQualified,
            message,
            value: None,
            status: Some(status),
        }
    }
    pub(crate) const fn invalid(message: &'static str) -> Self {
        Self::new(ErrorKind::InvalidInput, message)
    }
    pub(crate) const fn out_of_range(message: &'static str) -> Self {
        Self::new(ErrorKind::OutOfRange, message)
    }
    pub(crate) const fn below_normal(message: &'static str, value: f64) -> Self {
        Self {
            kind: ErrorKind::BelowNormal,
            message,
            value: Some(value),
            status: None,
        }
    }
    pub(crate) const fn below_normal_unvalued(message: &'static str) -> Self {
        Self::new(ErrorKind::BelowNormal, message)
    }
    pub(crate) const fn precision(message: &'static str) -> Self {
        Self::new(ErrorKind::InsufficientPrecision, message)
    }
    pub(crate) const fn not_convergent(message: &'static str) -> Self {
        Self::new(ErrorKind::NotConvergent, message)
    }
    pub(crate) const fn work_limit(message: &'static str) -> Self {
        Self::new(ErrorKind::WorkLimit, message)
    }
    pub(crate) const fn likelihood(message: &'static str) -> Self {
        Self::new(ErrorKind::LikelihoodNotComputable, message)
    }
    pub(crate) const fn not_identified(message: &'static str) -> Self {
        Self::new(ErrorKind::NotIdentified, message)
    }
    /// A refusal for want of spread that still names the estimate.
    pub(crate) const fn no_spread(message: &'static str, estimate: f64) -> Self {
        Self {
            value: Some(estimate),
            ..Self::not_identified(message)
        }
    }
    pub(crate) const fn search_failed(message: &'static str) -> Self {
        Self::new(ErrorKind::SearchFailed, message)
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message)
    }
}
impl std::error::Error for Error {}

// The weight of a history read without one: a single customer.
#[cfg(feature = "serde")]
fn unit_weight() -> f64 {
    1.
}

// Compare a result with the refusal message a unit test expects.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct Refused(pub(crate) &'static str);
#[cfg(test)]
impl<T> PartialEq<Refused> for Result<T, Error> {
    fn eq(&self, other: &Refused) -> bool {
        matches!(self, Err(e) if e.message == other.0)
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
