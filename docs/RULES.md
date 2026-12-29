# Rules over generated inputs

See [Checks](CHECKS.md) for the source and comparison records, generator,
tolerances and proof bounds. Counts below are completed ordinary cases per
test. One case can check several methods. Shared tests appear under each
module they exercise. The command after each rule runs that test alone.

## Error

**[opportunities](../tests/rules/lifetime.rs)** · 128 cases

Fixed probabilities and active forecasts stay bounded. One purchase per opportunity is an upper bound. An oversized forecast returns WorkLimit without a fit status or numeric value. A zero fit budget is refused.

`Error::fit_status`, `Error::kind`, `Error::value`

`cargo test --locked --test generated lifetime::opportunities -- --exact`

## FitStatus

**[active_fit](../tests/rules/lifetime.rs)** · 2 cases

Fit status and spread warning agree with the reported search, and a reported covariance is finite. Qualified predictions carry the limit warning.

`FitStatus::is_interior`, `FitStatus::is_qualified`

`cargo test --locked --test generated lifetime::active_fit -- --exact`

## adstock

**[carryover](../tests/rules/markets.rs)** · 512 cases

Batch and single recurrences agree. An isolated pulse halves at the reported half-life.

`adstock::adstock_half_life`, `adstock::adstock_rows`, `adstock::geometric_adstock`

`cargo test --locked --test generated markets::carryover -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`adstock::geometric_adstock`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## allocation

**[responses](../tests/rules/markets.rs)** · 32 cases

Calibration interpolates stated effort. Derivative and elasticity agree. Channel totals reconcile within budget.

`allocation::ChannelSpec::validate`, `allocation::ResponseCurve::derivative`, `allocation::ResponseCurve::elasticity`, `allocation::ResponseCurve::evaluate`, `allocation::ResponseCurve::validate`, `allocation::calibrate_adbudg`, `allocation::calibrate_exponential`, `allocation::calibrate_hill`, `allocation::optimize_fixed_budget`, `allocation::optimize_profit`

`cargo test --locked --test generated markets::responses -- --exact`

**[insufficient_response_data](../tests/rules/markets.rs)** · 128 cases

Least squares refuses an underdetermined single observation.

`allocation::calibrate_adbudg_least_squares`, `allocation::calibrate_hill_least_squares`

`cargo test --locked --test generated markets::insufficient_response_data -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`allocation::ChannelSpec::validate`, `allocation::ResponseCurve::derivative`, `allocation::ResponseCurve::elasticity`, `allocation::ResponseCurve::evaluate`, `allocation::ResponseCurve::validate`, `allocation::calibrate_exponential`, `allocation::optimize_profit`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`allocation::calibrate_adbudg_least_squares`, `allocation::calibrate_hill_least_squares`, `allocation::calibrate_adbudg`, `allocation::calibrate_hill`, `allocation::calibrate_exponential`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`allocation::ResponseCurve::evaluate`, `allocation::calibrate_adbudg_least_squares`, `allocation::calibrate_hill_least_squares`, `allocation::optimize_fixed_budget`, `allocation::optimize_profit`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`allocation::ResponseCurve::evaluate`, `allocation::calibrate_adbudg`, `allocation::calibrate_adbudg_least_squares`, `allocation::calibrate_exponential`, `allocation::calibrate_hill`, `allocation::calibrate_hill_least_squares`, `allocation::optimize_fixed_budget`, `allocation::optimize_profit`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[a_ceiling_beyond_the_search](../tests/rules/unchanged_plans.rs)** · 4 cases

A curve whose best floor or ceiling lies beyond the search is refused in every order of the points and in every unit.

`allocation::calibrate_adbudg_least_squares`, `allocation::calibrate_hill_least_squares`

`cargo test --locked --test generated unchanged_plans::a_ceiling_beyond_the_search -- --exact`

## assortment

**[every_assortment](../tests/rules/prices.rs)** · 315,488 cases

Every assortment problem with up to three products on a grid, and every problem with four and five products from a list in which several products tie at the best profit, is compared with all subsets in integer arithmetic. The reported set has the largest profit, then the fewest products, then the first indices. The tie flag is true exactly when a second set reaches that profit.

`assortment::optimize_mnl_assortment`, `assortment::mnl_assortment_profit`

`cargo test --locked --test generated prices::every_assortment -- --exact`

**[assortment_units](../tests/rules/prices.rs)** · 400 cases

A common unit for the attraction weights leaves the chosen set and the shares unchanged, a unit for margins scales the profit, and the order of the products only renames them. A larger shelf never earns less.

`assortment::optimize_mnl_assortment`, `assortment::mnl_assortment_profit`

`cargo test --locked --test generated prices::assortment_units -- --exact`

**[market_shares_go_back_in](../tests/rules/ranges.rs)** · 300 cases

Shares of a market, of a menu and of an assortment add up to 1 with the outside option, also when brands are alike and when all customers choose one of them.

`assortment::optimize_mnl_assortment`

`cargo test --locked --test generated ranges::market_shares_go_back_in -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`assortment::mnl_assortment_profit`, `assortment::optimize_mnl_assortment`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`assortment::mnl_assortment_profit`, `assortment::optimize_mnl_assortment`

`cargo test --locked --test generated unchanged::units -- --exact`

## attribution

**[credit](../tests/rules/markets.rs)** · 64 cases

Endpoints receive their respective credits. Converted value is conserved. Markov accepts orders one through four. Additive games return marginal contributions.

`attribution::Journey::new`, `attribution::Journey::with_timestamps`, `attribution::first_touch`, `attribution::last_touch`, `attribution::linear`, `attribution::markov_attribution`, `attribution::position_based`, `attribution::shapley_attribution`, `attribution::shapley_from_journeys`, `attribution::time_decay`

`cargo test --locked --test generated markets::credit -- --exact`

**[market_shares_go_back_in](../tests/rules/ranges.rs)** · 300 cases

Shares of a market, of a menu and of an assortment add up to 1 with the outside option, also when brands are alike and when all customers choose one of them.

`attribution::first_touch`, `attribution::last_touch`, `attribution::linear`, `attribution::position_based`, `attribution::shapley_from_journeys`, `attribution::markov_attribution`

`cargo test --locked --test generated ranges::market_shares_go_back_in -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`attribution::first_touch`, `attribution::last_touch`, `attribution::linear`, `attribution::markov_attribution`, `attribution::position_based`, `attribution::shapley_from_journeys`, `attribution::time_decay`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`attribution::first_touch`, `attribution::last_touch`, `attribution::linear`, `attribution::markov_attribution`, `attribution::position_based`, `attribution::shapley_attribution`, `attribution::shapley_from_journeys`, `attribution::time_decay`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## bass

**[diffusion](../tests/rules/markets.rs)** · 512 cases

Cumulative sales grow by the period increment. Peak summaries match evaluation. Intent weights give bounded probabilities and scale trial counts.

`bass::BassParams::cumulative`, `bass::BassParams::cumulative_at_peak`, `bass::BassParams::incremental`, `bass::BassParams::new`, `bass::BassParams::peak_rate`, `bass::BassParams::peak_time`, `bass::BassParams::rate`, `bass::BassParams::validate`, `bass::IntentAdjustment::adjusted_probability`, `bass::IntentAdjustment::new`, `bass::IntentAdjustment::trial_potential`, `bass::IntentAdjustment::validate`, `bass::adjust_purchase_intent`, `bass::cumulative`, `bass::cumulative_at_peak`, `bass::estimate_trial_potential`, `bass::forecast`, `bass::incremental`, `bass::peak_rate`, `bass::peak_time`, `bass::rate`

`cargo test --locked --test generated markets::diffusion -- --exact`

**[fitted_diffusion](../tests/rules/markets.rs)** · 2 cases

Forecasting the next periods begins immediately after the fitted sample.

`bass::BassFit::forecast`, `bass::BassFit::forecast_next`, `bass::fit`

`cargo test --locked --test generated markets::fitted_diffusion -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`bass::BassFit::forecast`, `bass::BassFit::forecast_next`, `bass::BassParams::cumulative`, `bass::BassParams::cumulative_at_peak`, `bass::BassParams::incremental`, `bass::BassParams::peak_rate`, `bass::BassParams::peak_time`, `bass::BassParams::rate`, `bass::fit`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[probabilities_of_models](../tests/rules/ranges.rs)** · 600 cases

The probability that a customer is active, survival and retention lie between 0 and 1, and survival never rises, for shapes and times from very small to very large.

`bass::cumulative`

`cargo test --locked --test generated ranges::probabilities_of_models -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`bass::fit`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`bass::fit`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## beta_binomial

**[probabilities_of_models](../tests/rules/ranges.rs)** · 600 cases

The probability that a customer is active, survival and retention lie between 0 and 1, and survival never rises, for shapes and times from very small to very large.

`beta_binomial::Posterior::predictive`, `beta_binomial::Predictive::pmf`

`cargo test --locked --test generated ranges::probabilities_of_models -- --exact`

**[posterior](../tests/rules/value.rs)** · 128 cases

Sequential updating equals pooling. Shapes give the rate moments. Predictive masses normalize and reproduce the count moments.

`beta_binomial::CountMoments::mean`, `beta_binomial::CountMoments::variance`, `beta_binomial::CredibleInterval::coverage`, `beta_binomial::CredibleInterval::lower`, `beta_binomial::CredibleInterval::upper`, `beta_binomial::Posterior::alpha`, `beta_binomial::Posterior::beta`, `beta_binomial::Posterior::credible_interval`, `beta_binomial::Posterior::moments`, `beta_binomial::Posterior::predictive`, `beta_binomial::Posterior::update`, `beta_binomial::Predictive::log_pmf`, `beta_binomial::Predictive::moments`, `beta_binomial::Predictive::pmf`, `beta_binomial::Predictive::trials`, `beta_binomial::Prior::alpha`, `beta_binomial::Prior::beta`, `beta_binomial::Prior::new`, `beta_binomial::Prior::update`, `beta_binomial::RateMoments::mean`, `beta_binomial::RateMoments::variance`

`cargo test --locked --test generated value::posterior -- --exact`

## bgbb

**[opportunities](../tests/rules/lifetime.rs)** · 128 cases

Fixed probabilities and active forecasts stay bounded. One purchase per opportunity is an upper bound. An oversized forecast returns WorkLimit without a fit status or numeric value. A zero fit budget is refused.

`bgbb::FitOptions::new`, `bgbb::History::new`, `bgbb::History::validate`, `bgbb::History::with_weight`, `bgbb::Parameters::validate`, `bgbb::discounted_expected_purchases`, `bgbb::fit_with_options`, `bgbb::history_probability_no_heterogeneity`, `bgbb::log_likelihood`, `bgbb::predict`, `bgbb::probability_active_next_opportunity_no_heterogeneity`, `bgbb::total_log_likelihood`, `bgbb::validate_histories`

`cargo test --locked --test generated lifetime::opportunities -- --exact`

**[opportunity_fit](../tests/rules/lifetime.rs)** · 2 cases

Distinct histories and shape warnings agree with the fitted sample and parameters. Forecast admission follows qualification.

`bgbb::Fit::converged`, `bgbb::Fit::diagnostics`, `bgbb::Fit::discounted_expected_purchases`, `bgbb::Fit::distinct_histories`, `bgbb::Fit::dropout_heterogeneity_not_identified`, `bgbb::Fit::is_qualified`, `bgbb::Fit::limit_model`, `bgbb::Fit::log_likelihood`, `bgbb::Fit::parameters`, `bgbb::Fit::predict`, `bgbb::Fit::purchase_heterogeneity_not_identified`, `bgbb::Fit::search_log_likelihood`, `bgbb::Fit::status`, `bgbb::LimitModel::limit`, `bgbb::fit`

`cargo test --locked --test generated lifetime::opportunity_fit -- --exact`

**[probabilities_of_models](../tests/rules/ranges.rs)** · 600 cases

The probability that a customer is active, survival and retention lie between 0 and 1, and survival never rises, for shapes and times from very small to very large.

`bgbb::predict`

`cargo test --locked --test generated ranges::probabilities_of_models -- --exact`

**[customers_that_occur_twice](../tests/rules/repeated.rs)** · 32 cases

Two customers with the same history get the same forecast, bit for bit, whatever customers stand between them.

`bgbb::predict`, `bgbb::discounted_expected_purchases`

`cargo test --locked --test generated repeated::customers_that_occur_twice -- --exact`

**[fits](../tests/rules/unchanged_plans.rs)** · 3 cases

The order of the customers changes neither the best likelihood nor the status of a purchase model fitted to them.

`bgbb::Fit::distinct_histories`, `bgbb::Fit::log_likelihood`, `bgbb::Fit::status`, `bgbb::fit`

`cargo test --locked --test generated unchanged_plans::fits -- --exact`

## bgcnbdk

**[gaps](../tests/rules/lifetime.rs)** · 64 cases

Purchase forecasts factor through activity. At k equal to one likelihood and activity agree with BG/NBD. Repetition doubles likelihood.

`bgcnbdk::BgCnbdKParams::new`, `bgcnbdk::BgCnbdKParams::validate`, `bgcnbdk::CustomerHistory::new`, `bgcnbdk::CustomerHistory::validate`, `bgcnbdk::customer_log_likelihood`, `bgcnbdk::expected_purchases`, `bgcnbdk::expected_purchases_if_active`, `bgcnbdk::log_likelihood`, `bgcnbdk::p_alive`

`cargo test --locked --test generated lifetime::gaps -- --exact`

**[interval_fit](../tests/rules/lifetime.rs)** · 2 cases

A single candidate fixes k. The fitted likelihood agrees with direct evaluation. Predictions factor through activity.

`bgcnbdk::BgCnbdKFit::expected_purchases`, `bgcnbdk::BgCnbdKFit::expected_purchases_if_active`, `bgcnbdk::BgCnbdKFit::log_likelihood_on`, `bgcnbdk::BgCnbdKFit::p_alive`, `bgcnbdk::fit`, `bgcnbdk::fit_selecting_k`

`cargo test --locked --test generated lifetime::interval_fit -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`bgcnbdk::BgCnbdKFit::expected_purchases`, `bgcnbdk::BgCnbdKFit::expected_purchases_if_active`, `bgcnbdk::BgCnbdKFit::log_likelihood_on`, `bgcnbdk::BgCnbdKFit::p_alive`, `bgcnbdk::fit`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[probabilities_of_models](../tests/rules/ranges.rs)** · 600 cases

The probability that a customer is active, survival and retention lie between 0 and 1, and survival never rises, for shapes and times from very small to very large.

`bgcnbdk::p_alive`

`cargo test --locked --test generated ranges::probabilities_of_models -- --exact`

**[customers_that_occur_twice](../tests/rules/repeated.rs)** · 32 cases

Two customers with the same history get the same forecast, bit for bit, whatever customers stand between them.

`bgcnbdk::p_alive`, `bgcnbdk::expected_purchases`

`cargo test --locked --test generated repeated::customers_that_occur_twice -- --exact`

**[fits](../tests/rules/unchanged_plans.rs)** · 3 cases

The order of the customers changes neither the best likelihood nor the status of a purchase model fitted to them.

`bgcnbdk::fit`, `bgcnbdk::fit_selecting_k`

`cargo test --locked --test generated unchanged_plans::fits -- --exact`

**[time_units](../tests/rules/unchanged_plans.rs)** · 4 cases

Customers whose ages are given in days, weeks or years get the same status and the same forecast.

`bgcnbdk::BgCnbdKFit::expected_purchases`, `bgcnbdk::fit`

`cargo test --locked --test generated unchanged_plans::time_units -- --exact`

## bgnbd

**[cached](../tests/rules/lifetime.rs)** · 64 cases

Weighted totals recover single-row likelihood. Cached, batched and individual forecasts agree, including rejected horizons and untouched lanes.

`bgnbd::History::new`, `bgnbd::History::validate`, `bgnbd::History::with_weight`, `bgnbd::Parameters::validate`, `bgnbd::Predictor::new`, `bgnbd::Predictor::predict`, `bgnbd::Predictor::predict_lanes`, `bgnbd::Predictor::probability_active`, `bgnbd::log_likelihood`, `bgnbd::predict`, `bgnbd::total_log_likelihood`, `bgnbd::validate_histories`

`cargo test --locked --test generated lifetime::cached -- --exact`

**[active_fit](../tests/rules/lifetime.rs)** · 2 cases

Fit status and spread warning agree with the reported search, and a reported covariance is finite. Qualified predictions carry the limit warning.

`bgnbd::Fit::converged`, `bgnbd::Fit::diagnostics`, `bgnbd::Fit::is_qualified`, `bgnbd::Fit::limit_model`, `bgnbd::Fit::log_covariance`, `bgnbd::Fit::log_likelihood`, `bgnbd::Fit::parameters`, `bgnbd::Fit::predict`, `bgnbd::Fit::purchase_rate_spread_not_identified`, `bgnbd::Fit::search_log_likelihood`, `bgnbd::Fit::status`, `bgnbd::LimitModel::limit`, `bgnbd::fit`

`cargo test --locked --test generated lifetime::active_fit -- --exact`

**[probabilities_of_models](../tests/rules/ranges.rs)** · 600 cases

The probability that a customer is active, survival and retention lie between 0 and 1, and survival never rises, for shapes and times from very small to very large.

`bgnbd::Predictor::new`

`cargo test --locked --test generated ranges::probabilities_of_models -- --exact`

**[customers_that_occur_twice](../tests/rules/repeated.rs)** · 32 cases

Two customers with the same history get the same forecast, bit for bit, whatever customers stand between them.

`bgnbd::predict`

`cargo test --locked --test generated repeated::customers_that_occur_twice -- --exact`

**[fits](../tests/rules/unchanged_plans.rs)** · 3 cases

The order of the customers changes neither the best likelihood nor the status of a purchase model fitted to them.

`bgnbd::Fit::log_likelihood`, `bgnbd::Fit::predict`, `bgnbd::Fit::status`, `bgnbd::Predictor::predict`, `bgnbd::fit`

`cargo test --locked --test generated unchanged_plans::fits -- --exact`

**[time_units](../tests/rules/unchanged_plans.rs)** · 4 cases

Customers whose ages are given in days, weeks or years get the same status and the same forecast.

`bgnbd::Fit::predict`, `bgnbd::Fit::status`, `bgnbd::fit`

`cargo test --locked --test generated unchanged_plans::time_units -- --exact`

## bgnbd_complaints

**[complaints](../tests/rules/lifetime.rs)** · 4 cases

Weighted likelihood agrees with repetition in both models. Forecast activity and zero-discount purchases match the individual routes, without complaints also at long horizons.

`bgnbd_complaints::ComplaintHistory::new`, `bgnbd_complaints::ComplaintHistory::validate`, `bgnbd_complaints::ComplaintHistory::with_weight`, `bgnbd_complaints::ComplaintParams::new`, `bgnbd_complaints::ComplaintParams::validate`, `bgnbd_complaints::MbgNbdHistory::new`, `bgnbd_complaints::MbgNbdHistory::validate`, `bgnbd_complaints::MbgNbdHistory::with_weight`, `bgnbd_complaints::MbgNbdParams::new`, `bgnbd_complaints::MbgNbdParams::validate`, `bgnbd_complaints::discounted_expected_purchases`, `bgnbd_complaints::expected_purchases`, `bgnbd_complaints::log_likelihood`, `bgnbd_complaints::mbgnbd_discounted_expected_purchases`, `bgnbd_complaints::mbgnbd_expected_purchases`, `bgnbd_complaints::mbgnbd_log_likelihood`, `bgnbd_complaints::mbgnbd_predict`, `bgnbd_complaints::mbgnbd_probability_active`, `bgnbd_complaints::mbgnbd_total_log_likelihood`, `bgnbd_complaints::predict`, `bgnbd_complaints::probability_active`, `bgnbd_complaints::total_log_likelihood`

`cargo test --locked --test generated lifetime::complaints -- --exact`

**[missing_events](../tests/rules/lifetime.rs)** · 256 cases

Neither fit identifies a purchase process from customers with no events.

`bgnbd_complaints::fit`, `bgnbd_complaints::fit_mbgnbd`

`cargo test --locked --test generated lifetime::missing_events -- --exact`

**[probabilities_of_models](../tests/rules/ranges.rs)** · 600 cases

The probability that a customer is active, survival and retention lie between 0 and 1, and survival never rises, for shapes and times from very small to very large.

`bgnbd_complaints::predict`, `bgnbd_complaints::mbgnbd_predict`

`cargo test --locked --test generated ranges::probabilities_of_models -- --exact`

**[customers_that_occur_twice](../tests/rules/repeated.rs)** · 32 cases

Two customers with the same history get the same forecast, bit for bit, whatever customers stand between them.

`bgnbd_complaints::predict`, `bgnbd_complaints::expected_purchases`, `bgnbd_complaints::probability_active`, `bgnbd_complaints::mbgnbd_predict`, `bgnbd_complaints::mbgnbd_discounted_expected_purchases`

`cargo test --locked --test generated repeated::customers_that_occur_twice -- --exact`

**[fits](../tests/rules/unchanged_plans.rs)** · 3 cases

The order of the customers changes neither the best likelihood nor the status of a purchase model fitted to them.

`bgnbd_complaints::fit`, `bgnbd_complaints::fit_mbgnbd`

`cargo test --locked --test generated unchanged_plans::fits -- --exact`

## bundling

**[menus](../tests/rules/markets.rs)** · 48 cases

Direct scores reproduce search results. Revenue less cost equals profit. Explicit additive values agree. Reference gaps and savings add up.

`bundling::PriceMenu::mixed`, `bundling::PriceMenu::pure_bundling`, `bundling::PriceMenu::pure_components`, `bundling::ReferencePriceParams::loss_aversion_ratio`, `bundling::ReferencePriceParams::new`, `bundling::ReferencePriceParams::validate`, `bundling::ReservationProfile::additive`, `bundling::ReservationProfile::effective_bundle_value`, `bundling::ReservationProfile::weighted`, `bundling::ReservationProfile::with_bundle_value`, `bundling::UnitCosts::additive`, `bundling::UnitCosts::effective_bundle_cost`, `bundling::UnitCosts::with_bundle_cost`, `bundling::bundle_perceived_savings`, `bundling::compare_bundling_strategies`, `bundling::evaluate_bundling`, `bundling::optimize_mixed_bundling`, `bundling::optimize_pure_bundling`, `bundling::optimize_pure_components`, `bundling::reference_price_utility`

`cargo test --locked --test generated markets::menus -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`bundling::PriceMenu::mixed`, `bundling::compare_bundling_strategies`, `bundling::evaluate_bundling`, `bundling::optimize_mixed_bundling`, `bundling::optimize_pure_bundling`, `bundling::optimize_pure_components`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`bundling::PriceMenu::mixed`, `bundling::compare_bundling_strategies`, `bundling::evaluate_bundling`, `bundling::optimize_mixed_bundling`, `bundling::optimize_pure_bundling`, `bundling::optimize_pure_components`

`cargo test --locked --test generated unchanged::units -- --exact`

## changepoint

**[every_split](../tests/rules/forecasts.rs)** · 109,136 cases

For every series of two to six values drawn from four levels and of seven to nine drawn from two, both costs and each shortest length, no split of the series is cheaper than the reported one. Each part has the cost of its own values. The mean and variance cost is refused exactly when some usable part is constant.

`changepoint::pelt_segment`

`cargo test --locked --test generated forecasts::every_split -- --exact`

**[loud_and_quiet](../tests/rules/forecasts.rs)** · 96 cases

Loud and quiet stretches, with spreads up to fourteen powers of ten apart, get the lowest cost that a search without pruning finds. Reversing the series, moving it and changing its unit keep that cost.

`changepoint::pelt_segment`

`cargo test --locked --test generated forecasts::loud_and_quiet -- --exact`

**[fitted_parts](../tests/rules/forecasts.rs)** · 1,000 cases

Fitted means and residuals add up to the series. Residuals sum to zero in each part. The root mean square agrees with the summed mean-shift cost. The jumps lead from the first mean to the last.

`changepoint::PeltResult::fitted_means`, `changepoint::PeltResult::mean_jumps`, `changepoint::PeltResult::residuals`, `changepoint::PeltResult::rms_residual`, `changepoint::PeltResult::series_len`

`cargo test --locked --test generated forecasts::fitted_parts -- --exact`

**[penalties](../tests/rules/forecasts.rs)** · 1,000 cases

The penalty is additive in the parameters. A product of lengths adds the penalties. Series below two points are refused.

`changepoint::sic_penalty`

`cargo test --locked --test generated forecasts::penalties -- --exact`

**[means_within_their_parts](../tests/rules/forecasts.rs)** · 4,000 cases

The mean of a part lies between its smallest and its largest value. Equal readings, in whole numbers or in decimals and of either sign, are their own mean.

`changepoint::pelt_segment`

`cargo test --locked --test generated forecasts::means_within_their_parts -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`changepoint::PeltResult::fitted_means`, `changepoint::PeltResult::mean_jumps`, `changepoint::PeltResult::residuals`, `changepoint::PeltResult::rms_residual`, `changepoint::PeltResult::series_len`, `changepoint::pelt_segment`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`changepoint::pelt_segment`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`changepoint::PeltResult::mean_jumps`, `changepoint::pelt_segment`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[level](../tests/rules/unchanged_plans.rs)** · 120 cases

The same amount added to both sides of a comparison, to a whole series or to every price changes no effect, change point, test or choice.

`changepoint::PeltResult::mean_jumps`, `changepoint::pelt_segment`

`cargo test --locked --test generated unchanged_plans::level -- --exact`

## clustering

**[partitions](../tests/rules/analysis.rs)** · 64 cases

Standardization repeats on training data. Centroid assignment chooses the first tied centroid. Ward cuts partition every row and silhouette averages agree.

`clustering::KMeansConfig::new`, `clustering::StandardizedData::transform`, `clustering::classify_nearest_centroid`, `clustering::cut_tree`, `clustering::kmeans`, `clustering::mean_silhouette`, `clustering::profile_clusters`, `clustering::silhouette_samples`, `clustering::standardize`, `clustering::ward_linkage`

`cargo test --locked --test generated analysis::partitions -- --exact`

**[rounding_of_a_feature](../tests/rules/analysis.rs)** · 64 cases

A feature that differs only by the rounding of a subtraction gets no weight in a clustering: its spread and its scores are zero, in every unit and row order. A feature that spreads over more than 1e-12 of its size keeps its scores.

`clustering::standardize`, `clustering::profile_clusters`, `clustering::StandardizedData::transform`

`cargo test --locked --test generated analysis::rounding_of_a_feature -- --exact`

**[a_column_of_two_values](../tests/rules/analysis.rs)** · 48 cases

A column of two values has standardized values that follow from the two counts alone: `-sqrt(b / a)` for the lower one, in `a` rows, and `sqrt(a / b)` for the other, in `b` rows. That holds to 1e-12 for levels of 1 to 9e9, spreads of a millionth of the level to all of it, up to 524,288 rows and any order. `transform` has the mean rounded to a double, so it can miss that by the last digit of the level, divided by the spread. A cluster of one value stands as far from the mean as the value.

`clustering::standardize`, `clustering::profile_clusters`, `clustering::StandardizedData::transform`

`cargo test --locked --test generated analysis::a_column_of_two_values -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`clustering::StandardizedData::transform`, `clustering::kmeans`, `clustering::mean_silhouette`, `clustering::silhouette_samples`, `clustering::standardize`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`clustering::StandardizedData::transform`, `clustering::classify_nearest_centroid`, `clustering::cut_tree`, `clustering::kmeans`, `clustering::mean_silhouette`, `clustering::standardize`, `clustering::ward_linkage`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`clustering::kmeans`, `clustering::silhouette_samples`, `clustering::profile_clusters`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[rows_that_occur_twice](../tests/rules/repeated.rs)** · 128 cases

A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.

`clustering::standardize`, `clustering::StandardizedData::transform`, `clustering::silhouette_samples`, `clustering::classify_nearest_centroid`

`cargo test --locked --test generated repeated::rows_that_occur_twice -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`clustering::kmeans`, `clustering::silhouette_samples`, `clustering::ward_linkage`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[a_large_coordinate_hides_no_cluster](../tests/rules/rounding.rs)** · 128 cases

A coordinate that two clusters share hides nothing, however large it is. Points that differ in thousandths next to the same time stamp have a silhouette of exactly 1, also when a third cluster has another time.

`clustering::silhouette_samples`, `clustering::mean_silhouette`

`cargo test --locked --test generated rounding::a_large_coordinate_hides_no_cluster -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`clustering::classify_nearest_centroid`, `clustering::profile_clusters`, `clustering::silhouette_samples`, `clustering::standardize`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`clustering::classify_nearest_centroid`, `clustering::cut_tree`, `clustering::kmeans`, `clustering::profile_clusters`, `clustering::silhouette_samples`, `clustering::standardize`, `clustering::ward_linkage`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[level](../tests/rules/unchanged_models.rs)** · 120 cases

The same amount added to every number of a table, or to every price, changes no slope, group, map or refusal that depends on differences.

`clustering::classify_nearest_centroid`, `clustering::cut_tree`, `clustering::kmeans`, `clustering::profile_clusters`, `clustering::silhouette_samples`, `clustering::standardize`, `clustering::ward_linkage`

`cargo test --locked --test generated unchanged_models::level -- --exact`

## clv

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`clv::constant_margin_value`, `clv::infinite_multiple`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`clv::constant_margin_value`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[annuities](../tests/rules/value.rs)** · 1,024 cases

Retention and effective rate compound back to annual inputs. Finite windows start at one. Multiples scale by margin.

`clv::constant_margin_value`, `clv::discounted_transactions_value`, `clv::finite_multiple`, `clv::infinite_multiple`, `clv::per_period_discount`, `clv::per_period_retention`, `clv::window_multiple`

`cargo test --locked --test generated value::annuities -- --exact`

## clv_extended

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`clv_extended::clv_elasticities`, `clv_extended::growing_margin_clv`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[break_even_to_the_cent](../tests/rules/one_answer.rs)** · 400 cases

At break-even an amount is exactly zero, one cent more is a gain and one cent less is a loss, for amounts in cents and in dollars. A ratio to an amount that is zero is refused or left out, and never huge.

`clv_extended::clv_elasticities`, `clv_extended::growing_margin_clv`, `clv_extended::schedule_clv`

`cargo test --locked --test generated one_answer::break_even_to_the_cent -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`clv_extended::clv_elasticities`, `clv_extended::growing_margin_clv`, `clv_extended::sbg_clv`, `clv_extended::sbg_cohort_cashflows`, `clv_extended::sbg_cohort_value`, `clv_extended::schedule_clv`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[schedules](../tests/rules/value.rs)** · 128 cases

Continuous and periodic rates agree. Level schedules agree with finite growing margins and the derivative route. Cohort value scales by size.

`clv_extended::clv_elasticities`, `clv_extended::continuous_discount_rate`, `clv_extended::effective_period_discount_rate`, `clv_extended::growing_margin_clv`, `clv_extended::sbg_clv`, `clv_extended::sbg_cohort_cashflows`, `clv_extended::sbg_cohort_value`, `clv_extended::schedule_clv`

`cargo test --locked --test generated value::schedules -- --exact`

**[transaction_value](../tests/rules/value.rs)** · 24 cases

Direct discounted counts agree with CLV after applying spend and margin. At k equal to one the two finite BG routes agree to 1e-8 times max(1, absolute count).

`clv_extended::bgbb_clv`, `clv_extended::bgbb_discounted_transactions_horizon`, `clv_extended::bgcnbdk_clv`, `clv_extended::bgcnbdk_discounted_transactions_horizon`, `clv_extended::bgnbd_clv`, `clv_extended::bgnbd_dert`, `clv_extended::bgnbd_dert_continuous`, `clv_extended::bgnbd_discounted_transactions_horizon`, `clv_extended::pareto_nbd_clv`, `clv_extended::pareto_nbd_dert`, `clv_extended::pareto_nbd_discounted_transactions_horizon`, `clv_extended::resolve_expected_spend`

`cargo test --locked --test generated value::transaction_value -- --exact`

## clv_prep

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`clv_prep::RfmInputs::score`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`clv_prep::BgBbResult::to_bgbb_histories`, `clv_prep::BgBbResult::to_gamma_gamma_histories`, `clv_prep::CbsSplitSummary::to_bgcnbdk_histories`, `clv_prep::CbsSplitSummary::to_bgnbd_histories`, `clv_prep::CbsSplitSummary::to_gamma_gamma_histories`, `clv_prep::CbsSplitSummary::to_pareto_nbd_histories`, `clv_prep::CbsSummary::to_bgcnbdk_histories`, `clv_prep::CbsSummary::to_bgnbd_histories`, `clv_prep::CbsSummary::to_gamma_gamma_histories`, `clv_prep::CbsSummary::to_pareto_nbd_histories`, `clv_prep::RfmInputs::score`, `clv_prep::RfmInputs::to_columns`, `clv_prep::SbgCohort::cohort_size`, `clv_prep::SbgCohort::fit`, `clv_prep::SbgCohort::observed_periods`, `clv_prep::SbgCohort::retention_rates`, `clv_prep::SbgCohort::survival_rates`, `clv_prep::prepare_bgbb_summaries`, `clv_prep::prepare_cbs`, `clv_prep::prepare_cbs_split`, `clv_prep::prepare_rfm_inputs`, `clv_prep::prepare_sbg_cohort`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[dates](../tests/rules/preparation.rs)** · 1,024 cases

Civil dates round-trip. Midnight belongs to the new day including before 1970. Timestamp constructors and time units agree.

`clv_prep::CivilDate::add_days`, `clv_prep::CivilDate::checked_to_days_since_epoch`, `clv_prep::CivilDate::days_in_month`, `clv_prep::CivilDate::from_days_since_epoch`, `clv_prep::CivilDate::is_leap_year`, `clv_prep::CivilDate::new`, `clv_prep::CivilDate::parse_iso`, `clv_prep::CivilDate::to_days_since_epoch`, `clv_prep::CivilDate::validate`, `clv_prep::TimeUnit::days_to_periods`, `clv_prep::TimeUnit::period_days`, `clv_prep::TimeUnit::periods_to_days`, `clv_prep::TimeUnit::seconds_to_periods`, `clv_prep::Transaction::from_date`, `clv_prep::Transaction::from_unix_millis`, `clv_prep::Transaction::from_unix_seconds`, `clv_prep::Transaction::from_unix_seconds_f64`, `clv_prep::Transaction::new`, `clv_prep::checked_days_between`, `clv_prep::days_between`, `clv_prep::epoch_day_to_unix_seconds`, `clv_prep::unix_millis_to_epoch_day`, `clv_prep::unix_seconds_f64_to_epoch_day`, `clv_prep::unix_seconds_to_epoch_day`

`cargo test --locked --test generated preparation::dates -- --exact`

**[decimal_days](../tests/rules/preparation.rs)** · 256 cases

A full refund cancels. A cent remains a purchase. Calibration, split, opportunity and RFM summaries agree with individual histories.

`clv_prep::BgBbConfig::from_boundaries`, `clv_prep::BgBbConfig::from_dates`, `clv_prep::BgBbConfig::uniform`, `clv_prep::BgBbConfig::validate`, `clv_prep::BgBbConfig::with_negative_amount_policy`, `clv_prep::BgBbConfig::with_zero_opportunity_policy`, `clv_prep::BgBbResult::to_bgbb_histories`, `clv_prep::BgBbResult::to_gamma_gamma_histories`, `clv_prep::BgBbSummary::to_bgbb_history`, `clv_prep::BgBbSummary::to_gamma_gamma_history`, `clv_prep::CbsConfig::from_date`, `clv_prep::CbsConfig::new`, `clv_prep::CbsConfig::validate`, `clv_prep::CbsConfig::with_aggregation_window_days`, `clv_prep::CbsConfig::with_holdout_date`, `clv_prep::CbsConfig::with_holdout_end`, `clv_prep::CbsConfig::with_negative_amount_policy`, `clv_prep::CbsConfig::with_zero_tenure_policy`, `clv_prep::CbsSplitSummary::to_bgcnbdk_histories`, `clv_prep::CbsSplitSummary::to_bgnbd_histories`, `clv_prep::CbsSplitSummary::to_gamma_gamma_histories`, `clv_prep::CbsSplitSummary::to_pareto_nbd_histories`, `clv_prep::CbsSummary::to_bgcnbdk_histories`, `clv_prep::CbsSummary::to_bgnbd_histories`, `clv_prep::CbsSummary::to_gamma_gamma_histories`, `clv_prep::CbsSummary::to_pareto_nbd_histories`, `clv_prep::CustomerCbs::to_bgcnbdk_history`, `clv_prep::CustomerCbs::to_bgnbd_history`, `clv_prep::CustomerCbs::to_gamma_gamma_history`, `clv_prep::CustomerCbs::to_pareto_nbd_history`, `clv_prep::RfmConfig::from_date`, `clv_prep::RfmConfig::new`, `clv_prep::RfmConfig::validate`, `clv_prep::RfmConfig::with_aggregation_window_days`, `clv_prep::RfmConfig::with_monetary_aggregation`, `clv_prep::RfmConfig::with_negative_amount_policy`, `clv_prep::RfmConfig::with_window_start`, `clv_prep::RfmConfig::with_window_start_date`, `clv_prep::RfmInputs::score`, `clv_prep::RfmInputs::to_columns`, `clv_prep::assess_cbs_regularity`, `clv_prep::prepare_bgbb_summaries`, `clv_prep::prepare_cbs`, `clv_prep::prepare_cbs_split`, `clv_prep::prepare_rfm_inputs`

`cargo test --locked --test generated preparation::decimal_days -- --exact`

**[refund_orders](../tests/rules/preparation.rs)** · 240 cases

Every order of five lines gives the same refund decision on both sides of cancellation.

`clv_prep::prepare_cbs`, `clv_prep::prepare_cbs_split`, `clv_prep::prepare_bgbb_summaries`, `clv_prep::prepare_rfm_inputs`

`cargo test --locked --test generated preparation::refund_orders -- --exact`

**[cohorts](../tests/rules/preparation.rs)** · 4 cases

Date and day subscriptions give the same survivor counts. One calendar cohort agrees with pooling and both fits match the direct routes.

`clv_prep::SbgCohort::cohort_size`, `clv_prep::SbgCohort::fit`, `clv_prep::SbgCohort::fit_mean_polarization`, `clv_prep::SbgCohort::observed_periods`, `clv_prep::SbgCohort::retention_rates`, `clv_prep::SbgCohort::survival_rates`, `clv_prep::Subscription::from_dates`, `clv_prep::Subscription::new`, `clv_prep::Subscription::validate`, `clv_prep::prepare_sbg_cohort`, `clv_prep::prepare_sbg_cohort_matrix`

`cargo test --locked --test generated preparation::cohorts -- --exact`

**[timing_without_names](../tests/rules/preparation.rs)** · 3,000 cases

Any purchases, with other names for the customers and in another order, give the same answer about their timing to the last bit of every number, or the same refusal. Several purchases and returns on one day are among them.

`clv_prep::assess_cbs_regularity`

`cargo test --locked --test generated preparation::timing_without_names -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`clv_prep::assess_cbs_regularity`, `clv_prep::prepare_bgbb_summaries`, `clv_prep::prepare_cbs`, `clv_prep::prepare_cbs_split`, `clv_prep::prepare_rfm_inputs`, `clv_prep::prepare_sbg_cohort`, `clv_prep::prepare_sbg_cohort_matrix`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`clv_prep::assess_cbs_regularity`, `clv_prep::prepare_bgbb_summaries`, `clv_prep::prepare_cbs`, `clv_prep::prepare_cbs_split`, `clv_prep::prepare_rfm_inputs`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[ranks_after_a_refund](../tests/rules/unchanged_plans.rs)** · 4 cases

A customer who paid 0.40 and got 0.10 back is ranked with one who paid 0.30, as in cents.

`clv_prep::prepare_rfm_inputs`

`cargo test --locked --test generated unchanged_plans::ranks_after_a_refund -- --exact`

## conformal

**[conformal_ranks](../tests/rules/forecasts.rs)** · 40,780 cases

For every calibration size up to 40 and every level in thousandths, the rank is the whole-number ceiling. A rank beyond the sample is refused. Both intervals take the value at that rank whatever the order of the rows, and go beyond it by rounding alone.

`conformal::split_conformal_interval`, `conformal::cqr_interval`

`cargo test --locked --test generated forecasts::conformal_ranks -- --exact`

**[conformal_coverage](../tests/rules/forecasts.rs)** · 4,000 cases

When each of the pooled observations takes its turn as the new one, at least the promised share is covered, with ties and in cents too. Without ties the count for the adjusted intervals is exactly the rank. A calibration point lies in its adjusted interval exactly when its score, in whole steps, is at most the adjustment.

`conformal::split_conformal_interval`, `conformal::cqr_interval`

`cargo test --locked --test generated forecasts::conformal_coverage -- --exact`

**[adaptive_levels](../tests/rules/forecasts.rs)** · 3,060 cases

For every history of up to eight steps and dyadic levels, each level is the start plus the step size times the target total less the misses. Levels at or beyond zero and one take the boundary regimes. The long-run bound appears exactly when the misses obey them, and then it holds.

`conformal::AciRegime::from_alpha`, `conformal::aci_step`, `conformal::aci_trajectory`

`cargo test --locked --test generated forecasts::adaptive_levels -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`conformal::aci_step`, `conformal::aci_trajectory`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`conformal::cqr_interval`, `conformal::split_conformal_interval`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`conformal::cqr_interval`, `conformal::split_conformal_interval`

`cargo test --locked --test generated unchanged::units -- --exact`

**[level](../tests/rules/unchanged.rs)** · 400 cases

The same amount added to every value moves only the answers that have a level, by that amount. Differences, ranks, groups, tests and choices stay.

`conformal::cqr_interval`

`cargo test --locked --test generated unchanged::level -- --exact`

**[an_interval_without_width](../tests/rules/unchanged.rs)** · 2 cases

A negative correction that takes away the whole width on paper leaves the point where the ends meet, in cents and in dollars.

`conformal::cqr_interval`

`cargo test --locked --test generated unchanged::an_interval_without_width -- --exact`

**[a_correction_of_half_the_width](../tests/rules/unchanged.rs)** · 9,504 cases

A correction in whole cents that takes away the whole width leaves the point where both ends meet, and nothing further away than rounding. One cent more or less leaves two ends.

`conformal::cqr_interval`

`cargo test --locked --test generated unchanged::a_correction_of_half_the_width -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`conformal::aci_trajectory`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

## conjoint

**[products](../tests/rules/analysis.rs)** · 64 cases

The design has one row per profile. Identical respondents give equal utilities. Shares normalize and volume lost to entry equals the entrant share.

`conjoint::ConjointFit::pooled_utility`, `conjoint::ConjointFit::respondent_utilities`, `conjoint::RespondentPartWorths::utility`, `conjoint::effects_design_matrix`, `conjoint::fit_conjoint`, `conjoint::optimize_product`, `conjoint::simulate_shares`, `conjoint::source_of_volume`

`cargo test --locked --test generated analysis::products -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`conjoint::ConjointFit::pooled_utility`, `conjoint::ConjointFit::respondent_utilities`, `conjoint::RespondentPartWorths::utility`, `conjoint::fit_conjoint`, `conjoint::optimize_product`, `conjoint::simulate_shares`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[market_shares_go_back_in](../tests/rules/ranges.rs)** · 300 cases

Shares of a market, of a menu and of an assortment add up to 1 with the outside option, also when brands are alike and when all customers choose one of them.

`conjoint::fit_conjoint`, `conjoint::simulate_shares`, `conjoint::source_of_volume`, `conjoint::optimize_product`

`cargo test --locked --test generated ranges::market_shares_go_back_in -- --exact`

**[rows_that_occur_twice](../tests/rules/repeated.rs)** · 128 cases

A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.

`conjoint::ConjointFit::respondent_utilities`

`cargo test --locked --test generated repeated::rows_that_occur_twice -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`conjoint::fit_conjoint`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[no_effect_has_no_shares](../tests/rules/rounding.rs)** · 256 cases

In a balanced design whose levels all have the same mean, no driver has a share, no attribute an importance and no preference a direction. That holds for whole numbers and tenths, and without the conjoint fit for calculated ratings. One rating a step higher gives both factors their real, equal shares.

`conjoint::fit_conjoint`

`cargo test --locked --test generated rounding::no_effect_has_no_shares -- --exact`

**[damaged_part_worths](../tests/rules/saved.rs)** · 200 cases

One stored part-worth that is not a finite number makes every question about its respondent, or about the pooled answer, invalid, whichever levels the profile has.

`conjoint::RespondentPartWorths::utility`, `conjoint::ConjointFit::pooled_utility`, `conjoint::ConjointFit::respondent_utilities`

`cargo test --locked --test generated saved::damaged_part_worths -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`conjoint::fit_conjoint`, `conjoint::optimize_product`, `conjoint::simulate_shares`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`conjoint::fit_conjoint`, `conjoint::simulate_shares`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[level](../tests/rules/unchanged_models.rs)** · 120 cases

The same amount added to every number of a table, or to every price, changes no slope, group, map or refusal that depends on differences.

`conjoint::fit_conjoint`, `conjoint::optimize_product`, `conjoint::simulate_shares`

`cargo test --locked --test generated unchanged_models::level -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`conjoint::effects_design_matrix`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

## cost_metrics

**[cost_units](../tests/rules/markets.rs)** · 1,024 cases

Scaling both amounts preserves the ratio. A zero denominator is refused.

`cost_metrics::cost_per_redemption`, `cost_metrics::cpc`, `cost_metrics::cpm`, `cost_metrics::roas`, `cost_metrics::safe_ratio`

`cargo test --locked --test generated markets::cost_units -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`cost_metrics::cost_per_redemption`, `cost_metrics::cpc`, `cost_metrics::cpm`, `cost_metrics::roas`, `cost_metrics::safe_ratio`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## costing

**[supplied_capacity](../tests/rules/choices.rs)** · 1,500 cases

Assigned and unused parts add up to what was supplied, by case, by driver and by base time, in exact fractions. Splitting a case in two keeps the totals. Doubling the cost doubles only the costs. Case order does not matter.

`costing::tdabc_pool`

`cargo test --locked --test generated choices::supplied_capacity -- --exact`

**[break_even_to_the_cent](../tests/rules/one_answer.rs)** · 400 cases

At break-even an amount is exactly zero, one cent more is a gain and one cent less is a loss, for amounts in cents and in dollars. A ratio to an amount that is zero is refused or left out, and never huge.

`costing::tdabc_pool`

`cargo test --locked --test generated one_answer::break_even_to_the_cent -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`costing::tdabc_pool`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`costing::tdabc_pool`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## customer_equity

**[spending](../tests/rules/markets.rs)** · 32 cases

Calibration and inversion recover spend. Boundary flags track spend. Budget components reconcile and allocation gaps are nonnegative.

`customer_equity::CeilingCurve::calibrate`, `customer_equity::CeilingCurve::calibrate_with_floor`, `customer_equity::CeilingCurve::derivative`, `customer_equity::CeilingCurve::new`, `customer_equity::CeilingCurve::probability`, `customer_equity::CeilingCurve::spend_for_probability`, `customer_equity::CeilingCurve::validate`, `customer_equity::CeilingCurve::with_floor`, `customer_equity::CustomerEquitySpec::validate`, `customer_equity::diagnose_allocation_imbalance`, `customer_equity::evaluate_prospect_equity`, `customer_equity::future_clv`, `customer_equity::optimal_acquisition_spend`, `customer_equity::optimal_retention_spend`, `customer_equity::optimize_constrained_budget`, `customer_equity::optimize_unconstrained`, `customer_equity::return_on_marketing`

`cargo test --locked --test generated markets::spending -- --exact`

**[break_even_to_the_cent](../tests/rules/one_answer.rs)** · 400 cases

At break-even an amount is exactly zero, one cent more is a gain and one cent less is a loss, for amounts in cents and in dollars. A ratio to an amount that is zero is refused or left out, and never huge.

`customer_equity::return_on_marketing`

`cargo test --locked --test generated one_answer::break_even_to_the_cent -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`customer_equity::CeilingCurve::calibrate`, `customer_equity::CeilingCurve::derivative`, `customer_equity::CeilingCurve::probability`, `customer_equity::CeilingCurve::spend_for_probability`, `customer_equity::CeilingCurve::validate`, `customer_equity::optimal_acquisition_spend`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[a_price_is_what_more_budget_earns](../tests/rules/ranges.rs)** · 3,000 cases

What one more unit of a budget is worth, as an answer says it, is what a slightly larger or smaller budget adds or takes away. This holds with the whole budget on one use, with both uses, and with few or many customers.

`customer_equity::optimize_constrained_budget`, `customer_equity::diagnose_allocation_imbalance`

`cargo test --locked --test generated ranges::a_price_is_what_more_budget_earns -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`customer_equity::CeilingCurve::calibrate_with_floor`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`customer_equity::CeilingCurve::calibrate_with_floor`, `customer_equity::diagnose_allocation_imbalance`, `customer_equity::evaluate_prospect_equity`, `customer_equity::optimal_acquisition_spend`, `customer_equity::optimal_retention_spend`, `customer_equity::optimize_constrained_budget`, `customer_equity::optimize_unconstrained`, `customer_equity::return_on_marketing`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## decision

**[information](../tests/rules/decisions.rs)** · 128 cases

The first equal payoff wins. Perfect signals recover perfect information. Costly uninformative tests are skipped.

`decision::DecisionProblem::new`, `decision::DecisionProblem::validate`, `decision::bayes_update`, `decision::binomial_evsi`, `decision::evpi`, `decision::evsi`, `decision::optimal_test_sample_size`, `decision::prior_analysis`

`cargo test --locked --test generated decisions::information -- --exact`

**[a_better_action_wins](../tests/rules/decisions.rs)** · 128 cases

An action that is never worse, and better in a state that can happen, is chosen at any level, gap and number of states. The expected value of perfect information and of a sample is then 0, and no test is paid for.

`decision::binomial_evsi`, `decision::evpi`, `decision::evsi`, `decision::optimal_test_sample_size`, `decision::prior_analysis`

`cargo test --locked --test generated decisions::a_better_action_wins -- --exact`

**[typed_probabilities_are_shares](../tests/rules/decisions.rs)** · 256 cases

Priors and likelihood rows typed with nine decimals may miss 1 by the last one, each by itself. Each list counts as shares of its total. The value of a sample is that of exact fractions, also with payoffs of both signs, and it is the expected value with the sample less the prior payoff, but for the last digits of the largest payoff. A signal that says nothing is worth exactly 0.

`decision::evsi`, `decision::prior_analysis`, `decision::binomial_evsi`, `decision::bayes_update`, `decision::optimal_test_sample_size`

`cargo test --locked --test generated decisions::typed_probabilities_are_shares -- --exact`

**[a_result_adds_up_from_its_fields](../tests/rules/decisions.rs)** · 256 cases

Every number of a result follows from the fields beside it. The probabilities of the signals times the payoffs after them give the expected value with the sample, and that less the prior payoff the value of the sample. The states after a signal add up to 1, and times the payoffs of the chosen action they give the payoff after it. That holds to 10 millionths of the value of the sample, or of a millionth of the largest payoff where that is more. Equal rows are worth exactly 0, however rare a signal is.

`decision::evsi`, `decision::prior_analysis`, `decision::binomial_evsi`, `decision::bayes_update`

`cargo test --locked --test generated decisions::a_result_adds_up_from_its_fields -- --exact`

**[the_order_of_states_does_not_matter](../tests/rules/decisions.rs)** · 128 cases

The order of the states changes no digit of the choice, the losses and the value of information. The chosen action has the largest expected payoff in exact arithmetic and the smallest loss.

`decision::evsi`, `decision::prior_analysis`

`cargo test --locked --test generated decisions::the_order_of_states_does_not_matter -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`decision::binomial_evsi`, `decision::evsi`, `decision::optimal_test_sample_size`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[break_even_to_the_cent](../tests/rules/one_answer.rs)** · 400 cases

At break-even an amount is exactly zero, one cent more is a gain and one cent less is a loss, for amounts in cents and in dollars. A ratio to an amount that is zero is refused or left out, and never huge.

`decision::prior_analysis`

`cargo test --locked --test generated one_answer::break_even_to_the_cent -- --exact`

**[distributions_go_back_in](../tests/rules/ranges.rs)** · 1,000 cases

A share, probability or rate in an answer lies between 0 and 1, a whole adds up to 1, and a distribution that one function returns is accepted where another one asks for it, after any number of steps.

`decision::bayes_update`, `decision::evsi`, `decision::binomial_evsi`, `decision::prior_analysis`

`cargo test --locked --test generated ranges::distributions_go_back_in -- --exact`

**[a_total_of_one_keeps_every_bit](../tests/rules/ranges.rs)** · 4,000 cases

A list that is given keeps every bit when its exact total rounds to 1, and otherwise changes only by what it misses. A probability of a signal is its share of all signals in fractions, but for the last digit.

`decision::bayes_update`

`cargo test --locked --test generated ranges::a_total_of_one_keeps_every_bit -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`decision::binomial_evsi`, `decision::evpi`, `decision::evsi`, `decision::optimal_test_sample_size`, `decision::prior_analysis`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`decision::binomial_evsi`, `decision::evpi`, `decision::evsi`, `decision::optimal_test_sample_size`, `decision::prior_analysis`

`cargo test --locked --test generated unchanged::units -- --exact`

**[level](../tests/rules/unchanged.rs)** · 400 cases

The same amount added to every value moves only the answers that have a level, by that amount. Differences, ranks, groups, tests and choices stay.

`decision::binomial_evsi`, `decision::evpi`, `decision::evsi`, `decision::optimal_test_sample_size`, `decision::prior_analysis`

`cargo test --locked --test generated unchanged::level -- --exact`

## discrete_choice

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`discrete_choice::ConditionalLogitFit::marginal_wtp`, `discrete_choice::ConditionalLogitFit::predict_shares`, `discrete_choice::ConditionalLogitFit::predict_task_probabilities`, `discrete_choice::fit_conditional_logit`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[campaign_discounts](../tests/rules/perfect.rs)** · 32 cases

A campaign with the same discount for every brand says nothing about their shares, also when the discount changes from one period to the next.

`discrete_choice::fit_conditional_logit`

`cargo test --locked --test generated perfect::campaign_discounts -- --exact`

**[shared_offsets](../tests/rules/prices.rs)** · 500 cases

Predicted choice depends on differences between alternatives only. A number that all of them share, such as a date in milliseconds, changes nothing, and both prediction methods agree.

`discrete_choice::ConditionalLogitFit::predict_task_probabilities`, `discrete_choice::ConditionalLogitFit::predict_shares`

`cargo test --locked --test generated prices::shared_offsets -- --exact`

**[conditional_logit_maximum](../tests/rules/prices.rs)** · 150 cases

For random tasks, the conditional logit fit is a maximum of the likelihood written out directly: no nearby point is better. The order of tasks and alternatives, a shift of a whole task and splitting a task in two change nothing, and a new unit for a feature rescales its coefficient, standard error and willingness to pay.

`discrete_choice::fit_conditional_logit`, `discrete_choice::ConditionalLogitFit::predict_task_probabilities`, `discrete_choice::ConditionalLogitFit::predict_shares`, `discrete_choice::ConditionalLogitFit::marginal_wtp`

`cargo test --locked --test generated prices::conditional_logit_maximum -- --exact`

**[willingness_grid](../tests/rules/prices.rs)** · 256 cases

The willingness to pay is the price rise that cancels the gain in utility, on a grid of signs and sizes. A price coefficient of zero or above is refused.

`discrete_choice::marginal_wtp`

`cargo test --locked --test generated prices::willingness_grid -- --exact`

**[tier_menus](../tests/rules/prices.rs)** · 1,000 cases

Shares of a tier menu are proportional to exponentiated utility and add to one with the outside option. A common utility shift and the order of tiers change nothing, and splitting off one tier leaves the ratios of the others unchanged.

`discrete_choice::evaluate_price_tiers`

`cargo test --locked --test generated prices::tier_menus -- --exact`

**[market_shares_go_back_in](../tests/rules/ranges.rs)** · 300 cases

Shares of a market, of a menu and of an assortment add up to 1 with the outside option, also when brands are alike and when all customers choose one of them.

`discrete_choice::evaluate_price_tiers`

`cargo test --locked --test generated ranges::market_shares_go_back_in -- --exact`

**[rows_that_occur_twice](../tests/rules/repeated.rs)** · 128 cases

A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.

`discrete_choice::ConditionalLogitFit::predict_shares`, `discrete_choice::ConditionalLogitFit::predict_task_probabilities`

`cargo test --locked --test generated repeated::rows_that_occur_twice -- --exact`

**[large_standard_error](../tests/rules/saved.rs)** · 24 cases

With equal counts the two alternatives split demand equally. The variance can be finite even when squaring the rounded standard error overflows.

`discrete_choice::fit_conditional_logit`, `discrete_choice::ConditionalLogitFit::predict_shares`, `discrete_choice::ConditionalLogitFit::predict_task_probabilities`

`cargo test --locked --test generated saved::large_standard_error -- --exact`

**[tiny_statistic](../tests/rules/saved.rs)** · 12 cases

A tiny contrast between choices can leave the z-statistic below the smallest normal number. Rounding before the final division must not invalidate the fit.

`discrete_choice::fit_conditional_logit`, `discrete_choice::ConditionalLogitFit::predict_task_probabilities`

`cargo test --locked --test generated saved::tiny_statistic -- --exact`

**[choice_statistics](../tests/rules/saved.rs)** · 48 cases

Swapping features and changing units preserves the probabilities and scales willingness to pay. All three questions use the same check.

`discrete_choice::ConditionalLogitFit::predict_shares`, `discrete_choice::ConditionalLogitFit::predict_task_probabilities`, `discrete_choice::ConditionalLogitFit::marginal_wtp`

`cargo test --locked --test generated saved::choice_statistics -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`discrete_choice::ConditionalLogitFit::marginal_wtp`, `discrete_choice::fit_conditional_logit`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`discrete_choice::ConditionalLogitFit::marginal_wtp`, `discrete_choice::fit_conditional_logit`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[level](../tests/rules/unchanged_models.rs)** · 120 cases

The same amount added to every number of a table, or to every price, changes no slope, group, map or refusal that depends on differences.

`discrete_choice::ConditionalLogitFit::marginal_wtp`, `discrete_choice::fit_conditional_logit`

`cargo test --locked --test generated unchanged_models::level -- --exact`

**[a_price_without_an_effect](../tests/rules/unchanged_models.rs)** · 300 cases

A price that has no effect on paper gives no willingness to pay and no best bid: with every count and row repeated, for prices at every level and in every unit, and for bids in every order.

`discrete_choice::ConditionalLogitFit::marginal_wtp`

`cargo test --locked --test generated unchanged_models::a_price_without_an_effect -- --exact`

**[a_price_with_an_effect](../tests/rules/unchanged_models.rs)** · 300 cases

A fitted price effect of more than a tenth of its standard error is used as it is.

`discrete_choice::ConditionalLogitFit::marginal_wtp`

`cargo test --locked --test generated unchanged_models::a_price_with_an_effect -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`discrete_choice::evaluate_price_tiers`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`discrete_choice::evaluate_price_tiers`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## driver

**[decomposition](../tests/rules/analysis.rs)** · 128 cases

Johnson and Shapley weights sum to explained variation. For orthogonal predictors the weights match squared correlations. Explicit mean thresholds reproduce the quadrants.

`driver::IpaThresholds::explicit`, `driver::IpaThresholds::means`, `driver::driver_regression`, `driver::importance_performance`, `driver::johnson_relative_weights`, `driver::johnson_relative_weights_from_correlations`, `driver::shapley_r_squared`, `driver::shapley_r_squared_from_correlations`

`cargo test --locked --test generated analysis::decomposition -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`driver::driver_regression`, `driver::johnson_relative_weights`, `driver::johnson_relative_weights_from_correlations`, `driver::shapley_r_squared`, `driver::shapley_r_squared_from_correlations`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[planes](../tests/rules/perfect.rs)** · 96 cases

An independent price can have a tiny effect even on an exact plane. Two rows differing only in that price fix its coefficient.

`driver::driver_regression`

`cargo test --locked --test generated perfect::planes -- --exact`

**[small_residuals](../tests/rules/perfect.rs)** · 48 cases

Four observations at each price fix the fitted means. The first four residuals are plus or minus half the gap. A nonzero gap below numerical resolution must never be reported as a perfect fit.

`driver::driver_regression`

`cargo test --locked --test generated perfect::small_residuals -- --exact`

**[tiny_intercepts](../tests/rules/perfect.rs)** · 48 cases

With prices zero and one the intercept equals the quantity at zero. The centered fitted norm is sqrt(2). The intercept crosses the resolution limit between 2^-85 and 2^-86 whichever observation comes first.

`driver::driver_regression`

`cargo test --locked --test generated perfect::tiny_intercepts -- --exact`

**[rounding_of_a_predictor](../tests/rules/perfect.rs)** · 48 cases

A computed decimal that differs only in its last digits cannot supply a predictor. A column that spreads over more than 1e-12 of its size can.

`driver::driver_regression`, `driver::johnson_relative_weights`, `driver::shapley_r_squared`

`cargo test --locked --test generated perfect::rounding_of_a_predictor -- --exact`

**[one_discount_everywhere](../tests/rules/perfect.rs)** · 32 cases

A discount that is the same in every store and period supplies no slope, also when list price less sale price leaves different last digits.

`driver::driver_regression`

`cargo test --locked --test generated perfect::one_discount_everywhere -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`driver::driver_regression`, `driver::johnson_relative_weights`, `driver::shapley_r_squared`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[no_effect_has_no_shares](../tests/rules/rounding.rs)** · 256 cases

In a balanced design whose levels all have the same mean, no driver has a share, no attribute an importance and no preference a direction. That holds for whole numbers and tenths, and without the conjoint fit for calculated ratings. One rating a step higher gives both factors their real, equal shares.

`driver::johnson_relative_weights`, `driver::shapley_r_squared`

`cargo test --locked --test generated rounding::no_effect_has_no_shares -- --exact`

**[one_outcome_in_every_row](../tests/rules/rounding.rs)** · 64 cases

An outcome that is the same in every row but for rounding gets the answer or the refusal of equal numbers. No price, driver or market explains it, and two arms that each have one value leave no error to test against. One cent of difference is real.

`driver::driver_regression`, `driver::johnson_relative_weights`, `driver::shapley_r_squared`

`cargo test --locked --test generated rounding::one_outcome_in_every_row -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`driver::driver_regression`, `driver::importance_performance`, `driver::johnson_relative_weights`, `driver::shapley_r_squared`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`driver::driver_regression`, `driver::importance_performance`, `driver::johnson_relative_weights`, `driver::shapley_r_squared`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[level](../tests/rules/unchanged_models.rs)** · 120 cases

The same amount added to every number of a table, or to every price, changes no slope, group, map or refusal that depends on differences.

`driver::driver_regression`, `driver::importance_performance`, `driver::johnson_relative_weights`, `driver::shapley_r_squared`

`cargo test --locked --test generated unchanged_models::level -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`driver::importance_performance`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`driver::importance_performance`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[level](../tests/rules/unchanged_plans.rs)** · 120 cases

The same amount added to both sides of a comparison, to a whole series or to every price changes no effect, change point, test or choice.

`driver::importance_performance`

`cargo test --locked --test generated unchanged_plans::level -- --exact`

## ets

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`ets::fit_smoothing`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[smoothing](../tests/rules/series.rs)** · 16 cases

Residuals reconstruct observations and their sum of squares. The final state gives the same forecasts. Fit diagnostics agree with qualification.

`ets::Diagnostics::successful`, `ets::Filter::final_state`, `ets::Filter::fitted`, `ets::Filter::forecast`, `ets::Filter::innovation_variance`, `ets::Filter::log_likelihood`, `ets::Filter::model`, `ets::Filter::parameters`, `ets::Filter::residuals`, `ets::Filter::sse`, `ets::Filter::updates`, `ets::Fit::converged`, `ets::Fit::diagnostics`, `ets::Fit::filter`, `ets::Fit::forecast`, `ets::Fit::is_qualified`, `ets::Fit::parameters`, `ets::Fit::status`, `ets::Model::validate`, `ets::Parameters::validate`, `ets::State::validate`, `ets::filter`, `ets::fit_smoothing`, `ets::forecast`

`cargo test --locked --test generated series::smoothing -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`ets::Filter::forecast`, `ets::Fit::forecast`, `ets::filter`, `ets::fit_smoothing`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## experiment

**[experimental_contrasts](../tests/rules/decisions.rs)** · 64 cases

Equal groups give zero effects. ANOVA partitions variation. Multiple testing bounds probabilities. Rounded sample sizes attain the requested detectable effect.

`experiment::anova_one_way`, `experiment::benjamini_hochberg_adjust`, `experiment::bonferroni_adjust`, `experiment::cuped_test`, `experiment::difference_in_differences`, `experiment::holm_bonferroni_adjust`, `experiment::lin_ancova_test`, `experiment::minimum_detectable_effect_means`, `experiment::minimum_detectable_effect_proportions`, `experiment::sample_ratio_mismatch`, `experiment::sample_size_means`, `experiment::sample_size_proportions`, `experiment::two_proportion_test`, `experiment::welch_anova`, `experiment::welch_t_test`

`cargo test --locked --test generated decisions::experimental_contrasts -- --exact`

**[event_times](../tests/rules/decisions.rs)** · 256 cases

Wilson endpoints agree with experiment. Step conversion reconciles. Survival cannot rise, hazard cannot fall and identical groups have zero log-rank statistic.

`experiment::wilson_interval`

`cargo test --locked --test generated decisions::event_times -- --exact`

**[return_on_added_spend](../tests/rules/experiments.rs)** · 1,000 cases

Incremental return is the difference in mean outcome over the difference in mean spend. Swapping the arms keeps it, a base outcome or base spend that both arms share cancels, and at the break-even margin the contribution equals the spend. Equal mean spend is refused.

`experiment::incremental_roas`

`cargo test --locked --test generated experiments::return_on_added_spend -- --exact`

**[every_switchback_assignment](../tests/rules/experiments.rs)** · 60 cases

Over every possible assignment of a small switchback test, weighted by its chance, the estimate averages to the true effect and the reported variance averages to at least the true variance. The two variances are equal when treatment changes nothing. The two assignments that leave an arm empty are refused, and the formula itself fills them in.

`experiment::switchback_zero_carryover`

`cargo test --locked --test generated experiments::every_switchback_assignment -- --exact`

**[every_lee_table](../tests/rules/experiments.rs)** · 9,801 cases

Every Lee-bounds table with up to four respondents per arm, up to five invited and three outcome levels. The bounds keep exactly the share of people that the other arm's response rate allows, also a fraction of one person, from the lowest or the highest outcomes. They hold the plain difference between them, and swapping the arms mirrors them.

`experiment::lee_bounds`

`cargo test --locked --test generated experiments::every_lee_table -- --exact`

**[lee_bounds_hold_the_truth](../tests/rules/experiments.rs)** · 1,000 cases

Lee bounds hold the true effect on people who always respond, when treatment only adds respondents or only removes them. The order of respondents and the unit of the outcome do not matter.

`experiment::lee_bounds`

`cargo test --locked --test generated experiments::lee_bounds_hold_the_truth -- --exact`

**[narrowest_at_the_target](../tests/rules/experiments.rs)** · 702 cases

The tuning value makes the interval narrowest at the target: no other value on a grid does better, and it solves the condition for the minimum from almost certain to almost impossible error rates. It grows in step with the target.

`experiment::optimal_normal_mixture_rho`

`cargo test --locked --test generated experiments::narrowest_at_the_target -- --exact`

**[sequential_step](../tests/rules/experiments.rs)** · 400 cases

The sequential test rejects exactly when the null value lies outside its interval, and at the edge of the interval the p-value equals alpha. The likelihood ratio agrees with a direct numerical average over the mixing distribution. Shifts, mirror images and a new unit change nothing.

`experiment::msprt_normal_step`

`cargo test --locked --test generated experiments::sequential_step -- --exact`

**[sequential_runs](../tests/rules/experiments.rs)** · 400 cases

A sequential run is the step test on each prefix: the running p-value never rises, the running interval never widens, and the first rejection is the first small p-value. Two arms are judged by their paired differences with twice the variance. The normal-mixture interval with the matching tuning value is the same interval.

`experiment::msprt_normal_trajectory`, `experiment::msprt_two_sample_trajectory`, `experiment::msprt_normal_step`, `experiment::normal_mixture_confidence_sequence`

`cargo test --locked --test generated experiments::sequential_runs -- --exact`

**[every_short_sequence](../tests/rules/experiments.rs)** · 16,384 cases

Over every sequence of twelve yes-or-no outcomes, weighted by its chance, the bounded interval misses each of five true rates at any step with at most the stated chance. It never leaves the allowed range, never widens, and follows the range when that is moved or stretched.

`experiment::bounded_confidence_sequence`

`cargo test --locked --test generated experiments::every_short_sequence -- --exact`

**[staggered_effects](../tests/rules/experiments.rs)** · 400 cases

When outcomes are a unit level plus a period level plus an effect, staggered difference-in-differences returns each effect without error, whatever the levels, and earlier leads are zero. On other data every cell is a difference of mean changes, and the summaries are averages of the cells. The order of rows does not matter.

`experiment::callaway_santanna_att`, `experiment::sun_abraham_event_study`

`cargo test --locked --test generated experiments::staggered_effects -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`experiment::difference_in_differences`, `experiment::welch_anova`, `experiment::welch_t_test`, `experiment::wilson_interval`, `experiment::msprt_normal_step`, `experiment::msprt_normal_trajectory`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[sides_that_change_places](../tests/rules/one_answer.rs)** · 400 cases

Two sides that change places give the same distance with the other sign, the same evidence and the same refusal. A yes and a no that change places give the other share.

`experiment::two_proportion_test`, `experiment::welch_t_test`

`cargo test --locked --test generated one_answer::sides_that_change_places -- --exact`

**[break_even_to_the_cent](../tests/rules/one_answer.rs)** · 400 cases

At break-even an amount is exactly zero, one cent more is a gain and one cent less is a loss, for amounts in cents and in dollars. A ratio to an amount that is zero is refused or left out, and never huge.

`experiment::incremental_roas`

`cargo test --locked --test generated one_answer::break_even_to_the_cent -- --exact`

**[adjusted_arms](../tests/rules/perfect.rs)** · 96 cases

CUPED removes a common slope. A shift d on just one arm changes the pooled slope by d squared divided by twice the pooled sum of squares. An error far below the last digits of the numbers counts as zero.

`experiment::cuped_test`, `experiment::lin_ancova_test`

`cargo test --locked --test generated perfect::adjusted_arms -- --exact`

**[fixed_discounts](../tests/rules/perfect.rs)** · 96 cases

The same discount in every row, calculated as list price less sale price, has no slope and no effect of its own. One cent more in some rows is real and gives the answers of the typed discounts. Two calculations of the same discounts leave no error.

`experiment::cuped_test`, `experiment::incremental_roas`, `experiment::lin_ancova_test`

`cargo test --locked --test generated perfect::fixed_discounts -- --exact`

**[tiny_adjusted_effects](../tests/rules/perfect.rs)** · 48 cases

Only one of two observations at zero differs by d. At the pooled mean the two lines differ by d/4. The residuals are plus and minus d/2, leverage is 1/2 and each prediction weight is 1/4.

`experiment::lin_ancova_test`

`cargo test --locked --test generated perfect::tiny_adjusted_effects -- --exact`

**[robust_error_in_fractions](../tests/rules/perfect.rs)** · 6,000 cases

In whole numbers the two robust variances are fractions. The test refuses when both are zero, also when every residual falls on a row without weight, and agrees with the fractions otherwise. Order and sign do not matter. Dividing the numbers by ten or a thousand, or adding a high level, changes no refusal.

`experiment::lin_ancova_test`

`cargo test --locked --test generated perfect::robust_error_in_fractions -- --exact`

**[robust_error_at_the_last_digit](../tests/rules/perfect.rs)** · 3,000 cases

Last digits decide nothing alone. Tenths that differ in the last digit on rows without weight leave no robust error, and the test refuses. So do time stamps a microsecond apart when no row off a line has weight on paper or as stored. Every other variance is the one of the stored numbers in fractions.

`experiment::lin_ancova_test`

`cargo test --locked --test generated perfect::robust_error_at_the_last_digit -- --exact`

**[robust_error_of_unequal_batches](../tests/rules/perfect.rs)** · 1,600 cases

Batches of very different size share a covariate value, so each row has a small weight. In decimals at any level, thirds, sixtieths and running totals, batches that balance around the pooled mean are refused. With a late row or a late batch the error is the one of the fractions, for both orders of the arms.

`experiment::lin_ancova_test`

`cargo test --locked --test generated perfect::robust_error_of_unequal_batches -- --exact`

**[running_totals_without_weight](../tests/rules/perfect.rs)** · 1,500 cases

A long running total is off by many last digits, and some of its values look like decimals with 15 places. Batches that balance around the pooled mean on paper are refused wherever in the total they stand.

`experiment::lin_ancova_test`

`cargo test --locked --test generated perfect::running_totals_without_weight -- --exact`

**[robust_error_on_a_slope](../tests/rules/perfect.rs)** · 1,000 cases

Outcomes on a slope at three to six values of the covariate, both typed in decimals or calculated in thirds, sevenths and sixtieths. The test refuses when in both arms only rows with zero weight in the prediction at the pooled mean are off the line. When one outcome in one arm is a step higher, the error is the one of the stored numbers in fractions.

`experiment::lin_ancova_test`

`cargo test --locked --test generated perfect::robust_error_on_a_slope -- --exact`

**[a_small_residual_beside_a_large_one](../tests/rules/perfect.rs)** · 1,500 cases

The covariates of the arms mirror each other around the pooled mean, and two rows of each arm without weight miss the line by a large amount. A last row that misses it by a tiny share of that has its error in fractions. Outcomes in steps of 1/4096 without such a row have none.

`experiment::lin_ancova_test`

`cargo test --locked --test generated perfect::a_small_residual_beside_a_large_one -- --exact`

**[adjusted_outcomes_without_spread](../tests/rules/perfect.rs)** · 2,000 cases

Outcomes on one line through both arms, or with a shift between arms that have the same covariates, typed or calculated, also from the stored covariate. Every adjusted outcome of an arm is then the same and the test refuses. With one outcome a step higher it refuses exactly when that still leaves no spread on paper, as with two covariate values in an arm. Any other error, however small, is the one of the stored numbers in fractions.

`experiment::cuped_test`

`cargo test --locked --test generated perfect::adjusted_outcomes_without_spread -- --exact`

**[the_same_change_in_every_store](../tests/rules/perfect.rs)** · 2,000 cases

Stores with levels of their own that all change by the same amount in an arm, typed or calculated. No store then has a score and the clustered test refuses. With one outcome a step higher the error is the one of the stored numbers in fractions.

`experiment::difference_in_differences`

`cargo test --locked --test generated perfect::the_same_change_in_every_store -- --exact`

**[one_step_far_from_the_mean](../tests/rules/perfect.rs)** · 700 cases

Whole numbers and decimals up to a billion steps on a line, some with one outcome a single step away. The tests refuse exactly when the fractions of the typed numbers have no error, however small it is. An answer has the error of the stored numbers in fractions.

`experiment::cuped_test`, `experiment::lin_ancova_test`

`cargo test --locked --test generated perfect::one_step_far_from_the_mean -- --exact`

**[one_step_in_one_cluster](../tests/rules/perfect.rs)** · 1,500 cases

Clusters with different numbers of rows, in two or in all four cells, at levels up to a billion steps. The clustered test refuses exactly when every score of the typed numbers is zero in fractions. An answer has the effect, the error and the p-value of the stored numbers. Another order of the rows and other cluster numbers give the same bits.

`experiment::difference_in_differences`

`cargo test --locked --test generated perfect::one_step_in_one_cluster -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`experiment::sun_abraham_event_study`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[one_outcome_in_every_row](../tests/rules/rounding.rs)** · 64 cases

An outcome that is the same in every row but for rounding gets the answer or the refusal of equal numbers. No price, driver or market explains it, and two arms that each have one value leave no error to test against. One cent of difference is real.

`experiment::welch_t_test`, `experiment::anova_one_way`, `experiment::welch_anova`, `experiment::cuped_test`, `experiment::lin_ancova_test`

`cargo test --locked --test generated rounding::one_outcome_in_every_row -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`experiment::anova_one_way`, `experiment::benjamini_hochberg_adjust`, `experiment::bonferroni_adjust`, `experiment::cuped_test`, `experiment::difference_in_differences`, `experiment::holm_bonferroni_adjust`, `experiment::incremental_roas`, `experiment::lee_bounds`, `experiment::lin_ancova_test`, `experiment::sample_ratio_mismatch`, `experiment::switchback_zero_carryover`, `experiment::welch_anova`, `experiment::welch_t_test`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`experiment::anova_one_way`, `experiment::cuped_test`, `experiment::difference_in_differences`, `experiment::incremental_roas`, `experiment::lee_bounds`, `experiment::lin_ancova_test`, `experiment::switchback_zero_carryover`, `experiment::welch_anova`, `experiment::welch_t_test`

`cargo test --locked --test generated unchanged::units -- --exact`

**[level](../tests/rules/unchanged.rs)** · 400 cases

The same amount added to every value moves only the answers that have a level, by that amount. Differences, ranks, groups, tests and choices stay.

`experiment::anova_one_way`, `experiment::cuped_test`, `experiment::difference_in_differences`, `experiment::incremental_roas`, `experiment::lee_bounds`, `experiment::lin_ancova_test`, `experiment::welch_anova`, `experiment::welch_t_test`

`cargo test --locked --test generated unchanged::level -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`experiment::callaway_santanna_att`, `experiment::sun_abraham_event_study`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`experiment::bounded_confidence_sequence`, `experiment::callaway_santanna_att`, `experiment::minimum_detectable_effect_means`, `experiment::msprt_normal_trajectory`, `experiment::msprt_two_sample_trajectory`, `experiment::normal_mixture_confidence_sequence`, `experiment::sample_size_means`, `experiment::sun_abraham_event_study`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[level](../tests/rules/unchanged_plans.rs)** · 120 cases

The same amount added to both sides of a comparison, to a whole series or to every price changes no effect, change point, test or choice.

`experiment::bounded_confidence_sequence`, `experiment::callaway_santanna_att`, `experiment::msprt_normal_trajectory`, `experiment::msprt_two_sample_trajectory`, `experiment::normal_mixture_confidence_sequence`, `experiment::sun_abraham_event_study`

`cargo test --locked --test generated unchanged_plans::level -- --exact`

## exponential_gamma

**[contracts](../tests/rules/lifetime.rs)** · 128 cases

Either cancellation flag gives additive likelihood. Conditional survival is a ratio. Median halves survival and discounting cannot increase lifetime.

`exponential_gamma::History::new`, `exponential_gamma::History::validate`, `exponential_gamma::History::with_weight`, `exponential_gamma::Parameters::validate`, `exponential_gamma::discounted_remaining_lifetime`, `exponential_gamma::expected_remaining_lifetime`, `exponential_gamma::log_likelihood`, `exponential_gamma::median_remaining_lifetime`, `exponential_gamma::retention`, `exponential_gamma::survival`, `exponential_gamma::total_log_likelihood`, `exponential_gamma::validate_histories`

`cargo test --locked --test generated lifetime::contracts -- --exact`

**[duration_fit](../tests/rules/lifetime.rs)** · 4 cases

Mean and total likelihood reconcile. Positive cancellation times clear the zero flag. All five checked forecasts follow qualification.

`exponential_gamma::Fit::cancellation_at_zero`, `exponential_gamma::Fit::converged`, `exponential_gamma::Fit::diagnostics`, `exponential_gamma::Fit::discounted_remaining_lifetime`, `exponential_gamma::Fit::expected_remaining_lifetime`, `exponential_gamma::Fit::is_qualified`, `exponential_gamma::Fit::limit_model`, `exponential_gamma::Fit::log_likelihood`, `exponential_gamma::Fit::mean_log_likelihood`, `exponential_gamma::Fit::median_remaining_lifetime`, `exponential_gamma::Fit::parameters`, `exponential_gamma::Fit::retention`, `exponential_gamma::Fit::search_log_likelihood`, `exponential_gamma::Fit::status`, `exponential_gamma::Fit::survival`, `exponential_gamma::LimitModel::limit`, `exponential_gamma::fit`

`cargo test --locked --test generated lifetime::duration_fit -- --exact`

**[probabilities_of_models](../tests/rules/ranges.rs)** · 600 cases

The probability that a customer is active, survival and retention lie between 0 and 1, and survival never rises, for shapes and times from very small to very large.

`exponential_gamma::survival`, `exponential_gamma::retention`

`cargo test --locked --test generated ranges::probabilities_of_models -- --exact`

**[customers_that_occur_twice](../tests/rules/repeated.rs)** · 32 cases

Two customers with the same history get the same forecast, bit for bit, whatever customers stand between them.

`exponential_gamma::expected_remaining_lifetime`

`cargo test --locked --test generated repeated::customers_that_occur_twice -- --exact`

**[fits](../tests/rules/unchanged_plans.rs)** · 3 cases

The order of the customers changes neither the best likelihood nor the status of a purchase model fitted to them.

`exponential_gamma::Fit::log_likelihood`, `exponential_gamma::Fit::status`, `exponential_gamma::fit`

`cargo test --locked --test generated unchanged_plans::fits -- --exact`

**[time_units](../tests/rules/unchanged_plans.rs)** · 4 cases

Customers whose ages are given in days, weeks or years get the same status and the same forecast.

`exponential_gamma::Fit::status`, `exponential_gamma::Fit::survival`, `exponential_gamma::fit`

`cargo test --locked --test generated unchanged_plans::time_units -- --exact`

## forecast_accuracy

**[accuracy_measures](../tests/rules/forecasts.rs)** · 1,500 cases

Every measure agrees with exact fractions on ties, zeros, small and large values. The order of the points does not matter, nor does a zero after a tiny actual. Swapping both series changes only the sign of the mean error and the percentages.

`forecast_accuracy::forecast_accuracy`

`cargo test --locked --test generated forecasts::accuracy_measures -- --exact`

**[rolling_benchmark](../tests/rules/forecasts.rs)** · 2,000 cases

The benchmark forecast is the latest value of the same season that was known at the origin. Handing in that benchmark gives relative errors of one and no better point. Each better point counts once.

`forecast_accuracy::rolling_seasonal_naive_comparison`

`cargo test --locked --test generated forecasts::rolling_benchmark -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`forecast_accuracy::forecast_accuracy`, `forecast_accuracy::rolling_seasonal_naive_comparison`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`forecast_accuracy::forecast_accuracy`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`forecast_accuracy::forecast_accuracy`, `forecast_accuracy::rolling_seasonal_naive_comparison`

`cargo test --locked --test generated unchanged::units -- --exact`

**[level](../tests/rules/unchanged.rs)** · 400 cases

The same amount added to every value moves only the answers that have a level, by that amount. Differences, ranks, groups, tests and choices stay.

`forecast_accuracy::rolling_seasonal_naive_comparison`

`cargo test --locked --test generated unchanged::level -- --exact`

## funnel

**[every_event_order](../tests/rules/choices.rs)** · 7,380 cases

Every history of one to four subjects over three times with two causes or no event. A subject who leaves without an event hands its weight in equal parts to those observed later, and the incidence is the weight of the events so far. Between the times both curves are flat.

`funnel::competing_risks_cif`, `funnel::CompetingRisksResult::cif_at`, `funnel::CompetingRisksResult::overall_survival_at`

`cargo test --locked --test generated choices::every_event_order -- --exact`

**[merged_causes](../tests/rules/choices.rs)** · 400 cases

Every step balances survival and incidence. Treating all causes as one gives the product-limit survival. Merging two causes adds their incidence. Row order and the unit of time do not matter.

`funnel::competing_risks_cif`, `funnel::CompetingRisksResult::cif_at`, `funnel::CompetingRisksResult::overall_survival_at`

`cargo test --locked --test generated choices::merged_causes -- --exact`

**[event_times](../tests/rules/decisions.rs)** · 256 cases

Wilson endpoints agree with experiment. Step conversion reconciles. Survival cannot rise, hazard cannot fall and identical groups have zero log-rank statistic.

`funnel::KaplanMeierResult::cumulative_hazard_at`, `funnel::KaplanMeierResult::rmst`, `funnel::KaplanMeierResult::survival_at`, `funnel::SurvivalObs::new`, `funnel::conversion_funnel`, `funnel::kaplan_meier`, `funnel::log_rank_test`, `funnel::wilson_interval`

`cargo test --locked --test generated decisions::event_times -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`funnel::conversion_funnel`, `funnel::wilson_interval`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[sides_that_change_places](../tests/rules/one_answer.rs)** · 400 cases

Two sides that change places give the same distance with the other sign, the same evidence and the same refusal. A yes and a no that change places give the other share.

`funnel::log_rank_test`

`cargo test --locked --test generated one_answer::sides_that_change_places -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`funnel::CompetingRisksResult::cif_at`, `funnel::CompetingRisksResult::overall_survival_at`, `funnel::KaplanMeierResult::cumulative_hazard_at`, `funnel::KaplanMeierResult::rmst`, `funnel::KaplanMeierResult::survival_at`, `funnel::competing_risks_cif`, `funnel::kaplan_meier`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`funnel::kaplan_meier`, `funnel::competing_risks_cif`, `funnel::conversion_funnel`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[saved_curve](../tests/rules/saved.rs)** · 48 cases

A censor between events removes a subject from the next risk set. An absent cause contributes exactly zero even when other causes have events.

`funnel::CompetingRisksResult::cif_at`, `funnel::CompetingRisksResult::overall_survival_at`

`cargo test --locked --test generated saved::saved_curve -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`funnel::CompetingRisksResult::cif_at`, `funnel::CompetingRisksResult::overall_survival_at`, `funnel::KaplanMeierResult::cumulative_hazard_at`, `funnel::KaplanMeierResult::rmst`, `funnel::KaplanMeierResult::survival_at`, `funnel::competing_risks_cif`, `funnel::kaplan_meier`, `funnel::log_rank_test`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`funnel::CompetingRisksResult::cif_at`, `funnel::CompetingRisksResult::overall_survival_at`, `funnel::KaplanMeierResult::cumulative_hazard_at`, `funnel::KaplanMeierResult::rmst`, `funnel::KaplanMeierResult::survival_at`, `funnel::competing_risks_cif`, `funnel::kaplan_meier`, `funnel::log_rank_test`

`cargo test --locked --test generated unchanged::units -- --exact`

**[level](../tests/rules/unchanged.rs)** · 400 cases

The same amount added to every value moves only the answers that have a level, by that amount. Differences, ranks, groups, tests and choices stay.

`funnel::CompetingRisksResult::cif_at`, `funnel::CompetingRisksResult::overall_survival_at`, `funnel::KaplanMeierResult::cumulative_hazard_at`, `funnel::KaplanMeierResult::rmst`, `funnel::KaplanMeierResult::survival_at`, `funnel::competing_risks_cif`, `funnel::kaplan_meier`, `funnel::log_rank_test`

`cargo test --locked --test generated unchanged::level -- --exact`

## gamma_gamma

**[spend](../tests/rules/lifetime.rs)** · 512 cases

Weighted likelihood is additive. The posterior mean lies between sample and population means.

`gamma_gamma::History::new`, `gamma_gamma::History::validate`, `gamma_gamma::History::with_weight`, `gamma_gamma::Parameters::validate`, `gamma_gamma::conditional_mean`, `gamma_gamma::log_likelihood`, `gamma_gamma::population_mean`, `gamma_gamma::total_log_likelihood`, `gamma_gamma::validate_histories`

`cargo test --locked --test generated lifetime::spend -- --exact`

**[spending_fit](../tests/rules/lifetime.rs)** · 4 cases

Search and kept likelihoods are finite when present. Checked means agree with qualification and limit warnings.

`gamma_gamma::Fit::conditional_mean`, `gamma_gamma::Fit::converged`, `gamma_gamma::Fit::diagnostics`, `gamma_gamma::Fit::is_qualified`, `gamma_gamma::Fit::limit_model`, `gamma_gamma::Fit::log_likelihood`, `gamma_gamma::Fit::parameters`, `gamma_gamma::Fit::population_mean`, `gamma_gamma::Fit::search_log_likelihood`, `gamma_gamma::Fit::status`, `gamma_gamma::LimitModel::limit`, `gamma_gamma::fit`

`cargo test --locked --test generated lifetime::spending_fit -- --exact`

**[customers_that_occur_twice](../tests/rules/repeated.rs)** · 32 cases

Two customers with the same history get the same forecast, bit for bit, whatever customers stand between them.

`gamma_gamma::conditional_mean`

`cargo test --locked --test generated repeated::customers_that_occur_twice -- --exact`

**[fits](../tests/rules/unchanged_plans.rs)** · 3 cases

The order of the customers changes neither the best likelihood nor the status of a purchase model fitted to them.

`gamma_gamma::Fit::population_mean`, `gamma_gamma::Fit::status`, `gamma_gamma::fit`

`cargo test --locked --test generated unchanged_plans::fits -- --exact`

**[time_units](../tests/rules/unchanged_plans.rs)** · 4 cases

Customers whose ages are given in days, weeks or years get the same status and the same forecast.

`gamma_gamma::Fit::population_mean`, `gamma_gamma::Fit::status`, `gamma_gamma::fit`

`cargo test --locked --test generated unchanged_plans::time_units -- --exact`

## geo_experiment

**[best_donor_mix](../tests/rules/geography.rs)** · 400 cases

No other mix of donors follows the treated market better before the test, with or without weights on the periods. A mix that is truly there is found, and with no more donors than earlier periods the effect added after it is returned. The order of donors, a change that hits all markets in a period, and a new unit do not alter the quality of the match.

`geo_experiment::synthetic_control`

`cargo test --locked --test generated geography::best_donor_mix -- --exact`

**[best_ridge_mix](../tests/rules/geography.rs)** · 400 cases

The ridge step moves the donor weights to the best trade between a close match and staying near the plain mix. No shift of weight between two donors improves it, the match before the test is never worse than that of the plain mix, and a very large penalty gives the plain mix back.

`geo_experiment::augmented_synthetic_control`, `geo_experiment::synthetic_control`

`cargo test --locked --test generated geography::best_ridge_mix -- --exact`

**[exact_ridge_step](../tests/rules/geography.rs)** · 400 cases

With two donors, both steps have a written answer. The plain mix is the nearest point on the line between the donors. The ridge step then moves weight from one to the other: half their distance times the miss, divided by the sum of half their squared distance and the penalty. The weights agree with that in exact fractions, also when the penalty is tiny next to the outcomes.

`geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated geography::exact_ridge_step -- --exact`

**[weighted_contrast](../tests/rules/geography.rs)** · 1,000 cases

The weighted contrast is a difference of differences: levels of markets and periods cancel, an effect on the treated markets after the start adds in full, and equal weights give the plain contrast of four means.

`geo_experiment::sdid_weighted_contrast`

`cargo test --locked --test generated geography::weighted_contrast -- --exact`

**[best_market_and_period_weights](../tests/rules/geography.rs)** · 300 cases

No other weights on the markets or on the earlier periods do better at their own stated goal, and the estimate is the contrast with the reported weights. Levels of markets and a shared trend cancel, an added effect adds in full, and the order of markets does not matter.

`geo_experiment::synthetic_did`, `geo_experiment::sdid_weighted_contrast`

`cargo test --locked --test generated geography::best_market_and_period_weights -- --exact`

**[exact_market_and_period_weights](../tests/rules/geography.rs)** · 200 cases

The reported weights are the exact best ones within rounding, also with fewer control markets than earlier periods, when only a tiny penalty chooses among the period weights. In exact fractions, every period or market with weight has the same slope at the best mix, and every other one has a slope at least as high.

`geo_experiment::synthetic_did`

`cargo test --locked --test generated geography::exact_market_and_period_weights -- --exact`

**[exact_donor_weights](../tests/rules/geography.rs)** · 400 cases

The donor weights are the exact best ones within rounding, also with more donors than earlier periods. When the treated market is an even mix of more donors than the earlier periods can tell apart, other mixes fit as well and disagree later, and there is no answer.

`geo_experiment::synthetic_control`

`cargo test --locked --test generated geography::exact_donor_weights -- --exact`

**[regression_over_time](../tests/rules/geography.rs)** · 300 cases

Before the test the treated series is a straight line of the control series, with errors unrelated to it. The intervals follow Student's t around that line. Each period alone, and each first stretch of periods, gives the same numbers as a test that ended there. The order of earlier periods and the units do not matter.

`geo_experiment::time_based_regression`

`cargo test --locked --test generated geography::regression_over_time -- --exact`

**[rounded_weights](../tests/rules/geography.rs)** · 2,000 cases

Weights rounded to ten decimals count as shares of their sum, in exact fractions. Markets and weeks without weight have no part, however large their outcomes, and the place of a week does not matter.

`geo_experiment::sdid_weighted_contrast`

`cargo test --locked --test generated geography::rounded_weights -- --exact`

**[fixed_discounts](../tests/rules/perfect.rs)** · 96 cases

The same discount in every row, calculated as list price less sale price, has no slope and no effect of its own. One cent more in some rows is real and gives the answers of the typed discounts. Two calculations of the same discounts leave no error.

`geo_experiment::synthetic_did`, `geo_experiment::time_based_regression`

`cargo test --locked --test generated perfect::fixed_discounts -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`geo_experiment::synthetic_control`, `geo_experiment::synthetic_did`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[one_outcome_in_every_row](../tests/rules/rounding.rs)** · 64 cases

An outcome that is the same in every row but for rounding gets the answer or the refusal of equal numbers. No price, driver or market explains it, and two arms that each have one value leave no error to test against. One cent of difference is real.

`geo_experiment::time_based_regression`

`cargo test --locked --test generated rounding::one_outcome_in_every_row -- --exact`

**[all_exchanges_must_agree](../tests/rules/synthetic.rs)** · 96 cases

A disagreement among three donors still counts when two much larger donors can take weight. All changes must allow the same correction in each later period.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::all_exchanges_must_agree -- --exact`

**[one_sided_period](../tests/rules/synthetic.rs)** · 64 cases

A one-sided constraint rules out a donor even at a very different scale. Ignoring just that period instead makes the two donors interchangeable.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::one_sided_period -- --exact`

**[resolving_a_small_exchange](../tests/rules/synthetic.rs)** · 24 cases

The two exact interpolations at 3h/4 between 0 and h or 1 and h give the last donor different weights. The solver must resolve their difference or refuse the tie.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::resolving_a_small_exchange -- --exact`

**[one_small_weight](../tests/rules/synthetic.rs)** · 48 cases

Interpolation at 1 between zero and a power of two h gives the second donor weight 1/h. That donor alone supplies the whole later effect.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::one_small_weight -- --exact`

**[ridge_and_period_order](../tests/rules/synthetic.rs)** · 64 cases

A projection outside the segment puts all the weight on its endpoint. A penalty equal to the centered sum of squares adds half a step. Each reported series follows its own period order.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::ridge_and_period_order -- --exact`

**[donor_dimensions](../tests/rules/synthetic.rs)** · 12 cases

Work limits apply before the contents of repeated donor slices are examined. Both fits reject a short or missing row.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::donor_dimensions -- --exact`

**[calculated_histories](../tests/rules/synthetic.rs)** · 32 cases

Subtracting prices or computing a ratio can leave last digits that should not decide between conflicting predictions. Compare with the typed discounts in both units.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::calculated_histories -- --exact`

**[donor_precision](../tests/rules/synthetic.rs)** · 16 cases

A real separation above the predictor allowance still identifies a donor. Whole observations keep even a one-unit difference at a high level.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::donor_precision -- --exact`

**[tiny_part_of_an_exchange](../tests/rules/synthetic.rs)** · 24 cases

A weight explained by rounding opens no exchange. An equally small weight required by whole observations can change the prediction.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::tiny_part_of_an_exchange -- --exact`

**[dependent_periods](../tests/rules/synthetic.rs)** · 32 cases

Dependent periods leave the same minimum-norm weights when the projection has to be calculated before the constraints are ranked.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::dependent_periods -- --exact`

**[mixed_percentages](../tests/rules/synthetic.rs)** · 48 cases

A rounding digit in one channel can affect every weight. Whole percentages in the same panel do not rule out conflicting mixes.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::mixed_percentages -- --exact`

**[decimal_boundaries](../tests/rules/synthetic.rs)** · 48 cases

Typed shares can put a projection exactly on a corner or an edge. A last digit in a weight cannot move the projection to a different face.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::decimal_boundaries -- --exact`

**[agreeing_twins](../tests/rules/synthetic.rs)** · 48 cases

When every donor has the same later outcome the prediction is known even if the most even split between near twins cannot be computed.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::agreeing_twins -- --exact`

**[sparse_agreeing_histories](../tests/rules/synthetic.rs)** · 12 cases

Repeating, multiplying or adding sparse earlier periods fixes the later prediction. Two identical histories can still disagree about a single zero.

`geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`

`cargo test --locked --test generated synthetic::sparse_agreeing_histories -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`geo_experiment::augmented_synthetic_control`, `geo_experiment::synthetic_control`, `geo_experiment::synthetic_did`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`geo_experiment::synthetic_control`, `geo_experiment::synthetic_did`, `geo_experiment::time_based_regression`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[level](../tests/rules/unchanged_plans.rs)** · 120 cases

The same amount added to both sides of a comparison, to a whole series or to every price changes no effect, change point, test or choice.

`geo_experiment::augmented_synthetic_control`, `geo_experiment::synthetic_control`, `geo_experiment::synthetic_did`, `geo_experiment::time_based_regression`

`cargo test --locked --test generated unchanged_plans::level -- --exact`

## logistic

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`logistic::classify`, `logistic::firth_profile_lr`, `logistic::fit_firth`, `logistic::prepare`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[one_discount_everywhere](../tests/rules/perfect.rs)** · 32 cases

A discount that is the same in every store and period supplies no slope, also when list price less sale price leaves different last digits.

`logistic::fit`, `logistic::fit_firth`

`cargo test --locked --test generated perfect::one_discount_everywhere -- --exact`

**[rows_that_occur_twice](../tests/rules/repeated.rs)** · 128 cases

A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.

`logistic::predict`

`cargo test --locked --test generated repeated::rows_that_occur_twice -- --exact`

**[binary_outcomes](../tests/rules/series.rs)** · 8 cases

The design and complete rows agree. Balanced cells have no separation. Both fits predict one half. Classification excludes equality and preserves missingness.

`logistic::Prepared::definitions`, `logistic::Prepared::design`, `logistic::Prepared::from_design`, `logistic::Prepared::original_rows`, `logistic::Prepared::outcomes`, `logistic::Prepared::terms`, `logistic::Prepared::valid_indices`, `logistic::check_separation`, `logistic::classify`, `logistic::event_counts`, `logistic::firth_profile_lr`, `logistic::fit`, `logistic::fit_firth`, `logistic::predict`, `logistic::prepare`

`cargo test --locked --test generated series::binary_outcomes -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`logistic::event_counts`, `logistic::firth_profile_lr`, `logistic::fit`, `logistic::fit_firth`, `logistic::prepare`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`logistic::event_counts`, `logistic::firth_profile_lr`, `logistic::fit`, `logistic::fit_firth`, `logistic::prepare`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[level](../tests/rules/unchanged_models.rs)** · 120 cases

The same amount added to every number of a table, or to every price, changes no slope, group, map or refusal that depends on differences.

`logistic::event_counts`, `logistic::firth_profile_lr`, `logistic::fit`, `logistic::fit_firth`, `logistic::prepare`

`cargo test --locked --test generated unchanged_models::level -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`logistic::classify`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

## markov

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`markov::clv_horizon`, `markov::customer_equity`, `markov::customer_equity_markov`, `markov::estimate_transition_matrix`, `markov::estimate_transition_matrix_from_pairs`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[break_even_to_the_cent](../tests/rules/one_answer.rs)** · 400 cases

At break-even an amount is exactly zero, one cent more is a gain and one cent less is a loss, for amounts in cents and in dollars. A ratio to an amount that is zero is refused or left out, and never huge.

`markov::customer_equity`

`cargo test --locked --test generated one_answer::break_even_to_the_cent -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`markov::TransitionMatrix::absorbing_states`, `markov::TransitionMatrix::entries`, `markov::TransitionMatrix::get`, `markov::TransitionMatrix::row`, `markov::TransitionMatrix::states`, `markov::TransitionMatrix::validate`, `markov::clv_infinite`, `markov::estimate_transition_matrix`, `markov::stationary_distribution`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[distributions_go_back_in](../tests/rules/ranges.rs)** · 1,000 cases

A share, probability or rate in an answer lies between 0 and 1, a whole adds up to 1, and a distribution that one function returns is accepted where another one asks for it, after any number of steps.

`markov::state_distribution`, `markov::stationary_distribution`, `markov::customer_equity`, `markov::estimate_transition_matrix`

`cargo test --locked --test generated ranges::distributions_go_back_in -- --exact`

**[a_total_of_one_keeps_every_bit](../tests/rules/ranges.rs)** · 4,000 cases

A list that is given keeps every bit when its exact total rounds to 1, and otherwise changes only by what it misses. A probability of a signal is its share of all signals in fractions, but for the last digit.

`markov::state_distribution`

`cargo test --locked --test generated ranges::a_total_of_one_keeps_every_bit -- --exact`

**[endless_values_of_positive_rewards](../tests/rules/ranges.rs)** · 4,000 cases

Rewards above zero never give a customer value below the first reward, an endless value is not below a finite one, and with two states that customers leave it is that of exact fractions. This holds for rows that miss 1 on either side and for states that customers hardly ever leave.

`markov::clv_infinite`, `markov::clv_horizon`, `markov::customer_equity_markov`

`cargo test --locked --test generated ranges::endless_values_of_positive_rewards -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`markov::customer_equity_markov`, `markov::estimate_transition_matrix`, `markov::estimate_transition_matrix_from_pairs`, `markov::stationary_distribution`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`markov::customer_equity_markov`, `markov::estimate_transition_matrix`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[transitions](../tests/rules/value.rs)** · 128 cases

Counts and pairs estimate the same chain. Absorption conserves mass. Finite value is bounded by the infinite value. Cohorts price identically by both routes.

`markov::TransitionMatrix::absorbing_states`, `markov::TransitionMatrix::entries`, `markov::TransitionMatrix::from_flat`, `markov::TransitionMatrix::from_rows`, `markov::TransitionMatrix::get`, `markov::TransitionMatrix::row`, `markov::TransitionMatrix::states`, `markov::TransitionMatrix::validate`, `markov::clv_horizon`, `markov::clv_infinite`, `markov::customer_equity`, `markov::customer_equity_markov`, `markov::estimate_transition_matrix`, `markov::estimate_transition_matrix_from_pairs`, `markov::state_distribution`, `markov::stationary_distribution`

`cargo test --locked --test generated value::transitions -- --exact`

**[equity_adds_up](../tests/rules/value.rs)** · 128 cases

The totals of customer equity add the cohorts exactly: each is the nearest number to the sum of its column in fractions. The gross value less the acquisition cost is the equity to the last digits of the sum of all gross values and costs without their signs, for amounts from cents to billions, also when hardly any equity is left. The value of a distribution over states is the exact sum of the state values times the shares, rounded once. The shares are those that are stored after the division by their total. At the end of one period, without costs and with nothing earned after leaving, the equity is proportional to retention. The retention elasticity is then 1, also when large cohorts all but cancel.

`markov::customer_equity`, `markov::customer_equity_markov`

`cargo test --locked --test generated value::equity_adds_up -- --exact`

## measure

**[factors](../tests/rules/analysis.rs)** · 32 cases

Reliability and adequacy are finite. Both score routes agree. Each rotated column has a nonnegative largest absolute loading.

`measure::EfaConfig::new`, `measure::EfaResult::factor_scores`, `measure::exploratory_factor_analysis`, `measure::factor_adequacy`, `measure::factor_scores`, `measure::scale_reliability`

`cargo test --locked --test generated analysis::factors -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`measure::EfaResult::factor_scores`, `measure::exploratory_factor_analysis`, `measure::factor_scores`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`measure::scale_reliability`, `measure::factor_adequacy`, `measure::exploratory_factor_analysis`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[reliability_agrees_with_fractions](../tests/rules/ranges.rs)** · 200 cases

Reliability agrees with exact fractions of the stored ratings, also when the sum of the items or of all but one varies much less than the items do.

`measure::scale_reliability`

`cargo test --locked --test generated ranges::reliability_agrees_with_fractions -- --exact`

**[rows_that_occur_twice](../tests/rules/repeated.rs)** · 128 cases

A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.

`measure::EfaResult::factor_scores`, `measure::factor_scores`

`cargo test --locked --test generated repeated::rows_that_occur_twice -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`measure::scale_reliability`, `measure::factor_adequacy`, `measure::exploratory_factor_analysis`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`measure::EfaResult::factor_scores`, `measure::exploratory_factor_analysis`, `measure::factor_adequacy`, `measure::scale_reliability`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`measure::EfaResult::factor_scores`, `measure::exploratory_factor_analysis`, `measure::factor_adequacy`, `measure::scale_reliability`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[level](../tests/rules/unchanged_models.rs)** · 120 cases

The same amount added to every number of a table, or to every price, changes no slope, group, map or refusal that depends on differences.

`measure::EfaResult::factor_scores`, `measure::exploratory_factor_analysis`, `measure::factor_adequacy`, `measure::scale_reliability`

`cargo test --locked --test generated unchanged_models::level -- --exact`

**[adequacy_without_correlation](../tests/rules/unchanged_models.rs)** · 4 cases

Items without any correlation have a sampling adequacy of zero, in every order of the respondents.

`measure::factor_adequacy`, `measure::exploratory_factor_analysis`

`cargo test --locked --test generated unchanged_models::adequacy_without_correlation -- --exact`

**[omega_in_another_order](../tests/rules/unchanged_models.rs)** · 2 cases

McDonald's omega does not depend on the order of the respondents.

`measure::scale_reliability`

`cargo test --locked --test generated unchanged_models::omega_in_another_order -- --exact`

**[factors_of_few_answers](../tests/rules/unchanged_models.rs)** · 4,000 cases

Few people who answer yes or no often give correlations that tie. The factor they get, or the refusal, is the same for every order of the people and every unit of the answers. So is omega.

`measure::exploratory_factor_analysis`, `measure::scale_reliability`

`cargo test --locked --test generated unchanged_models::factors_of_few_answers -- --exact`

**[the_first_of_the_largest_loadings_is_positive](../tests/rules/unchanged_models.rs)** · 300 cases

In every column of loadings, the first entry within one millionth of the largest is positive, also where blocks of items are unrelated or have the same correlations.

`measure::exploratory_factor_analysis`

`cargo test --locked --test generated unchanged_models::the_first_of_the_largest_loadings_is_positive -- --exact`

**[the_order_of_rotated_factors](../tests/rules/unchanged_models.rs)** · 400 cases

Varimax factors stand in the order of the variance that they explain. Where that is the same within one millionth, the leading item decides, not the order of the rows or the unit.

`measure::exploratory_factor_analysis`

`cargo test --locked --test generated unchanged_models::the_order_of_rotated_factors -- --exact`

## networks

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`networks::louvain`, `networks::greedy`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[graphs](../tests/rules/series.rs)** · 64 cases

The degree sum counts each edge twice. Both partitions reproduce their modularity. Reversing tied edges preserves the chosen communities.

`networks::Edge::new`, `networks::Graph::degrees`, `networks::Graph::edges`, `networks::Graph::neighbors`, `networks::Graph::new`, `networks::Graph::nodes`, `networks::Graph::total_weight`, `networks::Network::term`, `networks::build`, `networks::greedy`, `networks::louvain`, `networks::modularity`

`cargo test --locked --test generated series::graphs -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`networks::Graph::degrees`, `networks::Graph::neighbors`, `networks::Graph::total_weight`, `networks::build`, `networks::greedy`, `networks::louvain`, `networks::modularity`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`networks::Graph::degrees`, `networks::Graph::neighbors`, `networks::Graph::total_weight`, `networks::greedy`, `networks::louvain`, `networks::modularity`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## panel

**[panels](../tests/rules/analysis.rs)** · 32 cases

Both constructors agree on balanced panels. Intercepts, slopes and covariance slices select the corresponding fitted entries. Both Hausman routes agree on admission and statistic.

`panel::PanelData::entity_counts`, `panel::PanelData::entity_ids`, `panel::PanelData::from_tuples`, `panel::PanelData::is_balanced`, `panel::PanelData::n_entities`, `panel::PanelData::n_obs`, `panel::PanelData::n_predictors`, `panel::PanelData::new`, `panel::PanelData::observations`, `panel::PanelObservation::new`, `panel::PooledOlsEstimate::intercept`, `panel::PooledOlsEstimate::slope_clustered_covariance`, `panel::PooledOlsEstimate::slope_covariance`, `panel::PooledOlsEstimate::slopes`, `panel::RandomEffectsEstimate::intercept`, `panel::RandomEffectsEstimate::slope_clustered_covariance`, `panel::RandomEffectsEstimate::slope_covariance`, `panel::RandomEffectsEstimate::slopes`, `panel::fixed_effects`, `panel::hausman_test`, `panel::hausman_test_panel`, `panel::pooled_ols`, `panel::random_effects`

`cargo test --locked --test generated analysis::panels -- --exact`

**[panel_levels](../tests/rules/analysis.rs)** · 400 cases

A whole number added to every outcome or to every predictor moves only the intercept and the entity effects. Slopes, their standard errors, the fit and the residual variance stay the same, up to a level of a trillion with rows that differ by single units.

`panel::fixed_effects`, `panel::pooled_ols`

`cargo test --locked --test generated analysis::panel_levels -- --exact`

**[random_effects_levels](../tests/rules/analysis.rs)** · 400 cases

The same holds for random effects, with the weights theta and both variance components. The fit of an unbalanced panel is left out: its transformed outcomes contain the level.

`panel::random_effects`

`cargo test --locked --test generated analysis::random_effects_levels -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`panel::fixed_effects`, `panel::hausman_test`, `panel::hausman_test_panel`, `panel::random_effects`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`panel::PooledOlsEstimate::intercept`, `panel::PooledOlsEstimate::slope_clustered_covariance`, `panel::PooledOlsEstimate::slope_covariance`, `panel::PooledOlsEstimate::slopes`, `panel::RandomEffectsEstimate::intercept`, `panel::RandomEffectsEstimate::slope_clustered_covariance`, `panel::RandomEffectsEstimate::slope_covariance`, `panel::RandomEffectsEstimate::slopes`, `panel::fixed_effects`, `panel::hausman_test`, `panel::pooled_ols`, `panel::random_effects`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[planes](../tests/rules/perfect.rs)** · 96 cases

An independent price can have a tiny effect even on an exact plane. Two rows differing only in that price fix its coefficient.

`panel::pooled_ols`

`cargo test --locked --test generated perfect::planes -- --exact`

**[cluster_scores](../tests/rules/perfect.rs)** · 48 cases

A quadratic residual is orthogonal to the common slope. With variation in a single entity the sole cluster score is zero by the normal equation.

`panel::pooled_ols`, `panel::fixed_effects`, `panel::random_effects`

`cargo test --locked --test generated perfect::cluster_scores -- --exact`

**[nearly_zero_scores](../tests/rules/perfect.rs)** · 48 cases

Only one row departs from an orthogonal quadratic. Its contribution to the slope is -2d/60. Removing the mean across the six entities multiplies the score norm by sqrt(5/6).

`panel::pooled_ols`, `panel::fixed_effects`, `panel::random_effects`

`cargo test --locked --test generated perfect::nearly_zero_scores -- --exact`

**[equal_decimal_means](../tests/rules/perfect.rs)** · 64 cases

Average prices and shares are equal across entities in decimal units. Swamy-Arora then uses only the intercept between entities, also for unequal counts.

`panel::random_effects`, `panel::hausman_test`, `panel::hausman_test_panel`, `panel::fixed_effects`

`cargo test --locked --test generated perfect::equal_decimal_means -- --exact`

**[rounding_of_a_predictor](../tests/rules/perfect.rs)** · 48 cases

A computed decimal that differs only in its last digits cannot supply a predictor. A column that spreads over more than 1e-12 of its size can.

`panel::pooled_ols`, `panel::fixed_effects`, `panel::random_effects`

`cargo test --locked --test generated perfect::rounding_of_a_predictor -- --exact`

**[one_moving_price](../tests/rules/perfect.rs)** · 48 cases

A single entity moves around the common price. Its slope score cancels the other three even when the remaining error is much smaller than the classical one.

`panel::random_effects`

`cargo test --locked --test generated perfect::one_moving_price -- --exact`

**[calculated_prices](../tests/rules/perfect.rs)** · 48 cases

Round a calculated predictor to its intended decimals before fitting. Subtracting prices or centering them can leave unequal last digits even when the store means agree. The between regression then has only an intercept.

`panel::random_effects`, `panel::fixed_effects`, `panel::hausman_test`, `panel::hausman_test_panel`

`cargo test --locked --test generated perfect::calculated_prices -- --exact`

**[store_discounts](../tests/rules/perfect.rs)** · 32 cases

A discount can differ between stores or brands yet stay fixed over time. Subtracting separately rounded list and sale prices does not supply a within-group slope.

`panel::fixed_effects`, `panel::random_effects`

`cargo test --locked --test generated perfect::store_discounts -- --exact`

**[one_discount_everywhere](../tests/rules/perfect.rs)** · 32 cases

A discount that is the same in every store and period supplies no slope, also when list price less sale price leaves different last digits.

`panel::pooled_ols`, `panel::fixed_effects`, `panel::random_effects`, `panel::hausman_test_panel`

`cargo test --locked --test generated perfect::one_discount_everywhere -- --exact`

**[group_mean_resolution](../tests/rules/perfect.rs)** · 32 cases

Two stores suffice for an intercept-only between regression. A true mean difference needs another store, even with very unequal counts or large whole prices.

`panel::random_effects`

`cargo test --locked --test generated perfect::group_mean_resolution -- --exact`

**[one_line_for_all_stores](../tests/rules/perfect.rs)** · 1,000 cases

Revenue at a fixed number of units follows one line through every store. Random effects then gives the pooled answer without variances, in cents and in dollars, for any order of the rows and either sign. A store with a level of its own is refused.

`panel::random_effects`, `panel::pooled_ols`

`cargo test --locked --test generated perfect::one_line_for_all_stores -- --exact`

**[one_outcome_in_every_row](../tests/rules/rounding.rs)** · 64 cases

An outcome that is the same in every row but for rounding gets the answer or the refusal of equal numbers. No price, driver or market explains it, and two arms that each have one value leave no error to test against. One cent of difference is real.

`panel::pooled_ols`, `panel::fixed_effects`, `panel::random_effects`

`cargo test --locked --test generated rounding::one_outcome_in_every_row -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`panel::fixed_effects`, `panel::hausman_test_panel`, `panel::pooled_ols`, `panel::random_effects`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`panel::fixed_effects`, `panel::hausman_test_panel`, `panel::pooled_ols`, `panel::random_effects`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[level](../tests/rules/unchanged_models.rs)** · 120 cases

The same amount added to every number of a table, or to every price, changes no slope, group, map or refusal that depends on differences.

`panel::fixed_effects`, `panel::hausman_test_panel`, `panel::pooled_ols`, `panel::random_effects`

`cargo test --locked --test generated unchanged_models::level -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`panel::PanelData::entity_counts`, `panel::PanelData::entity_ids`, `panel::PanelData::is_balanced`, `panel::PanelData::n_entities`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

## pareto_nbd

**[pareto](../tests/rules/lifetime.rs)** · 64 cases

Doubling the row weight doubles the likelihood contribution. Expected purchases factor through activity and increase with horizon.

`pareto_nbd::History::new`, `pareto_nbd::History::validate`, `pareto_nbd::History::with_weight`, `pareto_nbd::Parameters::validate`, `pareto_nbd::discounted_expected_purchases`, `pareto_nbd::log_likelihood`, `pareto_nbd::predict`, `pareto_nbd::total_log_likelihood`, `pareto_nbd::validate_histories`

`cargo test --locked --test generated lifetime::pareto -- --exact`

**[pareto_fit](../tests/rules/lifetime.rs)** · 2 cases

The likelihood at returned parameters matches the search. Qualification controls both forecast routes and their warnings.

`pareto_nbd::Fit::converged`, `pareto_nbd::Fit::diagnostics`, `pareto_nbd::Fit::discounted_expected_purchases`, `pareto_nbd::Fit::is_qualified`, `pareto_nbd::Fit::limit_model`, `pareto_nbd::Fit::log_likelihood`, `pareto_nbd::Fit::parameters`, `pareto_nbd::Fit::predict`, `pareto_nbd::Fit::search_log_likelihood`, `pareto_nbd::Fit::status`, `pareto_nbd::LimitModel::limit`, `pareto_nbd::fit`

`cargo test --locked --test generated lifetime::pareto_fit -- --exact`

**[history_orders](../tests/rules/lifetime.rs)** · 120 cases

All orders of five histories give the same likelihood bits, including unequal weights on identical histories.

`pareto_nbd::History::new`, `pareto_nbd::History::with_weight`, `pareto_nbd::total_log_likelihood`

`cargo test --locked --test generated lifetime::history_orders -- --exact`

**[probabilities_of_models](../tests/rules/ranges.rs)** · 600 cases

The probability that a customer is active, survival and retention lie between 0 and 1, and survival never rises, for shapes and times from very small to very large.

`pareto_nbd::predict`

`cargo test --locked --test generated ranges::probabilities_of_models -- --exact`

**[customers_that_occur_twice](../tests/rules/repeated.rs)** · 32 cases

Two customers with the same history get the same forecast, bit for bit, whatever customers stand between them.

`pareto_nbd::predict`, `pareto_nbd::discounted_expected_purchases`

`cargo test --locked --test generated repeated::customers_that_occur_twice -- --exact`

**[fits](../tests/rules/unchanged_plans.rs)** · 3 cases

The order of the customers changes neither the best likelihood nor the status of a purchase model fitted to them.

`pareto_nbd::Fit::log_likelihood`, `pareto_nbd::Fit::status`, `pareto_nbd::fit`

`cargo test --locked --test generated unchanged_plans::fits -- --exact`

**[time_units](../tests/rules/unchanged_plans.rs)** · 4 cases

Customers whose ages are given in days, weeks or years get the same status and the same forecast.

`pareto_nbd::Fit::predict`, `pareto_nbd::Fit::status`, `pareto_nbd::fit`

`cargo test --locked --test generated unchanged_plans::time_units -- --exact`

## positioning

**[maps](../tests/rules/analysis.rs)** · 64 cases

Distances are symmetric with zero diagonal. Preference predictions agree row by row and in a batch.

`positioning::PerceptualMapConfig::new`, `positioning::PreferenceMap::predict_positions`, `positioning::PreferenceVector::predict`, `positioning::fit_preference_vectors`, `positioning::perceptual_map`

`cargo test --locked --test generated analysis::maps -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`positioning::PreferenceMap::predict_positions`, `positioning::PreferenceVector::predict`, `positioning::fit_preference_vectors`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`positioning::perceptual_map`, `positioning::fit_preference_vectors`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[rows_that_occur_twice](../tests/rules/repeated.rs)** · 128 cases

A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.

`positioning::PreferenceMap::predict_positions`, `positioning::PreferenceVector::predict`, `positioning::perceptual_map`

`cargo test --locked --test generated repeated::rows_that_occur_twice -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`positioning::perceptual_map`, `positioning::fit_preference_vectors`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[no_effect_has_no_shares](../tests/rules/rounding.rs)** · 256 cases

In a balanced design whose levels all have the same mean, no driver has a share, no attribute an importance and no preference a direction. That holds for whole numbers and tenths, and without the conjoint fit for calculated ratings. One rating a step higher gives both factors their real, equal shares.

`positioning::fit_preference_vectors`

`cargo test --locked --test generated rounding::no_effect_has_no_shares -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`positioning::fit_preference_vectors`, `positioning::perceptual_map`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`positioning::fit_preference_vectors`, `positioning::perceptual_map`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[level](../tests/rules/unchanged_models.rs)** · 120 cases

The same amount added to every number of a table, or to every price, changes no slope, group, map or refusal that depends on differences.

`positioning::fit_preference_vectors`, `positioning::perceptual_map`

`cargo test --locked --test generated unchanged_models::level -- --exact`

**[the_direction_of_a_map](../tests/rules/unchanged_models.rs)** · 2 cases

A map keeps its direction in cents and in dollars.

`positioning::perceptual_map`

`cargo test --locked --test generated unchanged_models::the_direction_of_a_map -- --exact`

**[the_first_of_the_largest_loadings_is_positive](../tests/rules/unchanged_models.rs)** · 300 cases

In every column of loadings, the first entry within one millionth of the largest is positive, also where blocks of items are unrelated or have the same correlations.

`positioning::perceptual_map`

`cargo test --locked --test generated unchanged_models::the_first_of_the_largest_loadings_is_positive -- --exact`

## price_index

**[price_index_grid](../tests/rules/prices.rs)** · 7,688 cases

On a fixed grid of lists of three products, each sold in the base period, the current period or both, the Laspeyres and Paasche indexes equal ratios of plain sums and lie between the smallest and largest price change. Price times volume gives the change in value, exchanging the periods inverts the Fisher index, and new or ended products do not move the matched indexes.

`price_index::bilateral_indexes`

`cargo test --locked --test generated prices::price_index_grid -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`price_index::bilateral_indexes`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`price_index::bilateral_indexes`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## pricing

**[prices](../tests/rules/decisions.rs)** · 128 cases

Count and proportion routes select the first computed tie. Fitted linear and constant elasticity curves recover synthetic quantities. Cross-price diagonal and questionnaire counts agree.

`pricing::ConstantElasticityFit::optimal_price`, `pricing::ConstantElasticityFit::predict_quantity`, `pricing::CrossPriceElasticity::elasticity`, `pricing::CrossPriceElasticity::own_elasticities`, `pricing::LinearDemandFit::point_elasticity`, `pricing::LinearDemandFit::predict_quantity`, `pricing::LinearDemandFit::profit_maximizing_price`, `pricing::LinearDemandFit::revenue_maximizing_price`, `pricing::VanWestendorpResponse::new`, `pricing::constant_elasticity_fit`, `pricing::cross_price_elasticity`, `pricing::gabor_granger`, `pricing::gabor_granger_from_counts`, `pricing::lerner_optimal_price`, `pricing::linear_demand_fit`, `pricing::van_westendorp`

`cargo test --locked --test generated decisions::prices -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`pricing::gabor_granger`, `pricing::gabor_granger_from_counts`, `pricing::ConstantElasticityFit::optimal_price`, `pricing::constant_elasticity_fit`, `pricing::lerner_optimal_price`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[break_even_to_the_cent](../tests/rules/one_answer.rs)** · 400 cases

At break-even an amount is exactly zero, one cent more is a gain and one cent less is a loss, for amounts in cents and in dollars. A ratio to an amount that is zero is refused or left out, and never huge.

`pricing::evaluate_bid_grid`, `pricing::gabor_granger`

`cargo test --locked --test generated one_answer::break_even_to_the_cent -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`pricing::BidResponseFit::expected_contribution`, `pricing::BidResponseFit::optimal_bid`, `pricing::BidResponseFit::predict_win_probabilities`, `pricing::BidResponseFit::win_probability`, `pricing::ConstantElasticityFit::optimal_price`, `pricing::ConstantElasticityFit::predict_quantity`, `pricing::CrossPriceElasticity::elasticity`, `pricing::CrossPriceElasticity::own_elasticities`, `pricing::LinearCrossDemandFit::predict_quantities`, `pricing::LinearDemandFit::point_elasticity`, `pricing::LinearDemandFit::predict_quantity`, `pricing::LinearDemandFit::profit_maximizing_price`, `pricing::LinearDemandFit::revenue_maximizing_price`, `pricing::constant_elasticity_fit`, `pricing::cross_price_elasticity`, `pricing::fit_bid_response`, `pricing::linear_cross_demand_fit`, `pricing::linear_demand_fit`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[planes](../tests/rules/perfect.rs)** · 96 cases

An independent price can have a tiny effect even on an exact plane. Two rows differing only in that price fix its coefficient.

`pricing::linear_cross_demand_fit`

`cargo test --locked --test generated perfect::planes -- --exact`

**[powers](../tests/rules/perfect.rs)** · 96 cases

These prices have exactly representable squares. Moving just one square by one spacing breaks the power law.

`pricing::constant_elasticity_fit`, `pricing::cross_price_elasticity`

`cargo test --locked --test generated perfect::powers -- --exact`

**[small_residuals](../tests/rules/perfect.rs)** · 48 cases

Four observations at each price fix the fitted means. The first four residuals are plus or minus half the gap. A nonzero gap below numerical resolution must never be reported as a perfect fit.

`pricing::linear_demand_fit`, `pricing::linear_cross_demand_fit`

`cargo test --locked --test generated perfect::small_residuals -- --exact`

**[two_price_levels](../tests/rules/perfect.rs)** · 48 cases

Two distinct prices can coincide modulo one prime. Their two outcomes still determine the slope and the nonzero intercept.

`pricing::linear_demand_fit`

`cargo test --locked --test generated perfect::two_price_levels -- --exact`

**[tiny_intercepts](../tests/rules/perfect.rs)** · 48 cases

With prices zero and one the intercept equals the quantity at zero. The centered fitted norm is sqrt(2). The intercept crosses the resolution limit between 2^-85 and 2^-86 whichever observation comes first.

`pricing::linear_cross_demand_fit`

`cargo test --locked --test generated perfect::tiny_intercepts -- --exact`

**[rounding_of_a_predictor](../tests/rules/perfect.rs)** · 48 cases

A computed decimal that differs only in its last digits cannot supply a predictor. A column that spreads over more than 1e-12 of its size can.

`pricing::linear_demand_fit`, `pricing::constant_elasticity_fit`, `pricing::cross_price_elasticity`, `pricing::linear_cross_demand_fit`

`cargo test --locked --test generated perfect::rounding_of_a_predictor -- --exact`

**[one_discount_everywhere](../tests/rules/perfect.rs)** · 32 cases

A discount that is the same in every store and period supplies no slope, also when list price less sale price leaves different last digits.

`pricing::linear_demand_fit`, `pricing::constant_elasticity_fit`, `pricing::cross_price_elasticity`, `pricing::linear_cross_demand_fit`, `pricing::fit_bid_response`

`cargo test --locked --test generated perfect::one_discount_everywhere -- --exact`

**[optimal_bid_grid](../tests/rules/prices.rs)** · 400 cases

The recommended bid solves its first-order condition on a dense grid from hopeless to certain deals. No price on a grid around it earns more, and money and volume units only rescale it.

`pricing::optimal_bid_price`, `pricing::evaluate_bid_grid`

`cargo test --locked --test generated prices::optimal_bid_grid -- --exact`

**[bid_response_maximum](../tests/rules/prices.rs)** · 150 cases

The bid-response fit is a maximum of the win likelihood written out directly, expects as many wins as were seen, and does not depend on the order of quotes. A new price unit rescales the slope. Its predictions and its optimal bid use the same curve.

`pricing::fit_bid_response`, `pricing::BidResponseFit::win_probability`, `pricing::BidResponseFit::predict_win_probabilities`, `pricing::BidResponseFit::expected_contribution`, `pricing::BidResponseFit::optimal_bid`

`cargo test --locked --test generated prices::bid_response_maximum -- --exact`

**[cross_demand_residuals](../tests/rules/prices.rs)** · 300 cases

The demand fit leaves residuals that add to zero and are unrelated to every price, and it returns a demand system without noise within rounding. Fit quality and standard errors follow from those residuals. The order of weeks changes nothing.

`pricing::linear_cross_demand_fit`, `pricing::LinearCrossDemandFit::predict_quantities`

`cargo test --locked --test generated prices::cross_demand_residuals -- --exact`

**[predicted_quantities](../tests/rules/prices.rs)** · 500 cases

Predicted quantities are the intercept plus one term per price, for signs, zeros, very large and very small values. A price list of the wrong length, a price that is not finite and a quantity too large for a number are refused.

`pricing::LinearCrossDemandFit::predict_quantities`

`cargo test --locked --test generated prices::predicted_quantities -- --exact`

**[bertrand_best_replies](../tests/rules/prices.rs)** · 400 cases

At the reported prices no owner gains by moving its prices, one product or its whole range. The marginal costs implied by that outcome are the ones that went in, partial ownership included. The order of products only renames them, and a new currency rescales prices. The refusal comes only where a product would sell less than nothing.

`pricing::bertrand_linear_equilibrium`, `pricing::bertrand_implied_marginal_costs`

`cargo test --locked --test generated prices::bertrand_best_replies -- --exact`

**[rows_that_occur_twice](../tests/rules/repeated.rs)** · 128 cases

A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.

`pricing::BidResponseFit::predict_win_probabilities`, `pricing::BidResponseFit::win_probability`, `pricing::BidResponseFit::expected_contribution`, `pricing::evaluate_bid_grid`

`cargo test --locked --test generated repeated::rows_that_occur_twice -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`pricing::gabor_granger`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[one_outcome_in_every_row](../tests/rules/rounding.rs)** · 64 cases

An outcome that is the same in every row but for rounding gets the answer or the refusal of equal numbers. No price, driver or market explains it, and two arms that each have one value leave no error to test against. One cent of difference is real.

`pricing::linear_demand_fit`, `pricing::constant_elasticity_fit`

`cargo test --locked --test generated rounding::one_outcome_in_every_row -- --exact`

**[demand_statistics](../tests/rules/saved.rs)** · 48 cases

Changing price and quantity units preserves the t-statistic. A change to a p-value outside the probability range is never rounding.

`pricing::linear_cross_demand_fit`, `pricing::LinearCrossDemandFit::predict_quantities`

`cargo test --locked --test generated saved::demand_statistics -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`pricing::van_westendorp`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`pricing::gabor_granger`, `pricing::gabor_granger_from_counts`, `pricing::van_westendorp`

`cargo test --locked --test generated unchanged::units -- --exact`

**[level](../tests/rules/unchanged.rs)** · 400 cases

The same amount added to every value moves only the answers that have a level, by that amount. Differences, ranks, groups, tests and choices stay.

`pricing::van_westendorp`

`cargo test --locked --test generated unchanged::level -- --exact`

**[crossing_prices](../tests/rules/unchanged.rs)** · 2 cases

The four crossing prices are the same in cents and in dollars.

`pricing::van_westendorp`

`cargo test --locked --test generated unchanged::crossing_prices -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`pricing::BidResponseFit::optimal_bid`, `pricing::ConstantElasticityFit::predict_quantity`, `pricing::LinearDemandFit::predict_quantity`, `pricing::LinearDemandFit::profit_maximizing_price`, `pricing::constant_elasticity_fit`, `pricing::cross_price_elasticity`, `pricing::fit_bid_response`, `pricing::linear_cross_demand_fit`, `pricing::linear_demand_fit`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`pricing::BidResponseFit::optimal_bid`, `pricing::ConstantElasticityFit::predict_quantity`, `pricing::LinearDemandFit::predict_quantity`, `pricing::LinearDemandFit::profit_maximizing_price`, `pricing::constant_elasticity_fit`, `pricing::cross_price_elasticity`, `pricing::fit_bid_response`, `pricing::linear_cross_demand_fit`, `pricing::linear_demand_fit`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[level](../tests/rules/unchanged_models.rs)** · 120 cases

The same amount added to every number of a table, or to every price, changes no slope, group, map or refusal that depends on differences.

`pricing::BidResponseFit::optimal_bid`, `pricing::ConstantElasticityFit::predict_quantity`, `pricing::LinearDemandFit::predict_quantity`, `pricing::LinearDemandFit::profit_maximizing_price`, `pricing::fit_bid_response`, `pricing::linear_cross_demand_fit`, `pricing::linear_demand_fit`

`cargo test --locked --test generated unchanged_models::level -- --exact`

**[a_price_without_an_effect](../tests/rules/unchanged_models.rs)** · 300 cases

A price that has no effect on paper gives no willingness to pay and no best bid: with every count and row repeated, for prices at every level and in every unit, and for bids in every order.

`pricing::BidResponseFit::optimal_bid`

`cargo test --locked --test generated unchanged_models::a_price_without_an_effect -- --exact`

**[a_price_with_an_effect](../tests/rules/unchanged_models.rs)** · 300 cases

A fitted price effect of more than a tenth of its standard error is used as it is.

`pricing::BidResponseFit::optimal_bid`

`cargo test --locked --test generated unchanged_models::a_price_with_an_effect -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`pricing::bertrand_implied_marginal_costs`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`pricing::bertrand_implied_marginal_costs`, `pricing::bertrand_linear_equilibrium`, `pricing::evaluate_bid_grid`, `pricing::lerner_optimal_price`, `pricing::optimal_bid_price`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[level](../tests/rules/unchanged_plans.rs)** · 120 cases

The same amount added to both sides of a comparison, to a whole series or to every price changes no effect, change point, test or choice.

`pricing::bertrand_implied_marginal_costs`

`cargo test --locked --test generated unchanged_plans::level -- --exact`

## projections

**[cash](../tests/rules/decisions.rs)** · 128 cases

One-period investment returns agree with bracketed IRR and zero NPV. Project totals reconcile and unit value deducts acquisition cost.

`projections::CohortPlan::gross_margin_rate`, `projections::ProjectionConfig::new`, `projections::irr`, `projections::irr_in_bracket`, `projections::npv`, `projections::payback_period`, `projections::profitability_index`, `projections::project_cohorts`, `projections::unit_economics`

`cargo test --locked --test generated decisions::cash -- --exact`

**[a_payback_waits_for_the_last_step](../tests/rules/decisions.rs)** · 20,000 cases

Typed cash flows pay back in the first period whose balance in whole steps reaches zero after it was below, however many large ones add up before it, and never when one step is still missing. The part of that period is what was still due over what came in, in whole steps. A project whose balance never falls below zero has nothing to pay back.

`projections::payback_period`

`cargo test --locked --test generated decisions::a_payback_waits_for_the_last_step -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`projections::npv`, `projections::payback_period`, `projections::profitability_index`, `projections::unit_economics`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[break_even_to_the_cent](../tests/rules/one_answer.rs)** · 400 cases

At break-even an amount is exactly zero, one cent more is a gain and one cent less is a loss, for amounts in cents and in dollars. A ratio to an amount that is zero is refused or left out, and never huge.

`projections::irr`, `projections::npv`, `projections::payback_period`, `projections::profitability_index`, `projections::project_cohorts`, `projections::unit_economics`

`cargo test --locked --test generated one_answer::break_even_to_the_cent -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`projections::project_cohorts`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`projections::irr`, `projections::irr_in_bracket`, `projections::npv`, `projections::payback_period`, `projections::profitability_index`, `projections::project_cohorts`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## reach

**[trade_areas](../tests/rules/analysis.rs)** · 64 cases

Huff shares conserve demand within rounding. Cannibalization sums to entrant demand. MCI predictions normalize and elasticities agree. Purchase and count tables give the same duplication.

`reach::MciFit::elasticities_at`, `reach::MciFit::predict`, `reach::MciPeriod::new`, `reach::duplication_of_purchase`, `reach::duplication_of_purchase_from_counts`, `reach::fit_huff`, `reach::fit_mci`, `reach::huff_new_store_impact`, `reach::huff_probabilities`, `reach::huff_trade_area`, `reach::mci_elasticities`, `reach::predict_mci`

`cargo test --locked --test generated analysis::trade_areas -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`reach::duplication_of_purchase`, `reach::huff_trade_area`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`reach::MciFit::elasticities_at`, `reach::MciFit::predict`, `reach::fit_mci`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[shares](../tests/rules/perfect.rs)** · 48 cases

Shares proportional to attractiveness divided by distance fit exactly. So do instruments equal to the shares. One changed cell breaks both fits.

`reach::fit_huff`, `reach::fit_mci`

`cargo test --locked --test generated perfect::shares -- --exact`

**[common_price_factors](../tests/rules/perfect.rs)** · 48 cases

Common multipliers disappear after log centering. Last-place rounding of a distance pair or a brand price does not identify a slope.

`reach::fit_mci`, `reach::fit_huff`

`cargo test --locked --test generated perfect::common_price_factors -- --exact`

**[store_discounts](../tests/rules/perfect.rs)** · 32 cases

A discount can differ between stores or brands yet stay fixed over time. Subtracting separately rounded list and sale prices does not supply a within-group slope.

`reach::fit_mci`

`cargo test --locked --test generated perfect::store_discounts -- --exact`

**[one_discount_everywhere](../tests/rules/perfect.rs)** · 32 cases

A discount that is the same in every store and period supplies no slope, also when list price less sale price leaves different last digits.

`reach::fit_mci`, `reach::fit_huff`

`cargo test --locked --test generated perfect::one_discount_everywhere -- --exact`

**[campaign_discounts](../tests/rules/perfect.rs)** · 32 cases

A campaign with the same discount for every brand says nothing about their shares, also when the discount changes from one period to the next.

`reach::fit_mci`

`cargo test --locked --test generated perfect::campaign_discounts -- --exact`

**[market_shares_go_back_in](../tests/rules/ranges.rs)** · 300 cases

Shares of a market, of a menu and of an assortment add up to 1 with the outside option, also when brands are alike and when all customers choose one of them.

`reach::huff_trade_area`, `reach::huff_new_store_impact`, `reach::predict_mci`, `reach::mci_elasticities`, `reach::fit_mci`, `reach::MciFit::elasticities_at`, `reach::MciFit::predict`

`cargo test --locked --test generated ranges::market_shares_go_back_in -- --exact`

**[rows_that_occur_twice](../tests/rules/repeated.rs)** · 128 cases

A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.

`reach::huff_probabilities`

`cargo test --locked --test generated repeated::rows_that_occur_twice -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`reach::fit_huff`, `reach::fit_mci`, `reach::huff_new_store_impact`, `reach::huff_trade_area`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`reach::fit_huff`, `reach::fit_mci`, `reach::huff_new_store_impact`, `reach::huff_trade_area`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`reach::duplication_of_purchase`, `reach::predict_mci`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`reach::predict_mci`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## recommend

**[baskets](../tests/rules/analysis.rs)** · 128 cases

Rule support agrees with counts. Similarity is symmetric. Excluding seen items removes them from the ranking.

`recommend::ItemSimilarityMatrix::common_count`, `recommend::ItemSimilarityMatrix::get`, `recommend::ItemSimilarityMatrix::row`, `recommend::evaluate_rule`, `recommend::item_similarity_matrix`, `recommend::mine_pair_rules`, `recommend::score_items_for_user`

`cargo test --locked --test generated analysis::baskets -- --exact`

**[every_basket](../tests/rules/choices.rs)** · 2,348 cases

Every list of three baskets over three items, with several thresholds. The itemsets are exactly the subsets that enough baskets hold, and the rules are exactly their splits with enough confidence. Counts come from looking at every basket. Repeated items and basket order do not matter.

`recommend::mine_itemset_rules`

`cargo test --locked --test generated choices::every_basket -- --exact`

**[every_view](../tests/rules/choices.rs)** · 300 cases

Averaged over every pattern of seen positions, the weighted loss is the full loss of all relevant ones, and clipping at the lowest chance changes nothing. Totals, query sums and the standard error agree with exact fractions. Row order does not matter.

`recommend::ips_ranking_evaluation`

`cargo test --locked --test generated choices::every_view -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`recommend::evaluate_rule`, `recommend::mine_pair_rules`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`recommend::ItemSimilarityMatrix::common_count`, `recommend::ItemSimilarityMatrix::get`, `recommend::ItemSimilarityMatrix::row`, `recommend::item_similarity_matrix`, `recommend::score_items_for_user`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`recommend::evaluate_rule`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[rows_that_occur_twice](../tests/rules/repeated.rs)** · 128 cases

A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.

`recommend::item_similarity_matrix`, `recommend::score_items_for_user`

`cargo test --locked --test generated repeated::rows_that_occur_twice -- --exact`

**[one_discount_in_the_other_functions](../tests/rules/rounding.rs)** · 32 cases

A discount that is the same in every row gets the answer or the refusal of equal numbers, also when list price less sale price leaves different last digits. It is no item, attribute, rating, spend or sales series that varies.

`recommend::item_similarity_matrix`

`cargo test --locked --test generated rounding::one_discount_in_the_other_functions -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`recommend::ips_ranking_evaluation`, `recommend::item_similarity_matrix`, `recommend::mine_itemset_rules`, `recommend::mine_pair_rules`, `recommend::score_items_for_user`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`recommend::ips_ranking_evaluation`, `recommend::item_similarity_matrix`, `recommend::score_items_for_user`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## reconciliation

**[coherent_totals](../tests/rules/forecasts.rs)** · 150 cases

All six weightings agree with a weighted least squares solution in exact fractions, for mixed trees with rows in any order. Lower totals always add up. Forecasts that already add up stay as they are.

`reconciliation::reconcile_forecasts`

`cargo test --locked --test generated forecasts::coherent_totals -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`reconciliation::reconcile_forecasts`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`reconciliation::reconcile_forecasts`

`cargo test --locked --test generated unchanged_models::units -- --exact`

## rfm

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`rfm::scores`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`rfm::RfmScore::segment`, `rfm::RfmScore::total`, `rfm::scores`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[rank_ties](../tests/rules/preparation.rs)** · 162 cases

All four-row assignments from three score levels and both scoring modes break ties in original order. Total and segment require all three bands.

`rfm::RfmScore::segment`, `rfm::RfmScore::total`, `rfm::scores`

`cargo test --locked --test generated preparation::rank_ties -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`rfm::scores`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`rfm::scores`

`cargo test --locked --test generated unchanged::units -- --exact`

**[level](../tests/rules/unchanged.rs)** · 400 cases

The same amount added to every value moves only the answers that have a level, by that amount. Differences, ranks, groups, tests and choices stay.

`rfm::scores`

`cargo test --locked --test generated unchanged::level -- --exact`

## risk

**[every_tail](../tests/rules/choices.rs)** · 34,164 cases

Every set of one to three losses (up to four in the deep run) on four levels with weights zero to three, at each confidence that a count can reach and between them. The value at risk is the first loss whose whole-number share reaches the confidence, and the tail mean is the minimum over all losses. Weights act like repeated rows, in any row order, and a common factor on them changes nothing, also at both ends of the number range. The curve gives the same quantile and the counted share above it.

`risk::cvar`, `risk::weighted_cvar`, `risk::weighted_exceedance_curve`

`cargo test --locked --test generated choices::every_tail -- --exact`

**[coherent_risk](../tests/rules/choices.rs)** · 1,000 cases

The tail mean lies between the value at risk and the largest loss and rises with the confidence. It is no larger for a sum of two losses than the two tail means together. It follows a shift and a change of unit. Row order and a common factor on the weights do not matter, and equal weights give the unweighted answer at every share.

`risk::cvar`, `risk::weighted_cvar`, `risk::weighted_exceedance_curve`

`cargo test --locked --test generated choices::coherent_risk -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`risk::cvar`, `risk::weighted_cvar`, `risk::weighted_exceedance_curve`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`risk::weighted_cvar`, `risk::weighted_exceedance_curve`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[a_tail_mean_lies_in_its_tail](../tests/rules/ranges.rs)** · 20,000 cases

The mean loss beyond a level lies between the loss at that level and the largest loss, for gains, for money and for losses of very different sizes, and the excess is the distance between the two. For whole losses and weights it is the mean of the worst cases, counted in whole numbers. Weights act like repeated rows.

`risk::cvar`, `risk::weighted_cvar`

`cargo test --locked --test generated ranges::a_tail_mean_lies_in_its_tail -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`risk::cvar`, `risk::weighted_cvar`, `risk::weighted_exceedance_curve`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`risk::cvar`, `risk::weighted_cvar`, `risk::weighted_exceedance_curve`

`cargo test --locked --test generated unchanged::units -- --exact`

**[level](../tests/rules/unchanged.rs)** · 400 cases

The same amount added to every value moves only the answers that have a level, by that amount. Differences, ranks, groups, tests and choices stay.

`risk::cvar`, `risk::weighted_cvar`, `risk::weighted_exceedance_curve`

`cargo test --locked --test generated unchanged::level -- --exact`

## sbg

**[renewals](../tests/rules/lifetime.rs)** · 128 cases

Survival falls by duration mass. Mean and polarization recover the shape route. Baseline likelihood agrees and the discounted series reproduces both starting points.

`sbg::MeanPolarization::from_parameters`, `sbg::MeanPolarization::is_constant_churn`, `sbg::MeanPolarization::to_parameters`, `sbg::MeanPolarization::validate`, `sbg::Parameters::validate`, `sbg::boundary_lrt_p_value`, `sbg::discounted_lifetime`, `sbg::discounted_remaining_lifetime`, `sbg::discounted_series`, `sbg::duration_probability`, `sbg::expected_lifetime`, `sbg::geometric_baseline`, `sbg::geometric_log_likelihood`, `sbg::log_likelihood`, `sbg::mean_churn`, `sbg::mean_churn_discounted_lifetime`, `sbg::mean_polarization_duration_probability`, `sbg::mean_polarization_expected_lifetime`, `sbg::mean_polarization_log_likelihood`, `sbg::mean_polarization_retention`, `sbg::mean_polarization_survival`, `sbg::retention`, `sbg::survival`

`cargo test --locked --test generated lifetime::renewals -- --exact`

**[renewal_fit](../tests/rules/lifetime.rs)** · 4 cases

Both fits reproduce their own likelihoods or search values. Checked forecasts follow qualification. Mean-polarization forecasts agree with the parameter route.

`sbg::Fit::converged`, `sbg::Fit::diagnostics`, `sbg::Fit::discounted_lifetime`, `sbg::Fit::discounted_remaining_lifetime`, `sbg::Fit::discounted_series`, `sbg::Fit::duration_probability`, `sbg::Fit::expected_lifetime`, `sbg::Fit::is_qualified`, `sbg::Fit::limit_model`, `sbg::Fit::log_covariance`, `sbg::Fit::log_likelihood`, `sbg::Fit::parameters`, `sbg::Fit::retention`, `sbg::Fit::search_log_likelihood`, `sbg::Fit::status`, `sbg::Fit::survival`, `sbg::LimitModel::limit`, `sbg::MeanPolarizationFit::duration_probability`, `sbg::MeanPolarizationFit::expected_lifetime`, `sbg::MeanPolarizationFit::retention`, `sbg::MeanPolarizationFit::survival`, `sbg::fit`, `sbg::fit_mean_polarization`

`cargo test --locked --test generated lifetime::renewal_fit -- --exact`

**[the_threshold_after_a_conversion](../tests/rules/lifetime.rs)** · 4,000 cases

Shapes with an `alpha` of 1 have no finite lifetime, and a conversion to the mean and the polarization, back, and there again does not give them one. An `alpha` of `1 + 1e-12` keeps its lifetime.

`sbg::MeanPolarization::from_parameters`, `sbg::MeanPolarization::to_parameters`, `sbg::discounted_lifetime`, `sbg::expected_lifetime`, `sbg::mean_polarization_expected_lifetime`

`cargo test --locked --test generated lifetime::the_threshold_after_a_conversion -- --exact`

**[a_lifetime_at_the_threshold](../tests/rules/lifetime.rs)** · 400 cases

A cohort whose `alpha` is 1 on paper has no finite lifetime, whatever its size, its `beta` and its number of periods, also after a conversion of the fitted parameters. A cohort whose `alpha` is a little above 1 has the lifetime of its curve.

`sbg::Fit::expected_lifetime`, `sbg::Fit::discounted_lifetime`, `sbg::MeanPolarizationFit::expected_lifetime`, `sbg::MeanPolarization::from_parameters`, `sbg::MeanPolarization::to_parameters`, `sbg::fit`, `sbg::fit_mean_polarization`

`cargo test --locked --test generated lifetime::a_lifetime_at_the_threshold -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`sbg::MeanPolarizationFit::duration_probability`, `sbg::MeanPolarizationFit::expected_lifetime`, `sbg::MeanPolarizationFit::retention`, `sbg::MeanPolarizationFit::survival`, `sbg::fit_mean_polarization`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[probabilities_of_models](../tests/rules/ranges.rs)** · 600 cases

The probability that a customer is active, survival and retention lie between 0 and 1, and survival never rises, for shapes and times from very small to very large.

`sbg::survival`, `sbg::retention`, `sbg::duration_probability`, `sbg::mean_polarization_survival`, `sbg::mean_polarization_retention`, `sbg::mean_polarization_duration_probability`

`cargo test --locked --test generated ranges::probabilities_of_models -- --exact`

## sensitivity

**[bias_bound_grid](../tests/rules/experiments.rs)** · 2,737 cases

The bias bound of Ding and VanderWeele covers every yes-or-no confounder on a grid and is reached by the worst one. The E-value is the strength at which the bound, with both links equally strong, just explains the ratio, and any weaker pair falls short. A protective ratio counts like its inverse.

`sensitivity::confounding_bias_factor`, `sensitivity::e_value_risk_ratio`

`cargo test --locked --test generated experiments::bias_bound_grid -- --exact`

**[interval_e_values](../tests/rules/experiments.rs)** · 5,456 cases

For an interval, the E-value is that of the limit nearest to no effect, and one when the interval holds no effect. It is never above the point's own value, and inverting the ratio and its limits keeps both.

`sensitivity::e_value_risk_ratio_ci`

`cargo test --locked --test generated experiments::interval_e_values -- --exact`

**[contour_grid](../tests/rules/experiments.rs)** · 1,327 cases

Every contour point just explains the ratio, reading a point backwards gives the other coordinate, and the contour meets the diagonal at the E-value. A curve runs from one end of its frame to the other, inside the frame, with the first link rising and the second falling.

`sensitivity::e_value_contour`, `sensitivity::e_value_contour_curve`

`cargo test --locked --test generated experiments::contour_grid -- --exact`

**[sides_that_change_places](../tests/rules/one_answer.rs)** · 400 cases

Two sides that change places give the same distance with the other sign, the same evidence and the same refusal. A yes and a no that change places give the other share.

`sensitivity::e_value_risk_ratio`, `sensitivity::e_value_risk_ratio_ci`

`cargo test --locked --test generated one_answer::sides_that_change_places -- --exact`

## stockout

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`stockout::AvailabilityMnlFit::predict_regime_shares`, `stockout::AvailabilityMnlFit::predict_shares`, `stockout::AvailabilityMnlFit::single_stockout_impacts`, `stockout::LatentStockoutFit::predict_period_demand`, `stockout::fit_availability_mnl`, `stockout::fit_latent_stockout`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[every_small_diversion](../tests/rules/prices.rs)** · 6,723 cases

For all small counts, the diversion ratio is the share the substitute gains divided by the share the focal product had. No change gives zero, and a substitute that takes every focal buyer gives one. Counting visits in another unit changes nothing.

`stockout::stockout_diversion`

`cargo test --locked --test generated prices::every_small_diversion -- --exact`

**[availability_maximum](../tests/rules/prices.rs)** · 200 cases

The availability fit is a maximum of the choice likelihood written out directly. Sales of each product, and of the outside option, equal the sales the fit expects. The order of regimes and products changes nothing. Under every availability mask, removing a product spreads its share in proportion to the others.

`stockout::fit_availability_mnl`, `stockout::AvailabilityMnlFit::predict_shares`, `stockout::AvailabilityMnlFit::predict_regime_shares`, `stockout::AvailabilityMnlFit::single_stockout_impacts`

`cargo test --locked --test generated prices::availability_maximum -- --exact`

**[latent_stockout_walk](../tests/rules/prices.rs)** · 100 cases

The latent stockout likelihood equals a direct walk over arrivals, one customer at a time, that changes the choice shares when the last focal unit is sold. No nearby point is better, the expected split adds up to the observed sales, and the order of periods changes nothing.

`stockout::fit_latent_stockout`, `stockout::LatentStockoutFit::predict_period_demand`

`cargo test --locked --test generated prices::latent_stockout_walk -- --exact`

**[saved_availability](../tests/rules/saved.rs)** · 32 cases

Full shares and substitution follow from counts when all products were available. Diversion from a product to itself is exactly zero.

`stockout::AvailabilityMnlFit::predict_shares`, `stockout::AvailabilityMnlFit::predict_regime_shares`, `stockout::AvailabilityMnlFit::single_stockout_impacts`

`cargo test --locked --test generated saved::saved_availability -- --exact`

**[saved_latent](../tests/rules/saved.rs)** · 16 cases

The full shares in a latent stockout fit form a partition. Changing the number of prospective arrivals scales the demand.

`stockout::LatentStockoutFit::predict_period_demand`

`cargo test --locked --test generated saved::saved_latent -- --exact`

**[order](../tests/rules/unchanged_models.rs)** · 120 cases

The order of rows, tasks and periods changes no fit, map, choice or refusal of the models that read a table, nor does a row that stands twice where they measure shares. A column that repeats another or holds one value is refused in any order. Searches end within their own tolerance.

`stockout::AvailabilityMnlFit::single_stockout_impacts`, `stockout::LatentStockoutFit::predict_period_demand`, `stockout::fit_availability_mnl`, `stockout::fit_latent_stockout`

`cargo test --locked --test generated unchanged_models::order -- --exact`

**[units](../tests/rules/unchanged_models.rs)** · 120 cases

Models that read a table give one answer in cents, in dollars and times 1,024. Shares, ranks, groups and refusals stay, and each coefficient follows its unit.

`stockout::AvailabilityMnlFit::single_stockout_impacts`, `stockout::fit_availability_mnl`

`cargo test --locked --test generated unchanged_models::units -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`stockout::stockout_diversion`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

## targeting

**[every_selection](../tests/rules/choices.rs)** · 41,160 cases

For every choice of three candidates with uplifts from minus one to two and costs up to three, at each budget, the selection is affordable, no other set has more uplift, and no equal set costs less. Larger generated lists get the same check over all subsets.

`targeting::budgeted_uplift_knapsack`

`cargo test --locked --test generated choices::every_selection -- --exact`

**[priced_budget](../tests/rules/choices.rs)** · 2,000 cases

The shares stay between zero and one and within the budget. The shadow price proves them best, because budget and surplus priced at it equal the uplift. They are never worse than whole selections. Candidates with equal ratios get equal shares.

`targeting::fractional_uplift_allocation`

`cargo test --locked --test generated choices::priced_budget -- --exact`

**[every_assignment](../tests/rules/choices.rs)** · 400 cases

Weighted by their chance, the estimates over every possible assignment average to the true value of the policy, whatever the outcome model. The standard error is that of the row terms. A model of zeros changes nothing and an exact model leaves only its own mean.

`targeting::evaluate_policy_ope`

`cargo test --locked --test generated choices::every_assignment -- --exact`

**[cutoff_grid](../tests/rules/decisions.rs)** · 1,134 cases

For every three-level score assignment and every nonconstant outcome vector on four rows, AUROC counts tied pairs by halves. The best cutoff is the first maximum of integer profit.

`targeting::auroc_and_gini`, `targeting::calibration_diagnostics`, `targeting::lift_table`, `targeting::targeting_profit_curve`

`cargo test --locked --test generated decisions::cutoff_grid -- --exact`

**[ranked_responses](../tests/rules/decisions.rs)** · 128 cases

Rescaling costs preserves the threshold. Qini and RFM counts reconcile. Tree batch and row predictions agree for duplicate features.

`targeting::CartTree::predict_probabilities`, `targeting::CartTree::predict_probability`, `targeting::fit_classification_tree`, `targeting::minimum_profitable_probability`, `targeting::qini_curve`, `targeting::rfm_cell_response`

`cargo test --locked --test generated decisions::ranked_responses -- --exact`

**[decimal_cutoffs](../tests/rules/decisions.rs)** · 512 cases

Decimal costs and margins choose the first maximum of the exact profit in cents. Reversing rows preserves that cutoff.

`targeting::targeting_profit_curve`

`cargo test --locked --test generated decisions::decimal_cutoffs -- --exact`

**[break_even_to_the_cent](../tests/rules/one_answer.rs)** · 400 cases

At break-even an amount is exactly zero, one cent more is a gain and one cent less is a loss, for amounts in cents and in dollars. A ratio to an amount that is zero is refused or left out, and never huge.

`targeting::budgeted_uplift_knapsack`

`cargo test --locked --test generated one_answer::break_even_to_the_cent -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`targeting::CartTree::predict_probabilities`, `targeting::fit_classification_tree`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`targeting::lift_table`, `targeting::auroc_and_gini`, `targeting::qini_curve`, `targeting::calibration_diagnostics`, `targeting::targeting_profit_curve`, `targeting::fit_classification_tree`, `targeting::rfm_cell_response`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[a_price_is_what_more_budget_earns](../tests/rules/ranges.rs)** · 3,000 cases

What one more unit of a budget is worth, as an answer says it, is what a slightly larger or smaller budget adds or takes away. This holds with the whole budget on one use, with both uses, and with few or many customers.

`targeting::fractional_uplift_allocation`

`cargo test --locked --test generated ranges::a_price_is_what_more_budget_earns -- --exact`

**[rows_that_occur_twice](../tests/rules/repeated.rs)** · 128 cases

A row that stands twice in a list gets the same number both times, bit for bit, wherever it stands. That holds for the probabilities, scores, utilities and distances by which rows are ranked, and a list gives the number that its row gets alone.

`targeting::CartTree::predict_probabilities`, `targeting::CartTree::predict_probability`, `targeting::fractional_uplift_allocation`

`cargo test --locked --test generated repeated::rows_that_occur_twice -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`targeting::CartTree::predict_probabilities`, `targeting::auroc_and_gini`, `targeting::budgeted_uplift_knapsack`, `targeting::calibration_diagnostics`, `targeting::fit_classification_tree`, `targeting::fractional_uplift_allocation`, `targeting::lift_table`, `targeting::qini_curve`, `targeting::rfm_cell_response`, `targeting::targeting_profit_curve`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`targeting::CartTree::predict_probabilities`, `targeting::auroc_and_gini`, `targeting::budgeted_uplift_knapsack`, `targeting::fit_classification_tree`, `targeting::fractional_uplift_allocation`, `targeting::lift_table`, `targeting::qini_curve`, `targeting::rfm_cell_response`, `targeting::targeting_profit_curve`

`cargo test --locked --test generated unchanged::units -- --exact`

**[level](../tests/rules/unchanged.rs)** · 400 cases

The same amount added to every value moves only the answers that have a level, by that amount. Differences, ranks, groups, tests and choices stay.

`targeting::CartTree::predict_probabilities`, `targeting::auroc_and_gini`, `targeting::fit_classification_tree`, `targeting::lift_table`, `targeting::qini_curve`

`cargo test --locked --test generated unchanged::level -- --exact`

**[a_segment_at_break_even](../tests/rules/unchanged.rs)** · 2 cases

A segment that earns exactly its contact cost is treated alike in cents and in dollars.

`targeting::rfm_cell_response`

`cargo test --locked --test generated unchanged::a_segment_at_break_even -- --exact`

**[order](../tests/rules/unchanged_plans.rs)** · 120 cases

The order of regions, channels, cohorts, baskets, posts, purchases and links changes no plan, count, group, network or refusal.

`targeting::evaluate_policy_ope`

`cargo test --locked --test generated unchanged_plans::order -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`targeting::evaluate_policy_ope`, `targeting::minimum_profitable_probability`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[level](../tests/rules/unchanged_plans.rs)** · 120 cases

The same amount added to both sides of a comparison, to a whole series or to every price changes no effect, change point, test or choice.

`targeting::evaluate_policy_ope`

`cargo test --locked --test generated unchanged_plans::level -- --exact`

## tracking

**[prediction_correction](../tests/rules/choices.rs)** · 1,500 cases

The estimate, both variances and the standard error agree with exact fractions, also for large whole numbers that differ by one rounding step. There is no standard error when the errors of the checked rows lie within a billionth of the largest number they come from. Exact predictions leave the mean prediction alone. Shifting all predictions keeps the estimate. Row order does not matter.

`tracking::ppi_mean`

`cargo test --locked --test generated choices::prediction_correction -- --exact`

**[every_answer_count](../tests/rules/choices.rs)** · 200 cases

Over every count of yes answers, weighted by its chance, the estimate averages to the true share. The reported share has the highest likelihood on a grid. Answers under a mirrored question count the same after swapping yes and no together with the trait. The interval maps back to the interval for the answers.

`tracking::randomized_response_prevalence`

`cargo test --locked --test generated choices::every_answer_count -- --exact`

**[survey_power](../tests/rules/choices.rs)** · 2,000 cases

The power is the chance that the estimate passes the critical value. It does not fall when the sample grows. It is above one half exactly when the alternative lies beyond that value. Counting the trait as its opposite keeps it.

`tracking::randomized_response_power`

`cargo test --locked --test generated choices::survey_power -- --exact`

**[waves](../tests/rules/decisions.rs)** · 256 cases

Kish size survives exact common rescaling. Equal weights give ordinary means. Identical waves give zero changes. Counts and scores agree on NPS.

`tracking::cochran_armitage_trend`, `tracking::compare_nps_waves`, `tracking::compare_waves_mean`, `tracking::compare_waves_proportion`, `tracking::kish_summary`, `tracking::nps_from_counts`, `tracking::nps_from_scores`, `tracking::weighted_mean`, `tracking::weighted_proportion`

`cargo test --locked --test generated decisions::waves -- --exact`

**[one_call_and_its_steps](../tests/rules/one_answer.rs)** · 400 cases

One call gives the answer, or the refusal, of the public steps that it stands for.

`tracking::nps_from_counts`, `tracking::nps_from_scores`, `tracking::weighted_mean`, `tracking::weighted_proportion`

`cargo test --locked --test generated one_answer::one_call_and_its_steps -- --exact`

**[sides_that_change_places](../tests/rules/one_answer.rs)** · 400 cases

Two sides that change places give the same distance with the other sign, the same evidence and the same refusal. A yes and a no that change places give the other share.

`tracking::compare_nps_waves`, `tracking::compare_waves_mean`, `tracking::compare_waves_proportion`, `tracking::nps_from_counts`, `tracking::randomized_response_prevalence`

`cargo test --locked --test generated one_answer::sides_that_change_places -- --exact`

**[results_read_back](../tests/rules/one_answer.rs)** · 100 cases

A result that was saved as JSON and read back gives the same answer or refusal in every method, bit for bit.

`tracking::compare_nps_waves`, `tracking::nps_from_counts`, `tracking::nps_from_scores`

`cargo test --locked --test generated one_answer::results_read_back -- --exact`

**[fixed_discounts](../tests/rules/perfect.rs)** · 96 cases

The same discount in every row, calculated as list price less sale price, has no slope and no effect of its own. One cent more in some rows is real and gives the answers of the typed discounts. Two calculations of the same discounts leave no error.

`tracking::cochran_armitage_trend`

`cargo test --locked --test generated perfect::fixed_discounts -- --exact`

**[sample_statistics_stay_in_range](../tests/rules/ranges.rs)** · 200 cases

Statistics of a sample stay in their range when columns are alike or depend on each other, when all answers are the same, and when a group or a sample is as small as it can be.

`tracking::kish_summary`, `tracking::weighted_proportion`, `tracking::weighted_mean`, `tracking::nps_from_scores`, `tracking::ppi_mean`, `tracking::nps_from_counts`, `tracking::cochran_armitage_trend`

`cargo test --locked --test generated ranges::sample_statistics_stay_in_range -- --exact`

**[one_outcome_in_every_row](../tests/rules/rounding.rs)** · 64 cases

An outcome that is the same in every row but for rounding gets the answer or the refusal of equal numbers. No price, driver or market explains it, and two arms that each have one value leave no error to test against. One cent of difference is real.

`tracking::weighted_mean`

`cargo test --locked --test generated rounding::one_outcome_in_every_row -- --exact`

**[order](../tests/rules/unchanged.rs)** · 400 cases

The order of rows, options and customers changes no answer, choice, count or refusal, and neither does a row that stands twice where the function measures shares. Sums may differ by rounding.

`tracking::cochran_armitage_trend`, `tracking::kish_summary`, `tracking::nps_from_scores`, `tracking::ppi_mean`, `tracking::weighted_mean`, `tracking::weighted_proportion`

`cargo test --locked --test generated unchanged::order -- --exact`

**[units](../tests/rules/unchanged.rs)** · 400 cases

Amounts in cents, in dollars with two decimals or times 1,024 give one answer: the same ranks, groups, choices and refusals, and amounts in the new unit. The same holds for the unit of weights and costs.

`tracking::cochran_armitage_trend`, `tracking::kish_summary`, `tracking::ppi_mean`, `tracking::weighted_mean`, `tracking::weighted_proportion`

`cargo test --locked --test generated unchanged::units -- --exact`

**[level](../tests/rules/unchanged.rs)** · 400 cases

The same amount added to every value moves only the answers that have a level, by that amount. Differences, ranks, groups, tests and choices stay.

`tracking::cochran_armitage_trend`, `tracking::ppi_mean`, `tracking::weighted_mean`

`cargo test --locked --test generated unchanged::level -- --exact`

**[promoters_only](../tests/rules/unchanged.rs)** · 2 cases

Respondents who all promote do not show how far their score can be off, in any order: they are refused, and the refusal carries the score of one.

`tracking::nps_from_scores`

`cargo test --locked --test generated unchanged::promoters_only -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`tracking::compare_waves_mean`, `tracking::nps_from_counts`

`cargo test --locked --test generated unchanged_plans::units -- --exact`

**[level](../tests/rules/unchanged_plans.rs)** · 120 cases

The same amount added to both sides of a comparison, to a whole series or to every price changes no effect, change point, test or choice.

`tracking::compare_waves_mean`

`cargo test --locked --test generated unchanged_plans::level -- --exact`

## tsb

**[intermittent](../tests/rules/series.rs)** · 512 cases

Filtering, streaming and restarting agree after leading zeros. A known state gives a level forecast. The output budget refuses one extra step.

`tsb::OutputBudget::new`, `tsb::Parameters::alpha_size`, `tsb::Parameters::beta_probability`, `tsb::Parameters::new`, `tsb::State::current`, `tsb::State::forecast`, `tsb::State::from_known`, `tsb::State::from_zero_history`, `tsb::State::new`, `tsb::State::observe`, `tsb::State::observe_all`, `tsb::State::observed_periods`, `tsb::State::parameters`, `tsb::filter`, `tsb::filter_from_state`

`cargo test --locked --test generated series::intermittent -- --exact`

**[units](../tests/rules/unchanged_plans.rs)** · 120 cases

Plans, forecasts, attributions, histories and tests of money give one answer in cents, in dollars and times 1,024: the same choices, counts and refusals, and amounts in the new unit.

`tsb::State::forecast`, `tsb::filter`, `tsb::filter_from_state`

`cargo test --locked --test generated unchanged_plans::units -- --exact`
