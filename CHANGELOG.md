# Changelog

## 0.5.0

Version 0.5.0 adds 12 modules, for 52 in all, and new functions in six
existing modules. It repairs wrong forecasts of `bgnbd_complaints`, answers in
`panel` and `experiment` that were made of rounding, and lost digits in `panel` and
`networks`. Most customer models gain an optional
feature, `parallel`, that fits them on several processor cores.

### Upgrading from 0.4.1

No public item of 0.4.1 was removed, and none changed its signature or
fields. Rust 1.88, the default features and the runtime dependency are
unchanged. The serialized fields of existing types are unchanged. Answers and
refusals that differ are under "Changes to existing answers".

### Changes to existing answers

For the Pareto/NBD common-dropout and common-purchase-rate limits, activity
now uses the time since the last purchase in the log odds. This avoids
losing a short interval at very large ages. It can change the last digits
of activity, expected purchases and discounted purchases even at ordinary
ages. The conditional mean given activity is unchanged.

The forecasts of `bgnbd_complaints` were wrong for some inputs and are
repaired: `probability_active` with a horizon, `expected_purchases`,
`discounted_expected_purchases` and `predict`. The errors below are relative.
They compare version 0.4.1 with a new answer key, in
`tests/fixtures/bgnbd_complaints_forecasts` of the repository. Two
separate calculations of that key agree to 18 digits.

The averages over the complaint share `mu` and over the dropout probability
after a complaint `q_c` used steps of a fixed width. When customers are much
alike, these two laws are narrower than the steps. That mattered on long
horizons, when both shapes of a law were large after the customer's history
was added. For one customer and a horizon of 1,000 weeks:

| Shapes of `mu` or of `q_c` | Purchases were off by up to | Activity at the horizon by up to |
|---|---|---|
| 5 and 100 | 1 in 7 trillion | 1 in 2 trillion |
| 50 and 500 | 8 in 10 billion | 1.2 in 1 billion |
| 100 and 1,000 | 5 in 10 million | 8.1 in 10 million |
| 300 and 1,000 | 4 in 100,000 | 8 in 100,000 |
| 1,000 and 1,000 | 3 in 10,000 | 7 in 10,000 |

With both laws at 1,000 and 1,000 and a horizon of 200 weeks, activity at the
horizon was off by about 1.3 in 1,000. A customer with 250 purchases was off by
about 8 in 10 billion at ordinary shapes. When complaints came far faster than
purchases, both answers could be wrong altogether: with `s = 20`,
`beta + T = 1` and a horizon of 100,000, 1e-23 purchases instead of 1e-11.

Other causes repaired in the same functions:

- Purchases lost digits when complaints come much faster than purchases (up
  to 2.1 in 100,000, for an `alpha + T` of 501 and a `beta + T` of 2) or when
  `r` is near zero (about 2 in a million at `r = 0.005` and a horizon of 10,000).
  The second also held for `mbgnbd_expected_purchases`, `mbgnbd_predict` and
  `mbgnbd_discounted_expected_purchases` with a finite horizon: about 8 in 10,000
  at `r = 0.001` and a horizon of 1,000 times `alpha + T`.
- `probability_active` at the end of the observation, and everything
  multiplied by it, lost digits to large log-gamma terms: about
  3 in 100 trillion for ordinary shapes, up to 1.4 in 1 trillion for shapes of
  1,000 and 1 in 100 billion for shapes of 100,000.
- Endless forecasts with a very small discount: about 2 in a trillion at a
  discount of 0.0001.
- The shortest interval of ages was 1e-12 in whatever unit of time the caller
  used. With ages of about 1e-17 an ordinary customer was off by about 2 in
  10 billion. This also held for the three MBG/NBD functions above: one
  purchase forecast was about 1.6 times too small.
- When the second shape of a dropout law was tiny, such as 1e-25, after a
  history with no event that adds to it, the few customers who stay were not
  counted. In one example of the key `probability_active` at the horizon was
  about 70,000 times too small.
- When the first shape `u_p` of the dropout law was below about 1e-20,
  `mbgnbd_probability_active` with a horizon and the
  MBG/NBD purchase forecasts could be close to zero or not a number. The
  chance of being active is now the one at the end of the observation.

The complaints forecasts of the key, the two probabilities of being active
and the purchases, now agree with it to 1 part in 100 trillion, and the
MBG/NBD purchases to 1 part in 10 trillion.
The key's customers with ordinary shapes, few purchases and horizons up to
1,000 change by about 2 parts in a trillion or less.

Extreme inputs change in three more ways:

- A probability of being active between 5e-324 and 1e-308 is returned with
  the digits that binary64 has left, where it was zero. This holds for the
  MBG/NBD functions as well.
- A customer whose purchases are below the smallest binary64 number gets a
  forecast of zero, also where shapes beyond 1e100 made such a call fail.
- Shapes or horizons so extreme that the calculation would overflow
  (`InsufficientPrecision`) or need over a billion points, or over a million
  for one of its beta laws (`WorkLimit`), are refused. Such a call could return a wrong number or run for hours.

`panel::fixed_effects` and `panel::pooled_ols` keep what rounding takes from
each mean. It matters when the level is very high next to the differences
between rows. On synthetic panels of a million rows, with outcomes and
predictors at a billion times their spread, `fixed_effects` slopes were off
by up to 4.2 parts in 10 million and the R-squared of `pooled_ols` by up to
1 part in a billion. On the same panels the errors are now below 1 part in
10 billion.

`panel::random_effects` no longer carries the level of the outcomes through its
last step, and it keeps what rounding takes from each mean. For sales near a
billion that differ by single units, slopes and clustered standard errors were
off by up to about 1 part in 100,000 on synthetic panels of 1,000 rows, and by
up to 2 parts in 10,000 on a million rows. The outputs of these panels are now
right to 1 part in 10 billion. On panels at 1,000 times their spread the errors
were below 2 parts in 100 million. `hausman_test_panel` uses the new estimates.

Where the outcomes of every entity follow the predictors exactly from a level of
its own, such as `fee + 2 * units` in whole numbers, and the means of the entities do
not follow them exactly too, `panel::random_effects` now returns `NotIdentified`, as
its documentation says. Rounding could hide such a fit,
and the intercept was then arbitrary and changed with the order of the rows. For
prices in cents, which are stored rounded, the intercept could be off by more than
1 percent. On 500 synthetic panels it now agrees with a reference of 80 digits
to 1 part in 10 trillion. When one line fits every row exactly, such as the revenue
of stores that all sell two units at any price, and the panel meets the requirements of `random_effects`, the answer is
that of `pooled_ols`. `hausman_test` and `hausman_test_panel` return `InsufficientPrecision` where the last digits of
the slopes would decide the statistic. The residuals of all three estimators are formed with about 32 digits, with extra
checks for nearly perfect fits. Whole numbers near 1e15 can now count as varying within an entity. When only one entity
changes its predictor, the clustered error of the single fixed-effects slope is zero.

Panel, driver, demand, Huff and MCI regressions check whether changes in a
predictor can come from rounding alone. A calculated price can now be refused
as constant, also when it is one price less another. `random_effects` leaves a
predictor out of the between step when rounding explains the differences in
average prices, including changes calculated from a base price. A discount that
stays fixed within each store can still differ between stores. This can change
the variance components, standard errors and Hausman test.

`logistic::fit`, `logistic::fit_firth` and `logistic::firth_profile_lr` refuse with `NotIdentified` when a
predictor next to the intercept is constant within rounding. The rule is the one of the regressions above. A
discount of 1.50 on every row, calculated as list price less sale price, could get a slope near -9e14, and
the slope of the price changed with it. In other data the same column was refused with the
text for separated outcomes. A predictor with the same number in every row returned
`InsufficientPrecision` before, and now returns `NotIdentified` too.

`driver::johnson_relative_weights` and `driver::shapley_r_squared` refuse such a predictor as well, with the
text of `driver_regression`. They gave the fixed discount a share of the explained variance, 6 percent in
one example of 12 rows. The versions that take correlations cannot see the predictors and answer as before.

`experiment::lin_ancova_test` and `experiment::cuped_test` form their distances
from the means and their residuals with about 32 digits. They now refuse with
`NotIdentified` what their documentation says they refuse: in the first, outcomes
that lie exactly on a line in both arms and an observation with leverage
1, also with covariates of 10,000 or more; in the second, outcomes that are a
multiple of the covariate, such as a metric that did not change. Both could answer
such data with a p-value made of rounding. `lin_ancova_test` also refuses when, in both
arms, every row lies on the line or has no weight in the prediction at the average
covariate, because the robust error is then zero. These two tests and
`difference_in_differences` with clusters now ask whether an error is zero of the numbers as typed, and for
calculated numbers an error that rounding explains counts as zero, however small it is; everything they report
follows the stored numbers.

A covariate that varies by rounding alone no longer gets a slope in `lin_ancova_test` and `cuped_test`. A discount
of 1.50 on every row, calculated as list price less sale price, could get a slope near 7e14 and hide a real
effect: in one example the p-value was 0.99 and is 0.011 without the covariate. `cuped_test` now gives that answer
without the covariate, and `lin_ancova_test` refuses with `NotIdentified`. `tracking::cochran_armitage_trend`
refuses wave scores of this kind too.

`difference_in_differences` now adds up the outcomes without rounding. The effect no longer depends on the
order of the rows, and with clusters neither do the standard error and the p-value. Answers can change in their
last digits, and by more for a small effect in many rows.

`lin_ancova_test` and `cuped_test` now keep small real
differences even when the adjusted values look equal after rounding.
Changing which row comes first could previously change a CUPED result
from an estimate to a refusal.

`clustering::standardize` and `clustering::profile_clusters` treat a feature as constant
when only rounding makes its values differ, by the rule of the regressions above. Its
standard deviation and its standardized values are zero. A discount of 1.50 on every row,
calculated as list price less sale price, got standardized values of about 1 in size, and so as
much weight in a clustering as a real feature. The same could happen to a feature with one
decimal in every row, because its rounded mean could miss the value by one digit.

The same rule now holds in the functions below. A column, series or rating whose differences are within the allowance
for rounding, such as a calculated 1.50 in every row, gets the answer or the refusal of equal numbers. In 0.4.1 it got
an answer made of rounding:

- `measure::scale_reliability`, `factor_adequacy` and `exploratory_factor_analysis` refuse an
  item that never changes. It could have a loading of 0.99 on a factor of its own.
  `scale_reliability` also refuses calculated items that always add up to the same total.
- `positioning::perceptual_map` refuses such an attribute when it standardizes, and gives it zero
  loadings otherwise. `positioning::fit_preference_vectors` refuses a coordinate that never
  changes, where a slope could be -2e13, and gives a respondent with one rating for every brand
  zero coefficients and zero `R^2`.
- `positioning::fit_preference_vectors` also refuses coordinates that are collinear on paper when their level is high
  beside their spread, such as 1000.00 to 1000.08 and the same numbers plus 0.35. In 0.4.1 the slopes could be beyond
  1e13, one of each sign, made of the last digits. It refuses three coordinates of which one is the sum of the others
  in every order of the brands. For brands at (5, 5, 0), (1005, 1006, 1), (2005, 2006, 1), (3005, 3005, 0), (4005,
  4006, 1) and (5005, 5006, 1), 0.4.1 refused 346 of the 720 orders and answered 374, mostly with slopes above 4e10
  for ratings from 1 to 6. Coordinates that differ by a cent beside a billion still have an answer.
- `positioning::fit_preference_vectors` works with about 32 digits and reads typed decimals as they are on paper. This
  changes the last digits of its answers, and more of them in long tables. Take one row at (1, 0) rated 1, then 225,000
  rows at (0, 0) rated 2 and 224,999 at (1800, 1800) rated 6. The first slope is -1. In 0.4.1 it was -1.000019.
- For these five functions, ratings and coordinates with a spread below `1e-12` of their level are
  constant, such as ratings in decimals with `1e14` added. In 0.4.1 they got an answer, and
  0.1 + 0.2 next to 0.3 counted as a real contrast. Whole numbers up to `2^53` get the same answers
  as before at any level.
- `conjoint::fit_conjoint` gives a respondent with one rating for every profile zero importances
  and zero `R^2`. The adjusted cosine of `recommend::item_similarity_matrix` leaves out a user
  with one rating for every item. Such users alone could make two items alike or opposite.
  An item that every user rates at their own mean, such as 4.2 between 4.1 and 4.3, now has
  similarity 0 with every item. Rounding could make it 1 or -1.
- `allocation::calibrate_adbudg_least_squares` and `calibrate_hill_least_squares` count spends
  that differ by rounding as one level, and `calibrate_adbudg_least_squares` refuses sales that
  never change. `calibrate_adbudg`, `calibrate_hill`, `calibrate_exponential` and the two
  calibrations of `customer_equity::CeilingCurve` refuse anchors that differ by rounding.
  `pricing::gabor_granger` and `gabor_granger_from_counts` refuse such price steps, where an
  elasticity could be -2e13.
- `bass::fit` reads flat sales as one value: its `r_squared` could be -1e7. `ets::fit_smoothing`
  refuses a flat history at the initial level, and could forecast from it before.
- `clustering::kmeans`, `ward_linkage`, `silhouette_samples` and `mean_silhouette` take no
  distance from such a feature. Equal points could get a silhouette of 0.67. The distances of a point
  are now added in one order, so that two equal rows of one cluster get the same silhouette. This can change the last
  digits of a silhouette, also the one that `kmeans` returns. `kmeans` refuses fewer different rows than clusters with
  `NotIdentified`, where 0.3 and 0.1 + 0.2 count as equal. In 0.4.1 it split equal rows at random and gave them
  different labels. Calculated values that rounding joins one to the next count as one, in every order of the rows:
  1000000, 1000000.0000007 and 1000000.0000016 are one value.
- `driver::importance_performance` compares scores with their exact mean. A score that equals the mean of the
  typed scores reaches it. The rounded mean could lie a last digit above it.
- An outcome that never changes follows no predictor. `driver::driver_regression`, `johnson_relative_weights`
  and `shapley_r_squared` refuse it as they refuse equal numbers, where the two decompositions could give
  shares that add up to 1. `pooled_ols`, `fixed_effects` and `random_effects` of `panel`, the demand fits of
  `pricing`, `reach::fit_huff` and `fit_mci` give it a slope of zero. `fixed_effects` and `random_effects` ask
  it of each entity as well.
- `experiment::welch_t_test`, `anova_one_way`, `welch_anova`, `cuped_test`, `lin_ancova_test`
  and `difference_in_differences` find no spread in an arm, a group or a cell that varies by
  rounding alone. Arms of a calculated 1.50 and 2.50 are refused like the typed ones, where
  the p-value could be 0. Typed numbers that differ are a real difference at any size.
- `tracking::weighted_proportion` and `kish_summary` give such weights no spread, and `weighted_mean` and
  `nps_from_scores` find none in such values. The last two refuse them, as said below.
- `ets::filter` has no error on a series that stays at its level, and `gamma_gamma::fit` reports
  `NotIdentified` for average spends that differ by rounding alone, as for equal ones.
- Numbers that are all above `2^53` have no decimals. `experiment` and `tracking` keep them as stored.

Ranks, groups, counts, ties, limits and choices follow the numbers as they are stored, as in 0.4.1. Two numbers that
are equal on paper can differ in the last digit when one of them was calculated. The section "Numbers as stored" of the
crate documentation says how to round them first, and the functions that rank, group or count link to it. The
documentation of `funnel` shows a survival curve that depends on it.

The functions below now compare a sum of their own after an allowance for its rounding: that of each step, and the
last digit of each decimal in it. Amounts that are equal on paper are then equal:

- `projections::payback_period`: flows of -0.40, 0.10 and 0.30 pay back. They could seem not to. Discounted flows get
  the same allowance, and a rate of 0 is the same as none. The part of the last period comes from the same whole steps:
  a loan of 1,000,000 with three payments of 333,333.33 and one of 0.01 is paid back after exactly 4 periods, and not
  after 3.999999995.
- `projections::unit_economics` sees that a margin of zero has no rate of return, which could be -0.9999, and that a
  cost is paid back by margins that add up to it, over one period or over several, also when only a part of the
  customers stays. It could answer that the cost is never paid back.
- `markov::customer_equity` and `customer_equity_markov` give no elasticities for an equity of zero, also when the
  value of a customer comes from a chain or from a mix of states. They could be about 1e16. An equity counts as zero
  when it is at most `1e-12` of the values and costs in it. The equity itself is reported as it was worked out.
- `clv_extended::clv_elasticities` refuses a customer who is worth the acquisition cost, as it did where the numbers
  add up exactly.
- `clv_prep`: under `KeepSigned` a customer whose later purchases and returns are typed amounts that add up to zero has
  a `monetary_mean` of 0 and gives no gamma-gamma history.
- `pricing::LinearDemandFit::profit_maximizing_price` requires demand at cost above one billionth
  of the absolute intercept. `predict_quantity` rounds the product and sum together.
- `pricing::linear_demand_fit` gives a slope of zero where typed prices and quantities have none. The slope could be
  -5e-15, and then `revenue_maximizing_price` and `profit_maximizing_price` gave a price of 1e15. They refuse it now.
- `pricing::LinearDemandFit::point_elasticity` requires demand above one billionth of the absolute intercept.
  At the price where demand ends, the answer could be -1e16.
- `pricing::ConstantElasticityFit::optimal_price` refuses a fitted elasticity within one millionth of −1.
  A price above a million times the unit cost could depend on the last digits of sales. The fit also counts
  as −1 within one millionth of its standard error or `1e-12` times one plus that error.
  `lerner_optimal_price` still takes the elasticity as given.
- `sbg::fit` with three or more renewals finds the shapes with two more steps with extra precision where `alpha` is within `1e-3` of 1,
  and it and `sbg::fit_mean_polarization` then count an `alpha` within `1e-6` of 1 as 1. The expected lifetime has no
  bound there and is `None`. For 60, 40, 30, 24 and 20 survivors it was 12.8 million periods. Two renewals are solved
  exactly from the counts.
- `sbg::Fit::log_covariance` is right for cohorts whose customers hardly differ in their churn. The variance of `ln alpha`
  for 100000, 50000 and 25001 survivors was 107.5 and is 18750.5. For 10000, 9000 and 8101 survivors it was about 2.54
  times too large. For ordinary cohorts it was right to about four digits. A variance that large says that the cohort
  cannot tell `alpha` and `beta` apart.
- `ets::fit_smoothing` refuses a forecast when other smoothing coefficients fit equally well and forecast something
  else. This happens when a series follows its starting states until close to its end, such as a product with zeros and
  then two sales. For eight periods of 10, then 12 and 11, with a trend, the fourth forecast was 12.84, and 11.5 and 12.5
  fit as well. The refusal was there only when the last period alone differed. `FitReason::Unidentified` has a new text.
- `ets::fit_smoothing` also searches near the limits of the coefficients and keeps the best end. It could stop at a lower
  peak of the likelihood. A fit takes longer.
- `ets::fit_smoothing` goes on from the bound of a coefficient when the likelihood rises from there. It could stop at
  a bound and refuse with `BoxLimited` although a point inside was better. Some of these histories now have a
  forecast. All six forms use the analytical derivative of the recursion. At a bound, an inward slope of the
  mean log likelihood of at most 1e-6, with every coefficient on a scale from 0 to 1, counts as level.
  `FitReason::BoundLimited` with neither `StabilityLimited` nor `WorkLimit` among the reasons means that no larger
  inward slope is left, apart from rounding. A search that goes on and does not come to an end is
  `Stalled(SolverExhausted)`, also when its point is almost level. A larger `max_evaluations` can finish it. At the
  edge of the stability region, with a trend and seasons, a better point can still lie close by.
- `ets::fit_smoothing` judges the slope of the likelihood at its end by the analytical derivatives of the recursion, with the
  same limit of 1e-6. It took differences, and refused many long histories with `Stalled(UnstableScore)` or
  `Stalled(Nonstationary)` at a true maximum. 0.4.1 gave a forecast for 1,855 of 12,000 simulated histories of 90 to
  3,650 whole numbers, and 0.5.0 gives one for 4,099. `Diagnostics::score` reports these slopes. No fit gives
  `FitReason::UnstableScore` any more; the name stays.
- An answer of `ets::fit_smoothing` in 0.4.1 can change through these entries. A few fits end at another, higher peak. On
  simulated histories the forecast then lies up to about 0.9 standard deviations of the errors from the old one. Where
  0.4.1 accepted a slope that is a little above the limit, the search goes on and the forecast changes in its last digits.
  Some answers become refusals: other coefficients fit as well, or a point at a limit has a higher likelihood.
- The likelihood of an ETS model can have separate peaks, and `ets::fit_smoothing` reports the one that its search
  reaches. A table in the documentation of `ets` counts, on simulated histories, how the fits end, how often another
  point is higher, and how 0.4.1 answered.
- `allocation::calibrate_hill_least_squares` and `calibrate_adbudg_least_squares` find the best curve also when it is
  steep. The search started from shapes up to 6 only and could miss a much lower sum of squares: for eight efforts it
  kept a curve with a sum of 555.7 where one with 293.5 exists.
- The same two functions refuse with `NotIdentified` when a curve with the largest shape of the search fits as well as
  any other. The response jumps then, and at most one effort lies where it rises, so nothing shows where a plan should
  spend. Add at least two efforts where the response rises, or use `calibrate_hill` or `calibrate_adbudg` with anchor
  points.
- `bgcnbdk::fit`, `bgcnbdk::fit_selecting_k`, `bgnbd_complaints::fit_mbgnbd` and `bgnbd_complaints::fit` refuse with
  `NotIdentified` when no customer had two occasions to drop out, as `bgnbd::fit` already does. The likelihood then
  depends on the two dropout shapes at most through their ratio, and any size of the pair fitted equally well with
  another forecast. For the two fits in `bgcnbdk`, a young shop where nobody has bought more than twice is such a
  case. `fit_mbgnbd` counts the first purchase as an occasion too, so one repeat purchase before the end of the data
  is enough there. The model with complaints needs a customer with two purchases without a complaint, one with two
  complaints and one with a repeat purchase. A last event at the end of the data does not count for the first two.
- The same four fits also search near the limits of their models and keep the best end. They could stop at a lower peak of
  the likelihood. It was lower by more than 0.01 in log likelihood in 9 of 169 answers of `bgnbd_complaints::fit` for
  simulated small shops, and in a smaller share of the answers of the other three. The crate's own likelihood scored
  that search. A fit takes longer, and the `evaluations` of the two fits in `bgnbd_complaints` count all searches.
- `bgcnbdk::expected_purchases`, and `bgnbd::Fit::predict` for a fit at a limit of the model, no longer give 0 when the
  probability of being active is too small for a number but the expected purchases are not.
- `logistic::prepare` finds the median of values such as -1e308 and 1e308. It was infinite.
- `sbg::MeanPolarization::to_parameters` gives an `alpha` of exactly 1, and `sbg::mean_polarization_expected_lifetime`
  gives `None`, where the mean and the polarization differ from those of `alpha = 1` by rounding only. Shapes of 1 and 1
  could have a lifetime of 6e15 periods after a conversion.
- `exponential_gamma::Fit::expected_remaining_lifetime` counts a fitted `r` within `1e-9` of 1 as 1: the lifetime has
  no bound and the answer is `None`. `gamma_gamma::Fit::population_mean` and `conditional_mean` count a fitted `q`, or
  `p x + q`, that close to 1 in the same way and refuse. The same rows in another order could give `None` or a
  lifetime of 2e15. The free functions take the parameters as they are given.
- `allocation::optimize_fixed_budget` accepts a budget equal to the least cost, which it could refuse.
  On concave curves it uses the remaining budget between the last two trial plans when another unit
  of spend still pays. Nearly straight curves could leave money unused. Both this function and
  `optimize_profit` follow the slope on a concave interval even when the profits round to the same value.
- `bundling`: a buyer's choice compares typed values, prices and costs as on paper, also their sums. Values of 0.70 and
  0.10 reach a bundle price of 0.80, and prices of 0.10 and 0.20 are within a value of 0.30. Such a buyer could be
  counted as buying nothing. `evaluate_bundling`, the three searches and `compare_bundling_strategies` use the same
  choice. Known limit: whole amounts near 9 quadrillion can lose a surplus of up to 3 over buying nothing.
- `targeting::fit_classification_tree` makes no split that leaves the same rate on both sides, and accepts one
  that explains exactly `min_impurity_decrease`.
- `recommend::score_items_for_user` gives a score of 0 where the ratings cancel. It could be 1e-16.
- `measure::exploratory_factor_analysis` and `positioning::perceptual_map` count entries of a factor or an axis within
  one millionth of the largest as equally large, and the first of them is positive. The sign could change with the
  order of the respondents or the unit of the ratings. So could the order of Varimax factors that explain the same
  variance: they now stand in the order of their leading items.
- `targeting::rfm_cell_response` and `targeting_profit_curve` count a typed cost and margin as they are typed. One
  buyer in three at a margin of 0.30 pays a contact cost of 0.10. The segment could be left out.
- `tracking::nps_from_scores` sees respondents who all promote for every order of the weights, and refuses them, as said
  below. The error could be 7e-9. The last digits of other scores can change.
- `pricing::van_westendorp` finds the same four prices in cents and in dollars. A marginal price could be 33.23 where
  it is 39.90 in whole cents.
- `measure::factor_adequacy`, `scale_reliability` and `exploratory_factor_analysis` count a correlation that is zero on
  paper as zero. The adequacy of two unrelated items could be 0.5 or 0 by the order of the respondents, and
  principal axis factoring could find a factor made of rounding, where it now refuses.
- `measure::exploratory_factor_analysis` refuses principal axis factoring when a start close beside the usual one ends
  at other communalities, as `scale_reliability` does for omega. With few answers on a short scale correlations tie,
  and the last digit could choose between loadings and a refusal: eight people and five yes or no questions could
  give one factor, and none in another order of the people. A communality within `1e-6` of one now counts as one,
  which is refused as before. An eigenvalue that is zero on paper no longer ends the search on the way, only at the
  end. Other answers do not change. The method takes two to three times as long.
- `clv_prep` adds typed amounts as they are typed and rounds once: 0.40 less 0.10 is 0.30. It could be
  0.30000000000000004, and such a customer could rank above one who paid 0.30. The last digits of other totals and
  averages of typed amounts can change.

- `clv_prep::assess_cbs_regularity` names `RegularTiming` or `ClumpedTiming` only when purchases at random moments would
  seldom look like that: the test is set to give them a pattern in at most 2.5% of samples in each direction, also with
  few customers and gaps of a few days. It named one from the estimate alone: with ten customers and two gaps each, 38%
  of samples of random timing got a pattern, and with more customers and weekly windows most did. Such data give
  `PoissonCompatible` now. So do some data with a weak pattern. The test draws random samples from a fixed seed, so the
  same purchases give the same answer every time. The estimate and the cutoffs of 0.85 and 1.25 are unchanged, but a
  value within 1e-12 of a cutoff counts as on it, and the order of the rows and the names of the customers change no
  digit of the answer. At exactly 0.85 or 1.25 they could decide the class.
- `clv_prep` adds calculated amounts without rounding in between, so rounding no longer makes a total, an average or a
  cancellation depend on the order of the rows. The last digit of some of them can change. With an aggregation window of
  0 the rows of one day still count in the order in which they are given, and the documentation says so now.
- `clv_extended::growing_margin_clv`, a `schedule_clv` that ends in a perpetuity, and `clv_elasticities` refuse an
  endless sum that has no end. With a retention of 0.84, a margin that grows by 0.25 a period and a discount rate of
  0.05, each period is worth as much as the one before: 0.84 times 1.25 is 1.05. For a margin of 100 the first function
  answered 2.5e18, and so could other such inputs. The error is `NotConvergent`, or `InsufficientPrecision` where one
  of the numbers was calculated and its last digit would decide.
- With a negative discount rate, `clv::infinite_multiple` and `constant_margin_value` refuse a retention typed with few
  decimals that equals one plus the rate. For some, such as 0.43 and -0.57, the multiple was 7.7e15. So do `future_clv`,
  `optimal_retention_spend` and the plans of `customer_equity` with an endless horizon, also when a calculated number
  is that close.
- `gamma_gamma::conditional_mean` refuses parameters typed with few decimals when `p x + q` is 1. For some, such as 0.1,
  7 purchases and 0.3, the answer could be beyond 1e17. The documentation of this function and of
  `infinite_multiple` says what happens to numbers that were calculated.
- Shares may miss a total of 1 by the documented tolerance itself, in any order: 0.333333 three times is accepted where
  the tolerance is 1e-6. About half of such typed shares were refused. This holds for
  `experiment::sample_ratio_mismatch`, `reach::fit_huff`, `fit_mci` and `mci_elasticities`, the probabilities of
  `decision` and `markov`, and `conjoint::source_of_volume`. The correlation matrices of `driver` and the ownership
  matrices of `pricing` have the same rule for each entry.
- `ets::Parameters::validate` accepts an `alpha` and a `gamma` that add up to 1, such as 0.9 and 0.1. It could refuse
  them.
- `projections::irr_in_bracket` finds a root that is an end of the bracket on paper. It could answer `NotIdentified`.
- `experiment::difference_in_differences` with `DidSeMethod::ClusterCr1` refuses with `NotIdentified` when an arm
  has rows from fewer than two clusters in one of the periods, also when it has more clusters in the other period.
  0.4.1 answered both. The residuals of one cluster alone add up to zero and add nothing to the variance, so the error
  was too small. The documentation has the shares for two clusters and more, which still get an answer. `Hc2` and `Hc3`
  are unchanged.

Answers with a range stay in it, and a list that is a whole adds up to 1 but for the last digits. Such an answer is
accepted where another function asks for it:

- `markov::state_distribution` divides the last distribution by its total. A share could be 1.0000000000000002, and with
  rows that miss 1 within the tolerance the total moved further from 1 with every step, until the next call refused it.
- `decision::bayes_update` and `evsi` do the same with the probabilities of the signals. The rows that `binomial_evsi`
  works out are divided by exact totals.
- Shares of 1.0000000000000002 no longer come from the rules of `attribution`, `conjoint::simulate_shares` and
  `optimize_product`, nor cumulative shares of the variance above 1 from `measure::exploratory_factor_analysis` and
  `positioning::perceptual_map`. The normalized weights of `driver`, the shares of `reach` and `conjoint` and the mean
  importances of `fit_conjoint` use exact totals too. The last digits of all these can change.
- `measure::scale_reliability` keeps each alpha at 1 or below, and adds up scores exactly when they vary by less than 1%
  of the items. An alpha without one item could be off by 3 in 10 billion when that item was 900,000 times the others.

The functions of `markov` that take steps or solve now use one chain, with each row divided by its total. A row may miss
1 within the tolerance, and then `clv_horizon`, `clv_infinite` and `customer_equity_markov` could disagree. Where
rows add up to 1 and customers do leave each state now and then, only last digits change:

- `clv_infinite` took what leaves a state from 1 less the probability of staying. With a probability of 0.999999 of
  staying and 0.000001001 of leaving, the value was off by 1 in 1,000. In a state that customers hardly ever leave it
  could be a large negative number for rewards above zero. It now adds up the other entries of the row, and solves
  without a subtraction, so that rewards above zero never give a negative value.
- `stationary_distribution` works out the residual of a chain with one state too. It said 0 where the row missed 1.

`customer_equity::optimize_constrained_budget` could give a wrong `shadow_price` when the whole budget belongs on
retention. The search left a crumb on acquisition, such as 2 in 10 billion of the budget, and reported what the crumb
earns: 0 where one more unit earns 0.95, or 1.00 where it earns 340.86. It was seen where the budget is tiny for each
existing customer. The budget now goes to the corner, and the price there is what the better of the two uses earns. The
plan itself changes by the crumb. `diagnose_allocation_imbalance` reports the same price.

Answers of one kind do not show how far a result can be off: 100 respondents who all promote can come from a market
where one in fifty does not. The formula then gives an error of 0, and with it an interval without width or a p-value
of 0 or 1. Six functions of `tracking` now refuse such data with `NotIdentified`:

- `weighted_mean` for equal values, which now also names the value when one respondent has all the weight, and `nps_from_counts` and `nps_from_scores` for respondents who are all promoters,
  all passives or all detractors. The mean or the score is in `Error::value`, from -1 to 1 for a score. As soon
  as two answers differ, there is an interval again. More answers of the same kind do not bring one.
- `compare_waves_proportion` when the share of a wave is 0 or 1, but for its last digits, also when the other wave
  varies. For two independent
  waves with counts, `experiment::two_proportion_test` answers.
- `compare_waves_mean` when both waves have a standard deviation of 0, also when the means are equal.
- `compare_nps_waves` when a wave has respondents of one kind only.

The three comparisons of waves also refuse a full panel in which everybody moved by the same amount and kept the same
weight: an overlap and a correlation of 1, and equal standard errors, each but for its last digits. In 0.4.1 the error
could then be made of rounding, such as 2 in 100 million of the standard errors, with a p-value of 0. Errors that are
apart keep the answer of 0.4.1, also with a correlation of 1. Close to that correlation its last digit decides the
error, as `compare_waves_mean` now says. The changes of the respondents, for example in `weighted_mean`, do not have
that limit.

`compare_nps_waves` also refuses a summary whose `effective_sample_size` is not positive, with `InvalidInput`.

Expected answers of the 0.4.1 tests change in three modules:

- `positioning`, three: `perceptual_map` of ratings with `1e14` added; `fit_preference_vectors` of coordinates
  of 1 and one or two last digits more; and both functions for 0.3 beside 0.1 + 0.2. All are refused as
  constant now.
- `measure`, one: `scale_reliability` and `factor_adequacy` of ratings with `1e14` added are refused.
- `tracking`, two, both refused now: `nps_from_counts` of 100 promoters, which had an interval from 100 to 100; and
  `compare_waves_mean` of two equal means without spread, which had a p-value of 1.

An outcome can also vary and still be unrelated to every factor of a balanced design. In 0.4.1
`driver::johnson_relative_weights` and `shapley_r_squared` could then give two drivers shares of 0.98 and
0.02, `positioning::fit_preference_vectors` a direction, and `conjoint::fit_conjoint` importances of 0.5 and
0.5, all from rounding. When rounding explains every effect, also the one of all factors together, these numbers and
`R^2` are now zero.
`clustering::silhouette_samples` and `mean_silhouette` likewise give 0 to a point of two clusters that stand
at the same place but for rounding, which is asked of every coordinate by itself. Two items of
`recommend::item_similarity_matrix` whose cosine or adjusted cosine is zero on paper get exactly 0. In 0.4.1 it could be
`6e-16`, and `score_items_for_user` then suggested an item with a score that rested on nothing.

Whole numbers one apart, a cent on a level of a million and a rate between 1.500 and 1.501
still count as different.

`measure::scale_reliability` decides from the stored ratings whether the total of the
scale varies. Ratings in tenths that always add up to the same total could give an
alpha near -1e30, and now return `NotIdentified`. The alpha of a total that hardly
varies keeps its digits. Ordinary ratings give the same answers as before.

`measure::scale_reliability` gives no omega where rounding would choose between two answers. The order of the
respondents chose one of them: five respondents had an omega of 0.23 or 0.47. It also gives none where a communality
reaches 1 to within `1e-6`: two identical items had none or an omega of 1. This happens with very few respondents.
The other omegas can change in the last digits. The function takes longer.

The clustered standard error of the intercept in `pooled_ols` and `random_effects`
was wrong for predictors that move almost together, such as a price without and with
tax: off by 3 percent at a correlation of 0.99999995 in one test, and by any amount
above that. For such predictors the standard errors of all three estimators now come
from cross-products and an inverse with about 32 digits. In a perfect fit a coefficient
that is zero but for rounding is now exactly zero, with a t-statistic of zero.

`driver::driver_regression` and the price regressions `linear_demand_fit`,
`constant_elasticity_fit` and `cross_price_elasticity` in `pricing` could compare one
rounding with another when the outcome follows the predictors almost exactly, such as
sales that are a tenth of the visits. A predictor without any share in the outcome then
had a p-value that rounding decided, on either side of 0.05: on the wrong one in 28 of 325 tests of
`driver_regression`. Nearly perfect fits are worked out again with about 32
digits. An exact power law over a narrow price range now gives zero standard
errors. In a perfect fit, a zero estimate has a p-value of 1.

`driver_regression`, `linear_demand_fit` and the panel estimators check a
perfect fit against the stored observations. A small slope can no longer
disappear just because another row came first. If the calculation cannot
resolve a nonzero value, it can return `InsufficientPrecision`.

`reach::fit_huff` and `reach::fit_mci` now give zero standard errors when the
shares fit the model to the precision of the logarithms. A change of one
spacing in a stored share can leave a real residual.

`allocation::calibrate_adbudg_least_squares` and `calibrate_hill_least_squares` refuse a curve whose best floor or
ceiling lies at the edge of the search, also where the search stops before the edge because the fit no longer
changes. The same four points could give a ceiling far above the sales, or be refused, by their order. Both
functions, and ADBUDG most of all, refuse more often than in 0.4.1. Without an observation at zero effort the floor of
an ADBUDG curve often lies far below the data and cannot be known. An observation at or near zero effort usually
settles it, and one at a much higher effort settles a ceiling far above the data. If there is no response without
effort, `calibrate_hill_least_squares` has a floor of zero.

`hausman_test` refuses with `NotIdentified` where the two covariances
are equal on paper, as with a week number that all entities share. The order of the
rows used to decide whether it answered with a p-value of 1.

A result with an infinite number can be read back from JSON. JSON has no infinity, and
`serde_json` wrote `null`. The number is now saved as `f64::MAX`, with its sign, and
read back as infinite. This concerns `allocation::AllocationResult::marginal_returns`
and the t-statistics of `panel`, `driver` and the price regressions in `pricing`.

`networks::louvain` keeps what rounding takes from its sums of edge weights and
modularity. On large networks, and on a star of 20,000 nodes, it could stop with
"Louvain arithmetic lost modularity during contraction or local moves". Those
networks no longer stop there. Some get an answer, and others still reach the limit
on passes and return `WorkLimit`. The modularity that `louvain`, `greedy` and
`networks::modularity` report can change in the last digits, on large networks from
the 11th decimal, and a tie in `louvain` can fall the other way. The
`normalized_weight` of each level of `louvain` is now an exact total, which can
change its last digits.

Three types no longer answer from damaged data. If the list that they read does not fit the number of items or states,
`get`, `common_count` and `row` of `recommend::ItemSimilarityMatrix` and `get` and `row` of `markov::TransitionMatrix`
return `None`. They could return the value of another cell. `conjoint::ConjointFit::pooled_utility` returns
`InvalidInput` if a part-worth is missing. It could use the one of the next level. Both it and
`conjoint::RespondentPartWorths::utility` return `InvalidInput` if any part-worth is not a finite number. They looked
only at the levels of the profile.

`clv_prep::prepare_sbg_cohort` and `prepare_sbg_cohort_matrix` count a renewal only when service
went on after the renewal day. `Subscription::end_day` is the first day without service. A
contract for days 0 to 29 that was not renewed, with `end_day` 30, counted as renewed once, so
that every lifetime was one period too long: of 100 such customers, 20 of whom leave after one
period and 20 after two, the table was `[100, 100, 80, 60]` and is now `[100, 80, 60, 60]`. If you store the
last day with service, add one. For contracts of whole periods longer than a day the table is
the same without it. With a period of one day it is one renewal short.

Both functions also count periods that are not a whole number of days as on paper. 33 days gave 29
completed periods of 1.1 days instead of 30, because the quotient rounds down, and the last column
of the table was missing.

`average_retention_cost` of `customer_equity::ProspectEvaluation` and
`customer_equity::RetentionOptimum` is the retention spend itself when that spend is paid
only for customers who renew (`RetentionCostTiming::IncurredOnRetained`). It was divided by the
retention rate once more: 20 where 10 is paid, at a rate of one half.
`average_cost_ratio` was too low by the same factor. Spends, customer
equity and the results for `IncurredBeforeRenewal` are unchanged.

The text of two fields of `bundling::BundlingEvaluation` named the conditions of Adams and
Yellen (1976) the wrong way round. `excluded_positive_surplus_weight`
counts buyers who break their Inclusion condition, and `inefficient_inclusion_weight` buyers who
break Exclusion. Each counts only a part of them, as the text now says. The numbers are
unchanged.

### Choices between large amounts with small differences

`decision::prior_analysis`, `evpi`, `evsi` and `binomial_evsi` choose by
exact sums of the probabilities times the payoffs. They used plain sums, where the rounding over
many states could hide a small difference between two actions. With 32,768 equally likely states, one
action at 9,000,000,000 in each and another that earns 0.01 more in the second half of them, 0.4.1 chose the first
and gave an EVPI of 0.005. It now chooses the second, and the EVPI is 0. In
a case with 262,144 states `optimal_test_sample_size` said to pay for one sample that could change nothing. It now adds
with about 32 digits, and exactly where the rounding could change which action is better. The order of the
states no longer matters, except for the last digits of that search. The action with the largest expected
payoff has the smallest `expected_opportunity_losses` up to rounding, and `evpi` is its loss. `evsi` is 0 when the
prior choice is best after every signal.

Probabilities that miss 1 within the tolerance count as shares of their total: the priors, and each row of a
likelihood matrix by itself, in `bayes_update` too. So the prior payoff, EVPI, EVSI and the results after each signal
fit each other, and a test with the same row for every state is worth exactly 0. The search divides
the binomial probabilities by their total, as `binomial_evsi` does. The probability of each signal, the distribution of
the states after it and the payoff after it come from one exact sum. With hundreds of thousands of states the
probabilities could miss the other numbers in the eleventh digit. A signal with a probability below 1e-250 adds
nothing to `evsi`.

`markov::customer_equity` and `customer_equity_markov` divide a `CohortValue::StateDistribution` by its exact total in
the same way. Where it misses 1, `per_customer_clv`, the totals and the elasticities change by as much as it misses, and
by more where a customer is worth hardly more than the acquisition cost. The value of a distribution, the totals over
the cohorts and the sum in the retention elasticity are now exact sums, rounded once. With hundreds of thousands of
cohorts and little equity left, the gross value less the acquisition cost missed the equity by more than 10 millionths
of it, and the retention elasticity could miss by as much.

The last digits of these outputs can change: `expected_payoffs`, `expected_opportunity_losses`,
`optimal_expected_payoff`, `expected_value_with_perfect_info`, `evpi`, `prior_expected_payoff`,
`expected_value_with_sample_info`, `evsi`, `engs`, `information_efficiency`,
`posterior_expected_payoff_by_signal`, `signal_probabilities` and `posteriors`. Where two actions or two sample sizes
were closer than the old rounding, `optimal_action`, `prior_optimal_action`, `optimal_action_by_signal` and
`optimal_sample_size` can change too.

`clustering::standardize` and `profile_clusters` measure from the exact mean of a
feature. `StandardizedData::transform` measures from that mean rounded to a double, and now says how far its scores can
be from those of `standardize`. The mean was a plain sum divided by the number of rows.
For 262,144 rows of 1000 and as many of 1000.002 the scores were -0.999987 and 1.000013 instead of -1 and 1. For 512
rows of 1,000,000 and 523,776 of 1,000,001.1 the score of the many was 0.03154 instead of 0.03127. The last digits of
`means`, `std_devs`, `data`, `overall_means`, `overall_std_devs`, `feature_means` and `standardized_diffs` can change.

`clustering::kmeans` sums each coordinate exactly before taking its mean.
A constant feature could move rows to the other cluster. In a file of 90,000 prices of 10,
200 of 10.01 and 2,000 of 10.03, adding a column of 9,000,000,000.03 could move all 200 middle prices.
The fit also adds the squared distances exactly before comparing starts. Centroids, inertia,
labels, the winning start, iteration count, convergence and silhouette can change.
`mean_silhouette` adds the signed scores exactly before taking their mean.

`bass::fit` adds scaled sales exactly and measures their variation before scaling.
On nearly flat sales, rounding in the total could distort `r_squared`. The fitted
parameters, fitted sales, standard errors, `sse`, `rmse` and convergence can also change.

`allocation::optimize_profit` and `optimize_fixed_budget` sum the stored costs, gross margins
and net profits exactly before rounding each total. The budget check also sums the minimum
costs this way. When the search spends too much, the plan now reduces effort to fit the budget.
This can change the efforts and every result calculated from them. If the minimum costs alone
reach the budget within rounding, the reported cost stops at the budget.

`conjoint::fit_conjoint` keeps small terms when averaging ratings and pooling coefficients.
It also keeps them in the sums for R². Intercepts, part-worths, predictions, importances and
individual and pooled R² can change. `simulate_shares` and `optimize_product` sum respondent
weights and weighted probabilities exactly. `optimize_product` also sums margin components
exactly. Shares, expected contributions and the order of designs can change.
`source_of_volume` keeps small losses when other losses and gains cancel in `total_cannibalized_share`.

`networks::Graph::total_weight` and `degrees` round each sum once. The total used to normalize
edge weights for `modularity`, `greedy` and `louvain` keeps its low part. Scores can change
in their last digits and a close choice of communities can change.

`targeting::rfm_cell_response` adds the stored profits of recommended segments exactly
before rounding `recommended_total_profit`.

### Repeated rows

Adding the same terms thousands of times can round the same way at every step.
These calculations now keep the rounding remainders.

- In `pricing`, the slopes, intercepts, R², standard errors and tests from `linear_demand_fit`,
  `constant_elasticity_fit` and `cross_price_elasticity` can change. So can prices based on a fit.
- In `allocation`, `optimize_fixed_budget` checks trial costs against the budget and compares
  finished plans before rounding the sums. Many fixed costs could hide the money left for
  another channel. The Hill and ADBUDG least-squares fits also keep more digits in trial scores.
- `measure::scale_reliability` can give different variances, correlations and raw and standardized
  alpha, including alpha after dropping an item. The difference is easiest to see near zero.
- `tracking::kish_summary` computes `weight_cv` from the spread of the positive survey
  weights. It could return zero for nearly equal weights. The design effect and effective
  sample size are unchanged.
- In `experiment`, a different order of the same observations now gives a difference of zero
  in `welch_t_test`. The two one-way ANOVAs, `cuped_test`, `lin_ancova_test` and
  `sample_ratio_mismatch` can change in their estimates, statistics and tests. The check for
  zero variation in `difference_in_differences` keeps more digits too.
- R² and uncertainty can change in the panel fits. The map in `positioning::perceptual_map`
  and the checks for a perfect fit in `reach::fit_mci` and `geo_experiment::time_based_regression`
  also keep more digits. In `bass::fit` this includes the search itself.
- `bundling::evaluate_bundling` and the menus returned by the searches use each buyer's original
  values and costs for total welfare, first-best welfare and deadweight loss. Equal gains give zero
  loss even when the buyer gets a different combination. Subtracting rounded totals could show a loss.
  A close choice of starting
  centers in `clustering::kmeans` or of a spending boundary in
  `targeting::fractional_uplift_allocation` can change too.

Some customer models still use plain sums for log likelihoods. Logistic fits use them
for column means and scales. In tests with up to 200,000 customers, keeping the remainders
changed each estimate by less than one thousandth of its standard error.

The paired calculation of `clustering::silhouette_samples` still uses plain sums of distances
when the means differ by more than one part in 10,000 of the larger one. Nearer than that,
it recomputes the means with rounding remainders. `ets::filter` rounds its level at every
step so a saved state can restart the calculation.
The crate page explains when to subtract a common level under "Large amounts with small differences".

`targeting::CartTree::predict_probability` now says that it checks only the nodes on the way of a row
to its leaf. It said that it refuses every malformed tree. `markov::TransitionMatrix` now says that its methods
read a deserialized matrix without checking it again, apart from `validate`. The code of both is the same.

### Logistic regression without an intercept

Without a first column of ones, `logistic::fit` tested against a model with an intercept, which the
fitted model does not contain, and counted one column too few. `null_log_likelihood`, `lr_statistic`,
`lr_df` and `lr_p_value` now compare with all coefficients at zero and count every column, as
`fit_firth` does. Two columns for two groups gave p = 0.028 where 0.089 is right. This changes
nothing for fits with an intercept, which is what `logistic::prepare` makes.

### Long files that a few rows decide

A regression adds up the products of two columns over all rows. When a hundred thousand rows are the same, a few others
can decide the answer, and in 0.4.1 the rounding of the long sums could hide them. The products are now added with about
32 digits in `pooled_ols`, `fixed_effects`, `random_effects` and `hausman_test_panel` of `panel`, in
`measure::scale_reliability`, `factor_adequacy` and `exploratory_factor_analysis`, in `driver::johnson_relative_weights`
and `shapley_r_squared`, in `pricing::cross_price_elasticity`, and in `logistic::fit`, `fit_firth` and
`firth_profile_lr`. The answers below come from the first two files in `tests/long_runs_05.rs` of the repository. They
have 141,009 and 147,006 rows, of which all but nine and six are in runs of equal rows. The expected values were
worked out with 60 digits.

| Function | Number | 0.4.1 | 0.5.0 and expected |
|---|---|---|---|
| `pooled_ols`, `random_effects` | clustered standard error of the intercept | 0 | 0.0001112 |
| `fixed_effects` | third slope | 0.007582 | 0.007604 |
| `hausman_test_panel` | statistic, in the second file | 0.2300 | 1.3342 |
| `factor_adequacy` | adequacy of the second item | 0.71194 | 0.71165 |
| `logistic::fit` | standard error of the first slope | 0.04204 | 0.04221 |

A cross-price elasticity could lose digits in the same way. For ordinary files the last digits change.

The likelihood-ratio statistics of `logistic::fit`, `fit_firth` and `firth_profile_lr` were differences between two long
sums. They now add up what each row gains. Take one group of 240,000 customers of whom 120,000 bought, and another of
240,001 with 120,001. The statistic of `firth_profile_lr` is 0.00000208331. In 0.4.1 it was 0 or 0.0000035483, by the
order of the rows, and the profile standard error was 0.0044 instead of 0.0058. A coefficient that moves no row has a
statistic of 0, a p-value of 1 and no profile standard error.

These functions take longer. On 200,000 rows with 11 predictors and an intercept, `logistic::fit` took about
0.6 seconds instead of 0.3, `fit_firth` 3.2 instead of 0.3, and the three panel fits together 1.1 instead of 0.3.

The critical value in `tracking::weighted_mean` changes too, by less than one part in 10 million at levels from 1% to
99.9%.

### A small budget goes to the channel that pays

`allocation::optimize_fixed_budget` could give nothing to an S-shaped channel that pays only above a
certain effort, and give it everything when the same amounts came in cents. Spending the whole
budget means an effort of `budget / unit_cost`, whose cost can round to the next number above the
budget. Such a plan was thrown away. The solver now reduces effort if needed and checks
the cost again. The reported `total_cost` is capped at the budget.

`allocation::calibrate_hill_least_squares` refuses with `NotIdentified` when only two different efforts lie above
zero, next to rows at zero. They fit a ceiling of 100 and one of 9,372 equally well, and an answer came anyway. Fewer
than three rows, or three rows at only two different efforts, are still refused with `InvalidInput`. The module now
says how many efforts each curve needs.

### Firth's logistic regression next to a far value

`logistic::fit_firth` and `firth_profile_lr` could stop at a local maximum and report it. One
visitor with 51 visits among 40 with none or two was enough: the penalized log likelihood was -23.25
where -11.64 exists, and the p-value 0.21 where it is below 0.00001. A far row makes several maxima
possible: one where it is almost certain and the other rows decide, and others where it is not. The
search now starts from each such case for up to five far rows, checks that it ended on a maximum,
and keeps the best one. The rows of a rare dummy hide a better maximum in the same way, so the search
also takes the best maxima it found and changes the part of one such row at a time, for up to three rounds. It can
still miss a better maximum. Fits that were at the best maximum keep their numbers but for rounding, unless another
one is equally high. They take longer, most of all with far rows.
`firth_profile_lr` refuses with `SearchFailed` when it finds more than the fit it is given has.

### The Hausman test on one scale

`panel::hausman_test` and `hausman_test_panel` put the residual variance of fixed effects into both
covariances. Each had its own, so their difference was often no covariance: the test refused, or rejected
too often. Statistics, p-values and `diff_covariance` change. Four stores over
nine weeks that were refused now give p = 0.038.

A predictor with the same mean in every entity, such as a campaign that all stores ran in the
same weeks, no longer counts as a degree of freedom in `hausman_test_panel`. With such a campaign the test
refused about a third of simulated panels and rejected in none of the others, whatever the number of stores.
`hausman_test` sees only the two fits and refuses there.

### Overlap between weighted waves

The text of `tracking::compare_waves_proportion`, `compare_waves_mean` and `compare_nps_waves` gave a
wrong formula for `overlap_fraction` with survey weights. It is the sum of the products of the two
weights of everybody who is in both waves, divided by `sqrt(sum(w1^2) * sum(w2^2))`. The count of
people that the old text used can say 0.96 where 0.24 is right, and then far too many changes look
real. Without weights nothing changes. The functions are the same: check the number you give them.

### How far to trust an answer

The page of the crate has four new sections. "How far to trust a small sample" and "Rows that belong together" give
measured shares of intervals and p-values that miss the truth, by function and by number of rows, and "Many tests at
once" names the corrections. "A method that picks always picks something" shows what groups, prices and designs come
out of data without any. The functions concerned link there. The shares are drawn again in `tests/small_samples_05.rs`
and `tests/error_rates_05.rs` of the repository.

### Faster customer models

No answer changes in this section, except as said for the last item.

- The new cargo feature `parallel`, off by default, lets the fits of
  `bgnbd`, `pareto_nbd`, `bgbb`, `bgcnbdk`, `bgnbd_complaints`,
  `exponential_gamma` and `gamma_gamma`, and the purchase forecasts of
  `bgnbd_complaints`, use several processor cores. In the tests, teams of two, three
  and eight threads gave the same results and refusals as one thread. How much faster a fit gets
  depends on the data and the machine. Small fits stay on one core.
- `bgnbd_complaints::fit` and `bgnbd_complaints::fit_mbgnbd` work out the
  gamma functions once for customers with the same counts, also without the
  feature. This can make an evaluation of the likelihood faster when many
  customers share their counts.
- `bgnbd_complaints::expected_purchases`, `discounted_expected_purchases`
  and `predict` are much faster over long horizons, such as 1,000 weeks. An
  average that was worked out hundreds of thousands of times now comes from a
  table made for each call. The table's interpolation error is bounded by 3 parts in
  100 quadrillion, and what the table cannot hold to that is worked out one
  by one. The changes in the answers are listed under "Changes to existing
  answers".

### New in 0.5.0

Twelve modules are new, and `experiment`, `funnel`, `pricing`,
`recommend`, `targeting` and `tracking` have new functions. With the feature
`serde`, the result types and many of the input types derive `Serialize` and
`Deserialize`. An input struct that borrows its data derives neither. Results
such as `pricing::LinearCrossDemandFit`, `discrete_choice::ConditionalLogitFit`,
`stockout::AvailabilityMnlFit` and `funnel::CompetingRisksResult` check their
fields before they answer a question, and their pages say which. The
`MAX_*` constants are size and work limits. A calculation above one returns
`ErrorKind::WorkLimit`. A requested itemset length above
`recommend::MAX_APRIORI_ITEMSET_LEN` returns `ErrorKind::InvalidInput`.
`changepoint::PeltResult::mean_jumps` only reads the segments and has no limit.

- **`marketing::experiment`**:
  - Added `experiment::incremental_roas`, `experiment::IncrementalRoasInput`, `experiment::OutcomeMargin`, `experiment::IncrementalRoas`, and `experiment::MAX_IROAS_OBSERVATIONS`, computing empirical incremental return on ad spend (`iROAS`) as the treatment-minus-control mean outcome difference divided by mean spend difference with named control/treatment fields, explicit `OutcomeMargin` (`GrossMarginFraction` vs `UnitContribution`) for margin-adjusted contribution `iROAS`, and `break_even_margin` (Chen and Au 2022, eq. 1.3), refusing zero incremental spend with `NotIdentified`.
  - Added `experiment::switchback_zero_carryover`, `experiment::SwitchbackInput`, `experiment::SwitchbackArm`, `experiment::SwitchbackResult`, and `experiment::MAX_SWITCHBACK_BLOCKS` for zero-carryover Bernoulli switchback experiments (`assignment_probability` in `(0, 1)`, arbitrary unequal splits with at least one treated and one control block), computing the Horvitz-Thompson effect (eq. 4) and conservative randomization `variance` and `standard_error` (derived here for zero carryover with the inequality in Appendix EC.4.3), with neither when every outcome is zero, while refusing non-zero carryover orders (Bojinov, Simchi-Levi, and Zhao 2023).
  - Added `experiment::lee_bounds`, `experiment::LeeBoundsInput`, `experiment::TrimmedArm`, `experiment::LeeBoundsResult`, and `experiment::MAX_LEE_BOUNDS_OBSERVATIONS` for bounds under selective response with named control/treatment fields, `trimmed_share`, tail trimming cutoffs, naive arm means, and bound width (Lee 2008 working paper; the documentation notes Semenova's 2025 retained-share convention) with deterministic equal-weight fractional tie splitting.
  - Added `experiment::callaway_santanna_att` (`StaggeredObservation`, `StaggeredControlGroup`, `GroupTimeAtt`, `CohortAggregateAtt`, `EventTimeAtt`, `CalendarTimeAtt`, `CallawaySantAnnaResult`) and `experiment::sun_abraham_event_study` (`SunAbrahamControl`, `SunAbrahamCohortEffect`, `SunAbrahamEventTimeEffect`, `SunAbrahamResult`), with the limits `experiment::MAX_STAGGERED_OBSERVATIONS`, `experiment::MAX_STAGGERED_CELLS` and `experiment::MAX_STAGGERED_CELL_WORK`, for staggered-adoption balanced panels using harmonized `event_time` indexing, giving no standard error where neither arm of a cell varies, and refusing unbalanced panels, period gaps, and always-treated or missing-control cohorts (Callaway and Sant'Anna 2021; Sun and Abraham 2021).
- **`marketing::funnel`**:
  - Added `funnel::competing_risks_cif`, `funnel::CompetingRisksInput`, `funnel::CompetingRiskObs`, `funnel::CompetingRiskStep`, `funnel::CompetingRisksResult`, `funnel::MAX_COMPETING_CAUSES`, and `funnel::MAX_COMPETING_RISK_CELLS` implementing the nonparametric Aalen-Johansen product-integral cumulative incidence function (with per-step `total_hazard` and `total_cif`) for multi-cause right-censored competing risks (Aalen and Johansen 1977 Copenhagen IMS Preprint No. 6).
- **`marketing::risk`**:
  - Added `risk` with `risk::cvar`, `risk::weighted_cvar`, `risk::weighted_exceedance_curve`, `risk::CvarInput`, `risk::WeightedCvarInput`, `risk::WeightedExceedanceInput`, `risk::CvarResult`, `risk::ExceedancePoint`, and `risk::MAX_SCENARIOS` implementing Value-at-Risk (`VaR_beta`), Conditional Value-at-Risk (`CVaR_beta`), tail-severity diagnostics (`tail_excess`, `tail_severity_ratio`, `flat_minimizer_width`), and weighted empirical exceedance curves, with tied losses split at the quantile and `BelowNormal`/`OutOfRange` checks (Rockafellar and Uryasev 2000).
- **`marketing::sensitivity`**:
  - Added `sensitivity` with `sensitivity::e_value_risk_ratio`, `sensitivity::e_value_risk_ratio_ci`, `sensitivity::confounding_bias_factor`, `sensitivity::e_value_contour`, `sensitivity::e_value_contour_curve`, `sensitivity::EValueCiInput`, `sensitivity::EValueContourCurveInput`, `sensitivity::EValuePoint`, `sensitivity::EValueResult`, `sensitivity::EValueContourPoint`, `sensitivity::EValueContour`, and `sensitivity::MAX_CONTOUR_POINTS` for point-estimate and confidence-limit-nearest-one E-values and full `(RR_EU, RR_UD)` bias-factor contour curves covering both harmful (`RR >= 1`) and protective (`0 < RR < 1`) risk ratios (Ding and VanderWeele 2016; VanderWeele and Ding 2017).
- **`marketing::costing`**:
  - Added `costing` with `costing::tdabc_pool`, `costing::TdabcPoolInput`, `costing::TdabcCase`, `costing::TdabcCaseResult`, `costing::TdabcPoolResult`, and `costing::MAX_TDABC_OPERATIONS` implementing Time-Driven Activity-Based Costing (capacity cost rate, linear driver time equations, per-case cost, per-driver and base time/cost attributions, and unused capacity reporting; Kaplan and Anderson 2003 HBS WP #04-045).
- **`marketing::tracking`**:
  - Added `tracking::ppi_mean`, `tracking::PpiMeanInput`, `tracking::PpiMeanResult`, and `tracking::MAX_PPI_OBSERVATIONS` implementing prediction-powered inference (equivalent to the survey-sampling difference estimator) with `1 / n` and `1 / N` empirical variance normal intervals and variance-share decomposition, and without error and interval when the predictions miss every checked row by the same amount, or by amounts within a billionth of the largest number they come from (Angelopoulos et al. 2023, Algorithm 1).
- **`marketing::price_index`**:
  - Added `price_index` with `price_index::bilateral_indexes`, `price_index::PeriodObservation`, `price_index::MatchedProduct`, `price_index::BilateralIndexes`, and `price_index::MAX_PRICE_INDEX_PRODUCTS` computing matched-assortment Laspeyres, Paasche, and Fisher price and volume indexes alongside entrant/exit turnover (SNA 2008, Ch. 15, eqs. 1–4 and 8).
- **`marketing::conformal`**:
  - Added `conformal` with `conformal::aci_step`, `conformal::aci_trajectory`, `conformal::AciStepInput`, `conformal::AciTrajectoryInput`, `conformal::AciRegime` (with `AciRegime::from_alpha`), `conformal::AciStepResult`, `conformal::AciTrajectory`, and `conformal::MAX_ACI_STEPS` implementing Adaptive Conformal Inference updates without clamping alongside regime counts and the Proposition 4.1 long-run miscoverage bound, which is `None` when the supplied hits and misses contradict the coverage rule at levels at or below 0 or at or above 1 (Gibbs and Candès 2021).
  - Added `conformal::split_conformal_interval`, `conformal::cqr_interval`, `conformal::SplitConformalInput`, `conformal::CqrInput`, `conformal::SplitConformalInterval`, `conformal::CqrInterval`, and `conformal::MAX_CONFORMAL_SAMPLES` implementing split conformal and Conformalized Quantile Regression intervals from the rank `ceil((n + 1)(1 - alpha))`, with a refusal when the rank exceeds `n` (Romano, Patterson, and Candès 2019, eqs. 7–11; Lei et al. 2018). A value whose score ties with the one at the rank lies inside, so an end can lie beyond the result on paper by rounding alone.
- **`marketing::recommend`**:
  - Added `recommend::ips_ranking_evaluation`, `recommend::IpsRankingInput`, `recommend::LoggedRankingObservation`, `recommend::QueryIpsLoss`, and `recommend::IpsRankingEvaluation` for inverse-propensity ranking risk estimation under position bias with `NotIdentified` on a zero propensity, optional propensity floor clipping (`propensity_clip_floor`), naive-loss baseline, position-bias gap, per-query losses and a standard error, which is absent for a single query and for queries that all lose the same (Joachims, Swaminathan, and Schnabel 2017, Sec. 5.1 eq. (5) and Sec. 7.2; Strehl et al. 2010, Sec. 2 eq. (2)).
  - Added `recommend::mine_itemset_rules`, `recommend::AprioriConfig`, `recommend::FrequentItemset`, `recommend::MultiItemRule`, `recommend::AprioriResult`, `recommend::MAX_APRIORI_ITEMSET_LEN`, `recommend::MAX_APRIORI_CANDIDATES`, `recommend::MAX_APRIORI_WORK`, `recommend::MAX_APRIORI_RULES`, and `recommend::DEFAULT_MAX_FREQUENT_ITEMSETS` for level-wise Apriori discovery of frequent itemsets of up to 16 items, and association rules from sets of two or more items (Agrawal and Srikant 1994).
- **`marketing::geo_experiment`**:
  - Added `geo_experiment::time_based_regression`, `geo_experiment::TimeBasedRegressionInput`, `geo_experiment::TimeBasedRegressionResult`, `geo_experiment::TbrPointwisePrediction`, `geo_experiment::TbrCumulativeStep`, and `geo_experiment::MAX_TBR_PERIODS` implementing Time-Based Regression (`TBR`) pre-post counterfactual cumulative lift, pre-period fitted values and residuals, pointwise and cumulative predictive trajectories, Student-t predictive intervals, posterior probability of positive lift, and fixed-spend `iROAS`, without scales, intervals and probabilities after a perfect fit of the pre-period (Kerman, Wang, and Vaver 2017, eqs. 1–9, 12).
- **`marketing::reconciliation`**:
  - Added `reconciliation::reconcile_forecasts`, `reconciliation::ReconciliationInput`, `reconciliation::ReconciliationMethod`, `reconciliation::ReconciliationResult`, `reconciliation::MAX_RECONCILIATION_SERIES`, and `reconciliation::MAX_RECONCILIATION_RESIDUAL_OPS` implementing coherent hierarchical and grouped forecast reconciliation (with per-series `adjustments` and pre/post coherence residuals) under `OLS`, structural `WLS`, variance `WLS`, supplied-covariance `MinT`, sample `MinT`, and Schäfer-Strimmer diagonal correlation-shrinkage `MinT` (Hyndman et al. 2011; Wickramasuriya, Athanasopoulos, and Hyndman 2019; Schäfer and Strimmer 2005).
- **`marketing::changepoint`**:
  - Added `changepoint::pelt_segment`, `changepoint::sic_penalty`, `changepoint::PeltInput`, `changepoint::SicPenaltyInput`, `changepoint::PeltCost`, `changepoint::PeltSegment`, `changepoint::PeltMeanJump`, `changepoint::PeltResult` (with `series_len`, `fitted_means`, `residuals`, `rms_residual`, `mean_jumps`), `changepoint::MAX_CHANGEPOINT_LEN`, and `changepoint::MAX_PELT_EVALUATIONS` implementing multiple changepoint segmentation via Pruned Exact Linear Time (`PELT`) under quadratic mean-shift and Gaussian mean-variance likelihood costs, with pruning delayed to respect `min_segment_len` (Killick, Fearnhead, and Eckley 2012). `sic_penalty` takes the parameters that one more changepoint adds, its position included: 2 for a change in mean and 3 for a change in mean and variance. Bounds on the segment costs settle most comparisons, so a noisy series of 20,000 values without a changepoint is answered. So is a constant series of that length under the quadratic mean-shift cost.
- **`marketing::pricing`**:
  - Added `pricing::linear_cross_demand_fit`, `pricing::bertrand_linear_equilibrium`, `pricing::bertrand_implied_marginal_costs`, `pricing::CrossDemandInput`, `pricing::BertrandEquilibriumInput`, `pricing::BertrandImpliedCostsInput`, `pricing::LinearCrossDemandFit`, `pricing::BertrandEquilibrium`, `pricing::BertrandImpliedCosts`, `pricing::MAX_PORTFOLIO_PRODUCTS`, and `pricing::MAX_PORTFOLIO_GRAM_OPS` for multi-product linear cross-demand OLS (without standard errors, t-statistics and p-values for a product that the line fits perfectly, and for prices or quantities whose range is a billionth of their size or less), ownership-adjusted Bertrand-Nash equilibrium prices, Lerner indices, revenues, implied intercepts/profits, and implied marginal cost recovery (Conlon and Gortmaker 2020, eqs. 5–6).
  - Added `pricing::fit_bid_response`, `pricing::optimal_bid_price`, `pricing::evaluate_bid_grid`, `pricing::BidResponseFitInput`, `pricing::BidQuote`, `pricing::BidDeal`, `pricing::OptimalBidInput`, `pricing::BidGridInput`, `pricing::BidResponseFit` (with `predict_win_probabilities`), `pricing::OptimalBid`, `pricing::BidGridPoint`, `pricing::MAX_BID_QUOTES`, and `pricing::MAX_BID_GRID_POINTS` for B2B logistic bid-response estimation (with the separation screening of `logistic`) and the profit-maximizing quote under the fitted curve by Lambert W inversion (Agrawal and Ferguson 2007, Sec. 3.1–3.2 and 3.5). `BidResponseFit::optimal_bid` refuses a fitted price effect of at most a millionth of its standard error, which is zero as far as the search can tell.
- **`marketing::discrete_choice`**:
  - Added `discrete_choice` with `fit_conditional_logit`, `marginal_wtp`, `evaluate_price_tiers`, `ChoiceAlternative`, `ChoiceTask`, `WtpIndices`, `MarginalWtpInput`, `PriceTiersInput`, `ConditionalLogitFit` (with `predict_task_probabilities`, `lr_statistic`, `lr_p_value`), `WtpEstimate`, `TierSpec`, `TierMenuEvaluation` (with `capture_rate`, `tier_margins`, `tier_revenues`, `expected_revenue`), `MAX_CHOICE_FEATURES`, `MAX_CHOICE_ALTERNATIVES`, and `MAX_PRICE_TIERS` for McFadden (1974) individual and aggregate choice-based conjoint (CBC) conditional logit MLE, Delta-method willingness to pay, and Good/Better/Best price-tier menu evaluation. `ConditionalLogitFit::marginal_wtp` refuses a fitted price effect of at most a millionth of its standard error.
- **`marketing::assortment`**:
  - Added `assortment` with `optimize_mnl_assortment`, `mnl_assortment_profit`, `AssortmentOptimizeInput`, `AssortmentProfitInput`, `AssortmentResult` (with `product_expected_profits` and `capture_rate`), `MAX_ASSORTMENT_PRODUCTS`, and `MAX_ASSORTMENT_WORK` implementing cardinality-constrained multinomial logit shelf assortment optimization via pairwise line-intersection geometry, with ties flagged within `1e-12` relative (Rusmevichientong, Shen, and Shmoys 2010, Theorem 2.2).
- **`marketing::targeting`**:
  - Added `targeting::budgeted_uplift_knapsack`, `targeting::fractional_uplift_allocation`, `targeting::evaluate_policy_ope`, `targeting::UpliftKnapsackInput`, `targeting::FractionalUpliftInput`, `targeting::PolicyOpeInput`, `targeting::UpliftKnapsackResult`, `targeting::FractionalUpliftResult`, `targeting::OpeObservation`, `targeting::OpeResult`, `targeting::MAX_TARGETING_CANDIDATES`, and `targeting::MAX_KNAPSACK_CELLS` for 0–1 budgeted uplift selection over integer costs, stochastic fractional uplift allocation under variable costs (Luedtke and van der Laan 2016, Theorem 2 and Sec. 8), and holdout IPS / DM / Doubly Robust off-policy evaluation that refuses a propensity of zero, leaves out the IPS and DR values when no logged action matches the policy, and leaves out standard errors and intervals when the terms have no spread (Dudík, Langford, and Li 2011, eq. 1).
- **`marketing::geo_experiment`** (continued):
  - Added `geo_experiment::synthetic_control`, `geo_experiment::augmented_synthetic_control`, `geo_experiment::SyntheticControlInput`, `geo_experiment::AugmentedScmInput`, `geo_experiment::SyntheticControlResult`, `geo_experiment::AugmentedScmResult`, `geo_experiment::MAX_SYNTHETIC_DONORS`, `geo_experiment::MAX_SYNTHETIC_PERIODS`, and `geo_experiment::MAX_SYNTHETIC_WORK` implementing simplex Synthetic Control with optimal-face post-prediction uniqueness checking, pre/post trajectories, RMSE diagnostics, and HHI concentration (Abadie and Gardeazabal 2003; Abadie, Diamond, and Hainmueller 2010) and centered Ridge Augmented SCM with SCM vs augmented comparisons (Ben-Michael, Feller, and Rothstein 2021, Lemma 1 eqs. 10–14). The weights are solved in double-double arithmetic, so that small penalties and high outcome levels keep their digits. Up to 512 donors.
  - Both synthetic controls return `NotIdentified` when the tie check
    finds conflicting predictions. Later outcomes, including zeros,
    allow for rounding of `1e-13` of their magnitude plus `1e-15` of the
    largest magnitude that period among donors whose weights can change.
    For histories treated as exact and whole outcomes through `2^53` the second factor
    is `1e-27`. One rounded predictor can affect the whole panel.
    A weight below one millionth can be set aside in this check if
    rounding explains it. This can hide a change in prediction when the
    other weights shift. In a panel of whole numbers through `2^53`
    every positive weight counts. When tied mixes agree the solver
    can keep the closest mix if it cannot find the most even one.
    Long panels share the calculation across later periods and can
    return `WorkLimit` for repeated agreement checks. Both fits check
    sizes before sorting and return series in the supplied period order.
    A tied fit returns `NotIdentified` if a nonzero gap between participating
    donors is below `1e-26` of their range in the same weighted period.
  - Added `geo_experiment::synthetic_did`, `geo_experiment::sdid_weighted_contrast`, `geo_experiment::SdidInput`, `geo_experiment::SdidContrastInput`, `geo_experiment::SdidResult`, `geo_experiment::MAX_SDID_DIM`, and `geo_experiment::MAX_SDID_CELLS` implementing Synthetic Difference-in-Differences with regularized unit weights, footnote-3 uniquely regularized time weights, full treated/synthetic/shifted trajectories, dynamic post effects, unweighted DiD benchmark, and weighted two-way fixed-effects contrast (Arkhangelsky et al. 2021, Algorithm 1 eqs. 1.1 and 2.1–2.3). Both sets of weights are solved in double-double arithmetic with a bound on their error. `synthetic_did` returns `SearchFailed` when that bound is above `1e-9`. Up to 512 control units and 512 periods before treatment.
- **`marketing::stockout`**:
  - Added `stockout` with `stockout_diversion`, `fit_availability_mnl`, `fit_latent_stockout`, `StockoutDiversionInput`, `StockoutDiversion`, `AvailabilityRegime`, `AvailabilityShares`, `SingleStockoutImpact`, `AvailabilityMnlFit` (with `predict_shares`, `predict_regime_shares`, `single_stockout_impacts`), `LatentStockoutPeriod`, `LatentPeriodDemand`, `LatentStockoutFit` (with `predict_period_demand`, regime counts, observed-information standard errors, `information_condition`, and `fraction_missing_information`), `MAX_AVAILABILITY_PRODUCTS`, `MAX_AVAILABILITY_REGIMES`, `MAX_AVAILABILITY_WORK`, `MAX_LATENT_ARRIVALS`, `MAX_LATENT_PERIODS`, and `MAX_LATENT_EM_WORK` implementing empirical two-regime diversion, Type 1/2 perpetual-inventory availability MNL MLE, and Type 3 periodic-inventory latent stockout-time EM + Newton estimation, which refuses with `NotIdentified` when a share runs to zero or one or has a standard error above one (Conlon and Mortimer 2013, BC WP 799 eqs. 1–11).
  - `fit_latent_stockout` searches from five points and returns the highest peak
    of the likelihood that it finds. It refuses with `NotIdentified` when two
    separate sets of shares fit the periods about equally well (within 1.92 in
    log-likelihood) and give different answers, which happens with few periods.
- **`marketing::experiment`** (sequential A/B inference):
  - Added `experiment::optimal_normal_mixture_rho`, `experiment::msprt_normal_step`, `experiment::msprt_normal_trajectory`, `experiment::msprt_two_sample_trajectory`, `experiment::normal_mixture_confidence_sequence`, `experiment::bounded_confidence_sequence`, `experiment::OptimalRhoInput`, `experiment::MsprtNormalStepInput`, `experiment::MsprtNormalTrajectoryInput`, `experiment::MsprtTwoSampleInput`, `experiment::NormalMixtureCsInput`, `experiment::BoundedCsInput`, `experiment::MsprtStepResult`, `experiment::MsprtTrajectory`, `experiment::MsprtTrajectoryStep`, `experiment::ConfidenceSequenceResult`, `experiment::ConfidenceSequenceStep`, and `experiment::MAX_SEQUENTIAL_STEPS` implementing always-valid `mSPRT` p-values and confidence intervals (Johari et al. 2022) and time-uniform conjugate-mixture normal and bounded Hoeffding confidence sequences with Lambert-W optimal tuning (Howard et al. 2021).
- **`marketing::forecast_accuracy`**:
  - Added `forecast_accuracy` with `forecast_accuracy`, `rolling_seasonal_naive_comparison`, `ForecastAccuracyInput`, `RollingComparisonInput`, `ForecastAccuracy`, `RollingComparison` (with `step_origins` and `seasonal_naive_forecasts`), and `MAX_FORECAST_POINTS` implementing scale-dependent (`ME`, `MAE`, `MSE`, `RMSE`, `MdAE`), percentage (`MAPE`), relative (`RelMAE`, `RelRMSE`, percent better), and scaled (`MASE`, `RMSSE`, `MdASE`) accuracy measures together with a rolling-origin seasonal naive comparison that uses no value after each origin (Hyndman and Koehler 2006).
- **`marketing::tracking`** (randomized response):
  - Added `tracking::randomized_response_prevalence`, `tracking::randomized_response_power`, `tracking::RandomizedResponseInput`, `tracking::RandomizedResponsePowerInput`, `tracking::RandomizedResponseDesign`, and `tracking::RandomizedResponseResult` implementing prevalence MLE/MoM estimation, Fisher information, `standard_error`, unconstrained and `[0, 1]`-constrained Wilson-mapped confidence intervals (`confidence_level`; the constrained interval is `None` when the mapped interval lies outside `(0, 1)`), and one-sided power analysis across mirrored, forced, disguised, and unrelated-question randomized response designs (Blair, Imai, and Zhou 2015).
- **Common to the new functions**:
  - Functions with several arguments of the same type take a named input struct (`*Input`, `BidQuote`, `BidDeal`, `WtpIndices`) or an enum such as `OutcomeMargin`, so that the call shows which value is which. Positional arguments to these do not compile. The one exception is `sensitivity::confounding_bias_factor`, whose two arguments can change places without changing the answer. Common slips, such as a percentage where a fraction is expected, are refused with a message that names the likely mistake.
  - Most sums whose terms can cancel keep the low-order part of each addition.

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
  These are the Regular segment estimates to three decimals in Fader and Hardie (2007),
  [“How to Project Customer Retention”](https://doi.org/10.1002/dir.20074), *Journal of Interactive Marketing*
  21(1), 76–90, p. 9 of the [May 2006 working paper](https://www.brucehardie.com/papers/021/sbg_2006-05-30.pdf#page=11).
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
  In a comparison of 50,237 calls of each function on synthetic inputs, 3,228
  `log_likelihood` and 5,930 `predict` calls kept the bits of 0.3.0. The other
  answers changed, mostly in the last digits. They match a separate 106-bit
  calculation, and 80-digit `mpmath` within one unit in the last place where
  the two were compared.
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
    history having `x >= 3` or (`x == 2` and `tx < T`), the likelihood depends on
    `a` and `b` at most through `a / b` and the fit reports `FitStatus::NotIdentified`
    (`converged() == false`, no covariance, checked forecast refuses). Otherwise the fit fits nine limit models (`PurchaseRates::{Gamma, Common}` paired with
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
    20261124), after the second search 1,971 are `InteriorMaximum` (including all 77 bases previously
    missed against the 192-Halton multi-start 50-digit oracle, leaving 0 of 20,000 small bases and
    0 of 35 large bases missed against that oracle), 17,538 are `AtModelLimit` and 491 are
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
