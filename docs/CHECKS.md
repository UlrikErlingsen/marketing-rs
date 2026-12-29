# Checks on marketing

Use the [rule index](RULES.md) to find a public function or inherent method,
the rule it exercises, the number of cases completed by its test and the
command to replay that test. The entries include constructors and accessors.
Every public function and inherent method of this version has an entry.
Shared checks cover several methods together. For example, preparing a
history and converting it two ways checks the agreement of both routes.

The [source list](SOURCES.md) distinguishes citations from works consulted.
The tables below record the published sources and outside comparisons for
the 0.4.0 additions, and the answer keys and outside comparisons for the
0.5.0 additions. A generated check can catch a change in a convention
even when no outside implementation uses that convention. Agreement between
two routes in this crate does not establish independent agreement.

## Reproducing the rules

```sh
cargo test --locked --test generated -- --nocapture
MARKETING_DEEP=1 cargo test --locked --test generated -- --nocapture
python3 tests/rules/record.py
```

The first command runs the same rules included in ordinary tests. The
second raises the sample sizes, up to 200,000 for inexpensive checks.
Fits and numerical integrations use smaller samples. The third builds the
rustdoc inventory with default features and with `serde`, checks it against
the registered paths, executes the ordinary tests and compares their
counts and descriptions with the index. Every public path must have a rule
or stand in `tests/rules/not_covered.txt`, and never both. With `--complete`
it also fails while that list names a path. It requires Python 3 and runs
from the repository root. It checks registration and execution. Review
the assertions to judge what the test establishes.

Each `RULE` line counts completed cases of one test, including those
that expect an error. An order counts once even when checked through
several functions. Do not add together repeated entries for shared tests.
The exhaustive checks visit every permutation of the five refund lines
for each remaining balance and of the five weighted purchase histories.
The rank checks enumerate four scores drawn from three levels in each
of two modes. The targeting grid crosses all such score assignments
with all nonconstant four-bit outcome vectors. Other checks visit every
set of up to five products, every small table for the Lee bounds, every
assignment of up to seven switchback blocks and every sequence of twelve
yes-or-no outcomes. The source of each check specifies its input grid.

Random case `i` starts its own SplitMix64 sequence at
`0xd76a_993e_44b3_01c5 ^ i`, counting from zero. A failed case prints its
index and starting state. Repeat the same command, including the deep
setting if used. Keep the smallest reproducing input as a regression.
In the generated tests, `close(x, y)` requires finite values and
`abs(x - y) <= 1e-10 * max(1, abs(y))`, and `within(x, y, t)` requires
`abs(x - y) <= t * abs(y)`. An explicit bound or equality in
a test applies where shown. These are acceptance criteria on the tested
inputs. The decimal cutoff check rescales the supplied binary prices to
integers before multiplying by counts.

## Regression checks

The following commands select fixed examples and related checks from the
ordinary suite. The last one separately checks the bundle key generator.

| Cases | Command |
|---|---|
| Refunds, rounded periods, spending, signed zero, cutoff and feature ties, extreme weights and refusal boundaries | `cargo test --locked --test numerical_boundaries --test clv_prep_golden` |
| Distinct and decimal prices, duplicate weights, welfare, savings, budget and boundary flags | `cargo test --locked --test bundling_golden --test customer_equity_golden` |
| Long horizons, cancellation of large log densities, overflow in time and rate sums | `cargo test --locked --test pareto_nbd_fit_status` and `cargo test --locked --lib pareto_nbd::limit_forecast` |
| Activity near shape limits, likelihood rounding and extreme counts | `cargo test --locked --test bgnbd_accuracy --test bgnbd_earlier_errors --test gamma_gamma_precision --test beta_binomial_cases` |
| Unit changes, likelihoods, fitted limits, conditioning and comparisons across modules | `cargo test --locked --test laws_regressions --test hardening_04_regressions --test property_04_cross_module --test late_04_independent_keys` |
| Exact values on a boundary (perfect fits, budgets and capacity used up, ties) and saved results that contradict themselves | `cargo test --locked --test boundary_answers_05` |
| Typed numbers exactly on the border of a rule, and one step to either side (endless sums, shares that add up to 1, smoothing coefficients, rates of return) | `cargo test --locked --test borders_05` |
| One value far larger than the rest, a small spread at a high level and values that differ by one last digit | `cargo test --locked --test last_digits_05` |
| Ranges of returned shares, rates, probabilities, correlations and intervals, totals of 1, answers used again as inputs, and customer values of chains whose rows miss 1 | `cargo test --locked --test generated ranges::` |
| ETS fits refused with `ets::FitReason::BoundLimited`, and with neither `ets::FitReason::StabilityLimited` nor `ets::FitReason::WorkLimit` among the reasons: at a bound, an inward slope of the mean log likelihood is at most 1e-6, apart from rounding, with every coefficient on a scale from 0 to 1 | `cargo test --locked --test ets_limits` |
| ETS: the slopes behind the score and the test at a limit, against slopes at 50 digits for all six forms (`tools/reference/ets_scores/generate.py`) | `cargo test --locked --lib slope_tests` |
| Mixed menu indifference prices | `python3 -B -m unittest discover -s tools/reference/bundling` |

## Integer proofs

With Kani 0.68.0 installed separately, run `cargo kani --lib`. The two
harnesses passed with CBMC 6.11.0.

* For every unsigned 32-bit observation end, last repeat and forecast
  length with last repeat at most the observation end, BG/BB forecast
  work equals twice the remaining observed opportunities plus the forecast
  length. The work check accepts exactly the totals at or below 1,000,000.
  The repeat count and weight are unrestricted. Other validation can
  still reject a history.
* For every signed 64-bit epoch day, conversion to Unix seconds at
  midnight succeeds exactly when the day times 86,400 fits in a signed
  64-bit integer. The returned value equals the product computed with
  signed 128-bit arithmetic.

These proofs cover the work calculation and gate, and the integer
conversion. They establish no floating-point accuracy, convergence,
or forecast result. Ordinary builds and tests require no verifier.

## Checks on the new methods in 0.4.0

Of 75 method groups, 44 have both checks, 22 have package checks only
and nine have source checks only.

Each row names the part checked. **Source** means a formula, procedure or
worked example in a publication that was opened. **Package** means a comparison
with an outside implementation. The two checks can cover different parts of a row.
A dash means no check of that kind is recorded here. A comparison can reveal a
difference. None covers every input, option or output.

See [Sources](SOURCES.md) for citations and reading status. A worked example
in a later publication can check a result even when the original article was
unavailable. These comparisons are separate from the test cases in this
repository.

The tests use inputs chosen for each case or generated by simulation. Some
model parameters are published estimates or values chosen near them. For
example, the [Pareto/NBD value test](../tools/reference/clv_extended/generate_keys.py)
pairs parameters close to the cited CDNOW estimates with a purchase history
chosen for the test.

## Customers and value

| # | Method | Source | Package |
|---|---|---|---|
| 1 | Civil dates and day spans | Hinnant | NumPy, Python dates |
| 2 | Histories, holdouts and cohorts | Fader and colleagues, including survival counts | Lifetimes, BTYD, rfm |
| 3 | Purchase regularity | Platzer and Reutterer, coefficient of variation of Erlang gaps only | BTYDplus agrees on the mean within-customer coefficient of variation for the histories checked in days. The regularity estimators differ. |
| 4 | BG/NBD with complaints | Van Oest and Knox, equations only | — |
| 5 | Modified BG/NBD | Batislam and colleagues, activity. Wagner and Hoppe, corrected expected purchases. | Lifetimes fit, activity and purchases |
| 6 | BG/CNBD-k | Reutterer and colleagues, purchase paths | BTYDplus agrees on selection, path likelihood and activity. Fits vary and forecasts above k = 1 use different formulas. |
| 7 | Discount conversion and scheduled value | Fader and Hardie, Gupta and colleagues | numpy-financial, rate conversion |
| 8 | BG/NBD, Pareto/NBD and BG/BB value | Fader and colleagues | Lifetimes for finite value, BTYD for Pareto and BG/BB discounted purchases |
| 9 | BG/CNBD-k value | — | Lifetimes at k = 1, BTYDplus near acquisition at zero discount |
| 10 | Shifted beta-geometric projections | Fader and Hardie, survival | foretell, active counts only |
| 11 | Markov customers | Pfeifer and Carraway, finite and infinite value | PyDTMC, transitions and state probabilities |
| 12 | Acquisition and retention spending | Pfeifer, unconstrained example | — |
| 13 | Cash flows | [Dahlquist and Knight](https://openstax.org/books/principles-finance/pages/16-1-payback-period-method), payback. Fader and Hardie, present value. | numpy-financial, present value and single-root IRR |
| 14 | Cohort projections | Gupta and colleagues, Fader and Hardie | foretell, active counts |

## Prices, products and channels

| # | Method | Source | Package |
|---|---|---|---|
| 15 | Lerner price | [Emerson](https://open.oregonstate.education/intermediatemicroeconomics/chapter/module-15/), implied markups | — |
| 16 | Demand and cross-price regressions | — | statsmodels |
| 17 | Van Westendorp | Kloss and Kunter, the pairs of curves only | pricesensitivitymeter, intersections only after aligning conventions |
| 18 | Gabor-Granger | Gabor and Granger, buy shares by price. [Lipovetsky and colleagues](https://doi.org/10.4236/iim.2011.35020), selected price only | — |
| 19 | Components, pure and mixed bundles | Adams and Yellen, profits | — |
| 20 | Reference-price utility | [Hähnchen and Baumgartner](https://doi.org/10.1007/s41464-020-00082-2), price gap only | — |
| 21 | Perceived bundle savings | Hähnchen and Baumgartner, nominal split only | — |
| 22 | Ratings conjoint | Green and Srinivasan, part-worth design. Bradley and Terry, Luce, Green and Krieger, choice rules. | statsmodels, conjoint first-choice shares |
| 23 | Bass adoption | Bass, Srinivasan and Mason | diffusion, cumulative and incremental sales |
| 24 | Bass fit | Srinivasan and Mason, model and standard errors | diffusion with BOBYQA. One other fit missed tolerance. |
| 25 | Purchase intent and trial potential | Jamieson and Bass, equation (1) and estimates in Table 2 | — |
| 26 | Huff probabilities and demand | — | huff |
| 27 | Huff and competitive interaction fits | — | huff, standard errors after adjusting degrees of freedom |
| 28 | Purchase duplication | Goodhardt and colleagues, the duplication law only | arules, observed proportions only |
| 29 | Media response | Little, ADBUDG | Robyn, Hill response and selected calibrations |
| 30 | First, last, linear, position and decay credit | — | marketing_attribution_models |
| 31 | Shapley credit | Shapley | CoopGame, unanimity games |
| 32 | Markov removal credit | Anderl and colleagues, order 1 only | marketing_attribution_models |

## Experiments, funnels and targeting

| # | Method | Source | Package |
|---|---|---|---|
| 33 | Wilson interval | Wilson | statsmodels |
| 34 | Two proportions | Wilson and Pearson, components | statsmodels, SciPy |
| 35 | Sample ratio mismatch | Fabijan and colleagues | SciPy |
| 36 | Welch t test | — | SciPy |
| 37 | CUPED | Deng and colleagues | tea-tasting, adjusted contrast and interval |
| 38 | Interacted regression adjustment | Lin. Davidson and MacKinnon, HC3 scaling. | statsmodels |
| 39 | Bonferroni adjustment | Dunn | statsmodels |
| 40 | Holm adjustment | — | statsmodels |
| 41 | False discovery rate | Benjamini and Hochberg | statsmodels |
| 42 | Sample size and detectable effect | — | statsmodels, aligned power conventions |
| 43 | One-way ANOVA | — | SciPy, statsmodels |
| 44 | Welch ANOVA | — | pingouin, statsmodels |
| 45 | Difference in differences | Bertrand and colleagues | statsmodels |
| 46 | Value of information | Raiffa and Schlaifer, Howard | voi, perfect information only |
| 47 | Funnel conversion | Wilson intervals | statsmodels |
| 48 | Survival curves | Kaplan and Meier | lifelines, SciPy |
| 49 | Log-rank test | — | lifelines, SciPy |
| 50 | ROC area, Gini and KS | — | scikit-learn, SciPy |
| 51 | Calibration | Brier and Murphy | scikit-learn, SpecsVerification. Binned error summaries remain unchecked. |
| 52 | Targeting tables | — | ROCR, cumulative lift only |
| 53 | Qini | Radcliffe, prefix estimates | scikit-uplift where controls are present. Missing prefixes change the area convention. |
| 54 | Classification trees | — | scikit-learn |

## Surveys, recommendations and multivariate methods

| # | Method | Source | Package |
|---|---|---|---|
| 55 | Survey weights | Kish, design effect and effective sample size only | svyweight, statsmodels. Overlapping waves remain unchecked. |
| 56 | Proportion trend | — | statsmodels after variance conversion |
| 57 | Net promoter score | — | marketr, point scores only |
| 58 | Reliability | Cronbach, alpha. McDonald, omega and a worked example. | psych, alpha. semTools, omega on exact one-factor data. Observed-variance omega differs. |
| 59 | KMO and Bartlett tests | — | factor_analyzer |
| 60 | Factors and rotation | Kaiser, varimax | factor_analyzer |
| 61 | Factor scores | Harman, regression scores | factor_analyzer, unrotated components |
| 62 | Driver regression | — | statsmodels, pingouin |
| 63 | Relative weights | — | relativeImp |
| 64 | Shapley decomposition of R² | Grömping. Lindeman and colleagues, worked example. | dominance-analysis |
| 65 | Importance and performance | [Chen and Lin](https://doi.org/10.5539/ibr.v6n4p45), mean cutoffs and quadrants | — |
| 66 | Pair rules and association tests | Agrawal and colleagues, Brin and colleagues, Fisher | mlxtend, SciPy |
| 67 | Item similarity and recommendations | Sarwar and colleagues. Three entries in [a separate example](https://doi.org/10.55324/ijoms.v1i4.72) disagree. | scikit-learn, Surprise with aligned centering and positive neighbors |
| 68 | Standardization | — | scikit-learn |
| 69 | K-means and nearest centroid | Arthur and Vassilvitskii, Lloyd, MacQueen | scikit-learn |
| 70 | Ward linkage and tree cuts | — | SciPy |
| 71 | Silhouettes | Rousseeuw | scikit-learn |
| 72 | Perceptual maps and preference vectors | — | scikit-learn, statsmodels |
| 73 | Pooled and fixed effects | Arellano, clustered errors | linearmodels |
| 74 | Random effects | Croissant and Millo | linearmodels |
| 75 | Hausman test | Hausman, working paper | A second route that adds the entity means to the random-effects regression. plm gives each fit a residual variance of its own, so its statistic differs. |

## Checks on the new methods in 0.5.0

Every method below has an answer key in `tests/fixtures/`, computed by a
Python program under `tools/reference/` that never calls this crate. The
keys use exact fractions or decimals of 64 digits or more, apart from some
values, such as normal quantiles, that the programs name. Some
fields are computed in two ways and others once. A program that repeats
one formula in another number type checks the arithmetic, not the formula.

Each method was also compared with outside software on two to seven inputs.

- **Package** names software that implements the method itself.
- **Own setup** means that a general solver, or a second program, worked from
  a problem written for the comparison. It checks the arithmetic and the
  search. It does not check that the formula is the right one.

Of the 29 method groups, 14 were compared with packages only, 10 with a
package and an own setup, and **five with an own setup only: rows 78, 79, 84,
96 and 97**. Agreement means a difference at rounding level unless the
row gives another size. The comparisons cover a few inputs each, not the
limits or refusals. Published worked examples are not listed here for these
methods.

| # | Method | Second route in the answer key | Outside comparison |
|---|---|---|---|
| 76 | Incremental return on ad spend | None. One formula, repeated in decimals. | Package: Google's trimmed_match without trimming, for equal arms. Own setup: unequal arms and the margin fields. |
| 77 | E-values and bias contours | None. The result is put back into its equation. | Package: EValue, for the E-values and the bias factor. Own setup: the contour grid. |
| 78 | Activity-based costing | None | **Own setup only** |
| 79 | Switchback without carryover | For the effect, in balanced designs with q = 1/2 | **Own setup only** |
| 80 | Prediction-powered mean | None | Package: ppi-python |
| 81 | Price and volume indexes | Laspeyres and Paasche. The Fisher index has an identity check. | Packages: gpindex, IndexNumR |
| 82 | Adaptive conformal inference | The final level only | Package: conformalForecast, for the path of levels. The long-run bound is not in it. |
| 83 | Split conformal and quantile-regression intervals | The rank, by sorting and by counting | Package: MAPIE. For split conformal, crepes agrees on three cases and takes the next rank at n = 99 and alpha = 0.10. |
| 84 | Lee bounds | The trimmed means, also straight from the definition of the bound | **Own setup only** |
| 85 | Ranking evaluation by inverse propensity | None | Package: obp, for the weighted mean. Own setup: click handling, clipping and the standard error. |
| 86 | Group-time effects and event studies under staggered adoption | The Sun-Abraham cohort effects. No standard error has a second route. | Packages: did for Callaway-Sant'Anna estimates, fixest for Sun-Abraham estimates |
| 87 | Competing risks | Survival and cumulative incidence | Packages: survival and cmprsk. lifelines on data without ties. |
| 88 | Value-at-Risk and CVaR | VaR, its upper end and CVaR | Package: PerformanceAnalytics agrees when the tail holds a whole number of scenarios, and differs by its convention otherwise. Own setup: weighted cases as linear programs. |
| 89 | Itemsets and their rules | The itemsets and their counts | Package: mlxtend |
| 90 | Time-based regression | The regression, the cumulative effect and its scale | Package: GeoexperimentsResearch. Own setup: the fixed-spend return. |
| 91 | Forecast reconciliation | The bottom forecasts, in six of seven cases | Package: FoReco, for OLS, both WLS weightings, and sample and shrinkage MinT. A supplied covariance was not compared. hierarchicalforecast centers its covariance and differs. |
| 92 | Changepoints | The segmentation, on series of up to 15 points | Packages: changepoint and ruptures, two series |
| 93 | Cross-price demand and Bertrand equilibrium | The demand coefficients. The equilibrium has checks of its conditions. | Packages: statsmodels for demand, antitrust for prices and implied costs |
| 94 | Bid response and best bid | The coefficients and the price | Package: statsmodels, for the fit. Own setup: the price, by root finding. |
| 95 | Conditional logit and willingness to pay | The coefficients, with a shared gradient function | Package: survival, for the fit. Willingness to pay was not compared. |
| 96 | Price tiers | The expected contribution of one case, in fractions | **Own setup only** |
| 97 | Shelf assortment | The profit | **Own setup only**, as a linear program |
| 98 | Budgeted uplift and off-policy evaluation | The best total uplift of the 0-1 selection | Package: obp, for the three policy values. Own setup: the 0-1 selection, by OR-Tools and HiGHS, and the fractional allocation, by HiGHS. The standard errors and intervals were not compared. |
| 99 | Synthetic control, plain and augmented | The weights and the augmented outcomes | Packages: Synth to about 5e-11 with tightened settings (its defaults stop early and differ by about 0.016), augsynth to about 6e-8. Own setup: quadratic programs. |
| 100 | Synthetic difference-in-differences | The weights and the estimate | Own setup: quadratic programs agree, and so do exact fractions and solutions with 70 digits when there are fewer controls than earlier periods. Package: synthdid differs by about 4e-4 on its California data, because it scales the penalty differently, drops small weights and stops its search earlier. |
| 101 | Demand under stockouts | Both fitted models, each with a shared likelihood function. Diversion has one route. | Package: survival, for the availability model. Own setup: diversion, and the hidden-stockout model to about 4e-8. |
| 102 | Sequential tests and confidence sequences | The likelihood ratio at three steps and the width of the sequences | Packages: msprt, and confseq at the same tuning value. The tuning value itself differs from confseq's approximation. |
| 103 | Forecast accuracy | MASE, MdASE and RMSSE in an equivalent form | Packages: forecast and scikit-learn. The rolling comparison was not compared. |
| 104 | Randomized response | The constrained estimate | Package: rr, for the four designs and power, to about 1e-7. The Wilson-based intervals were not compared with it. |

The comparisons read results from software with other rules for ties, small
samples and stopping. Where a row names a difference, the crate follows the
equation cited in its documentation.
