# Checks on the new methods in 0.4.0

Of 75 method groups, 37 have both checks, 29 have package checks only
and eight have source checks only. **Row 25 has neither yet.** The purchase
intent and trial calculations have synthetic arithmetic tests.

Each row names the part checked. **Source** means a formula, procedure or
worked example in a publication that was opened. **Package** means a comparison
with an outside implementation. The two checks can cover different parts of a row.
A dash means no check of that kind is recorded here. A comparison can reveal a
difference. None covers every input, option or output.

See [Sources](SOURCES.md) for citations and reading status. A worked example
can check one result even when the original article was unavailable.

## Customers and value

| # | Method | Source | Package |
|---|---|---|---|
| 1 | Civil dates and day spans | Hinnant | NumPy, Python dates |
| 2 | Histories, holdouts and cohorts | Fader and colleagues, including survival counts | Lifetimes, BTYD, rfm |
| 3 | Purchase regularity | — | BTYDplus agrees on the mean within-customer coefficient of variation for the histories checked in days. The regularity estimators differ. |
| 4 | BG/NBD with complaints | Van Oest and Knox, equations only | — |
| 5 | Modified BG/NBD | — | Lifetimes fit, activity and purchases |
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
| 17 | Van Westendorp | — | pricesensitivitymeter, intersections only after aligning conventions |
| 18 | Gabor-Granger | [Lipovetsky and colleagues](https://doi.org/10.4236/iim.2011.35020), selected price only | — |
| 19 | Components, pure and mixed bundles | Adams and Yellen, profits | — |
| 20 | Reference-price utility | [Hähnchen and Baumgartner](https://doi.org/10.1007/s41464-020-00082-2), price gap only | — |
| 21 | Perceived bundle savings | Hähnchen and Baumgartner, nominal split only | — |
| 22 | Ratings conjoint | Green and Srinivasan, part-worth design | statsmodels, conjoint first-choice shares |
| 23 | Bass adoption | Bass, Srinivasan and Mason | diffusion, cumulative and incremental sales |
| 24 | Bass fit | Srinivasan and Mason, model and standard errors | diffusion with BOBYQA. One other fit missed tolerance. |
| 25 | Purchase intent and trial potential | **Jamieson and Bass (1989) not found (not opened)** | **None yet** |
| 26 | Huff probabilities and demand | — | huff |
| 27 | Huff and competitive interaction fits | — | huff, standard errors after adjusting degrees of freedom |
| 28 | Purchase duplication | — | arules, observed proportions only |
| 29 | Media response | Little, ADBUDG | Robyn, Hill response and selected calibrations |
| 30 | First, last, linear, position and decay credit | — | marketing_attribution_models |
| 31 | Shapley credit | Shapley | CoopGame, unanimity games |
| 32 | Markov removal credit | — | marketing_attribution_models |

## Experiments, funnels and targeting

| # | Method | Source | Package |
|---|---|---|---|
| 33 | Wilson interval | Wilson | statsmodels |
| 34 | Two proportions | Wilson and Pearson, components | statsmodels, SciPy |
| 35 | Sample ratio mismatch | Fabijan and colleagues | SciPy |
| 36 | Welch t test | — | SciPy |
| 37 | CUPED | Deng and colleagues | tea-tasting, adjusted contrast and interval |
| 38 | Interacted regression adjustment | Lin | statsmodels |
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
| 55 | Survey weights | — | svyweight, statsmodels. Overlapping waves remain unchecked. |
| 56 | Proportion trend | — | statsmodels after variance conversion |
| 57 | Net promoter score | — | marketr, point scores only |
| 58 | Reliability | Cronbach, alpha | psych, alpha. semTools, omega on exact one-factor data. Observed-variance omega differs. |
| 59 | KMO and Bartlett tests | — | factor_analyzer |
| 60 | Factors and rotation | Kaiser, varimax | factor_analyzer |
| 61 | Factor scores | — | factor_analyzer, unrotated components |
| 62 | Driver regression | — | statsmodels, pingouin |
| 63 | Relative weights | — | relativeImp |
| 64 | Shapley decomposition of R² | Grömping | dominance-analysis |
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
| 75 | Hausman test | Hausman, working paper | plm on two accepted panels. The crate refuses an indefinite covariance difference. |
