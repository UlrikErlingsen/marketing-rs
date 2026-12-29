# Additive-error ETS with known states

`ets` provides six additive-error forms: `ANN` (additive error, no trend, no season),
`AAN` (additive error, additive trend, no season), `AAdN` (additive error, damped
additive trend, no season), `ANA` (additive error, no trend, additive season),
`AAA` (additive error, additive trend, additive season), and `AAdA` (additive
error, damped additive trend, additive season). The caller chooses the form,
period and every initial state. The module filters fixed parameters, returns
one-step fits and innovations, records state updates, and forecasts
finite-horizon conditional means. `fit_smoothing` estimates only smoothing
parameters by bounded unpenalized Gaussian maximum likelihood.

The scope excludes automatic model or period selection, estimated initial
states, multiplicative errors/trends/seasons, intervals, parameter covariance,
regressors and missing-value or stockout repair. A finite optimum is not a proof
of identifiability or a global maximum.

## Sources and damping choice

- Hyndman, R. J., Koehler, A. B., Snyder, R. D. and Grose, S. 2002.
  "A state space framework for automatic forecasting using exponential smoothing
  methods." *International Journal of Forecasting* 18(3), 439-454.
  [DOI](https://doi.org/10.1016/S0169-2070(01)00110-8),
  [author's paper](https://robjhyndman.com/papers/hksg.pdf),
  sections 2-4 and the additive-error state equations.
- Gardner, E. S., Jr. and McKenzie, E. 1985. "Forecasting Trends in Time Series."
  *Management Science* 31(10), 1237-1246.
  [DOI](https://doi.org/10.1287/mnsc.31.10.1237).
- [statsmodels ETSModel equations](https://www.statsmodels.org/stable/generated/statsmodels.tsa.exponential_smoothing.ets.ETSModel.html)
  provide the independent implementation reference.

Further reading, not consulted for this implementation: E. S. Gardner Jr. 1985,
"Exponential smoothing: the state of the art," *Journal of Forecasting* 4(1).
The immediate damping rule here is stated in full in the state equations below
and checked against `tests/fixtures/ets`. The 2002 paper (page 441) distinguishes
its delayed damping convention from immediate damping, which Gardner and McKenzie
(1985) and statsmodels `ETSModel` use. Under immediate damping the first forecast
includes `phi*b`, and the h-step trend contribution is `b * sum(phi^j, j=1..h)`.
The 2002 convention instead starts with `b` at the first step. Supplied trends
cannot be interchanged between these conventions without a parameterization
adjustment.

Symbols: Hyndman, Koehler, Snyder and Grose (2002) write the level, trend and
seasonal states as `l`, `b` and `s`, the seasonal period as `m`, the smoothing
coefficients as alpha, beta, gamma and phi, and the one-step error as epsilon.
This module's [`alpha`](Parameters::alpha), [`gamma`](Parameters::gamma) and
[`phi`](Parameters::phi) are those coefficients. Its [`beta`](Parameters::beta) is
the innovation coefficient of the trend, which their Table 2 writes as the
product alpha times beta, so it is not their beta of equations 2 and 5. Their
initial states `l_0`, `b_0` and `s_(-m+1)` to `s_0` are [`State::level`],
[`State::trend`] and [`State::seasons`], in chronological order. Gardner and
McKenzie (1985), equations 7 and 8, write the same innovation form with
coefficients `h1 = alpha` and `h2 = alpha * gamma`, where their gamma is the
trend coefficient.

Two conventions of the 2002 article are not followed here: it centres the
initial seasonal states, and it limits the smoothing parameters to the range
0.1 to 0.9. This module does neither. The domains below are this module's own.

## Inputs and equations

Observations must be finite, equally spaced and complete, in one declared unit.
The caller owns time indexing and data preparation. Zero and negative observations
are valid additive data. Negative forecasts remain negative. Sales during
restricted availability do not measure unconstrained demand.

`State.level` and optional `State.trend` precede the first observation.
`State.seasons` holds exactly m finite seasonal states, in chronological order.
`State.seasons[phase]` is the oldest slot, used for the next observation. Advance
phase modulo m after each update. `phase=0` corresponds to the conventional
`[s_(1-m), ..., s_0]` initial cycle. A nonzero phase rotates where consumption
starts. The module never centers seasons or shifts level to normalize them.
Final states follow the same convention and may start a subsequent chunk.
A nonseasonal state requires an empty season vector and phase zero.

For old level l, trend b and next seasonal slot s, the recursion is

```text
base   = l + phi*b
fitted = base + s
e      = y - fitted
l_new  = base + alpha*e
b_new  = phi*b + beta*e
s_new  = s + gamma*e
```

An absent trend contributes zero, an absent season contributes zero, and an
undamped trend uses phi=1. Beta is the innovation coefficient. It is not the
component-form beta-star, which would be beta/alpha where that ratio exists.
Every right-hand side uses the old states and the same innovation.

Fixed smoothing domains are `0 <= alpha <= 1`, `0 <= beta <= alpha`,
`0 <= gamma <= 1-alpha`, and `0 < phi <= 1`. They are this module's own rule:
they keep the component-form coefficients `beta/alpha` and `gamma/(1-alpha)`
between zero and one, which the fit coordinates below use. Parameters and states for absent
components must be absent, including phi for an undamped trend. Irrelevant
fields, wrong dimensions, nonfinite values and unsafe arithmetic return errors.

`Filter.updates()` records level, optional trend, the updated seasonal value and
its slot index for each observation. This takes O(n+m) storage, without copying
all m seasonal states at each observation. Filtering and objective loops allocate
no per-observation scratch. Admission limits are one million observations, ten
thousand seasonal slots and one million forecast steps. Allocation failure,
overflow and nonzero innovations whose squared values underflow return errors.
A positive SSE whose variance underflows also returns an error.

## Likelihood and zero variance

The likelihood assumes independent Gaussian additive innovations with one
constant variance. With n innovations, SSE is the compensated sum of squared
innovations; ML variance is SSE/n, with no fitted-state or parameter degrees of
freedom subtraction. The concentrated log likelihood is

```text
loglik = -n/2 * (log(2*pi) + 1 + log(SSE/n))
```

All n supplied observations contribute. For exact zero SSE, filtering and fixed
forecasts remain useful, variance is zero and `log_likelihood()` returns `None`.
There is no finite positive-variance Gaussian ML certificate in this case.
`fit_smoothing` returns an error if it finds no finite positive-variance candidate.
The result reports no uncertainty intervals or parameter covariance.

## Smoothing-only fit and refusal policy

Known-state fitting requires n greater than the number of free smoothing
parameters and at least two complete cycles for a seasonal form. It estimates
no level, trend, seasonal state, phase or variance parameter independently.

For each present component, fitting uses coordinates z in `[0,1]`. With
`eps=1e-4` and `d=1-2*eps`, the transformation is

```text
alpha = eps + d*z_alpha
u     = eps + d*z_u           # only with trend
v     = eps + d*z_v           # only with seasons
beta  = alpha*u
gamma = (1-alpha)*v
phi   = 0.8 + 0.18*z_phi      # only with damped trend
```

These are computational fit bounds, narrower than the fixed mathematical
domains. Coordinates appear in order alpha, u if present, v if present, phi if
present. The fit minimizes mean negative concentrated log likelihood. Below,
"the series being fitted" is the caller's series for the fit as given and the
centred series for the centred fit (see "Series far from zero"). Its
observations and initial states are divided by their maximum absolute magnitude
for solver evaluation. In real arithmetic this shifts the mean objective
by a constant and leaves the score unchanged. The final filter recomputes SSE and
likelihood in the units of the series being fitted and compares the objective
with the solver value. For the centred fit, the reported SSE and likelihood are
then recomputed in the caller's units.

The model-local solver uses reflection, expansion, contraction and shrink,
projection onto the box, several fixed starts, a test for accepting an
expansion and a rule for exact ties. Further reading,
not consulted for this implementation: J. A. Nelder and R. Mead (1965), "A
Simplex Method for Function Minimization," *The Computer Journal* 7(4),
[DOI 10.1093/comjnl/7.4.308](https://doi.org/10.1093/comjnl/7.4.308). The
solver is stated in full in this document and `fit.rs` and checked against
`tests/fixtures/ets`. It has four deterministic starts, the rows
`[.2,.1,.1,.5]`, `[.5,.3,.3,.7]`, `[.8,.7,.5,.2]`, `[.35,.8,.8,.8]`, truncated
to the active dimension.

The likelihood can have more than one peak, often one inside and one where the
trend hardly changes. So a second search starts from eight further points, where
each gain is close to 0 or to its largest value: `[.05,.01,.01,.5]`,
`[.3,.01,.01,.9]`, `[.65,.01,.01,.1]`, `[.95,.01,.01,.5]`, `[.1,.9,.1,.5]`,
`[.3,.1,.9,.5]`, `[.05,.2,.9,.9]`, `[.6,.9,.01,.9]`. Its end replaces that of the
first search only when its cost is lower by more than `1e-10 * (1 + |cost|)`.

A simplex that lies flat on a limit cannot leave it. So an end at a limit is
looked at once more (see "At a limit"). The answer is a local maximum all the
same. The likelihood can have separate peaks: with a trend often one where the
trend hardly changes and one with the largest trend share. The fit reports the
peak that its search reaches. "How the fits end" counts how often another point
is higher.

For AAA and AAdA, a start that the stability test
below does not prove inside is moved toward smaller gains, mainly a smaller
beta (see "How the fit uses it"). Each simplex starts with an axis increment
of .08.
Reflection, expansion, contraction and shrink use factors 1, 2, .5 and .5.
Coordinates project to `[0,1]`. Convergence requires simplex coordinate spread
below 1e-9 and objective spread below 1e-12. The budget of the first search is 4000 objective
evaluations by default, configurable between 4 and 20000 across its four starts.
The second search has twice that budget.
Qualification adds the final filter and one pass for the slopes, less than the
`1 + 4 * k` evaluations that admission counts for it. `fit_smoothing` makes two fits
(see "Series far from zero" below), each with the full budgets and its own
qualification. Admission counts the first search of both and limits twice n times `(budget + 1 + 4 * k)` observation
visits to 400 million (`floor(2e8 / (budget + 1 + 4 * k))` observations per
series): at the default budget of 4000, up to 49,788
observations are admitted when all four coefficients are fitted and 49,937 when
one is (49,938 is refused). For a longer series, pass a smaller
[`FitOptions::max_evaluations`]: 1000 admits up to 196,656 observations with
four coefficients. A smaller budget can end in [`Termination::WorkLimit`]
before the simplex converges, so check the result. The second search adds at most
twice the evaluations of the first, and going on from a limit at most as many as
the first; admission counts neither. For AAA and AAdA the
stability test below also runs at every evaluation, at every start and in the
qualification of both fits; admission does not count it.

Qualification works out the gradient of the mean negative log likelihood with
respect to z, the score, from the errors of the final filter and their
derivatives (see "At a limit"). It takes no differences. The errors are those of
the series being fitted: the caller's for the fit as given, the centred ones for
the centred fit. No component may be larger than 1e-6. A fit that misses this at
a point inside the limits, and whose search ended within its budget, goes on with
the steps of "At a limit" before it is judged. A long series bends so sharply
that a difference with a fixed step can say little about its slope.
This stationarity check concerns the
optimization objective; it does not assert that the observed series is stationary.
Coordinates at distance <=1e-5 of either bound
are bound-limited; the fit does not claim an interior score there.

### At a limit

Where a bound alone refuses a fit, the likelihood must be level there or fall
when the coefficient at that bound moves inwards. An inward slope of the mean log
likelihood of at most 1e-6, with every coefficient on a scale from 0 to 1, counts
as level. So when the fit that would be returned ends bound-limited, or for AAA
and AAdA against the stability boundary, both fits are looked at again there.

The errors `e` are smooth functions of at most four coordinates, and the cost is
`ln(e'e) / 2` plus a constant. Differentiating each line of the recursion above
gives the rows of `J`, the derivatives of the errors by the coordinates. The
slope of the cost by coordinate i is then `J_i'e / e'e`, with no step and no
difference. A step of a fixed length can jump over the best point of a long
series, where the likelihood bends sharply; a slope cannot.

A coordinate can move when it lies on no bound or when its slope points into the
allowed area. If a coordinate that can move has a slope above 1e-6, the search
goes on with damped Gauss-Newton steps in these coordinates (Levenberg 1944,
Marquardt 1963): the least `|e + J d|^2 + c |D d|^2`, with D the lengths of the
columns of J, so that a coefficient with a sharp bend gets a short step. A
coordinate that would leave its range stops at the bound and the others are
solved again. A step counts when it lowers the cost, or leaves it the same up to
rounding with smaller slopes. Otherwise c grows tenfold and the step gets
shorter. For AAA and AAdA a point that the stability test does not prove inside
never counts. The steps use at most the budget of the first search.

What the result says:

- `FitReason::BoundLimited` with neither `StabilityLimited` nor `WorkLimit` among
  the reasons: at a bound the slope points out, or it points inwards and is at
  most 1e-6, which counts as level. The likelihood can still be a little higher
  close by. Along a coordinate inside its range the slope is at most 1e-6, or it
  is larger and the further steps gained no more than `1e-10 * (1 + |cost|)` in
  the mean.
- `FitReason::WorkLimit`: the evaluations ran out, or a slope above 1e-6 is left
  and no further step counts. The search did not finish. The point can be almost
  level all the same. Inside the limits, a slope above 1e-6 also gives
  `Nonstationary`. A larger `max_evaluations` can finish the search. `J'J` leaves
  out a part of the bend of the cost. Where that part is large, each step goes too
  far and the slope falls slowly.
- `FitReason::StabilityLimited`: the search stopped at the stability boundary,
  because no step that it tried stays inside and lowers the cost, however short.
  It does not walk along that boundary, and the slope along it is not tested. A
  better point can lie close by. `BoundLimited` can be among the reasons too. It
  then says only that a coordinate lies on its bound: the slope there can point
  inwards.

At a bound, a slope pointing inwards counts as zero when it can be rounding: when
`|J_i'e|` is at most `8 * n * f64::EPSILON * |J_i| * (|e| + 1)`, with the series
divided by its largest magnitude and n its length. When the steps gain no more
than `1e-10 * (1 + |cost|)` and no bound was left, the fit keeps the point where
the search first ended. When the first end already gives an answer, no step is
taken.

References: K. Levenberg (1944), "A Method for the Solution of Certain Non-Linear
Problems in Least Squares," *Quarterly of Applied Mathematics* 2(2), 164-168,
[DOI 10.1090/qam/10666](https://doi.org/10.1090/qam/10666). D. W. Marquardt
(1963), "An Algorithm for Least-Squares Estimation of Nonlinear Parameters,"
*Journal of the Society for Industrial and Applied Mathematics* 11(2), 431-441,
[DOI 10.1137/0111030](https://doi.org/10.1137/0111030). Neither was opened for
this implementation, which is stated in full above.

### Open coefficients

A fit also fails qualification, with `FitReason::Unidentified`, when the data
leave the smoothing coefficients open and the forecast depends on the choice:
some change of the coefficients, within their bounds, moves no fitted
prediction error and does move the forecast. The errors are those of the
returned fit in the caller's units: the final filter's for the fit as given, the
converted errors for the centred fit.

The rule is derived here from the recursion above. Let `J` hold the derivatives
of the prediction errors by the normalized coordinates at the fitted point, one
row for each period, and `F` those of the forecasts. The recursion gives both:
differentiate each of its lines. The fit is refused when a direction `v` has
`J v = 0` and `F v` not zero, and `v` or `-v` leaves no bound. Zero means at most
`16 * f64::EPSILON` times the largest derivative. When the open direction does
not move the forecast either, the fit keeps its answer.

An error changes the forecast at once, but it says something about a
coefficient only through later errors. So a series that follows its initial
states until close to its end leaves coefficients open:

- Eleven zero periods and one sale of 5, with zero initial states. Every update
  before the last period adds zero, so no error depends on a coefficient. The last
  level is alpha times 5, and every forecast from 0.0005 to 4.9995 fits equally
  well for the level-only form.
- Eight periods of 10, then 12 and 11, with initial level 10 and trend 0. For AAN
  the last two errors are 2 and `1 - 2 (alpha + beta)`. Every pair with the sum 0.5
  fits best. The fourth forecast is 11.5 for (0.4375, 0.0625) and 12.5 for
  (0.3125, 0.1875).
- The same series for ANA with four seasons. It settles alpha at 0.5, but the
  season of the first error has not come back. The third forecast is `11 + 2 gamma`.

In general `d` coefficients need at least `d` errors after the first one that is
not zero, and gamma needs an error one season after the first. At a bound fewer
coefficients can move, and the best fit can be the only one.

An error counts as zero when it is at most `8 * n * f64::EPSILON * scale`. `n` is
the number of observations and `scale` the largest magnitude among the caller's
observations and initial states. A larger error is real, however small: two
errors of a billionth of the last ones, early in the series, settle the
coefficients, although only just.

Data written in decimals rarely give exact zeros. Eleven values of 0.1 and a
last value of 0.5, with the initial level set to the binary64 mean of the eleven
(0.09999999999999999), leave earlier errors near 1e-17; the history is flat in
exact arithmetic all the same. The tolerance treats such rounding as zero. Its
factor 8 is an observation with margin, not a proven bound. The ignored test
`decimal_flat_histories_stay_below_the_factor_where_the_recursion_is_stable` in
`tests/ets_flat_history.rs` of the crate's repository measures it on a fixed sample of 2,160 decimal
histories that are flat in exact arithmetic by construction: all six forms, 8 to
1,000 observations, seasonal periods 4, 7, 12 and 52, constant, linear and
seasonal shapes whose last value leaves the pattern, values such as prices in
cents, rates with one to four decimals, ratios of small integers, integers,
amounts from one million to one billion and values from 0.000001 to 0.01, and
initial states given as the decimals or computed in binary64 as means, first
values, first differences or cycle means. On the fits that every other check
qualifies and whose fitted recursion is stable (the matrix that carries an error
into the next state, the transition matrix minus the gains times the observation
row, has spectral radius at most 1), it asserts that every earlier error stays
below 8 times `n * f64::EPSILON * scale`; on Linux x86-64 the largest it prints
is 0.337 times that unit.

On an unstable AAA or AAdA recursion (spectral radius above 1), rounding can
grow each period, so `fit_smoothing` accepts AAA and AAdA candidates only where
the recursion is proven stable (see "Stability of AAA and AAdA fits"). On Linux
x86-64 the ignored test
`decimal_flat_histories_stay_below_the_factor_where_the_recursion_is_stable`
prints 2,151 fits that every other check qualifies, all with a stable
recursion and all refused by this rule, the largest earlier error 0.337 times
`n * f64::EPSILON * scale`, and 0 fits with an unstable recursion; it still
prints each such fit if one occurs. The margin also depends on how the data
were computed: flat totals that are themselves binary64 sums of very many
amounts can have earlier errors above the tolerance, and then keep their
forecast. On
synthetic ordinary histories (noisy decimal series, counts, intermittent demand
and prices that change by a cent now and then), no history that was not flat in
exact arithmetic was refused; the refused fits were constant series, such as
prices, or zero demand before a first sale, that changed only in their last
period.

Invalid input/options or no finite candidate returns an error. A valid finite
candidate with exhausted work, bound-limited coordinates, an inconsistent
objective, failed stationarity, open smoothing
coefficients or an AAA or AAdA fit against the stability boundary remains inspectable as `Fit` with explicit unsuccessful diagnostics.
`Fit::forecast` refuses it, even for zero horizon. A converged solver flag alone
cannot qualify it. Reaching a bound is different from merely optimizing under
finite bounds.

Refusing a fitted forecast at a computational bound is this module's conservative
policy. It does not prove that every constrained boundary optimum is invalid.
`Filter::forecast` and the standalone fixed `forecast` remain mathematical
operations for explicitly supplied states and smoothing parameters. A caller
that uses an unsuccessful fit's filter is choosing that separate operation.

### How the fits end

Three sets of histories were drawn, and every history was fitted with the default
options. The likelihood, its slopes and the forecast at a higher point elsewhere
were worked out apart from the crate. Wherever a higher point was looked for, the
search started from at least 12 places. The forecasts of the two versions are the
ones they return. Every history counts once, so the six ends add up to all
histories. "At most" is rounded up.

| Drawn histories | 40,000 of 2 to 25 years, periods 4 and 12, AAA and AAdA | 12,600 of 2 to 25 years, periods 4 and 12, all six forms | 12,000 of 90 to 3,650 whole numbers, periods 7 to 52, all six forms |
|---|---|---|---|
| **How the fit ends** | | | |
| With an answer | 4,984 | 3,082 | 4,099 |
| Refused at the bound of a coefficient | 33,266 | 9,279 | 7,881 |
| Refused at the edge of the stability region | 869 | 81 | 7 |
| Refused with `WorkLimit`: the search did not finish | 717 | 38 | 12 |
| Refused with `NotIdentified`: the data leave the coefficients open | 19 | 58 | 1 |
| No fit, an error | 145 | 62 | 0 |
| All histories | 40,000 | 12,600 | 12,000 |
| **A point elsewhere is more than 0.01 higher** | | | |
| With an answer | 8, at most 0.45 | none | 17, at most 1.63 |
| Distance of the two forecasts then | at most 0.72 | none | at most 0.14 |
| Refused at the bound of a coefficient | 34, at most 0.87 | 10, at most 0.29 | not searched |
| Refused at the edge of the stability region | 9, at most 0.61 | none | not searched |
| **The likelihood rises from the end itself** | | | |
| Refused at the bound of a coefficient, slope inwards above 1e-6 | none | none | none |
| Refused at the edge of the stability region | 53, at most 0.07 | not searched | not searched |
| **Version 0.4.1 on the same histories** | | | |
| With an answer in 0.4.1 | 4,438 | 2,803 | 1,855 |
| With an answer in both versions | 4,381 | 2,748 | 1,849 |
| Of these, with another forecast now | 4, at most 0.89 | 4, at most 0.60 | 1, at most 0.29 |

- Refused at the edge of the stability region: `StabilityLimited` is among the
  reasons. `BoundLimited` can be there too. The row for the bound of a coefficient
  leaves out fits with `StabilityLimited`.
- A point elsewhere: how many of these fits have a point that is higher by more
  than 0.01 in log likelihood, and by how much at most. The distance of the two
  forecasts is the largest over one season and at least 12 periods. It is
  measured in half widths of the 95% interval at the higher point.
- The likelihood rises from the end itself: at a bound, by the slope of the mean
  log likelihood, with every coefficient on a scale from 0 to 1. At the edge, by
  the gain in log likelihood along the steepest way that stays inside. A history
  counts there when that slope is above 2e-6 and the gain is above 1e-6.
- Another forecast now: at least one bit differs in the forecasts of these two
  versions. The distance is the largest over the same periods, in standard
  deviations of the errors.

An answer of 0.4.1 became a refusal where other coefficients fit as well and give
another forecast, or where a point at a limit has a higher likelihood. The ignored
test `few_fits_miss_a_separate_peak` in `tests/ets_limits.rs` of the crate's
repository repeats the searches for the second set.

## Series far from zero

A common offset in the data, carried by the initial level, leaves every
prediction error and so the likelihood surface unchanged in exact arithmetic.
In binary64 the recursion in the caller's units rounds at the size of the
offset. For a series far from zero relative to its spread, such as weekly sales
of 120 to 190 recorded on top of one million, the fit as given can then fail
the score check or the objective check for rounding alone.

`fit_smoothing` therefore makes two fits and returns one of them:

- The fit as given: the method above on the caller's series.
- The centred fit: the same method on the series with the initial level
  subtracted from every observation and from the level, and everything divided
  by `s`, the largest power of two at or below the largest remaining magnitude
  among the observations, the initial trend and the initial seasonal states.
  This division is exact when the result stays in the normal range. The solver still divides
  that series by its largest magnitude, and qualification works in the centred
  units, so the objective check stays independent of the solver as above.

The centred fit returns to the caller's units field by field. Fitted values and
levels become `initial level + s * x`, with one rounding. Prediction errors,
trends and seasonal states are multiplied by `s`. The sum of squares is
recomputed from the converted errors. In real arithmetic it is `s * s` times
the centred sum. Underflow can break this scaling. The variance, log likelihood
and mean negative log likelihood follow from the recomputed sum. The forecast comes from the converted final state. Coordinates,
coefficients, bound flags, score, termination, evaluation count and the
objective check are those of the centred fit, which made them; the evaluation
count is the returned fit's own, and the fit not returned used its own budget
besides. The test for open coefficients is made in the caller's units, with the
caller-unit errors and the caller-unit `scale`, so the same tolerance applies whichever fit is
returned.

The rule that chooses is derived here. With `l_A`
and `l_C` the reported log likelihoods of the fit as given and the centred fit
and `n` the number of observations, the centred fit is returned when

`l_C - l_A > 4 * n * f64::EPSILON * max(|l_A|, n)`,

computed in binary64 as written. A tie or a smaller gain keeps the fit as given,
and so does a centred fit that fails. There are two exceptions. The centred fit
is returned when the fit as given ends in an error, or alone lacks a likelihood.
It is also returned when the fit as given fails its objective check, the centred
fit qualifies, and the fit as given is not ahead by more than the margin.
The margin keeps a gain of the size of rounding from moving the answer. The centred fit computes its errors from
numbers the size of the data's spread, so its reported log likelihood is
accurate to a small part of the margin, and a gain above the margin is a true
gain unless the fit as given itself lost accuracy to the offset. The floor `n`
covers series whose log likelihood is near zero. The factor 4 is an observation
with margin, not a proven bound. It was measured with the ignored test
`centred_margin_sample` in the crate's repository, on Linux x86-64, on 600
synthetic histories in all six forms (3,600 fits), each as given and shifted by
one million. The histories have 16 to 52 observations. A sixth each are: a
level of 0, 12, 100, 250 or 1,000 plus noise of up to 4 in steps of 1/256; the
same with a slope of up to 0.5 per period; the same with a seasonal shape of
period 4 and up to 8; the same with both a slope and a shape of period 12;
intermittent counts, zero or 1 to 12 in about a third of periods; and prices
from 19.99 that change by up to 20 cents in about one period of eight. Their
initial states are computed in binary64 from the first two cycles. Each
reported log likelihood was compared with the one given by the sum of squares
of the exact recursion at the same coefficients, in units of `n * f64::EPSILON * max(|l_A|, n)`.
The sample takes both fits as their searches end, before one goes on from a limit:

- The centred fit was within 0.13 units, as given and shifted.
- The fit as given was within 12.1 units as given and within 1.4e5 units shifted.
- As given, the centred fit was returned 16 times, each truly higher; 3
  qualified forecasts changed and none was lost.
- Shifted, it was returned 2,015 times. 135 of these had the same coefficients
  as the fit as given and more accurate reported values. 2 were truly lower by
  at most 0.013 units, between two refused fits. 443 refused forecasts became
  qualified, 122 qualified forecasts changed and none was lost.
- Shifted, the fit as given was refused and the centred fit qualified in 781
  fits. 443 of them (56.7%) returned the qualified centred fit; the other 338
  kept the refused fit as given. As given, this happened in no fit.

The rule compares reported values. When rounding raised the reported log
likelihood of the fit as given above that of the centred fit by more than the
margin, the fit as given is kept even when it is refused and the centred fit
qualifies; a series far from zero can therefore still be refused for rounding. Weekly sales of 119 to
177 on top of one billion over 26 weeks, with an additive trend, are such a
case: the fit as given fails its objective check and reports the higher log
likelihood, although the centred coefficients give exactly the smaller sum of
squares. Moving the series nearer to zero before fitting avoids this.

## Stability of AAA and AAdA fits

For AAA and AAdA the likelihood can be largest at coefficients where the
effect of a past observation on the forecasts grows instead of fading. The
fit never stops there: the search counts a point only when a test proves that
the effect of every past observation on every forecast decays. The four other
forms never run the test, because that effect decays at every coefficient
their fit can produce; their outputs are unchanged by it.

The condition and the stability test are stated in full in the next section
and checked against `tests/fixtures/ets_stability`. Further reading, not
consulted for this implementation:

- R. J. Hyndman, M. Akram and B. C. Archibald (2008), "The admissible parameter
  space for exponential smoothing models," *Annals of the Institute of
  Statistical Mathematics* 60(2),
  [DOI](https://doi.org/10.1007/s10463-006-0109-x).
- I. Schur (1917), "Über Potenzreihen, die im Innern des Einheitskreises
  beschränkt sind," *Journal für die reine und angewandte Mathematik* 147,
  [DOI](https://doi.org/10.1515/crll.1917.147.205).
- A. Cohn (1922), "Über die Anzahl der Wurzeln einer algebraischen Gleichung in
  einem Kreise," *Mathematische Zeitschrift* 14,
  [DOI](https://doi.org/10.1007/BF01215894).

The stability test and the reduction step follow from the recursion above.

### The condition

Write a = alpha, b = beta, g = gamma, p = phi (p = 1 without damping) and
S_m(z) = 1 + z + ... + z^(m-1). With B the backshift operator, the recursion
gives `(1 - pB) b_t = beta e_t`, `(1 - B) l_t = (p beta B / (1 - pB) + a) e_t`,
`(1 - B^m) s_t = g e_t` for the season updated at t, and
`y_t = B l_t + p B b_t + B^m s_t + e_t`. Multiplying by `(1 - pB)(1 - B^m)`,
which every denominator divides because 1 - B divides 1 - B^m, gives

```text
(1 - pB)(1 - B^m) y_t = theta(B) e_t
theta(B) = (1 - pB)(1 - B^m) + B S_m(B) (p b B + a (1 - pB))
         + p b B (1 - B^m) + g B^m (1 - pB)
```

With B = 1/z and a factor z^(m+1), theta becomes

```text
P(z) = S_m(z) [(z - 1 + a)(z - p) + p b z] + g (z - p).
```

The innovations, and therefore the one-step forecasts `y_t - e_t`, follow from
the observations through `(1 - pB)(1 - B^m) / theta(B)`. The weight of an
observation k periods back decays geometrically in k when every root of P
lies strictly inside the unit circle, and does not decay when a root lies on or
outside it and is not cancelled. With strictly positive a, b and g no root of P
is cancelled: P(1) = m (a (1 - p) + p b) + g (1 - p) > 0, at every other m-th
root of unity w the sum S_m(w) is zero and P(w) = g (w - p) is not, and for
p < 1, P(p) = S_m(p) p^2 b > 0. Every forecast at a later horizon is a fixed
linear function of the final states, and in the state form the matrix that
carries a state into the next one with the observation given has the
characteristic polynomial (z - 1) P(z). Its factor z - 1 belongs to adding one
to the level and subtracting one from every season, which changes no forecast.
Every answer key of the stability tests in the crate's repository, in
`tests/fixtures/ets_stability`, was decided by two routes that agree: an exact
reduction of P in rational arithmetic, and the eigenvalues of that matrix
computed at 80 digits. The folder holds the generator that runs both routes
and a manifest of hashes that the tests check; the tests themselves rerun the
exact route on every key.

The fit's transformation makes every gain strictly positive (alpha at least
1e-4, beta at least 1e-4 times alpha, gamma at least 1e-4 times 1 - alpha,
phi from 0.8 to 0.98),
so the condition is exact for every point the fit evaluates. It is not offered
for the fixed-parameter functions, which accept zero gains.

For the four other forms the same steps give z - 1 + a for ANN, whose root
1 - a lies in (0, 1); `(z - 1 + a)(z - p) + p b z` for AAN and AAdN, which is
inside by the quadratic test below because p (1 - a) < 1 and
`1 + p (1 - a) - |a + p b - p - 1| = a (1 - p) + p b > 0`; and
`(z - 1 + a) S_m(z) + g` for ANA. For ANA,
`P(z) = (z^m - 1) T(z)` with `T(z) = 1 + a / (z - 1) + g / (z^m - 1)`. For
|w| >= 1 the real part of 1 / (w - 1) is at least -1/2, so the real part of T
is at least 1 - (a + g) / 2 > 0 outside the unit circle, away from the m-th
roots of unity, where P equals g or, at 1, m a + g. So no root of P lies on or
outside the circle.

### The test

In descending powers, P has the coefficients

```text
[1, a + p b - p, V (m - 2 times), V + g - 1, p (1 - a - g)],  V = a (1 - p) + p b.
```

Let Q be monic of degree d with real coefficients and constant t, and let
`Q*(z) = z^d Q(1/z)`. If |t| >= 1, the product of the root moduli is at least
one and some root is not inside. Otherwise, on the unit circle
|Q*(z)| = |Q(z)| > |t Q*(z)| where Q has no root there, so by Rouché's theorem
`Q - t Q*` has as many roots inside as Q. That difference is
`z (1 - t^2) R(z)` with R monic of degree d - 1, so Q has all d roots inside
exactly when R has all d - 1 inside. A root of Q on the circle is also a root
of Q* and so of R, and the equivalence holds there too. For the coefficients
above the step is

```text
[1, u, v, ..., v, w, t]  ->  [1, (u - t w) / n, v / (1 + t), ..., v / (1 + t), (w - t u) / n],
n = 1 - t^2,
```

so the repeated middle survives as one number and its last copy becomes the
next w. After m - 1 steps the quadratic z^2 + u z + t remains, whose roots lie
inside exactly when |t| < 1 and |u| < 1 + t. The test therefore needs O(m)
work and constant storage.

Every quantity is held as a closed interval of binary64 numbers. Each
operation rounds to nearest and widens the lower end one representable number
down and the upper end one up, so the interval contains the exact result for
every point of its operands. A comparison counts only when it holds on the
whole interval, an interval with an infinite or NaN end decides nothing, and a
point that is not decided counts as outside. A point the test calls inside is
therefore inside. Each step divides by n instead of carrying a leading
coefficient, and n is computed from the square of t, so the intervals stay
narrow; in the crate's repository tests, points a relative 2^-30 inside the boundary at periods 7,
12 and 52 are proven inside, and every point outside, including the point one
double outside the boundary, is called outside.

### How the fit uses it

A point that is not proven inside has an infinite cost, so it cannot be the
answer, and no observation is filtered there. A start that is not proven
inside moves along the segment between it and an anchor that is proven
inside: the start with its trend coordinate at 0 (the smallest beta, the
start's alpha, gamma and phi kept); if that is not proven inside, the smallest
gains with the start's own phi; and if that is not either, the corner z = 0
(the smallest gains, and phi = 0.8 for AAdA). Thirty bisection steps from the
anchor toward the start find a point of the segment that is proven inside,
within 2^-30 of the segment's length of a point that is not, and the start
becomes the point halfway from the anchor to it, or that point itself if the
halfway point is not proven inside. Each
start keeps its own direction from its anchor and stays away from the
boundary. At periods 7, 12, 52, 168 and 365 the crate's repository tests prove
the first anchor of every start that is not inside, so there the starts keep
their own alpha, gamma and phi; at those periods and at 500 the tests find
every two repaired starts more than 0.15 apart in some coordinate. At longer
periods an AAA start can fall back to the smaller gains, and the starts stay
distinct. A start with no anchor proven inside would be skipped without any
evaluation; the crate's repository tests prove the corner inside at every
period from 2 to 200, at a sample of larger periods and at the largest
admitted period, 10,000, so there it does not happen. Because every point
that is not proven inside has an infinite cost and every start is proven
inside, the search returns only points proven inside. Starts that are already
inside, and every point inside, are evaluated exactly as without the test.

The search can therefore take another path than it would without the test and
end at another point, with a lower or a higher likelihood. A fit that qualified
at a point inside the region can then be refused, for example when the new
path reaches a higher likelihood at a computational bound, and a fit that was
refused can qualify.

Qualification checks the fitted point and the points next to it: each normalized
coordinate moved by 1e-5 (called the score step) and by 5e-6, up and down.
If any of them is not proven inside, the fit has stopped against the boundary
of the region and is not an interior stationary point. When no step from there
stays inside and lowers the cost (see "At a limit"), it is refused with
`FitReason::StabilityLimited`, no score is computed, and `Fit::forecast`
refuses with the message "ets: the fitted AAA or AAdA coefficients are within
the score step of the boundary of the region where the effect of a past
observation on every forecast decays, so the fit is not an interior stationary
point". As with a computational bound, this does not prove that the
constrained optimum is a poor forecast; the module does not certify it.

How often this refuses was observed on Linux x86-64 with the ignored test
`two_samples_of_seasonal_trend_fits` in `tests/ets_stability_samples.rs` of the
crate's repository. Of 2,600 AAA and AAdA fits of ordinary synthetic histories
(periods 4, 7, 12 and 52), 933 qualify and 51 are refused with this reason; an
earlier version of the fit, without the test, stopped outside the region in 55 of
them, all at period 52, and 15 of those qualified. Of 1,536 fits of histories simulated from AAA
and AAdA with gains that are often outside the region (periods 7, 12 and 52),
428 qualify and 909 are refused with this reason; the earlier version stopped
outside in 922 and 545 of those qualified. Every set of gains of that sample lies outside the region at
period 52, where most such fits refuse with this reason.

The test adds m - 1 interval steps to each evaluation, start and
qualification point of an AAA or AAdA fit, in the fit as given and in the
centred fit alike. A fit needs at least two cycles, so these steps number less
than half the observation visits of the same evaluation, plus, for each of the
two fits, at most 4 * 35 + 1 + 4 * k further tests for the starts and the
qualification, and one for each call of `Fit::forecast`. The work admission does not count them: counting them would refuse inputs admitted by
the observation-visit limit, and the extra work stays within a fixed multiple of
the counted work.
The ignored test `seasonal_trend_fit_times` in `tests/ets_timing.rs` of the
crate's repository times one fit for periods 4, 7, 12, 52, 365 and 10,000,
the last with the largest admitted budget.

Since a fitted AAA or AAdA recursion is always proven stable, the rule that
refuses a flat history does not encounter a fit whose recursion is unstable (see
the flat-history paragraphs above), though a recursion near the boundary can
still let rounding grow for many periods.

## Data scale limits

`filter` and the fit's final filter work in the units of the data. They return
an error when a squared innovation overflows, and when a nonzero innovation is
so small that its square rounds to zero. Innovations scale with the data, so
very large and very small units both fail. On the nonseasonal series
`[3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10]` with initial level 4 and `alpha = 0.5`,
multiplied by a common scale:

- `filter` answers at 1.5e153 and returns an error at 1e154 and above.
- `filter` answers at 1e-158 and returns an error at 1e-159 and below, which
  includes 1e-170. Other series reach this limit at other scales, because it
  depends on the smallest nonzero innovation.
- From about 1e-154 down to the lower limit, the sum of squared innovations is
  a subnormal number and keeps fewer significant digits.
- `fit_smoothing` divides the data by its largest magnitude for the solver, but
  its final filter recomputes the sum of squares in the original units. It
  returns an error at 1e200 and at 1e-200. Its centred fit (see "Series far from
  zero") recomputes the sum of squares in the original units too. Its limits lie
  near those of `filter` and depend on the fitted errors.

Rescale such data to a moderate unit before filtering or fitting, and convert
the forecasts back.

## Example

```rust
use marketing::ets::{Model, Parameters, State, Trend, filter};
let model = Model { trend: Trend::None, seasonal_period: None };
let parameters = Parameters { alpha: 0.5, beta: None, gamma: None, phi: None };
let initial = State { level: 10.0, trend: None, seasons: vec![], phase: 0 };
let result = filter(&[12.0, 11.0], model, parameters, &initial)?;
assert_eq!(result.fitted(), &[10.0, 11.0]);
assert_eq!(result.forecast(2)?, vec![11.0, 11.0]);
# Ok::<(), marketing::Error>(())
```
