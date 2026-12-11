# Exponential-gamma limit models and identification rule

The answer key of `tests/support/exponential_gamma_limit_checks.rs` (unit tests of `src/exponential_gamma/limits.rs`).
It was computed with mpmath by `tools/reference/exponential_gamma_limits/generate.py`, which never calls the crate.
Besides the limit models and the identification rule, it holds the best point at the lower wall of the fit's search
box in `alpha`, against which a fit on data with a cancellation at `t = 0` is compared.

## The model and its two limit models

Each customer's time to cancellation is exponential with the customer's own rate, and the rates are gamma with shape
`r` and rate parameter `alpha`. The survival is `S(t) = (alpha / (alpha + t))^r` and the density
`f(t) = (r / alpha) (alpha / (alpha + t))^(r + 1)`, stated in Donald G. Morrison and David C. Schmittlein (1980),
"Jobs, Strikes, and Wars: Probability Models for Duration", *Organizational Behavior and Human Performance* 25(2),
224–251, DOI 10.1016/0030-5073(80)90065-3, equations (11) and (10) on page 231. A history `(t, d, w)` contributes
`ln f(t)` when the customer cancelled at `t` (`d = 1`) and `ln S(t)` when the customer is still active at `t`
(`d = 0`), as Marnik G. Dekimpe and Donald G. Morrison (1991), "A Modeling Framework for Analyzing Retail Store
Durations", *Journal of Retailing* 67(1), 68–92, Appendix B on page 91, state for completed and uncompleted
durations. Over shares `s_i` of the weights that sum to one, with `L = ln(1 + t / alpha)`, the mean log
likelihood is

    l(r, alpha) = D (ln r - ln alpha) - sum s_i (r + d_i) L_i,    D = sum s_i d_i,    m = sum s_i t_i.

A history counts when its share, formed as the fit forms it in binary64 (each weight divided by the largest, then by
the total of those ratios), is positive. `D0` is the counted share of cancellations at `t = 0`, `P` the counted share
with `t > 0`, `m2 = sum s t^2` and `mc = sum s d t`.

Everything below is derived here; none of it is printed in the articles above.

- **No dropout**, `S(t) = 1` for every customer: the limit `r -> 0`. Its mean is `0` when `D = 0` and minus infinity
  when `D > 0`.
- **Common dropout**, one rate `lambda` for every customer: the limit `r, alpha -> infinity` with `r / alpha = lambda`.
  From `t - t^2 / (2 alpha) <= alpha ln(1 + t / alpha) <= t` and `0 <= L <= t / alpha`,
  `|l - (D ln lambda - lambda m)| <= (lambda m2 / 2 + mc) / alpha`, so the mean tends to `D ln lambda - lambda m`, the
  mean of exponential lifetimes with rate `lambda`, at the rate `1 / alpha`. It is highest at `lambda = D / m`, where
  it is `D (ln D - ln m - 1)`; without a cancellation its supremum is `0` at `lambda -> 0`, which is no dropout.
- **No other limit when no cancellation is at `t = 0`.** Along any other way to the boundary of `(0, inf)^2` the mean
  falls to minus infinity or stays below one of these two values: `r -> infinity` gives minus infinity, and
  `alpha -> 0` gives at most `D ln D - D - D ln(P A + K0) - Kc0` with `A = -ln alpha`, `K0` and `Kc0` constants of
  the data, which tends to minus infinity when `D > 0`, and at most `0` when `D = 0`. So the supremum of `l` is the
  largest of an interior maximum and the two limit values, and when it exceeds both it is attained inside.
- **A sufficient condition for an interior maximum.** With `r` profiled out (`r = D / sum s L`), the mean at large
  `alpha` is `D (ln D - ln m - 1) + Q / alpha + O(alpha^-2)` with `Q = D m2 / (2 m) - mc`. When `Q > 0` the
  likelihood has an interior maximum above the common-dropout limit. For exponential lifetimes without censoring `Q`
  is zero in expectation, so data from one common rate lie at the boundary and either outcome occurs.
- **No cancellation.** `l = -r sum s L < 0` at every point, and every sequence along which `l -> 0` has `S(t) -> 1`
  at every `t` (`ln(1 + c y) <= c ln(1 + y)` for `c >= 1`), so the supremum is the no-dropout law.
- **The identification rule.** In `(ln r, ln alpha)` the log likelihood of an active customer at `t > 0` has gradient
  proportional to `(1, -g(x))`, `x = t / alpha`, `g(x) = x / ((1 + x) ln(1 + x)) = (1 - e^-y) / y` with
  `y = ln(1 + x)`, strictly decreasing and above `1 / (1 + x)`; a cancellation at `t` has gradient
  `(1 - r L, -1 / (1 + x) + r L g(x))`; a cancellation at `t = 0` has `(1, -1)`; an active customer at `t = 0`
  contributes nothing. Two kinds `(t, d)` of histories always have gradients that are independent somewhere (for
  example as `r -> 0`), so a direction that leaves every history's likelihood unchanged at every point exists
  exactly when all counted histories other than active customers at `t = 0` are of one kind. With a positive mean
  time served that kind has `t > 0`: either no cancellation and one time (only `S(t)` is fixed), or cancellations at
  one time and nothing else with `t > 0` (only `f(t)` is fixed). In the second case the profile over `r` is
  `-D (ln(t h(x)) + 1)` with `h = 1 / g` strictly increasing, so the mean rises strictly with `alpha` toward the
  common-dropout limit at `lambda = 1 / t`. In both cases the supremum is a limit model with no free parameter.
- **A cancellation at `t = 0`.** With `alpha = m e^-A`, `L_i = A + ln(t_i / m) + ln(1 + alpha / t_i)` exactly, and
  along `r = D / (P A + K)`, `K = sum over t > 0 of s ln(t / m)`,
  `l = D ln D - D ln(P A + K) - D ln m + D0 A - D - Kc - E` with `Kc` the same sum over cancellations and
  `0 < E <= (r + 1) e^-A m / t_min`. When `D0 > 0` this tends to `+infinity` like `D0 A - D ln A`: the likelihood has
  no maximum. Along the path `S(t) -> e^(-D / P)` for every `t > 0`, a law in which a share of customers leaves at
  once and the rest never leaves; every such share, and the law in which everyone leaves at once, is the end of a
  path along which `l -> +infinity`. A stationary point with a negative definite Hessian is then a local maximum.
- **The best point at a fixed `alpha`.** With `M = sum s L` over the counted histories and `C` the same sum over the
  counted cancellations, `l(r, alpha) = D ln r - D ln alpha - r M - C`. For `D > 0` it is strictly concave in `r`
  (and in `ln r`), tends to minus infinity at both ends, and is highest at `r = D / M`, where it is
  `D (ln D - 1 - ln alpha - ln M) - C`. The fit searches `ln(alpha / m)` in `[-12, 12]`; at its lower wall,
  `alpha_w = m e^-12`, this value `W` is the highest mean at that `alpha` (for `r` inside or outside the search's
  range). When the data have a cancellation at `t = 0`, a point that the fit keeps with a mean not above `W` is not
  the highest point of its search box: the likelihood rises out of the box toward the cancellation at `t = 0`.

## Files

- `inputs.json`: 39 bases in twelve families (below), each with its histories `(t, cancelled, weight)`; every
  JSON number is used at its exact binary64 value.
- `expected.json`: for each base, which histories count, the flags `counted_cancellation` (`D > 0`),
  `cancellation_at_zero` (`D0 > 0`) and `flat` (the identification rule), `D`, `m`, the no-dropout mean, the
  common-dropout rate and mean with their magnitude `M = D (1 + |ln D| + |ln m|)`, the label of the base, `Q`, the
  local maxima of the likelihood, and for a base with a cancellation at `t = 0` the path and the `alpha` below which
  the likelihood climbs back above its best local maximum. Under `walls`, for each base with a cancellation: the
  wall's `alpha_w`, `r_w` and mean `W` with their magnitude `Mw = D (1 + |ln D| + |ln alpha_w| + |ln M_w|) + C_w`,
  whether `r_w` lies in the search's range `[e^-12, e^12]`, and for a base with a cancellation at `t = 0`, `W` less
  the common-dropout mean and less the best local maximum. It also states the tolerances of the tests.
- `manifest.json`: the SHA-256 and size of every other file, the generator's SHA-256, the SHA-256 of
  `tests/fixtures/exponential_gamma/inputs.json` (the source of the base `t0_pooled_weights`), and the Python and
  mpmath versions. The generator's SHA-256 is that of the run that wrote the key. Since that run the generator has
  changed only in its docstring and in the `model` text it writes, and the `model` text in `manifest.json` was
  edited by hand to the same words.
- `requirements.txt`, `LICENSE-MIT`, `LICENSE-APACHE`, `LICENSE-mpmath`.

## Routes

1. **Limit means.** Route one: the closed forms at 50 digits on the exact shares. Route two: the full model's mean,
   which does not use the closed forms, at a point on the path to the limit at 120 digits (common dropout at
   `alpha = c m`, `r = lambda alpha`; no dropout at `r = 1 / c`), for `c = 1e30` and `1e60`. At `c = 1e60` route two
   must lie within `1e-40 (1 + M)` of route one, and its distance to route one (at 120 digits) must fall by at least
   `1e20` from `c = 1e30` to `1e60`. Where `D > 0`, no dropout must fall by more than `D ln(1e30) / 2` between the two
   (for the family `rate_underflow`, whose cancelled share is `1e-300`, between `c = 1e330` and `1e660` by more than
   `D ln(1e330) / 2`, since at `c = 1e30` the term `r sum s L` still outweighs `D ln c`). For the family
   `wall_underflow`, where `t / m` is `1e200` and the common-dropout path converges like `t / (c m)`, route two of the
   common-dropout mean is taken at `c = 1e230` and `1e260` in place of `1e30` and `1e60`, with the same bars.
2. **Local maxima and the label.** Route one: the profile over `r` on the grid `ln(alpha / m) = -60, ..., 60` in
   steps of `1/16` at 50 digits, each local maximum on the grid refined by a root of the profile's derivative. Route
   two: `findroot` on both scores. Both must agree within `1e-35 (1 + |l|)`, with a negative definite Hessian. A
   base is `interior` when its best local maximum exceeds the common-dropout mean by more than `1e-30 (1 + |l|)`,
   `limit` when no grid value reaches that mean and the profile still rises at the right end of the grid,
   `unbounded` when it has a cancellation at `t = 0`, and `no_cancellation` when `D = 0`. A base with no cancellation
   at `t = 0` and `Q > 0` must be `interior`. The bases of the family `rate_underflow` are `not_classified`: every
   mean there is of order `1e-297`, and the thresholds above are absolute at that scale. For the family
   `wall_underflow` route one runs at 320 digits: there `1 + S / m` in the profile's form (the profile less the
   common-dropout mean, written to keep its relative precision at large `alpha`) is between about `1e-224` and
   `1e-172` and cancels at 50 digits.
3. **The flags.** Exact rational arithmetic on the counted histories. Numerically, at 50 digits: two points of one
   level set of the likelihood of the base's first kind must give the same mean within `1e-45 (1 + |l|)` on a flat
   base, and means that differ by more than `1e-10` on any other base.
4. **The path of a cancellation at `t = 0`.** The full model's mean at 60 digits against the asymptotic form above,
   within `1e-40 (1 + |l|)` for `A >= 100`, strictly rising from `A = 100` to `A = 1e6`, where it must exceed the
   common-dropout mean and every local maximum.
5. **The wall of the search box**, for each base with a cancellation. Route one: the closed form above for `r_w` and
   `W` at `alpha_w = m e^-12`, at 50 digits. Route two, which does not use it: the full model's mean `l(e^u, alpha_w)`
   maximised over `u = ln r` by golden-section search on `[-800, 800]` at 80 digits until the bracket is narrower
   than `1e-35`. They must agree within `1e-40 Mw` on `W` and `1e-30` relative on `r_w`.

Largest disagreement between the routes, relative to the stated scale, over the whole key: common-dropout means
`1.0e-51`, no-dropout means `3.5e-61`, local maxima `1.1e-51`, the `t = 0` path `3.6e-44`, the wall's mean
`2.2e-51` and its `r` `2.7e-36`.

The crate-facing numbers are rounded to the nearest binary64 number from a 45-digit decimal string; the generator
stops if the 40-digit string rounds differently.

## Tolerances of the tests

- The common-dropout mean within `8 (n + 4) u M` and its rate within `8 (n + 4) u` relative, `u = 2^-53`, `n` the
  number of histories; when the rate is below `2^-1022`, the rate within `8 (n + 4) u` relative plus `2^-1074`, half
  the subnormal spacing for the crate's rounding and as much for the key's. Each share carries at most `(n + 3) u` relative error (a division by the largest weight,
  `n - 1` additions, a division by the total), the sums `D` and `m` add at most `n u`, a logarithm of a value with
  relative error `e` has absolute error at most about `e + u |ln|`, and the last operations add a few `u M`; the
  total is below `(4 n + 16) u M`, and the tolerance allows twice that.
- The no-dropout mean exactly `0` or minus infinity, and every flag and which histories count exactly.
- The wall: `alpha_w` within `(4 n + 17) u` relative, `r_w` within `4 (3 n + 11) u` relative, and `W` within
  `20 (n + 4) u Mw`. These are twice a first-order count of the roundings of the crate's operations (shares, `D`,
  `m`, `alpha_w = m e^-12`, each `ln(1 + t / alpha_w)`, the sums `M_w` and `C_w`, three logarithms, three
  subtractions, a product and a subtraction), assuming the platform's `exp`, `ln` and `ln_1p` within two units in the
  last place and every counted share a normal number. Where the high-precision difference between `W` and a mean
  `k` exceeds the bar on `W` plus `u |k|`, the crate's comparison "`W` at least `k`" must agree with its sign.

## The bases

| Family | Bases | Labels |
|---|---|---|
| `no_cancellation`: no cancellation, at several times, at one time (flat) and a single customer (flat) | 3 | 3 `no_cancellation` |
| `zero_weights`: cancellations with weight zero (one at `t = 0`), and a cancellation whose share rounds to zero | 3 | 2 `no_cancellation`, 1 `interior` |
| `one_time`: all histories at one positive time, all cancelled (flat, three bases) or mixed | 4 | 4 `limit` |
| `distinct_times`: cancellations at two or more times, with and without active customers | 3 | 1 `limit`, 2 `interior` |
| `cancellation_at_zero`: the smallest such base, two small ones, and `pooled_weights` | 4 | 4 `unbounded` (two with a local maximum) |
| `weights`: weights over 300 orders of magnitude, fractional weights | 2 | 1 `interior`, 1 `limit` |
| `scale`: times near `4e180` and near `2.4e-181` | 2 | 2 `interior` |
| `near_common_dropout`: exponential lifetimes with one rate, 25 to 200 customers, with and without censoring | 8 | 7 `limit`, 1 `interior` |
| `interior`: gamma rates of shape 1 to 3, 60 to 200 customers | 4 | 4 `interior` |
| `whole_days`: times rounded down to whole periods, with same-period cancellations at `t = 0`; 30 to 200 customers | 3 | 3 `unbounded` (two with a local maximum) |
| `rate_underflow`: a cancelled share of `1e-300` at a mean time of `1e10` or `1e30`, so that `D / m` is subnormal or rounds to zero | 2 | 2 `not_classified` |
| `wall_underflow`: a cancellation at `t = 0` and an active customer at `t = 1e-100` with weight `1e-200`, so that `alpha_w` (about `6.1e-306`) is a normal number and `alpha_w M_w` (about `3e-503`) rounds to zero in binary64 | 1 | 1 `unbounded` (no local maximum) |

Five bases are flat. Every `interior` base has `Q > 0` and every `limit` base `Q <= 0`; this is an observation on
these bases, since `Q > 0` is only sufficient. On `t0_local_maximum` the likelihood climbs back above its local
maximum at `alpha = 4.2e-3` (`ln(alpha / m) = -6.0`); on `t0_pooled_weights` only at `alpha = 2.6e-28`
(`ln(alpha / m) = -65.5`). On the whole-period bases it climbs back at `ln(alpha / m) = -10.8` (`whole_days_0`) and
`-11.3` (`whole_days_1`), inside the search box: there the wall's mean `W` lies above the local maximum, by `0.074`
and `0.042`, as on `t0_local_maximum` (by `0.81`); on `t0_pooled_weights` it lies `0.71` below. On `whole_days_2`
the profile has no local maximum and `W` lies `0.44` below the common-dropout mean. On `wall_product_underflow` the
profile has no local maximum and `W`, about `1156.13`, lies `466.4` above the common-dropout mean. On the two
`rate_underflow` bases `r_w` is about `8e-302`, and on `wall_product_underflow` about `2.1e197`, outside the
search's range of `r`; on every other base it lies inside.

The inputs are synthetic: invented small bases, and draws from Python's `random.Random` with recorded seeds (dyadic
uniforms), mpmath logarithms at 50 digits and exact rounding up to multiples of `1/1024`, so that no platform `ln` or
`exp` enters an input. The exception is the family `whole_days`: per customer, with `random.Random(seed)`,
`lam = gammavariate(shape, 1 / alpha)`, `life = expovariate(lam)`, `join = uniform(0, window)`, and the time served
`min(life, window - join)` rounded down to a whole period (cancelled when `life <= window - join`); shape `1.4`,
`alpha = 10`, window 90, 50 customers, seed 1; shape `0.7`, `alpha = 3`, window 60, 30 customers, seed 3; shape
`1e9`, `alpha = 1e10` (one rate `0.1` within about `1e-4`), window 90, 200 customers, seed 5. These Python functions
use the platform's `ln` and `exp`; the generator records the SHA-256 of each base's rows and stops when a replay
differs. One base is the data set `pooled_weights` of `tests/fixtures/exponential_gamma`. No customer
data and no published observations. Original inputs, generator and prose are MIT OR Apache-2.0; the mpmath notice
remains.

## Replay

```sh
python -m pip install -r requirements.txt
KEY=$(mktemp -d)
python3 -B tools/reference/exponential_gamma_limits/generate.py generate "$KEY"
python3 -B tools/reference/exponential_gamma_limits/generate.py seal "$KEY"
```

`inputs.json` and `expected.json` must be identical to the files here. The run took 3 minutes 49 seconds on Linux x86-64
(Python 3.13, mpmath 1.3.0, one process).
