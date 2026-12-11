# Exponential-gamma forecasts at a model limit

The answer key of `tests/exponential_gamma_limit_forecasts.rs`: the checked forecasts of an exponential-gamma fit at
each of its two model limits. It was computed with mpmath by
`tools/reference/exponential_gamma_limit_forecasts/generate.py`, which never calls the crate.

## The model and its limits

Each customer's time to cancellation is exponential with the customer's own rate, and the rates are gamma with shape
`r` and rate parameter `alpha`, so that the survival is `S(t) = (1 + t / alpha)^-r`. The fit keeps one of two limit
models where the likelihood rises toward it (derived in the module documentation of `exponential_gamma`):

- no dropout, `S(t) = 1`, the limit as `r` falls to zero at a fixed `alpha`;
- common dropout, `S(t) = exp(-lambda t)` with one rate `lambda`, the limit as `r` and `alpha` grow with
  `r / alpha = lambda`. A rate of zero is the no-dropout law.

With `lambda = 0` for no dropout, the remaining lifetime after any time served `t` is exponential with rate
`lambda`, and the forecasts are (derived here):

| Forecast | `lambda > 0` | `lambda = 0` |
|---|---|---|
| `survival(t)` | `exp(-lambda t)` | `1` |
| `retention(t, h)` | `exp(-lambda h)` | `1` |
| `expected_lifetime(t)` | `1 / lambda` | unbounded (`None`) |
| `median_lifetime(t)` | `ln 2 / lambda` | unbounded (an error) |
| `discounted_lifetime(t, delta)` | `1 / (lambda + delta)` | `1 / delta` |

## The files

`inputs.json` holds 2,296 cases: the model (`no_dropout`, or `common_dropout` with its `rate`), the forecast and its
arguments, each a binary64 number written in its shortest decimal form (or `"nan"`, `"inf"`, `"-inf"`) together with
its bits. Rates: `0`, the smallest subnormal number, `1e-310`, three neighbouring subnormal numbers around
`ln 2 / MAX` and three around `1 / MAX` (where `ln 2 / lambda` and `1 / lambda` meet `MAX`, the largest binary64
number), `2^-1022`, `1e-300` to `1e300`, `4.5e307` and `MAX`, and the no-dropout model. Times from `0` (and `-0`) and
the smallest subnormal number to `MAX`, with `-ln(2^-1022)` rounded, where `exp(-t)` meets the smallest normal
number, and times just below and above it (`708.39`, `708.4`); horizons from the same set at `t = 0`, `3` and
`1e300`; discount rates from the smallest subnormal number to `MAX`, at `t = 0` and `1e300`. Every combination of a rate with the arguments of each forecast,
plus arguments that the forecasts refuse (a negative, NaN or infinite time or horizon, a discount rate that is not
finite and positive) and rates that a fit never returns (negative, NaN, infinite).

`expected.json` holds, per case, one of:

- `kind: "value"`: the value at 50 significant digits, the label `in_range` (inside
  `[2^-1022 (1 + 1e-12), MAX (1 - 1e-12)]`), `out_of_range` (outside `[2^-1022 (1 - 1e-12), MAX (1 + 1e-12)]`) or
  `near_threshold` (between), and the distances of route 2 below;
- `kind: "unbounded_mean"` or `"unbounded_median"`;
- `kind: "error"` with the expected error text.

Counts: 1,673 `in_range`, 469 `out_of_range`, 46 `near_threshold`, 6 unbounded means, 6 unbounded medians, 96 errors.

## Two routes

1. The closed forms of the table at 60 significant digits, stored to 50.
2. The full model's forecast, never the closed form, at two points on the path to the limit model, at 120 digits:
   survival `(1 + t / alpha)^-r`, retention `((alpha + t) / (alpha + t + h))^r`, expected remaining lifetime
   `(alpha + t) / (r - 1)` (unbounded for `r <= 1`), median `(alpha + t) (2^(1/r) - 1)`, and the discounted remaining
   lifetime as the integral of `exp(-delta u) (1 + u / (alpha + t))^-r` over `u > 0` (`mp.quad`). The path is
   `r = K`, `alpha = K / lambda` for `lambda > 0`, and `r = 1 / K`, `alpha = 1` for `lambda = 0`, at
   `K1 = 1e40 (1 + q)^2` and `K2 = 1e40 K1` with `q = lambda (t + h)`. For survival and retention both routes add the
   digits of `q` to their precision.

For every value route 2 at `K2` lies within `1e-40` of route 1, relative (the largest distance is `7.4e-78`), and the
distance falls by at least `1e20` from `K1` to `K2` (the smallest fall is `1e40`), or both are below `1e-100`. For the
unbounded answers the full model's `r = 1 / K` is below one, so its mean is unbounded, and its median at `K1` exceeds
`MAX` and grows to `K2`.

## The bars of the test

`u = 2^-53`, `L = -ln` of the key's value (derived in the module documentation of `exponential_gamma`): survival and
retention within `2 (L + 2) u` relative, and exactly `1` at `lambda = 0`; the expected lifetime and the discounted
`1 / delta` within `2u`; the median and the discounted `1 / (lambda + delta)` within `4u`. `out_of_range` must give
the error "The exponential-gamma calculation exceeds the finite numerical range."; `near_threshold` either an answer
within the bar or that error. Every answer carries the warning of its limit.

The inputs are invented binary64 numbers; no platform function computes them. No customer data and no published
observations. Original inputs, generator and prose are MIT OR Apache-2.0; the mpmath notice remains.

## Replay

```sh
python -m pip install -r requirements.txt
python3 -B tools/reference/exponential_gamma_limit_forecasts/generate.py generate /tmp/key
python3 -B tools/reference/exponential_gamma_limit_forecasts/generate.py seal /tmp/key
```

`inputs.json` and `expected.json` must be identical to the files here. The run took about 3 minutes on Linux x86-64
(Python 3.13, mpmath 1.3.0, one process), and a second run gave identical files.
