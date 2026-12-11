# Gamma-gamma means at a model limit

The answer key of `tests/support/gamma_gamma_limit_forecast_checks.rs` (unit tests of `src/gamma_gamma.rs`): the
means that `gamma_gamma::Fit::population_mean` and `gamma_gamma::Fit::conditional_mean` return under
`FitStatus::AtModelLimit`, from the kept limit model's own parameters. It is written by
`tools/reference/gamma_gamma_limit_forecasts/generate.py`, whose docstring describes the bases, the two parts of the
key and their two routes.

The model is that of Peter S. Fader and Bruce G. S. Hardie (2013), "The Gamma-Gamma Model of Monetary Value", the
authors' technical note, equation 1b and the population and conditional means,
<https://www.brucehardie.com/notes/025/gamma_gamma.pdf>. The two limit models are derived in the module documentation
of `src/gamma_gamma/limits.rs`, and the means at each limit in "Means at a model limit" in the module documentation of
`gamma_gamma`.

## The parts of the key

1. `models`: the population mean and the conditional means at given histories of a limit model at given parameters
   (a common spend rate `p, rate`; no spend variation `q, scale`), from ordinary values to the ends of the binary64
   range, with `q` at, just below and just above one. Route one: the closed limit forms. Route two: the full model's
   means far along the limit's path, and for the population mean of no spend variation the mean of the inverse gamma
   law by term-by-term and numerical integration.
2. `fits`: both limit models fitted to each of ten synthetic bases, with the means of each at its fit: purchases with
   one law for every customer in dollars and in cents, subscription prices in dollars and in cents, prices at
   quantiles of an inverse gamma law with shape 0.8 (where the population mean of no spend variation does not exist)
   and 1.5, the same bases times `1e290` and `1e-300`, weights from `1e-6` to `1e6`, and repeat counts from `10^6` to
   4,294,967,295. Route one: the closed-form center and the root of the shape equation by bisection. Route two: a
   direct maximization of equation 1b far along the limit's path, and the full model's means there.

## The tolerances of the tests

Stated before the crate was measured against the key. `u = 2^-53`.

Part 1, the means of a limit model at given parameters (a key value written to 40 digits is read as the binary64
number nearest to it):

- A common spend rate, population and conditional means (`p / rate`, one division of two binary64 numbers): the
  binary64 number nearest to the key, bit for bit.
- No spend variation, conditional mean: the history's `m`, bit for bit.
- No spend variation, population mean (`scale / (q - 1)`): for `q <= 2`, where `q - 1` is exact, the binary64
  number nearest to the key, bit for bit; for `q > 2`, within `2u` of the key relative to it (one rounding of `q - 1`
  and one of the quotient), or within `2^-1074` where the key lies below `2^-1022`.
- A key value above the largest binary64 number, or below half the smallest subnormal one: refused with "mean
  overflowed or underflowed". A population mean that does not exist (`q <= 1`): refused with the text that begins
  "The gamma-gamma fit is AtModelLimit(NoSpendVariation) with q <= 1".

Part 2, the fits:

- The status that the rule of "The status of a fit" gives from the key's walls, totals and terms `T` and the crate's
  search total is `AtModelLimit` on every base, with the limit the key's leader names; the kept limit model's
  parameters within `2e-12` relative of the key's (the bar of the limit-model key).
- Every mean carries the warning `Some(limit)` of the status.
- A common spend rate, both means: within `2e-14` relative of the key's center (`p / (p / c)`: the center within
  `1e-14`, the bar of the limit-model key, and two roundings; the error of `p` cancels).
- No spend variation, conditional mean: the history's `m`, bit for bit.
- No spend variation, population mean: within `1e-13 (1 + 1 / |q - 1|)` relative of the key, `q` the key's shape
  (the mean `q c / (q - 1)` moves by `1 / |q - 1|` times an error in `ln q`); refused as in part 1 where `q <= 1`.

The changes of unit, on the bases of the key given in dollars and in cents: the same status and warning; the means of
a common spend rate in cents within `1e-13` relative of 100 times those in dollars (each amount rounded once in either
unit, the center a weighted mean of them); the population mean of no spend variation within `1e-10 (1 + 1 / |q - 1|)`
relative of 100 times; the conditional mean of no spend variation the history's own amount in either unit.

These bars are chosen to catch a wrong formula, a swapped limit, a lost factor of the unit or a wrong refusal; those
of part 1 are the rounding of the stated operations.

The generator itself requires its two routes to agree: to `1e-50` relative for the means at given parameters
along the path and `1e-40` for the integral; to `1e-25` relative in `ln` shape and center, `1e-25 (1 + M)` in a
fitted mean log likelihood and `1e-30 M_T` in `T`; and to `1e-24` relative in a mean at a fit (`1e-24 (1 + 1 /
|q - 1|)` for the population mean of no spend variation).
