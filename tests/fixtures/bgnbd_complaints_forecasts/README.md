# Forecasts of the BG/NBD model with complaints

The answer key of `tests/bgnbd_complaints_forecast_keys.rs` and of
`tests/support/bgnbd_complaints_table_checks.rs` (unit tests of `src/bgnbd_complaints/power_table.rs`). It is written by
`tools/reference/bgnbd_complaints_forecasts/generate.py`, whose docstring gives the formulas, the two routes of each
part and how closely they must agree. The values are written with 34 digits, but not all of those are proven: the two
routes agree to 18 digits for the forecasts and to 22 for the other parts, and beyond that the digits are those of the
first route. The tests need 17.

The model is that of Rutger van Oest and George Knox (2011), "Extending the BG/NBD: A simple model of purchases and
complaints", International Journal of Research in Marketing 28(1), 30-37,
<https://doi.org/10.1016/j.ijresmar.2010.11.001>.

## The parts

1. `powers`: 184 values of `E[(1 + z X)^(-m)]` for `X ~ Beta(p, q)`, with shapes from `1e-6` to `1e5` and second shapes of
   `1e-9` and `1e-25`, `m` from 1.005 to `1e5` and `z` from `1e-12` to `1e9`.
2. `forecasts`: 67 forecasts. Each has the discounted purchases until a finite or infinite horizon, the probability of
   being active at the end of the observation and, for a finite horizon, the one of being active then. They cover
   ordinary customers, `r` near zero, small shapes, 250 purchases, shapes up to `1e5` of the dropout after a purchase
   and up to 1,000 of the complaint share and the dropout after a complaint, very unequal shapes such as 0.05 and
   1,000, and complaint rates that turn much earlier or later than the purchase rate. In the first 61 the finite
   horizons go from a millionth to a million time units. The last six are extreme: a silence of over `1e308` times
   `alpha`, complaints that come `1e10` times faster than purchases, dropout laws with a second shape of `1e-25`, and
   an ordinary customer in a unit of time that makes every age about `1e-17`.
3. `inputs_mbgnbd.json`, `expected_mbgnbd.json`: 6 forecasts of the special case without complaints.

`tests/fixtures/bgnbd_complaints_keys.json` and `tests/bgnbd_complaints_golden.rs` hold older values for the same
functions, from a coarser integration in binary64. For infinite horizons those have about 8 correct digits, and their
tests allow for that. One customer is in both: the endless forecast `low_discount_high_retention` is
245.1069344178019 there and 245.106937703752726 here. This key is the sharper check.

## The tolerances of the tests

Unlike the two routes, these were not fixed before the crate was first compared with the key. They come from the
rounding of the operations and from the largest errors seen.

- `forecasts`: within `1e-14` relative, all outputs. The largest error seen was `3e-15`.
- `inputs_mbgnbd.json`: within `1e-13` relative. The probability of being active uses log-gamma functions there.
- `powers`: within `5e-16 (4 + |ln E| + ln(1 + z))` relative. The value is the exponential of a sum of logarithms, and a
  shape below one adds a term of the size of `1 / z`, so that the units in the last place of those logarithms count.
