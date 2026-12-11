# BG/NBD forecasts at a model limit

The answer key of `tests/support/bgnbd_limit_forecast_checks.rs` (unit tests of `src/bgnbd.rs`): the forecasts of
the limit models of BG/NBD that `bgnbd::Fit::predict` returns under `FitStatus::AtModelLimit`. Each case is one
limit model with its parameters in the caller's time unit, one history `(x, tx, T)` and one horizon; the key holds
the probability of being active, the expected purchases over the horizon if active and their product, or the refusal
the crate must give. `tools/reference/bgnbd_limit_forecasts/generate.py` describes the two routes in its docstring:

- route one, the closed forms that the module documentation of `bgnbd` derives ("Forecasts at a model limit"), at 60
  digits, and for one purchase rate with beta dropout the limit of equation 10 of the source through `hyp1f1`;
- route two, for the expected purchases if active, a numerical integral over the gamma law of the purchase rate
  given activity, a sum over the Poisson count of purchase events, or an integral of the probability of being still
  active, none of them a closed form; for the probability of being active, the full model's probability at points
  that tend to the limit along the paths of "The limit models", at concentrations up to which it closes in.

The routes agree to within 1e-30 relative on every answered case (the largest gap is recorded with each case as
`route_two_gap`). A path check, not a route, evaluates equation 10 of the source for the full model at two
concentrations along the path and requires it to close in on route one; `path_gaps` records it where it was
evaluated.

The key has 1,574 cases over the nine limit models (60 for gamma rates with no dropout, 300 with one probability,
240 polarized and 60 immediate; 386 for one rate with beta dropout, 48 with no dropout, 240 with one probability,
192 polarized and 48 immediate). 1,411 are answered; 163 are refusals: 63 immediate dropout with two or more repeat
purchases, 27 immediate dropout with one, and 73 of one rate with beta dropout beyond the bound of the series, among
them the next binary64 horizon after `rate * horizon = 65,536`, whose answer at exactly 65,536 is keyed. The routes
agree to 3.7e-38 relative at worst; the path check ran on 803 cases, every one closing in to 1e-24 or better at the
second concentration.

The first baseline pair (`r = 0.243, alpha = 4.414, a = 0.793, b = 2.426`) gives the CDNOW BG/NBD estimates from Table 2, p. 281 of Fader, Hardie and Lee (2005), DOI 10.1287/mksc.1040.0098; the remaining parameters are invented near the fits of ordinary, regular-buyer and low-dropout customer bases, and at the
corners of the range the crate's fit can return (`a` and `b` at `e^-12` and `e^16`, rates near `3e-12` and `1.4e12`,
probabilities near `6.9e-13` and `1 - 2^-40`), with histories from no repeat purchase to a million, observation ages
up to 4,330 periods (where the probability of being active falls below the normal range) and horizons from zero to
52,000 periods. No customer data and no other published observations.

The model is that of Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy
Way: An Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098. The
limit models and their forecasts are derived in the module documentation of `bgnbd`.

The test applies to each case the bound that the module documentation derives for it, evaluated at the case's
inputs: for the probability of being active `16 u (1 + |G| + L) + 10 u` relative (`u = 2^-53`, `G` the purchase part
of the log odds, `L` the sum of the absolute values of the logarithms in its dropout part), for the closed forms of
the expected purchases if active `24 u`, for the sum of one rate with beta dropout `(7 K + 10 M + 4) u` with `K` and
`M` bounded from `mu h`, and for their product the sum of the two plus `2 u`; a key below `2^-1022` allows
`1e-9 * 2^-1022` absolutely.

Run `python3 tools/reference/bgnbd_limit_forecasts/generate.py generate DIR`, then `seal DIR`. Neither replaces an
existing file. The manifest records the SHA-256 of the generator, the Python and mpmath versions and the SHA-256 of
every other file here; the test pins the manifest's own digest. The generator's SHA-256 is that of the run that wrote
the key. Since that run the generator has changed only in its docstring and in the `data_origin` text it writes, and
the `data_origin` text in the manifest was edited by hand to the same words. Original inputs, generator and prose are MIT OR
Apache-2.0; the mpmath notice remains.