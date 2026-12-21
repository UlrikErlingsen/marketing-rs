# BG/BB forecasts at a model limit

The answer key of `tests/support/bgbb_limit_forecast_checks.rs` (unit tests of `src/bgbb.rs`): the forecasts of
the 15 limit models of BG/BB that `bgbb::Fit::predict` and `bgbb::Fit::discounted_expected_purchases` return
under `FitStatus::AtModelLimit`. Each case specifies one limit model, one history `(x, tx, n)`, and either a
forecast horizon `future_periods` (`predict`) or a per-period discount `discount` (`discounted_expected_purchases`),
with either the high-precision expected values or the expected refusal.

Two independent routes verify every case (see the docstring of `tools/reference/bgbb_limit_forecasts/generate.py`):

- Route 1: the closed-form limit laws at 80 digits (and `mp.hyp2f1` for `(Limit, Beta)` discounted expected
  remaining transactions).
- Route 2: the full BG/BB model (Fader, Hardie and Shang 2010, equations 5, 11, 13, and 14, with `E[1 / (d + q)]`
  evaluated by direct numerical quadrature over the posterior Beta density of `q` for `Beta` and `Common` dropout)
  along concentration paths approaching each limit at two concentrations `c1` and `c2`.

The key has 1,187 `predict` cases (931 answered, 256 zero-probability refusals) and 892
cases under the JSON key `discounted_expected_remaining` (699 answered, 192 zero-probability refusals, 1 series-cap refusal), covering
all 15 limit models plus three subnormal/underflow-`alive` cases verifying log-space scaling. Across all 1,630
answered cases, Route 1 and Route 2 agree to `2.0e-27` relative at worst.

The parameters and histories are invented; no customer data and no published observations are included.

The model is that of Peter S. Fader, Bruce G. S. Hardie and Jen Shang (2010), "Customer-Base Analysis in a
Discrete-Time Noncontractual Setting", Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580. The limit
models and their forecasts are derived in the module documentation of `bgbb`.

`expected.json` records the tolerances applied by the test: `1e-12` relative for `predict` and closed-form
discounted values, `1e-11` relative for `Dropout::Beta` discounted series (which truncates at `2e-14`),
`1e-12 * 2^-1022` absolute below the normal binary64 range, and exact `0` where the key is `0`.

Run `python3 tools/reference/bgbb_limit_forecasts/generate.py generate DIR`, then `seal DIR`. Neither replaces an
existing file. The manifest records the SHA-256 of the generator, the Python and mpmath versions, and the SHA-256
of every other file here; the test pins the manifest's own digest. Original inputs, generator, and prose are
MIT OR Apache-2.0; the mpmath notice remains.
