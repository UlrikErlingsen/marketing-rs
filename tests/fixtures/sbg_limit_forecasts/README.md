# Forecasts of the sBG limit models

The answer key of `tests/sbg_limit_forecasts.rs`. Each case of `inputs.json` is a limit model of sBG (common churn
with its probability `p`, no churn, polarized churn with its share `m`, churn at once) with its binary64 parameter, a
checked forecast of `sbg::Fit` (`survival`, `retention`, `expected_lifetime`, `duration_probability`,
`discounted_lifetime`, `discounted_remaining_lifetime`, `discounted_series`) and its arguments. `expected.json` holds, for each
case, the value at 60 significant digits with its relative bar, or `unbounded` (an expected lifetime that the crate
answers as `None`), or the refusal that the crate must return. The test builds a fit at that limit and checks the
value, the warning that names the limit, and every refusal with its message.

The generator, `tools/reference/sbg_limit_forecasts/generate.py`, computes every value by two routes, the closed form
of the limit model and the full model's own formulas at a beta law on the path into the limit model (or, for a
discount below `10^-3`, the mean over the limit model's atoms), and asserts that they agree within `1e-40`. Its
docstring gives the routes; `tools/reference/sbg_limit_forecasts/README.md` states the forecasts, the refusals and the
bars, which were written before the key.

The limit models, periods and discounts are invented: monthly horizons up to 120 periods, yearly up to 30, periods up
to `2^32 - 1`, discounts from `5e-324` to 1, and parameters at the edges of their range. No customer data and no
published observations.

The model is that of Peter S. Fader and Bruce G. S. Hardie (2007), "How to Project Customer Retention", Journal of
Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074 (read in the authors' May 2006 working paper).

`expected.json` states the tolerances the test applies: relative error at most the case's bar against the exact value,
plus `4 * 2^-1074` absolutely where the exact value is below `2^-1022`; a bar of 0 means equal bits; a value below
`2^-1022` may be refused by the resolution rule and one at or above it must answer; refusals exact.

Run `python3 tools/reference/sbg_limit_forecasts/generate.py generate DIR`, then `seal DIR`. Neither replaces an
existing file. The manifest records the SHA-256 of the generator, the Python and mpmath versions and the SHA-256 of
every other file here; the test pins the manifest's own digest. Original inputs, generator and prose are MIT OR
Apache-2.0; the mpmath notice remains.
