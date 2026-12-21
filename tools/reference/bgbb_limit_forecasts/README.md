# BG/BB forecasts at a model limit

`generate.py` builds and seals the answer key in `tests/fixtures/bgbb_limit_forecasts`: `probability_alive` and
`expected_future_purchases` for `bgbb::Fit::predict`, and `value` for `bgbb::Fit::discounted_expected_purchases`,
across all 15 limit models of BG/BB by two independent high-precision routes. Its docstring describes the cases and
routes; `tests/fixtures/bgbb_limit_forecasts/README.md` records the counts and tolerances. It ran in 2 minutes 22
seconds on Linux x86_64 (Python 3.14, mpmath 1.4.1, four worker processes).

## Commands

```sh
python3 tools/reference/bgbb_limit_forecasts/generate.py generate DIR
python3 tools/reference/bgbb_limit_forecasts/generate.py seal DIR
```

Original code and prose are MIT OR Apache-2.0.

The manifest identifies the generator used for the run. The generator's documentation has since been corrected to name `bgbb::Fit::discounted_expected_purchases`. The generator still writes the JSON key `discounted_expected_remaining`.
