# BG/BB limit models and fit status

`generate.py` builds and seals the answer key in `tests/fixtures/bgbb_limit_models`: limit-model likelihoods
across all 15 limit models on identified data, the exact score and Hessian of the full model in log parameters
(including `n > 1024` histories exercising the Euler-Maclaurin fallback), limit-model maxima on 12 synthetic
customer bases, and the fit status of each base, all verified by two independent high-precision routes. Its
docstring describes the routes; `tests/fixtures/bgbb_limit_models/README.md` records the counts and tolerances.
It ran in 4 minutes 43 seconds on Linux x86_64 (Python 3.14, mpmath 1.4.1, four worker processes).

## Commands

```sh
python3 tools/reference/bgbb_limit_models/generate.py generate DIR
python3 tools/reference/bgbb_limit_models/generate.py seal DIR
```

Original code and prose are MIT OR Apache-2.0.
