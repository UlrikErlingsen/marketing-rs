# Gamma-gamma derivatives

`generate.py` builds the answer key in `tests/fixtures/gamma_gamma_derivatives`: the score and the Hessian of the
gamma-gamma weighted mean log likelihood in `(ln p, ln q, ln v)` on synthetic bases, at points inside the search box,
at its corners and at the likelihood's maximum, by two routes. Its docstring describes the bases, the points and the
routes; the key's README gives the magnitudes and the tolerances of the tests.

It ran in 2 minutes 47 seconds on Linux x86-64 (Python 3.13, mpmath 1.4.1 with its Python backend, three worker
processes). The two routes agreed on all 88 cases to `6.5e-68` of `1 + M`.
