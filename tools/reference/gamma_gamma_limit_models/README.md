# Gamma-gamma limit models

`generate.py` builds the answer key in `tests/fixtures/gamma_gamma_limit_models`: values of `chi'`, limit-model
likelihoods at given points, the fits of the two limit models on synthetic bases, and the checks of the
identification rule (`generate`), and the fits over the wider shape range with the local-maximum test and the full
model's maximum beyond the search box (`wide`). Its docstring describes the bases, the six parts and their two routes;
the key's README gives the counts and the tolerances of the tests.

It ran in 56 seconds on Linux x86-64 (Python 3.13, mpmath 1.4.1 with its Python backend, three worker processes).

`wide` ran in 2 minutes 49 seconds on the same machine; it also uses python-flint 0.9.0 (MIT, with FLINT, GMP and MPFR under
LGPL-3.0-or-later) for the second route of the full model's maximum. Both libraries only run the generator; nothing
of them is copied into the key.
