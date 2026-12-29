# Forecasts of the BG/NBD model with complaints

`generate.py` builds the answer key in `tests/fixtures/bgnbd_complaints_forecasts`. Its docstring gives the model, the
formulas and the two routes of each part; the key's README gives the counts and the tolerances of the tests.

It needs python-flint 0.9.0 (MIT, with FLINT, GMP and MPFR under LGPL-3.0-or-later). The library only runs the
generator; nothing of it is copied into the key. The forecasts take about two hours on six cores. Each finished
one is kept in `DIR/parts` until the last, so that a run that stopped goes on from there. The names of those files hold a
hash of the script, so that no answer of another version is taken over, and only files with that hash are removed.
