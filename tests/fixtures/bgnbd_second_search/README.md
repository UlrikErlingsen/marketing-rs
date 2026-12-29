# BG/NBD second search: certified interior maxima on missed small bases

The answer key of `tests/bgnbd_second_search.rs`. Made by `tools/reference/bgnbd_second_search/generate.py`, which
calls nothing of the crate; its docstring gives the likelihood and the two independent high-precision routes.

`inputs.json` holds ten synthetic bases drawn by `tools/reference/bgnbd_two_starts/generate.py` (seed 20261124,
2 to 30 customers, unequal weights), covering every status that stopped below a higher interior maximum before the
second search:

- four from `AtModelLimit(CommonDropout)`: bases `00338`, `03331`, `04556` and `19811`;
- two from `AtModelLimit(NoDropout)`: bases `10130` and `10868`;
- two from `AtModelLimit(PolarizedDropout)`: bases `01087` and `02259`;
- two from `InteriorMaximum` (at a lower interior maximum): bases `05022` and `13880`.

`expected.json` holds, for each base over its weights as given (written to 30 significant digits, with the two
independent routes agreeing to at most `1.05e-38`): the certified interior maximum's log parameters
`(ln r, ln alpha, ln a, ln b)` and parameters `(r, alpha, a, b)`, the total log likelihood, the scaled 1-norm
condition number `kappa` of minus the exact Hessian, the exact inverse covariance matrix of `(ln r, ln alpha, ln a,
ln b)`, and the forecast of row 0 at the base's plain median observation age.

The model is that of Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the Easy
Way: An Alternative to the Pareto/NBD Model", *Marketing Science* 24(2), 275-284, DOI 10.1287/mksc.1040.0098 (using
the likelihood and equation 10 forecast stated in the module documentation of `bgnbd`). All data are synthetic; no
customer data and no published observations.

`manifest.json` records the size and SHA-256 of every other file here and the SHA-256 of the generator, with the Python and
mpmath versions. mpmath is distributed under the BSD 3-clause licence (`LICENSE-mpmath`); this folder is licensed MIT
OR Apache-2.0 like the crate.

The generator hash in `manifest.json` is that of the generator file as it is now, which the test checks. The run that
wrote `inputs.json` and `expected.json` used the generator with SHA-256
`d03905f21f317532d2727c56dab1697adedb2ba1cd6b0fc435297120dee0ccdf`. Since then the generator has changed only in its
docstring and comments, not in its code. Nothing was generated again.
