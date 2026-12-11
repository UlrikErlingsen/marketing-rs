# sBG exact derivatives

The answer key of `tests/support/sbg_derivative_checks.rs` (unit tests of `src/sbg/screen.rs`): the score and the
Hessian of the mean log likelihood of the shifted beta-geometric model in `(ln alpha, ln beta)`, at given binary64
shapes, for synthetic cohorts. `tools/reference/sbg_derivatives/generate.py` writes `inputs.json` and
`expected.json`; its docstring gives the two routes, the cohorts and the points, and
`tools/reference/sbg_derivatives/README.md` gives the derivation of route one and the bar.

- `inputs.json`: the cohorts (survivor counts as decimal strings) and the cases, each a cohort and binary64 values
  of `alpha` and `beta` written so that they read back exactly.
- `expected.json`: for each case the score and the Hessian entries `(uu, uv, vv)` of route one at 60 digits,
  rounded to 30 significant digits; the magnitude `M` of each entry (the sum of the absolute values of the pieces
  of its closed form, divided by the first count); the mean log likelihood; the determinant of minus the Hessian;
  and, where minus the Hessian is positive definite, its condition number scaled to a unit diagonal (1-norm), the
  Newton step and the predicted gain. Route two, mpmath's numerical differentiation of the log-gamma form of the
  likelihood, agrees with route one to `1e-30 M` on every entry, or the generator stops; `routes_agree_to` gives
  the largest difference found.

The bar the tests apply, stated in `expected.json` too: every entry within `1e-14 M` of the key. The screen's tests
compare the crate's Newton screen and wall test with what the key's values decide, where they are not within a
stated distance of a threshold of the screen.

The cohorts are synthetic (exact rational arithmetic and Python's integer random draws) or invented; no customer
data and no published observations. The model is that of Peter S. Fader and Bruce G. S. Hardie (2007), "How to
Project Customer Retention", Journal of Interactive Marketing 21(1), 76-90, DOI 10.1002/dir.20074 (read in the
authors' May 2006 working paper).

Run `python3 tools/reference/sbg_derivatives/generate.py generate DIR`, copy this README, the licence files and
`requirements.txt` into DIR, then run `seal DIR`. Neither step replaces an existing file. The manifest records the
SHA-256 of the generator, the Python and mpmath versions and the SHA-256 of every other file here; the test pins
the manifest's own digest. Inputs, generator and prose are MIT OR Apache-2.0; the mpmath notice remains.
