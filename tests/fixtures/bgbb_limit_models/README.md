# BG/BB limit models, exact derivatives and fit status

The answer key of `tests/support/bgbb_status_checks.rs` (unit tests of `src/bgbb.rs`). It has three parts, each
verified by two independent routes (see the docstring of `tools/reference/bgbb_limit_models/generate.py`):

1. `likelihoods`: 450 cases of one history `(x, tx, n)` at one parameter point of each of the 15 limit models of
   BG/BB on identified data (355 positive-probability, 95 zero-probability). Route 1 evaluates the closed-form
   limit law at 80 digits; Route 2 evaluates the full BG/BB log likelihood (Fader, Hardie and Shang 2010, equation 5)
   along concentration paths at two concentrations `c1` and `c2` (up to `10^140` at 240 digits for `n > 1000`).
   Positive-probability cases agree between Route 1 and Route 2 to `3.88e-37` at worst; zero-probability cases
   diverge toward `-inf`.
2. `derivatives`: 28 cases of the score (length 4) and symmetric Hessian (4x4) of the weighted mean log likelihood
   of the full model in `(ln alpha, ln beta, ln gamma, ln delta)`, at seven points (ordinary, small-beta, near
   lower and upper walls of `[-12, 12]^4`, and ridges toward limits) on each of four synthetic bases, including
   `large_n_fallback` (`n = 1500`) and `compact_extreme_n` (`n = 10000`) exercising the `n > 1024` Euler-Maclaurin
   fallback. Route 1 evaluates closed-form analytical derivatives via `mp.digamma` and `mp.polygamma(1, .)` at 65
   digits; Route 2 evaluates 4th-order central differences of equation 5 at 90 digits. Both routes agree to
   `9.26e-49` relative to the largest entry at worst.
3. `bases`: 12 synthetic customer bases built with pure integer arithmetic (no real customer data and no published
   numerical observations), covering `InteriorMaximum` (3 bases), `NotIdentified` (2 bases: `all x = 0` and
   `all n <= 2`), all 6 BG/BB `ModelLimit` outcomes (`NoDropout`, `CommonDropout`, `PolarizedDropout`,
   `CommonPurchaseRate`, `PolarizedPurchase`, `CertainPurchase`), and the nested `(Certain, Never)` limit
   (`NoDropout`, log likelihood `0`). Across the 12 bases and 15 limit models, 56 interior limit maxima are keyed
   (51 hit an edge, 73 have probability zero), each polished by 55-digit Newton (Route 1) and checked by direct
   numerical quadrature over the Beta mixing densities / finite mixtures at 45 digits (Route 2).

The model is that of Peter S. Fader, Bruce G. S. Hardie and Jen Shang (2010), "Customer-Base Analysis in a
Discrete-Time Noncontractual Setting", Marketing Science 29(6), 1086-1108, DOI 10.1287/mksc.1100.0580. The limit
models, their likelihoods, and the derivatives are derived in the module documentation of `bgbb`.

`expected.json` states the tolerances applied by the test: `1e-12 * (1 + magnitude)` for a likelihood,
`1e-10 * (1 + max_entry)` for the score and Hessian, and `[key - 1e-8 * (1 + |key|), key + 1e-11 * (1 + |key|)]`
for a fitted limit-model mean log likelihood.

Run `python3 tools/reference/bgbb_limit_models/generate.py generate DIR`, then `seal DIR`. Neither replaces an
existing file. The manifest records the SHA-256 of the generator, the Python and mpmath versions, and the SHA-256
of every other file here; the test pins the manifest's own digest. The generator's SHA-256 is that of the run that
wrote the key; since that run the generator has changed only in its docstrings and comments, which now state the
working precision and tolerances that its code uses. Original inputs, generator, and prose are
MIT OR Apache-2.0; the mpmath notice remains.
