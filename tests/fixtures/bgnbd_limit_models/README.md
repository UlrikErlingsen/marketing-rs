# BG/NBD limit models, exact derivatives and fit status

The answer key of `tests/support/bgnbd_status_checks.rs` (unit tests of `src/bgnbd.rs`). It has four parts, each
described with its two routes in the docstring of `tools/reference/bgnbd_limit_models/generate.py`:

1. `likelihoods`: 324 cases of one history at one point of one of the nine limit models of BG/NBD. Route one is the
   closed form of the limit law at 80 digits; route two is the full model's likelihood at a point that tends to the
   limit, at two concentrations, at least 120 digits. 40 cases have probability zero under the limit (immediate
   dropout with two or more repeat purchases). Each case records the sum of the absolute values of the additive
   terms of its log likelihood (`magnitude`).
2. `derivatives`: 56 cases of the score and the Hessian of the weighted mean log likelihood of the full model in
   `(ln r, ln alpha, ln a, ln b)`, at seven points on each of eight bases, among them points within 5e-5 of a wall of
   the crate's search box and points far out on ridges toward a limit. Route one is the closed form of the module
   documentation of `bgnbd` at 50 digits; route two is mpmath's numerical differentiation of the log-gamma form of
   the likelihood at 50 digits. They agree to 6.3e-51 relative to the largest entry of each case.
3. `bases[].limits`: for 20 bases (17 simulated, 3 single histories) and each limit model, the largest mean log
   likelihood of the model within the range of the crate's search, by a 50-digit Newton polish of a float search
   (route one), checked by integrals over the mixing densities at 40 digits (route two); 97 are keyed, the others run
   to an edge of the range ("edge") or have probability zero ("zero").
4. `bases[].status`: the label of a base by the rule "the highest likelihood wins, limit models included", from the
   highest point of the full model inside the box, searched from 12 fixed starts and from the wall nearest each
   limit maximum, and the highest limit maximum; 13 bases are labelled (7 `InteriorMaximum`, 5 `AtModelLimit`:
   `PolarizedDropout`, `CommonDropout`, `CommonPurchaseRate` and `NoDropout` twice, and 1 `NotIdentified`), the
   others tie within the margin of the rule or have their highest finite point on a ridge to a wall, and carry no
   label. The three bases of steady buyers win at a limit by about 46 to 50 times the margin, polarized-2 by 1.5
   times and the single history `(2, 8, 12)` by 1.03 times.

The bases are synthetic: weekly simulations with integer arithmetic only (three of steady buyers, with times in
hours), pooled into integer weights, and invented
single histories `(2, 8, 12)`, `(40, 50, 52)` and `(1, 1, 2)`. No customer data and no published observations.

The model is that of Peter S. Fader, Bruce G. S. Hardie and Ka Lok Lee (2005), "'Counting Your Customers' the
Easy Way: An Alternative to the Pareto/NBD Model", Marketing Science 24(2), 275-284, DOI 10.1287/mksc.1040.0098.
The limit models, their likelihoods and the derivatives are derived in the module documentation of `bgnbd`.

`expected.json` states the tolerances the tests apply: 1e-13 times (1 + magnitude) for a likelihood, 1e-10 times
(1 + the largest absolute entry) for the score and the Hessian, and for a limit model's fitted mean at most the key
plus 1e-12 (1 + |key|) and at least the key less 1e-8 (1 + |key|). The last is the search's own resolution with a
margin: the search stops when the mean costs of its simplex differ by less than 1e-10 (1 + |cost|) and its points
by less than 1e-6 in each coordinate. These tolerances are chosen to catch a wrong term or a wrong comparison, not
to bound the rounding of the binary64 arithmetic.

Run `python3 tools/reference/bgnbd_limit_models/generate.py generate DIR`, then `seal DIR`. Neither replaces an
existing file. The manifest records the SHA-256 of the generator and of the generator it imports, the Python and
mpmath versions and the SHA-256 of every other file here; the test pins the manifest's own digest. Original inputs,
generator and prose are MIT OR Apache-2.0; the mpmath notice remains.
