# Gamma-gamma limit models

The answer key of `tests/support/gamma_gamma_limit_checks.rs` (unit tests of `src/gamma_gamma/limits.rs`). It is
written by `tools/reference/gamma_gamma_limit_models/generate.py`, whose docstring describes the bases, the parts of
the key and their two routes.

The model is that of Peter S. Fader and Bruce G. S. Hardie (2013), "The Gamma-Gamma Model of Monetary Value", the
authors' technical note, equation 1b, <https://www.brucehardie.com/notes/025/gamma_gamma.pdf>. The two limit models
(a common spend rate; no spend variation), their closed-form fits and the identification rule are derived in the
module documentation of `src/gamma_gamma/limits.rs`.

## The parts of the key

1. `chi_prime`: 47 values of `chi'(z) = trigamma(z) - 1/z` for `z` from `1e-6` to `1.5e15`, by polygamma and by a
   numerical derivative of digamma at 120 digits.
2. `points`: 36 weighted mean log likelihoods of a limit model at a given shape and center (6 bases, both limit models,
   three shapes), by the limit density with log-gamma functions and by equation 1b at a concentration of `10^80` along
   the limit's path.
3. `fits`: both limit models fitted to each of 15 bases, 30 fits: 21 with the root of the shape equation inside the
   box, 7 on the upper wall (nearly equal amounts, one customer, equal amounts, and no spend variation on a base whose
   averages spread by about `0.6%`) and 2 on the lower wall (a common rate with repeat counts in the millions or
   billions and averages that spread). Route one is the closed-form center and the root of the shape equation by
   bisection; route two maximizes equation 1b along the limit's path directly. The largest gap between the routes is
   recorded with each fit.
4. `identification`: the mean of equation 1b along the path to the point mass on a base of equal averages and on one
   history (it rises without bound) and on two different averages (it falls), and the interior maximum of the full
   model on a base in which every history has `x = 1`, with the eigenvalues of minus its Hessian.

5. `fits` of the second part (`expected_wide.json`): both limit models fitted to the 15 bases and to seven more over
   the shape's range `(-40, 40)`, 44 fits, by the same two routes, each with the term `T` of the local-maximum test
   by two routes (the closed form, and equation 1b at a concentration of `10^80` less the limit model's mean, times
   `10^80`). The seven: two subscription bases with a price of 9.99 and a few averages a few cents away, 200 histories
   at 9.99 with one purchase at 10.00 by one more customer, two customers at 10.00 and 10.01, 199 histories at 9.99
   with one whose purchases average 0.50 more over its count, and two pooled bases with weights up to `1e9` and
   averages one or two cents apart. Several fits have their shape beyond the search box, up to about `e^35`.
6. `beyond_box`: on the two subscription bases, the full model's maximum beyond the search box (Newton's method at 60
   digits, and the total and gradient in ball arithmetic as the second route), with the eigenvalues of minus its
   Hessian.

The bases include nearly equal amounts, one customer, repeat counts up to 4,294,967,295, weights from `1e-8` to `1e8`,
amounts of `1e-6` and `1e6` together, amounts near `1e300` whose products with the counts exceed the binary64 range,
subnormal amounts, a small-weight outlier, and rows of weight zero. The bases are synthetic: invented, drawn with
Python's integer random draws, or quantiles of a beta prime law rounded to multiples of 1/1024. No customer data and
no published observations.

Run `python3 tools/reference/gamma_gamma_limit_models/generate.py generate DIR`, then `seal DIR`. Neither replaces an
existing file. The manifest records the SHA-256 of the generator, the Python and mpmath versions and the SHA-256 of
every other file here; the test pins the manifest's own digest.

## The tolerances of the tests

Stated before the crate was measured against the key. `M` is the magnitude of a mean: the weighted sum of the
absolute values of the terms `1/2 ln k`, `ln sqrt(2 pi)`, `omega(k)`, `k phi(r - 1)` and `ln m` of each row, which
the key records with each mean.

- `chi'(z) = trigamma(z) - 1/z`: relative error at most `1e-14`.
- The weighted mean log likelihood of a limit model at a given shape and center: absolute error at most
  `1e-13 (1 + M)`.
- The fit of a limit model on a base: the same wall as the key (none, lower or upper) wherever the key's root of the
  shape equation lies more than `1e-9` from a wall in `ln` shape; inside the box, the `ln` shape within `1e-12` of
  the key; on a wall, exactly that wall (`-12` or `12`); the center within `1e-14` relative; the mean within
  `1e-13 (1 + M)`; and the public parameters (in the rows' unit) within `2e-12` relative.

These bars allow about 90 units of `2^-53` (45 units of `2^-52`) relative for the center and `chi'`, about 9,000
units of `2^-53` absolute in `ln` shape, and `1e-13` of the magnitude for a mean. They are chosen to catch a wrong term, a wrong center, a wrong wall or a wrong root,
not to bound the rounding of the binary64 arithmetic: the root of the shape equation and the closed forms are
evaluated to a few units of `2^-53` relative to their terms (derived in the module documentation), and the stopping
rule of the shape solver is `4 * 2^-52 * max(1, |u|)` in `ln` shape.

The generator itself requires its two routes to agree: to `1e-25` relative for a fitted `ln` shape and center and to
`1e-25 (1 + M)` for a fitted mean, and to `1e-30 (1 + M)` for a mean at a given point.

## The wider range and the local-maximum test: the tolerances

The second part of the key, in `inputs_wide.json` and `expected_wide.json`, holds the fits of both limit models over
the shape's range `(-40, 40)` in `ln` shape, with shapes beyond the search box, and the first-order term `T` of the
local-maximum test at each fit; on two bases where a limit model rises inward it also holds the full model's maximum
beyond the search box. The tolerances below were stated before the crate was measured against it.

- The fit of a limit model over `(-40, 40)`: the bars of the fits above, with the ends of the range in place of the
  walls of the box: the same end as the key (none, lower or upper) wherever the key's root lies more than `1e-9` from
  an end in `ln` shape; inside the range, the `ln` shape within `1e-12` of the key; at an end, exactly that end (`-40`
  or `40`); the center within `1e-14` relative; the mean within `1e-13 (1 + M)`; and the public parameters (in the
  rows' unit) within `2e-12` relative.
- The term `T = s/2 (s A - B)` at the fit (the module documentation of `src/gamma_gamma/limits.rs` defines `A` and
  `B`): within `1e-11 M_T + 1e-14 N_T` of the key, with `M_T = s/2 (s A + B)` and `N_T = s^2 sqrt(A C)` recorded with
  each fit, `C = sum f x^2 r^2` (a common rate) or `sum f r^2 / x` (no spend variation). The first part allows for the
  rounding of `A` and `B` and for the fitted shape (an error `du` in `ln` shape moves `T` by at most `2 M_T du`, and
  the `ln`-shape bar is `1e-12`); the second for the rounding of the center by a relative `d` (at most a few units of
  `2^-53`), which moves `T` by at most about `d N_T`.
- The test's verdict: wherever the key's `|T|` exceeds that bound, the crate's fit passes the local-maximum test
  exactly when the key's `T` is negative.
- The full model's maximum beyond the box: on those bases the crate's rule keeps no limit model (`RisesInward`), and
  the key's maximum lies beyond the box, has a negative definite Hessian and a total above the crate's leading limit
  model's total.

The generator requires its two routes for `T` (the closed form, and the mean of equation 1b at a concentration of
`10^80` less the limit model's mean, times `10^80`, at 240 digits) to agree to `1e-30 M_T`, and its two evaluations of
the full model's maximum to agree to `1e-30 (1 + |total|)` in the total and to `1e-20` in the largest entry of the
gradient of the weighted mean in the log parameters.

Original inputs, generator and prose are MIT OR Apache-2.0; the mpmath notice remains. python-flint (MIT, with FLINT, GMP and MPFR
under LGPL-3.0-or-later) runs only in the generator's second part; nothing of it is copied here.
