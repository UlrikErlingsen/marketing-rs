# Exponential-gamma derivatives and screen

The answer key of `tests/support/exponential_gamma_screen_checks.rs` (unit tests of
`src/exponential_gamma/screen.rs`). It was computed with mpmath by
`tools/reference/exponential_gamma_derivatives/generate.py`, which never calls the crate.

## The model and the coordinates

Each customer's time to cancellation is exponential with the customer's own rate, and the rates are gamma with shape
`r` and rate parameter `alpha`. The survival is `S(t) = (alpha / (alpha + t))^r` and the density
`f(t) = (r / alpha) (alpha / (alpha + t))^(r + 1)`, stated in Donald G. Morrison and David C. Schmittlein (1980),
"Jobs, Strikes, and Wars: Probability Models for Duration", *Organizational Behavior and Human Performance* 25(2),
224–251, DOI 10.1016/0030-5073(80)90065-3, equations (11) and (10) on page 231. A history `(t, d, w)` contributes
`d (ln r - ln alpha) - (r + d) ln(1 + t / alpha)` to the log likelihood, `d = 1` for a cancellation at `t` and `0` for
a customer still active at `t`.

Over the shares `s_i = w_i / sum w_j` of the counted histories (a history counts when its share, as the fit forms it
in binary64, is positive) the mean log likelihood is `l = sum s_i (d_i (ln r - ln alpha) - (r + d_i) L_i)` with
`L = ln(1 + t / alpha)`. The coordinates are the fit's search coordinates `z = (ln r, ln(alpha / m))`, with
`m = sum s_i t_i` the weighted mean time served; a case's point is the binary64 pair `z` of `inputs.json`, taken
exactly, `r = e^z0` and `alpha = m e^z1` with the exact `m`.

The crate forms the score and the Hessian in closed form (derived here; the module documentation of
`src/exponential_gamma/screen.rs` gives the steps). With `q = t / (alpha + t)`, `p = alpha / (alpha + t)` and `D` the
cancelled share:

```text
g0 = D - r SL           SL = sum s L      SQ = sum s q      SPc = sum over cancellations of s p
g1 = r SQ - SPc         SQP = sum s q p   SQPc = sum over cancellations of s q p
H00 = -r SL    H01 = H10 = r SQ    H11 = -(r SQP + SQPc)
```

The key does not use these forms.

## Files

- `inputs.json`: the bases (`histories` with `t`, `cancelled` and `weight`, each a binary64 number written so that
  it reads back exactly) and the cases (`base`, the point `z`, a `label`).
- `expected.json`: for each case, `n` (the number of histories of the base), the mean `l`, the score `(g0, g1)` and
  the Hessian at the point, each to 50 significant digits; `scale`, the scale `A_e` of each of `g0`, `g1`, `H00`,
  `H01` and `H11` to 20 digits; and for the screen cases, the expected outcome and the exact quantities that decide
  it. `tolerances` and `summary` state the tolerances and the counts.
- `manifest.json`: the SHA-256 of every other file and of the generator, the Python and mpmath versions.
- `requirements.txt`, `LICENSE-MIT`, `LICENSE-APACHE`, `LICENSE-mpmath`.

## Routes

Two routes, neither of which uses the closed forms above, both on the exact shares and the exact point:

1. `mp.diff`, mpmath's numerical differentiation, of `l(z0, z1)` written as the sum of the histories' log
   likelihoods;
2. forward-mode automatic differentiation of the same sum with second-order (hyper-dual) numbers
   `a + b e1 + c e2 + e e1 e2` (`e1^2 = e2^2 = 0`) over mpmath, with the derivative rules of `+`, `-`, `*`, `/`,
   `exp` and `ln` only.

Both run at 100 significant digits, raised by the decimal digits that `1 + t / alpha` loses when a ratio `t / alpha`
is below `1e-30`. The scale of an entry is the sum of the absolute values of the terms that make it up:
`A_g0 = D + r SL`, `A_g1 = r SQ + SPc`, `A_H00 = r SL`, `A_H01 = r SQ`, `A_H11 = r SQP + SQPc`, at 100 digits. The
generator stops unless the routes agree within `1e-45 A_e` on every entry of every case. The largest difference was
`3.8e-91 A_e`. The key stores route 2.

## Tolerances of the tests

- Each entry of the crate's score and Hessian lies within `8 (n + 5) u A_e + 1e-300` of the key, `u = 2^-53`, and the
  crate's `H10` equals its `H01` bit for bit. The bound is derived here to first order in `u`: the shares carry at
  most `(n + 3) u` relative error each; the crate's point differs from the exact one by at most `2u` relative in `r`
  and `(2n + 6) u` in `alpha` (its `m` is formed from rounded shares), and every term's logarithmic derivative in
  `ln r` and in `ln alpha` is at most the term itself (`q <= L`, `|d (q p) / d ln alpha| <= q p`,
  `|d p / d ln alpha| <= p`), so the point's error moves an entry by at most `(2n + 8) u A_e`; each term's own
  evaluation adds at most `9u` relative (assuming the platform's `exp` within one unit and `ln_1p` within two units
  in the last place), each sum of nonnegative terms `(n - 1) u` of itself, the product of a sum with `r` `u` and the
  one addition or subtraction `u`. The total is below `(4n + 21) u A_e`, and the tolerance, `(8n + 40) u A_e`, is at
  least 1.9 times that. The absolute `1e-300` covers terms
  whose ratio `t / alpha` is subnormal or whose `p` underflows. Reading the key's 50-digit strings as binary64 adds
  at most `u A_e`.
- Each screen case reaches its expected outcome exactly.

## The cases

16 bases and 263 cases. The bases: interior maxima (`two_times_censored`, `three_times_spread`, 60 and 300 seeded
draws with gamma rates); weighted data (`zero_weights`: four histories of weight zero or whose share rounds to zero,
one of them a cancellation at `t = 0`; `unequal_weights`: weights over six orders of magnitude); data whose likelihood
rises toward one common cancellation rate (three bases); data without a cancellation; data with a counted
cancellation at `t = 0` (two bases); and extreme data (`t / alpha` overflows at the lower wall of `ln(alpha / m)`;
`t / alpha` subnormal; every time multiplied by `2^600` and by `2^-600`).

On every base: 13 fixed points (`(0, 0)`, `(0.5, -0.75)`, `(-3, 2.5)`, near the lowest `r` at `(-11.5, 0.25)` and
`(-11.9, 1)`, near the highest at `(11.5, -0.5)`, the four corners of the box, and within `5e-5` of a wall at
`(11.99995, 3)`, `(2, -11.99995)` and `(-1, 11.99995)`), and, with a cancellation, a point on the way to one common
cancellation rate (`r / alpha = D / m` at `ln(alpha / m) = 11.5`).

Screen cases, each label checked by the generator on route 2 with the margins below (`tau = 1e-10 (1 + |l|)`; the
screen's box is `(-12, 12)` in both coordinates and the wall margin `1e-4`):

| Label | Count | How the point is made | What holds there | Expected |
|---|---|---|---|---|
| `interior_maximum` | 7 | a root of the score by Newton's method at 100 digits, rounded to binary64 | `-H` positive definite, condition of its unit-diagonal scaling at most `1e8`, Newton point at least `1e-3` inside the box, gain at most `1e-6 tau` | `Pass`, not on a wall |
| `near_maximum` | 7 | the maximum moved along `(1, -1)` | as above, gain in `[1e-2 tau, 0.5 tau]` | `Pass` |
| `stopped_early` | 7 | the maximum moved by `(1e-3, -1e-3)` | `-H` as above, gain at least `100 tau` | `Moves` |
| `saddle` | 1 | a root of the score from a minimum of the profile | `det(-H) <= -1e-6 (H00^2 + H11^2)` | `Indefinite`, not on a wall |
| `toward_limit` | 12 | on a rising base, `ln(alpha / m)` at 3, 6 and 9 and `ln r` at the root of its score; without a cancellation, three fixed points | indefinite with the margin above, or definite with gain at least `100 tau` | the decided outcome (`Moves` 9, `Indefinite` 3) |
| `on_a_wall` | 3 | `ln(alpha / m)` on a wall, `ln r` at the root of its score | the wall's score points out by at least `1e-6 A_g`; the other coordinate's gain at most `1e-6 tau`, its Newton point at least `1e-3` inside | on a wall |
| `corner` | 1 | `(-12, 12)` without a cancellation | both scores point out by at least `1e-6 A_g` | on a wall |
| `wall_not_stationary` | 1 | an `on_a_wall` point with `ln r` moved by `0.05` | the other coordinate's gain at least `100 tau` | not on a wall |
| `wall_pointing_in` | 1 | the lower wall of `ln(alpha / m)` on an interior base | the wall's score points in by at least `1e-6 A_g` | not on a wall |

The inputs are synthetic: invented small bases, and draws from Python's `random.Random` with recorded seeds (dyadic
uniforms), mpmath logarithms at 50 digits and exact rounding up to multiples of `1/1024`, so that no platform `ln` or
`exp` enters an input. Points found at high precision are rounded to binary64, and the key is computed at the rounded
point. No customer data and no published observations. Original inputs, generator and prose are MIT OR Apache-2.0;
the mpmath notice remains.

## Replay

```sh
python -m pip install -r requirements.txt
python3 -B tools/reference/exponential_gamma_derivatives/generate.py generate /tmp/key
python3 -B tools/reference/exponential_gamma_derivatives/generate.py seal /tmp/key
```

`inputs.json` and `expected.json` must be identical to the files here. The run took 38 seconds on Linux x86-64
(Python 3.13, mpmath 1.3.0, one process), and a second run gave identical files.
