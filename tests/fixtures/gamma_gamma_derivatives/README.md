# Gamma-gamma derivatives

The answer key of the score and the Hessian of the gamma-gamma weighted mean log likelihood in the log parameters
`(ln p, ln q, ln v)`, which `tests/support/gamma_gamma_screen_checks.rs` compares with `src/gamma_gamma/screen.rs`. It
is written by `tools/reference/gamma_gamma_derivatives/generate.py`, whose docstring describes the bases, the points
and the two routes.

The model is that of Peter S. Fader and Bruce G. S. Hardie (2013), "The Gamma-Gamma Model of Monetary Value", the
authors' technical note, equation 1b, <https://www.brucehardie.com/notes/025/gamma_gamma.pdf>. The closed forms the crate
uses are derived in the module documentation of `src/gamma_gamma/screen.rs`.

A case is a base of rows `(x, m, weight)` and a point `(p, q, v)` of binary64 numbers, each used at its exact value;
the rows of positive weight count, with `f = weight / W` and `W` the sum of the weights in row order, both rounded to
binary64 as the crate rounds them. The key gives the score `g = sum f dl/dz` and the Hessian `H = sum f d2l/dz dz'` at
the exact point, and for each entry a magnitude `M`, the weighted sum over the rows of the sizes of the terms that
the entry is made of. With `a = p x`, `s = a + q`, `t = x m / (v + x m)`, `A = x (q m - p v) / (v + x m)`,
`y_a = A / a`, `y_q = -A / q`, `chi(z) = digamma(z) - ln z` and `chi'(z) = trigamma(z) - 1/z`, a row's sizes are

- `G_p = a (|chi(s)| + |chi(a)| + |ln(1 + y_a)| + min(|y_a|, 1))` for `g_p`,
- `G_q = q (|chi(s)| + |chi(q)| + |ln(1 + y_q)| + min(|y_q|, 1))` for `g_q`,
- `|A|` for `g_v`,
- `G_p + a^2 (chi'(s) + chi'(a)) + a q / s` for `H_pp`, `a q chi'(s) + a q / s` for `H_pq`, `a (1 - t)` for `H_pv`,
- `G_q + q^2 (chi'(s) + chi'(q)) + a q / s` for `H_qq`, `q t` for `H_qv`, and `s t (1 - t)` for `H_vv`.

The key also gives, for the score, the magnitude of the terms of the search's own score (`src/gamma_gamma.rs`,
function `score`), which forms `a ln(1 + y_a)` as `A - a phi(y_a)` and `q ln(1 + y_q)` as `-A - q phi(y_q)` on every
row: `S_p = sum f (a |chi(s)| + a |chi(a)| + |A| + a phi(y_a))`, `S_q = sum f (q |chi(s)| + q |chi(q)| + |A| +
q phi(y_q))` and `S_v = sum f |A|`, with `phi(y) = y - ln(1 + y)`.

## The tolerances of the tests

Stated before the crate was measured against the key, except the term `2^-1074` (below). `u = 2^-53`, `n` is the
number of rows of positive weight.

- Every entry of the screen's score and Hessian: absolute error at most `(64 + n) (u M + 2^-1074)`, with `M` the
  entry's magnitude above.
- The search's own score, with the sign changed: absolute error at most `(64 + n) (u S + 2^-1074)`, with `S` its
  magnitude above.
- The Hessian is symmetric bit for bit.

The bar allows 64 units of `u` for the terms of a row (each term is formed from a few roundings of quantities of its
own size, derived in the module documentation; `chi` and `chi'` to a few units) and `n` more for the recursive sum
over the rows, whose error is at most `(n - 1) u` times the sum of the absolute values of its terms. Below the normal
range a rounding errs by up to `2^-1075` absolutely, whatever the size of its operands, so each of those roundings may
add that much; the term `2^-1074` per rounding matters only for entries below about `1e-305`. (The term `2^-1074` is
not part of the bar stated before measurement; without it the bar allows no error at all on an entry of about
`1.3e-319`, which no binary64 number other than the key's own value can meet.) It is chosen to catch a wrong term, sign or factor,
not to bound every rounding: an entry whose terms cancel, such as the score near a maximum, is checked only to the
size of its terms. The magnitudes are formed in the generator from the exact values, not from the crate's.

The generator itself requires its two routes to agree to `1e-40 (1 + M)` on every entry.

Original inputs, generator and prose are MIT OR Apache-2.0; the mpmath notice remains.
